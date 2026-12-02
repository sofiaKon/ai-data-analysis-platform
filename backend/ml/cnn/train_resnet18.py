import argparse
import csv
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = False


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loaders(root, batch_size, workers):
    normalization = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
        transforms.ToTensor(), normalization,
    ])
    eval_transform = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224),
        transforms.ToTensor(), normalization,
    ])
    datasets_by_split = {
        'train': datasets.ImageFolder(root / 'train', transform=train_transform),
        'val': datasets.ImageFolder(root / 'val', transform=eval_transform),
        'test': datasets.ImageFolder(root / 'test', transform=eval_transform),
    }
    for split, dataset in datasets_by_split.items():
        if dataset.classes != ['Cat', 'Dog']:
            raise ValueError(f'{split}: expected Cat and Dog folders; found {dataset.classes}')
    loaders = {
        split: DataLoader(dataset, batch_size=batch_size, shuffle=(split == 'train'),
                          num_workers=workers, pin_memory=False)
        for split, dataset in datasets_by_split.items()
    }
    return loaders


def configure_stage(model, stage):
    for parameter in model.parameters():
        parameter.requires_grad = stage == 'finetune'
    if stage == 'head':
        for parameter in model.fc.parameters():
            parameter.requires_grad = True


def build_optimizer(model, stage):
    if stage == 'head':
        return torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)
    return torch.optim.AdamW([
        {'params': model.layer4.parameters(), 'lr': 1e-4},
        {'params': model.layer3.parameters(), 'lr': 3e-5},
        {'params': model.layer2.parameters(), 'lr': 1e-5},
        {'params': model.layer1.parameters(), 'lr': 1e-5},
        {'params': model.conv1.parameters(), 'lr': 1e-5},
        {'params': model.bn1.parameters(), 'lr': 1e-5},
        {'params': model.fc.parameters(), 'lr': 3e-4},
    ], weight_decay=1e-4)


def run_epoch(model, loader, criterion, optimizer=None, freeze_batchnorm=False):
    training = optimizer is not None
    model.train(training)
    if training and freeze_batchnorm:
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
    total_loss = total_correct = total = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()
            count = labels.size(0)
            total_loss += loss.item() * count
            total_correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += count
    return total_loss / total, total_correct / total


def save_atomic(payload, path):
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--head-epochs', type=int, default=3)
    parser.add_argument('--finetune-epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.head_epochs, args.finetune_epochs, args.batch_size, args.patience, args.threads) < 1:
        parser.error('Epochs, batch size, patience and threads must be positive')

    root = Path(__file__).resolve().parents[3]
    data_dir = root / 'data' / 'cnn' / 'processed'
    model_dir = root / 'models' / 'cnn'
    report_dir = root / 'reports' / 'cnn'
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / 'training_checkpoint.pth'
    best_path = model_dir / 'resnet18_best.pth'
    history_path = report_dir / 'training_history.csv'

    seed_everything(42)
    torch.set_num_threads(args.threads)
    loaders = make_loaders(data_dir, args.batch_size, args.workers)
    print('Images:', {key: len(loader.dataset) for key, loader in loaders.items()}, flush=True)

    if args.resume:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if (checkpoint['head_epochs'], checkpoint['finetune_epochs']) != (args.head_epochs, args.finetune_epochs):
            raise ValueError('Resume with the same --head-epochs and --finetune-epochs')
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(checkpoint['model'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint['best_loss']
        bad_epochs = checkpoint['bad_epochs']
        last_stage = checkpoint['stage']
        print(f'Resuming from epoch {start_epoch + 1}', flush=True)
    else:
        if checkpoint_path.exists():
            raise FileExistsError('Checkpoint exists. Use --resume to continue, or archive it before a new run.')
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, 2)
        start_epoch, best_loss, bad_epochs, last_stage = 0, float('inf'), 0, None
        with history_path.open('w', newline='', encoding='utf-8') as file:
            csv.writer(file).writerow(['epoch', 'stage', 'train_loss', 'train_accuracy', 'val_loss', 'val_accuracy', 'seconds'])

    criterion = nn.CrossEntropyLoss()
    total_epochs = args.head_epochs + args.finetune_epochs
    optimizer = None
    for epoch in range(start_epoch, total_epochs):
        stage = 'head' if epoch < args.head_epochs else 'finetune'
        if stage != last_stage:
            configure_stage(model, stage)
            optimizer = build_optimizer(model, stage)
            if args.resume and epoch == start_epoch and stage == checkpoint['stage']:
                optimizer.load_state_dict(checkpoint['optimizer'])
            if stage == 'finetune':
                bad_epochs = 0
            last_stage = stage
        elif optimizer is None:
            configure_stage(model, stage)
            optimizer = build_optimizer(model, stage)
            if args.resume:
                optimizer.load_state_dict(checkpoint['optimizer'])

        start = time.perf_counter()
        train_loss, train_acc = run_epoch(model, loaders['train'], criterion, optimizer, freeze_batchnorm=True)
        val_loss, val_acc = run_epoch(model, loaders['val'], criterion)
        elapsed = time.perf_counter() - start
        improved = val_loss < best_loss - 1e-5
        if improved:
            best_loss = val_loss
            bad_epochs = 0
            save_atomic({'model': model.state_dict(), 'classes': ['Cat', 'Dog'],
                         'epoch': epoch + 1, 'val_loss': val_loss, 'val_accuracy': val_acc}, best_path)
        else:
            bad_epochs += 1
        with history_path.open('a', newline='', encoding='utf-8') as file:
            csv.writer(file).writerow([epoch + 1, stage, train_loss, train_acc, val_loss, val_acc, elapsed])
        save_atomic({'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                     'epoch': epoch, 'stage': stage, 'best_loss': best_loss,
                     'bad_epochs': bad_epochs, 'head_epochs': args.head_epochs,
                     'finetune_epochs': args.finetune_epochs}, checkpoint_path)
        print(f'Epoch {epoch + 1}/{total_epochs} [{stage}] '
              f'train_loss={train_loss:.4f} train_acc={train_acc:.4%} '
              f'val_loss={val_loss:.4f} val_acc={val_acc:.4%} '
              f'time={elapsed / 60:.1f}min {"BEST" if improved else ""}', flush=True)
        if stage == 'finetune' and bad_epochs >= args.patience:
            print('Early stopping: validation loss did not improve.', flush=True)
            break

    best = torch.load(best_path, map_location='cpu', weights_only=True)
    model.load_state_dict(best['model'])
    test_loss, test_acc = run_epoch(model, loaders['test'], criterion)
    with (report_dir / 'test_metrics.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['test_loss', 'test_accuracy', 'best_epoch', 'best_val_accuracy'])
        writer.writerow([test_loss, test_acc, best['epoch'], best['val_accuracy']])
    print(f'Test loss: {test_loss:.4f}; test accuracy: {test_acc:.4%}', flush=True)
    print(f'Best model: {best_path}', flush=True)


if __name__ == '__main__':
    main()

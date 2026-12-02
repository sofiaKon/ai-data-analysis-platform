from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
from torch import nn
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from PIL import ImageFile
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')

ImageFile.LOAD_TRUNCATED_IMAGES = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    report_dir = root / 'reports' / 'cnn'
    model_path = root / 'models' / 'cnn' / 'resnet18_best.pth'
    data_path = root / 'data' / 'cnn' / 'processed' / 'test'
    report_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)

    history = pd.read_csv(report_dir / 'training_history.csv')
    for metric in ('loss', 'accuracy'):
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(history['epoch'],
                history[f'train_{metric}'], marker='o', label='Train')
        ax.plot(history['epoch'],
                history[f'val_{metric}'], marker='o', label='Validation')
        ax.axvline(3.5, linestyle='--', color='gray',
                   alpha=0.7, label='Fine-tuning begins')
        ax.set(xlabel='Epoch', ylabel=metric.capitalize(),
               title=f'ResNet-18 Training and Validation {metric.capitalize()}')
        ax.grid(alpha=0.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(report_dir / f'{metric}_curve.png', dpi=180)
        plt.close(fig)

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = datasets.ImageFolder(data_path, transform=transform)
    if dataset.classes != ['Cat', 'Dog']:
        raise ValueError(f'Unexpected classes: {dataset.classes}')
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=False, num_workers=0)
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
    if checkpoint.get('classes') != dataset.classes:
        raise ValueError('Model and dataset class names do not match')
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(dataset.classes))
    model.load_state_dict(checkpoint['model'])
    model.eval()

    truth, predictions, confidences = [], [], []
    with torch.inference_mode():
        for images, labels in loader:
            probabilities = torch.softmax(model(images), dim=1)
            scores, predicted = probabilities.max(dim=1)
            truth.extend(labels.tolist())
            predictions.extend(predicted.tolist())
            confidences.extend(scores.tolist())

    cm = confusion_matrix(truth, predictions, labels=[0, 1])
    disp = ConfusionMatrixDisplay(cm, display_labels=dataset.classes)
    disp.plot(cmap='Blues', values_format='d', colorbar=False)
    plt.title('ResNet-18 Test Confusion Matrix')
    plt.tight_layout()
    plt.savefig(report_dir / 'confusion_matrix.png', dpi=180)
    plt.close()

    report = classification_report(
        truth, predictions, target_names=dataset.classes, output_dict=True, zero_division=0)
    pd.DataFrame(report).transpose().to_csv(
        report_dir / 'classification_report.csv', index_label='class')
    pd.DataFrame(cm, index=dataset.classes, columns=dataset.classes).to_csv(
        report_dir / 'confusion_matrix.csv', index_label='actual\\predicted')
    samples = pd.DataFrame({
        'file': [str(Path(path).relative_to(root)) for path, _ in dataset.samples],
        'actual': [dataset.classes[x] for x in truth],
        'predicted': [dataset.classes[x] for x in predictions],
        'confidence': confidences,
    })
    samples.to_csv(report_dir / 'test_predictions.csv', index=False)

    wrong = samples[samples.actual != samples.predicted].sort_values(
        'confidence', ascending=False)
    fig, axes = plt.subplots(2, 4, figsize=(12, 7))
    for ax, (_, item) in zip(axes.flat, wrong.head(8).iterrows()):
        from PIL import Image
        with Image.open(root / item['file']) as im:
            ax.imshow(im.convert('RGB'))
        ax.set_title(
            f"True: {item['actual']} | Pred: {item['predicted']}\nConfidence: {item['confidence']:.1%}", fontsize=9)
        ax.axis('off')
    for ax in list(axes.flat)[min(8, len(wrong)):]:
        ax.axis('off')
    fig.suptitle('Misclassified Test Images')
    fig.tight_layout()
    fig.savefig(report_dir / 'misclassified_examples.png', dpi=150)
    plt.close(fig)

    print(f"Best checkpoint epoch: {checkpoint['epoch']}")
    print(f"Test images: {len(dataset)}; errors: {len(wrong)}")
    print(classification_report(truth, predictions,
          target_names=dataset.classes, zero_division=0))
    print('Confusion matrix:\n', cm)
    print('Saved reports to:', report_dir)


if __name__ == '__main__':
    main()

from pathlib import Path
from collections import Counter
from io import BytesIO
import csv
import random
import shutil
import zipfile

from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[3]
ARCHIVE = ROOT / 'data' / 'cnn' / 'archive (3).zip'
OUTPUT = ROOT / 'data' / 'cnn' / 'processed'
SEED = 42
SPLITS = ('train', 'val', 'test')
CLASSES = ('Cat', 'Dog')


def main():
    if not ARCHIVE.is_file():
        raise FileNotFoundError(f'Archive not found: {ARCHIVE}')
    if OUTPUT.exists():
        raise FileExistsError(f'Output directory already exists: {OUTPUT}. Move or remove it before rerunning.')

    randomizer = random.Random(SEED)
    valid = {name: [] for name in CLASSES}
    invalid = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        for info in archive.infolist():
            parts = Path(info.filename.replace('\\', '/')).parts
            if len(parts) != 3 or parts[0] != 'PetImages' or parts[1] not in CLASSES or not parts[2].lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            try:
                raw = archive.read(info)
                with Image.open(BytesIO(raw)) as img:
                    img.verify()
                with Image.open(BytesIO(raw)) as img:
                    img = ImageOps.exif_transpose(img)
                    img.convert('RGB').load()
                valid[parts[1]].append(info.filename)
            except (OSError, ValueError, UnidentifiedImageError, EOFError, zipfile.BadZipFile) as exc:
                invalid.append((info.filename, str(exc)))

        if not all(valid.values()):
            raise RuntimeError('Archive must contain valid images for both Cat and Dog.')

        assignments = []
        for label in CLASSES:
            filenames = sorted(valid[label])
            randomizer.shuffle(filenames)
            n = len(filenames)
            train_end = int(n * 0.70)
            val_end = train_end + int(n * 0.15)
            for split, subset in zip(SPLITS, (filenames[:train_end], filenames[train_end:val_end], filenames[val_end:])):
                for idx, source in enumerate(subset):
                    assignments.append((split, label, source, f'{idx:05d}.jpg'))

        try:
            for split, label, source, target in assignments:
                destination = OUTPUT / split / label / target
                destination.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(BytesIO(archive.read(source))) as img:
                    image = ImageOps.exif_transpose(img).convert('RGB')
                    image.save(destination, format='JPEG', quality=95)
        except Exception:
            shutil.rmtree(OUTPUT, ignore_errors=True)
            raise

    counts = Counter((split, label) for split, label, _, _ in assignments)
    with (OUTPUT / 'split_summary.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(('split', 'Cat', 'Dog', 'total'))
        for split in SPLITS:
            cat, dog = counts[split, 'Cat'], counts[split, 'Dog']
            writer.writerow((split, cat, dog, cat + dog))
            print(f'{split:5} | Cat: {cat:5} | Dog: {dog:5} | Total: {cat + dog:5}')
    with (OUTPUT / 'invalid_images.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(('filename', 'error'))
        writer.writerows(invalid)
    print(f'Invalid images skipped: {len(invalid)}')
    print(f'Output: {OUTPUT}')


if __name__ == '__main__':
    main()

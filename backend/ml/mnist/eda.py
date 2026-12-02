
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "mnist"
FIGURES_DIR = ROOT / "reports" / "mnist" / "figures"

DATA_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

X, y = fetch_openml(
    "mnist_784",
    version=1,
    return_X_y=True,
    as_frame=False
)

X = X.astype(np.uint8)
y = y.astype(np.uint8)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=10000,
    random_state=42,
    stratify=y
)

np.savez_compressed(
    DATA_DIR / "mnist.npz",
    X_train=X_train,
    X_test=X_test,
    y_train=y_train,
    y_test=y_test
)

print("=== MNIST DATASET ===")
print("Total images:", len(X))
print("Image size: 28 x 28")
print("Number of classes:", len(np.unique(y)))
print("Training images:", len(X_train))
print("Testing images:", len(X_test))
print("Missing values:", int(np.isnan(X).sum()))

counts = pd.Series(y).value_counts().sort_index()

print("\n=== CLASS DISTRIBUTION ===")
print(counts.to_string())

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for digit, ax in enumerate(axes.flat):
    index = np.where(y == digit)[0][0]
    ax.imshow(X[index].reshape(28, 28), cmap="gray")
    ax.set_title(f"Digit {digit}")
    ax.axis("off")

plt.suptitle("MNIST — Handwritten Digit Samples")
plt.tight_layout()
plt.savefig(
    FIGURES_DIR / "mnist_samples.png",
    dpi=200,
    bbox_inches="tight"
)
plt.show()

plt.figure(figsize=(10, 5))
plt.bar(counts.index.astype(str), counts.values)

plt.title("MNIST — Class Distribution")
plt.xlabel("Digit")
plt.ylabel("Number of Images")
plt.tight_layout()

plt.savefig(
    FIGURES_DIR / "mnist_distribution.png",
    dpi=200,
    bbox_inches="tight"
)
plt.show()

print("\nDataset and figures saved successfully.")

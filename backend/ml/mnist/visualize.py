
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports" / "mnist"
FIGURES = REPORTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(REPORTS / "mnist_model_comparison.csv")
df = df.sort_values("Average Score", ascending=False)

metrics = ["Accuracy", "Precision", "Recall", "F1-score"]
best_model = df.iloc[0]["Model"]

x = np.arange(len(df))
width = 0.19

fig, ax = plt.subplots(figsize=(14, 7))

colors = ["#4472C4", "#ED7D31", "#70AD47", "#9E480E"]

for i, metric in enumerate(metrics):
    values = df[metric].to_numpy()
    positions = x + (i - 1.5) * width

    bars = ax.bar(
        positions,
        values,
        width,
        label=metric,
        color=colors[i]
    )

    for j, bar in enumerate(bars):
        if df.iloc[j]["Model"] != best_model:
            bar.set_alpha(0.35)

ax.set_xticks(x)
ax.set_xticklabels(df["Model"], rotation=20, ha="right")
ax.set_ylim(0, 1.08)
ax.set_ylabel("Evaluation Score")
ax.set_title("MNIST — Machine Learning Model Comparison")
ax.legend(loc="upper right")
ax.grid(axis="y", alpha=0.2)

ax.get_xticklabels()[0].set_color("darkorange")
ax.get_xticklabels()[0].set_fontweight("bold")

fig.tight_layout()
fig.savefig(
    FIGURES / "mnist_model_comparison.png",
    dpi=200,
    bbox_inches="tight"
)
plt.show()

cm = np.load(REPORTS / "mnist_confusion_matrix.npy")

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=range(10),
    yticklabels=range(10)
)

plt.title(f"MNIST — Confusion Matrix ({best_model})")
plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")
plt.tight_layout()

plt.savefig(
    FIGURES / "mnist_confusion_matrix.png",
    dpi=200,
    bbox_inches="tight"
)
plt.show()

print("\nBest model:", best_model)
print("Visualizations saved successfully.")

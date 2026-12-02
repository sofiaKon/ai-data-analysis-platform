
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from backend.ml.titanic.preprocessing import FEATURES, create_preprocessor


ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports" / "titanic"
FIGURES = REPORTS / "figures"
DATA_PATH = ROOT / "data" / "titanic" / "train.csv"
MODEL_PATH = ROOT / "models" / "titanic" / "best_titanic_model.joblib"

FIGURES.mkdir(parents=True, exist_ok=True)

baseline = pd.read_csv(REPORTS / "titanic_baseline_5fold.csv")
tuned = pd.read_csv(REPORTS / "titanic_tuned_5fold.csv")
parameters = pd.read_csv(REPORTS / "titanic_best_parameters.csv")

metrics = [
    "FN+FP",
    "FPR",
    "Recall",
    "Precision",
    "F1-Score",
    "PR_AUC",
    "AUROC",
]

best_row = tuned.loc[tuned["F1-Score"].idxmax()]
best_name = best_row["Model"]

colors = {
    "Baseline": "#4472C4",
    "Tuned": "#ED7D31",
}

plt.rcParams.update({
    "figure.figsize": (12, 6),
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_figure(name):
    plt.tight_layout()
    plt.savefig(
        FIGURES / name,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()
    print(f"Saved: {name}", flush=True)


def plot_all_metrics():
    df = tuned.sort_values(
        "F1-Score", ascending=False
    ).reset_index(drop=True)

    selected = [
        "FPR (오탐률)",
        "Recall (재현율)",
        "Precision (정밀도)",
        "F1-Score",
        "PR_AUC",
        "AUROC",
    ]

    x = np.arange(len(df))
    width = 0.13

    fig, ax = plt.subplots(figsize=(15, 7))

    palette = [
        "#4472C4",
        "#ED7D31",
        "#70AD47",
        "#9E480E",
        "#8064A2",
        "#00A6A6",
    ]

    for i, metric in enumerate(selected):
        positions = x + (i - 2.5) * width

        label = metric.split(" (")[0]

        bars = ax.bar(
            positions,
            df[metric],
            width,
            label=label,
            color=palette[i],
        )

        for j, bar in enumerate(bars):
            if df.iloc[j]["Model"] != best_name:
                bar.set_alpha(0.45)

    ax.set_xticks(x)
    ax.set_xticklabels(
        df["Model"], rotation=20, ha="right"
    )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Evaluation Score")
    ax.set_title(
        "Titanic - Tuned 5-Fold Model Comparison"
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3,
    )

    best_index = df.index[df["Model"] == best_name][0]
    labels = ax.get_xticklabels()
    labels[best_index].set_color("darkorange")
    labels[best_index].set_fontweight("bold")

    save_figure("titanic_tuned_model_comparison.png")


def plot_metric_comparison(metric, filename, title):
    merged = baseline[["Model", metric]].merge(
        tuned[["Model", metric]],
        on="Model",
        suffixes=("_Baseline", "_Tuned"),
    )

    merged = merged.sort_values(
        f"{metric}_Tuned",
        ascending=False,
    ).reset_index(drop=True)

    x = np.arange(len(merged))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))

    bars_baseline = ax.bar(
        x - width / 2,
        merged[f"{metric}_Baseline"],
        width,
        label="Baseline",
        color=colors["Baseline"],
    )

    bars_tuned = ax.bar(
        x + width / 2,
        merged[f"{metric}_Tuned"],
        width,
        label="Tuned (Optuna)",
        color=colors["Tuned"],
    )

    for bars in [bars_baseline, bars_tuned]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.3f}",
                (
                    bar.get_x() + bar.get_width() / 2,
                    height,
                ),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        merged["Model"],
        rotation=20,
        ha="right",
    )
    ax.set_ylim(
        0,
        max(
            merged[f"{metric}_Baseline"].max(),
            merged[f"{metric}_Tuned"].max(),
        ) * 1.15,
    )
    ax.set_ylabel(metric)
    ax.set_title(title)
    ax.legend()

    save_figure(filename)


def evaluate_best_model():
    print("\nEvaluating best model with 5-Fold CV...")

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df["Survived"]

    model = joblib.load(MODEL_PATH)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    y_pred = cross_val_predict(
        clone(model),
        X,
        y,
        cv=cv,
        method="predict",
        n_jobs=1,
    )

    y_prob = cross_val_predict(
        clone(model),
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    return y, y_pred, y_prob


def plot_confusion_matrix(y, y_pred):
    cm = confusion_matrix(
        y,
        y_pred,
        labels=[0, 1],
    )

    fig, ax = plt.subplots(figsize=(8, 7))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Not Survived", "Survived"],
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
        values_format="d",
    )

    ax.grid(False)
    ax.set_title(
        f"Titanic - {best_name} Confusion Matrix\n"
        "5-Fold Out-of-Fold Predictions"
    )

    save_figure("titanic_confusion_matrix.png")

    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion Matrix:")
    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")


def plot_roc_curve(y, y_prob):
    fpr, tpr, _ = roc_curve(y, y_prob)
    auc = roc_auc_score(y, y_prob)

    fig, ax = plt.subplots(figsize=(9, 7))

    ax.plot(
        fpr,
        tpr,
        linewidth=2.5,
        color="#4472C4",
        label=f"{best_name} (AUROC = {auc:.4f})",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random Classifier",
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(
        "Titanic - ROC Curve\n"
        "5-Fold Out-of-Fold Predictions"
    )
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    save_figure("titanic_roc_curve.png")

    print(f"Out-of-Fold AUROC: {auc:.4f}")


def plot_precision_recall_curve(y, y_prob):
    precision, recall, _ = precision_recall_curve(
        y, y_prob
    )

    ap = average_precision_score(y, y_prob)
    prevalence = float(np.mean(y))

    fig, ax = plt.subplots(figsize=(9, 7))

    ax.plot(
        recall,
        precision,
        linewidth=2.5,
        color="#ED7D31",
        label=f"{best_name} (AP = {ap:.4f})",
    )

    ax.axhline(
        prevalence,
        linestyle="--",
        color="gray",
        label=f"Baseline = {prevalence:.4f}",
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(
        "Titanic - Precision-Recall Curve\n"
        "5-Fold Out-of-Fold Predictions"
    )
    ax.legend(loc="lower left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    save_figure("titanic_precision_recall_curve.png")

    print(f"Out-of-Fold PR-AUC (AP): {ap:.4f}")


def main():
    print("\n=== TITANIC VISUALIZATION ===")
    print(f"Best Model: {best_name}")

    plot_all_metrics()

    plot_metric_comparison(
        "F1-Score",
        "titanic_f1_comparison.png",
        "Titanic - F1-Score Before and After Optuna",
    )

    plot_metric_comparison(
        "AUROC",
        "titanic_auroc_comparison.png",
        "Titanic - AUROC Before and After Optuna",
    )

    plot_metric_comparison(
        "PR_AUC",
        "titanic_prauc_comparison.png",
        "Titanic - PR-AUC Before and After Optuna",
    )

    y, y_pred, y_prob = evaluate_best_model()

    plot_confusion_matrix(y, y_pred)
    plot_roc_curve(y, y_prob)
    plot_precision_recall_curve(y, y_prob)

    print("\nAll visualizations saved successfully.")
    print(f"Output directory: {FIGURES}")


if __name__ == "__main__":
    main()

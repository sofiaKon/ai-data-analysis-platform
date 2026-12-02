
from pathlib import Path
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT / "data" / "mnist" / "mnist.npz"
MODELS_DIR = ROOT / "models" / "mnist" / "tuned"
REPORTS_DIR = ROOT / "reports" / "mnist"
FIGURES_DIR = REPORTS_DIR / "figures"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = [
    "KNN",
    "Logistic Regression",
    "Naive Bayes",
    "Decision Tree",
    "Random Forest",
    "Linear SVM",
]


def load_test_data():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    with np.load(DATA_PATH, allow_pickle=False) as data:
        print("Dataset keys:", data.files)

        if "X_test" not in data or "y_test" not in data:
            raise KeyError(
                "Dataset must contain X_test and y_test."
            )

        X_test = data["X_test"]
        y_test = data["y_test"]

    if X_test.ndim == 3 and X_test.shape[1:] == (28, 28):
        X_test = X_test.reshape(len(X_test), 784)

    if X_test.ndim != 2 or X_test.shape[1] != 784:
        raise ValueError(
            f"Unexpected X_test shape: {X_test.shape}"
        )

    y_test = y_test.reshape(-1)

    if len(X_test) != len(y_test):
        raise ValueError(
            "X_test and y_test have different sample counts."
        )

    X_test = X_test.astype(np.float32) / 255.0

    return X_test, y_test


def find_model_file(model_name):
    candidates = [
        MODELS_DIR / f"{model_name}.joblib",
        MODELS_DIR / f"{model_name.lower()}.joblib",
        MODELS_DIR / (
            model_name.lower().replace(" ", "_") + ".joblib"
        ),
        MODELS_DIR / (
            model_name.lower().replace(" ", "_") + "_tuned.joblib"
        ),
    ]

    for path in candidates:
        if path.is_file():
            return path

    available = [
        path.name for path in MODELS_DIR.glob("*.joblib")
    ]

    raise FileNotFoundError(
        f"Model not found: {model_name}\n"
        f"Available model files: {available}"
    )


def save_confusion_matrix(matrix, model_name):
    filename = model_name.lower().replace(" ", "_")

    fig, ax = plt.subplots(figsize=(8, 7))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=np.arange(10),
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False,
    )

    ax.set_title(
        f"MNIST — {model_name}\nTest Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{filename}_test_confusion_matrix.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_model_comparison(results):
    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
    ]

    x = np.arange(len(results))
    width = 0.18

    fig, ax = plt.subplots(figsize=(12, 6))

    for index, metric in enumerate(metrics):
        positions = x + (index - 1.5) * width

        ax.bar(
            positions,
            results[metric],
            width=width,
            label=metric,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(
        results["Model"],
        rotation=20,
        ha="right",
    )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("MNIST — Final Test Model Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "test_model_comparison.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_per_class_f1(results_by_class):
    fig, ax = plt.subplots(figsize=(11, 5.5))

    for model_name, class_scores in results_by_class.items():
        ax.plot(
            np.arange(10),
            class_scores,
            marker="o",
            label=model_name,
        )

    ax.set_xticks(np.arange(10))
    ax.set_xlabel("Digit")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1.05)
    ax.set_title("MNIST — Per-Class Test F1-score")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "test_per_class_f1.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    print("\n=== MNIST FINAL TEST EVALUATION ===")

    X_test, y_test = load_test_data()

    print(f"Test samples: {len(y_test)}")
    print(f"Features: {X_test.shape[1]}")

    results = []
    per_class_results = {}
    predictions = pd.DataFrame({
        "Actual": y_test,
    })

    for model_name in MODEL_NAMES:
        print(f"\nEvaluating: {model_name}", flush=True)

        model_path = find_model_file(model_name)
        model = joblib.load(model_path)

        start = time.perf_counter()

        y_pred = model.predict(X_test)

        prediction_time = time.perf_counter() - start

        metrics = {
            "Model": model_name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(
                y_test,
                y_pred,
                average="macro",
                zero_division=0,
            ),
            "Recall": recall_score(
                y_test,
                y_pred,
                average="macro",
                zero_division=0,
            ),
            "F1-score": f1_score(
                y_test,
                y_pred,
                average="macro",
                zero_division=0,
            ),
            "Prediction Time (s)": prediction_time,
        }

        results.append(metrics)

        predictions[model_name] = y_pred

        matrix = confusion_matrix(
            y_test,
            y_pred,
            labels=np.arange(10),
        )

        filename = model_name.lower().replace(" ", "_")

        np.save(
            REPORTS_DIR / f"{filename}_test_confusion_matrix.npy",
            matrix,
        )

        save_confusion_matrix(matrix, model_name)

        report = classification_report(
            y_test,
            y_pred,
            labels=np.arange(10),
            output_dict=True,
            zero_division=0,
        )

        pd.DataFrame(report).transpose().to_csv(
            REPORTS_DIR / f"{filename}_classification_report.csv",
            index_label="Class",
        )

        per_class_results[model_name] = [
            report[str(digit)]["f1-score"]
            for digit in range(10)
        ]

        print(
            f"Accuracy: {metrics['Accuracy']:.4f} | "
            f"F1-score: {metrics['F1-score']:.4f} | "
            f"Prediction time: {prediction_time:.2f}s",
            flush=True,
        )

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "F1-score",
        ascending=False,
    ).reset_index(drop=True)

    results_df.to_csv(
        REPORTS_DIR / "test_model_comparison.csv",
        index=False,
    )

    predictions.to_csv(
        REPORTS_DIR / "test_predictions.csv",
        index=False,
    )

    save_model_comparison(results_df)
    save_per_class_f1(per_class_results)

    best_model = results_df.iloc[0]["Model"]

    print("\n=== FINAL TEST RESULTS ===")
    print(
        results_df.round(4).to_string(index=False)
    )

    print(f"\nBest test model: {best_model}")
    print(f"Reports: {REPORTS_DIR}")
    print(f"Figures: {FIGURES_DIR}")
    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()

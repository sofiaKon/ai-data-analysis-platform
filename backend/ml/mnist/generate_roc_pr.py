from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports" / "mnist"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models" / "mnist"
DATA = [ROOT / "data" / "mnist" / "mnist.npz", ROOT / "data" / "second_dataset" / "mnist.npz"]
NAMES = {
    "KNN": "knn",
    "Random Forest": "random_forest",
    "Logistic Regression": "logistic_regression",
    "Linear SVM": "linear_svm",
    "Decision Tree": "decision_tree",
    "Naive Bayes": "naive_bayes",
}


def find_model(stem):
    for folder in (MODELS / "tuned", MODELS / "legacy", MODELS):
        for name in (f"{stem}.joblib", f"{stem}_tuned.joblib", f"{stem}.pkl"):
            path = folder / name
            if path.is_file():
                return path
    return None


def main():
    data_path = next((p for p in DATA if p.is_file()), None)
    if data_path is None:
        raise FileNotFoundError("MNIST dataset not found in data/mnist or data/second_dataset")

    with np.load(data_path, allow_pickle=False) as data:
        X = data["X_test"].reshape(-1, 784).astype(np.float32)
        y = data["y_test"].reshape(-1).astype(int)
    if X.max() > 1:
        X /= 255.0
    classes = np.arange(10)
    y_binary = label_binarize(y, classes=classes)

    expected_path = REPORTS / "test_model_comparison.csv"
    expected = pd.read_csv(expected_path) if expected_path.is_file() else None
    rows = []
    curves = []

    for name, stem in NAMES.items():
        path = find_model(stem)
        if path is None:
            print(f"SKIP {name}: model not found", flush=True)
            continue
        print(f"Evaluating {name}: {path}", flush=True)
        model = joblib.load(path)
        model_classes = np.asarray(getattr(model, "classes_", []))
        if len(model_classes) != 10 or set(model_classes.tolist()) != set(classes.tolist()):
            print(f"SKIP {name}: expected ten digit classes", flush=True)
            del model
            continue
        if hasattr(model, "predict_proba"):
            scores = np.asarray(model.predict_proba(X), dtype=float)
        elif hasattr(model, "decision_function"):
            scores = np.asarray(model.decision_function(X), dtype=float)
        else:
            print(f"SKIP {name}: no probability or decision scores", flush=True)
            del model
            continue
        scores = scores[:, np.argsort(model_classes)]
        if scores.shape != y_binary.shape or not np.isfinite(scores).all():
            print(f"SKIP {name}: invalid scores", flush=True)
            del model
            continue
        pred = np.asarray(model.predict(X)).astype(int)
        accuracy = accuracy_score(y, pred)
        if expected is not None and {"Model", "Accuracy"}.issubset(expected.columns):
            reference = expected.loc[expected["Model"].astype(str).str.casefold() == name.casefold(), "Accuracy"]
            if not reference.empty and abs(accuracy - float(reference.iloc[0])) > 0.03:
                print(f"WARNING {name}: computed accuracy {accuracy:.4f} differs from saved {float(reference.iloc[0]):.4f}; check preprocessing/model version", flush=True)
                del model
                continue
        fpr, tpr, _ = roc_curve(y_binary.ravel(), scores.ravel())
        precision, recall, _ = precision_recall_curve(y_binary.ravel(), scores.ravel())
        auc = roc_auc_score(y_binary.ravel(), scores.ravel())
        ap = average_precision_score(y_binary.ravel(), scores.ravel())
        rows.append({"Model": name, "Accuracy": accuracy, "ROC-AUC (micro)": auc, "Average Precision (micro)": ap})
        curves.append((name, fpr, tpr, recall, precision, auc, ap))
        print(f"{name}: accuracy={accuracy:.4f} AUROC={auc:.4f} AP={ap:.4f}", flush=True)
        del model

    if not rows:
        sys.exit("No valid models found. No ROC/PR charts were generated.")

    FIGURES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(REPORTS / "roc_pr_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, fpr, tpr, _, _, auc, _ in curves:
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", linewidth=1.6)
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Random classifier")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="MNIST — Micro-average ROC (10 classes)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "roc_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    for name, _, _, recall, precision, _, ap in curves:
        ax.plot(recall, precision, label=f"{name} (AP={ap:.3f})", linewidth=1.6)
    ax.axhline(0.1, color="gray", linestyle="--", label="Class prevalence")
    ax.set(xlabel="Recall", ylabel="Precision", title="MNIST — Micro-average Precision–Recall")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES / "precision_recall_comparison.png", dpi=150)
    plt.close(fig)
    print(f"Saved {len(rows)} models' metrics and charts to {REPORTS}", flush=True)


if __name__ == "__main__":
    main()

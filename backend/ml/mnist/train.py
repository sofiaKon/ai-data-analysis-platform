
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data" / "mnist" / "mnist.npz"
MODELS_DIR = ROOT / "models" / "mnist" / "baseline"
REPORTS_DIR = ROOT / "reports" / "mnist"
FIGURES_DIR = REPORTS_DIR / "figures"

for directory in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    directory.mkdir(parents=True, exist_ok=True)

with np.load(DATA_PATH) as data:
    X_train = data["X_train"].astype(np.float32) / 255.0
    X_test = data["X_test"].astype(np.float32) / 255.0
    y_train = data["y_train"]
    y_test = data["y_test"]

models = {
    "KNN": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    "Logistic Regression": LogisticRegression(
        max_iter=500, solver="lbfgs"
    ),
    "Naive Bayes": MultinomialNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    "Linear SVM": LinearSVC(
        max_iter=3000, dual=False, random_state=42
    ),
}

results = []
parameters = []

for name, model in models.items():
    filename = name.lower().replace(" ", "_")
    model_path = MODELS_DIR / f"{filename}.joblib"

    print(f"\nTraining: {name}", flush=True)
    start = time.perf_counter()

    model.fit(X_train, y_train)
    training_time = time.perf_counter() - start

    joblib.dump(model, model_path)

    predictions = model.predict(X_test)

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "F1-score": f1_score(
            y_test, predictions, average="macro", zero_division=0
        ),
        "Training Time (s)": round(training_time, 2),
    }

    metrics["Average Score"] = np.mean([
        metrics["Accuracy"],
        metrics["Precision"],
        metrics["Recall"],
        metrics["F1-score"],
    ])

    results.append(metrics)

    parameters.append({
        "Model": name,
        "Parameters": json.dumps(
            model.get_params(),
            ensure_ascii=False,
            default=str,
        ),
    })

    matrix = confusion_matrix(
        y_test, predictions, labels=np.arange(10)
    )
    np.save(REPORTS_DIR / f"{filename}_confusion_matrix.npy", matrix)

    print(
        f"Accuracy: {metrics['Accuracy']:.4f} | "
        f"F1: {metrics['F1-score']:.4f} | "
        f"Time: {training_time:.2f}s",
        flush=True,
    )

df = pd.DataFrame(results).sort_values(
    "Average Score", ascending=False
)

df.to_csv(REPORTS_DIR / "baseline_comparison.csv", index=False)

pd.DataFrame(parameters).to_csv(
    REPORTS_DIR / "baseline_hyperparameters.csv", index=False
)

best_name = df.iloc[0]["Model"]
best_filename = best_name.lower().replace(" ", "_")

print("\n=== BASELINE MODEL COMPARISON ===")
print(df.round(4).to_string(index=False))
print(f"\nBest baseline model: {best_name}")
print(f"Saved models: {MODELS_DIR}")
print("Training completed successfully.")


from pathlib import Path

import joblib
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from backend.ml.titanic.preprocessing import FEATURES, create_preprocessor


ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data" / "titanic" / "train.csv"
MODELS_DIR = ROOT / "models" / "titanic" / "baseline"
REPORTS_DIR = ROOT / "reports" / "titanic"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)

X = df[FEATURES]
y = df["Survived"]

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        random_state=42,
        eval_metric="logloss"
    )
}

results = []
trained_models = {}

for name, model in models.items():
    print(f"\nTraining: {name}")

    pipeline = Pipeline([
        ("preprocessor", clone(create_preprocessor())),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_val)
    y_prob = pipeline.predict_proba(X_val)[:, 1]

    metrics = {
        "Model": name,
        "Recall": recall_score(y_val, y_pred),
        "F1-score": f1_score(y_val, y_pred),
        "AUROC": roc_auc_score(y_val, y_prob),
        "PR-AUC": average_precision_score(y_val, y_prob)
    }

    results.append(metrics)
    trained_models[name] = pipeline

results_df = pd.DataFrame(results)

results_df["Average Score"] = results_df[
    ["Recall", "F1-score", "AUROC", "PR-AUC"]
].mean(axis=1)

results_df = results_df.sort_values(
    "Average Score",
    ascending=False
)

print("\n=== MODEL COMPARISON ===")
print(results_df.round(4).to_string(index=False))

best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]

joblib.dump(
    best_model,
    MODELS_DIR / "best_titanic_model.joblib"
)

results_df.to_csv(
    REPORTS_DIR / "model_comparison.csv",
    index=False
)

print(f"\nBest Model: {best_name}")
print("Model saved successfully.")

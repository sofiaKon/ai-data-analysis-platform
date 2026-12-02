
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import optuna
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from backend.ml.titanic.preprocessing import FEATURES, create_preprocessor


warnings.filterwarnings("ignore", category=UserWarning)
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data" / "titanic" / "train.csv"
MODELS_DIR = ROOT / "models" / "titanic"
REPORTS_DIR = ROOT / "reports" / "titanic"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5
N_TRIALS = 50
TUNING_METRIC = "f1"

MODEL_NAMES = [
    "KNN",
    "Logistic Regression",
    "Naive Bayes",
    "Decision Tree",
    "Random Forest",
    "XGBoost",
]


def make_model(name, params=None):
    params = params or {}

    if name == "KNN":
        return KNeighborsClassifier(**params)

    if name == "Logistic Regression":
        return LogisticRegression(
            solver="liblinear",
            max_iter=1000,
            random_state=RANDOM_STATE,
            **params,
        )

    if name == "Naive Bayes":
        return GaussianNB(**params)

    if name == "Decision Tree":
        return DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            **params,
        )

    if name == "Random Forest":
        return RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            **params,
        )

    if name == "XGBoost":
        return XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
            **params,
        )

    raise ValueError(f"Unknown model: {name}")


def suggest_params(name, trial):
    if name == "KNN":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 3, 31),
            "weights": trial.suggest_categorical(
                "weights", ["uniform", "distance"]
            ),
            "p": trial.suggest_int("p", 1, 2),
        }

    if name == "Logistic Regression":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "penalty": trial.suggest_categorical(
                "penalty", ["l1", "l2"]
            ),
        }

    if name == "Naive Bayes":
        return {
            "var_smoothing": trial.suggest_float(
                "var_smoothing", 1e-11, 1e-5, log=True
            ),
        }

    if name == "Decision Tree":
        return {
            "criterion": trial.suggest_categorical(
                "criterion", ["gini", "entropy"]
            ),
            "max_depth": trial.suggest_int("max_depth", 2, 12),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
        }

    if name == "Random Forest":
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 400, step=50
            ),
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", "log2"]
            ),
        }

    if name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 50, 300, step=50
            ),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.6, 1.0
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "min_child_weight": trial.suggest_int(
                "min_child_weight", 1, 7
            ),
            "gamma": trial.suggest_float("gamma", 0.0, 0.5),
        }

    raise ValueError(f"Unknown model: {name}")


def pipeline_for(model):
    return Pipeline([
        ("preprocessor", create_preprocessor()),
        ("model", model),
    ])


def evaluate_cv(model, X, y, cv):
    scores = {
        "FN+FP (오분류 수)": [],
        "FPR (오탐률)": [],
        "Recall (재현율)": [],
        "Precision (정밀도)": [],
        "F1-Score": [],
        "PR_AUC": [],
        "AUROC": [],
    }

    for train_idx, val_idx in cv.split(X, y):
        estimator = clone(pipeline_for(model))

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]
        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        estimator.fit(X_train, y_train)

        y_pred = estimator.predict(X_val)
        y_prob = estimator.predict_proba(X_val)[:, 1]

        tn, fp, fn, tp = confusion_matrix(
            y_val, y_pred, labels=[0, 1]
        ).ravel()

        scores["FN+FP (오분류 수)"].append(fn + fp)

        scores["FPR (오탐률)"].append(
            fp / (fp + tn) if fp + tn else 0.0
        )

        scores["Recall (재현율)"].append(
            recall_score(y_val, y_pred, zero_division=0)
        )

        scores["Precision (정밀도)"].append(
            precision_score(y_val, y_pred, zero_division=0)
        )

        scores["F1-Score"].append(
            f1_score(y_val, y_pred, zero_division=0)
        )

        scores["PR_AUC"].append(
            average_precision_score(y_val, y_prob)
        )

        scores["AUROC"].append(
            roc_auc_score(y_val, y_prob)
        )

    return {
        key: float(np.mean(values))
        for key, values in scores.items()
    }


def evaluate_models(names, X, y, cv, parameters=None):
    results = []

    for name in names:
        params = (
            parameters.get(name, {})
            if parameters is not None
            else {}
        )

        print(f"Evaluating: {name}", flush=True)

        model = make_model(name, params)
        metrics = evaluate_cv(model, X, y, cv)

        results.append({
            "Model": name,
            **metrics,
        })

    return pd.DataFrame(results)


def tune_model(name, X, y, cv):
    def objective(trial):
        params = suggest_params(name, trial)
        model = make_model(name, params)
        pipeline = pipeline_for(model)

        scores = cross_val_score(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=TUNING_METRIC,
            n_jobs=1,
            error_score="raise",
        )

        return float(scores.mean())

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=RANDOM_STATE
        ),
        study_name=name,
    )

    study.optimize(
        objective,
        n_trials=N_TRIALS,
        show_progress_bar=True,
    )

    return study


def main():
    print("\n=== TITANIC CROSS VALIDATION & OPTUNA ===", flush=True)

    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]
    y = df["Survived"]

    print(f"\nDataset shape: {df.shape}", flush=True)
    print(f"Training features: {FEATURES}", flush=True)
    print("Target: Survived", flush=True)
    print(f"Cross Validation: {N_SPLITS}-Fold", flush=True)
    print(f"Optuna trials per model: {N_TRIALS}", flush=True)

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    print("\n=== BASELINE 5-FOLD ===", flush=True)

    baseline_df = evaluate_models(
        MODEL_NAMES,
        X,
        y,
        cv,
    )

    baseline_df = baseline_df.round(4)

    print(
        "\n[Baseline 5-Fold Performance]",
        flush=True,
    )
    print(
        baseline_df.to_string(index=False),
        flush=True,
    )

    baseline_df.to_csv(
        REPORTS_DIR / "titanic_baseline_5fold.csv",
        index=False,
    )

    print("\n=== OPTUNA HYPERPARAMETER TUNING ===", flush=True)

    best_parameters = {}
    tuning_results = []

    for name in MODEL_NAMES:
        print(
            f"\nTuning: {name} ({N_TRIALS} trials)",
            flush=True,
        )

        study = tune_model(name, X, y, cv)

        best_parameters[name] = study.best_params

        tuning_results.append({
            "Model": name,
            "Best CV F1": study.best_value,
            "Best Parameters": json.dumps(
                study.best_params,
                ensure_ascii=False,
            ),
        })

        print(
            f"Best F1: {study.best_value:.4f}",
            flush=True,
        )
        print(
            f"Best Parameters: {study.best_params}",
            flush=True,
        )

        pd.DataFrame(tuning_results).to_csv(
            REPORTS_DIR / "titanic_best_parameters.csv",
            index=False,
        )

    print("\n=== TUNED 5-FOLD ===", flush=True)

    tuned_df = evaluate_models(
        MODEL_NAMES,
        X,
        y,
        cv,
        parameters=best_parameters,
    )

    tuned_df = tuned_df.round(4)

    print(
        "\n[Tuned 5-Fold Performance]",
        flush=True,
    )
    print(
        tuned_df.to_string(index=False),
        flush=True,
    )

    tuned_df.to_csv(
        REPORTS_DIR / "titanic_tuned_5fold.csv",
        index=False,
    )

    comparison = baseline_df.merge(
        tuned_df,
        on="Model",
        suffixes=("_Baseline", "_Tuned"),
    )

    comparison["F1_Improvement"] = (
        comparison["F1-Score_Tuned"]
        - comparison["F1-Score_Baseline"]
    )

    comparison.to_csv(
        REPORTS_DIR / "titanic_optuna_comparison.csv",
        index=False,
    )

    print("\n=== BASELINE VS TUNED ===", flush=True)
    print(
        comparison[
            [
                "Model",
                "F1-Score_Baseline",
                "F1-Score_Tuned",
                "F1_Improvement",
            ]
        ].to_string(index=False),
        flush=True,
    )

    best_idx = tuned_df["F1-Score"].idxmax()
    best_name = tuned_df.loc[best_idx, "Model"]
    best_params = best_parameters[best_name]

    best_pipeline = pipeline_for(
        make_model(best_name, best_params)
    )

    best_pipeline.fit(X, y)

    model_path = MODELS_DIR / "best_titanic_model.joblib"

    joblib.dump(
        best_pipeline,
        model_path,
    )

    print("\n=== FINAL RESULT ===", flush=True)
    print(f"Best Model: {best_name}", flush=True)
    print(f"Best Parameters: {best_params}", flush=True)
    print(
        f"Best F1-Score: {tuned_df.loc[best_idx, 'F1-Score']:.4f}",
        flush=True,
    )
    print(f"Model saved: {model_path}", flush=True)
    print(f"Reports saved: {REPORTS_DIR}", flush=True)


if __name__ == "__main__":
    main()

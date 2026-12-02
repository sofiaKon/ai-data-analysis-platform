
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.base import clone
import matplotlib.pyplot as plt
from pathlib import Path
import json
import time
import warnings

import joblib
import numpy as np
import optuna
import pandas as pd
import matplotlib

matplotlib.use("Agg")


warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = ROOT / "data" / "mnist" / "mnist.npz"
BASELINE_DIR = ROOT / "models" / "mnist" / "baseline"
TUNED_DIR = ROOT / "models" / "mnist" / "tuned"
REPORTS_DIR = ROOT / "reports" / "mnist"
FIGURES_DIR = REPORTS_DIR / "figures"

for directory in (TUNED_DIR, REPORTS_DIR, FIGURES_DIR):
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_TRIALS = 20
TUNING_SAMPLE_SIZE = 12000
CV_FOLDS_TUNING = 3
CV_FOLDS_FINAL = 5

MODEL_NAMES = [
    "KNN",
    "Logistic Regression",
    "Naive Bayes",
    "Decision Tree",
    "Random Forest",
    "Linear SVM",
]


def filename_for(name):
    return name.lower().replace(" ", "_")


def create_baseline_models():
    return {
        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            n_jobs=-1,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=500,
            solver="lbfgs",
        ),
        "Naive Bayes": MultinomialNB(),
        "Decision Tree": DecisionTreeClassifier(
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Linear SVM": LinearSVC(
            max_iter=3000,
            dual=False,
            random_state=RANDOM_STATE,
        ),
    }


def suggest_parameters(trial, name):
    if name == "KNN":
        return {
            "n_neighbors": trial.suggest_int(
                "n_neighbors", 3, 25, step=2
            ),
            "weights": trial.suggest_categorical(
                "weights", ["uniform", "distance"]
            ),
            "p": trial.suggest_int("p", 1, 2),
        }

    if name == "Logistic Regression":
        return {
            "C": trial.suggest_float(
                "C", 0.001, 100.0, log=True
            ),
            "solver": "lbfgs",
            "max_iter": 500,
        }

    if name == "Naive Bayes":
        return {
            "alpha": trial.suggest_float(
                "alpha", 0.001, 10.0, log=True
            ),
            "fit_prior": trial.suggest_categorical(
                "fit_prior", [True, False]
            ),
        }

    if name == "Decision Tree":
        return {
            "max_depth": trial.suggest_int(
                "max_depth", 5, 40
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            "criterion": trial.suggest_categorical(
                "criterion", ["gini", "entropy"]
            ),
        }

    if name == "Random Forest":
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", 50, 200, step=25
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 10, 40
            ),
            "min_samples_split": trial.suggest_int(
                "min_samples_split", 2, 15
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 5
            ),
            "max_features": trial.suggest_categorical(
                "max_features", ["sqrt", "log2"]
            ),
        }

    if name == "Linear SVM":
        return {
            "C": trial.suggest_float(
                "C", 0.001, 10.0, log=True
            ),
            "max_iter": 3000,
            "dual": False,
        }

    raise ValueError(f"Unknown model: {name}")


def calculate_cv_metrics(model, X, y, cv):
    scoring = {
        "Accuracy": "accuracy",
        "Precision": "precision_macro",
        "Recall": "recall_macro",
        "F1-score": "f1_macro",
    }

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        error_score="raise",
        return_train_score=False,
    )

    result = {}

    for metric in scoring:
        values = scores[f"test_{metric}"]

        result[f"{metric} Mean"] = float(np.mean(values))
        result[f"{metric} Std"] = float(np.std(values))
        result[f"{metric} Folds"] = values.tolist()

    return result


def save_optimization_chart(study, name):
    completed = [
        trial for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]

    if not completed:
        return

    numbers = [trial.number + 1 for trial in completed]
    scores = [trial.value for trial in completed]
    best_scores = np.maximum.accumulate(scores)

    fig, ax = plt.subplots(figsize=(9, 4.5))

    ax.scatter(numbers, scores, label="Trial F1-score")
    ax.plot(numbers, best_scores, label="Best F1-score")

    ax.set_title(f"{name} — Optuna Optimization")
    ax.set_xlabel("Trial")
    ax.set_ylabel("Mean 3-Fold Macro F1-score")
    ax.grid(alpha=0.2)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{filename_for(name)}_optuna_history.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_comparison_chart(df):
    ordered = df.sort_values("Tuned F1-score", ascending=True)

    y = np.arange(len(ordered))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5.5))

    ax.barh(
        y - width / 2,
        ordered["Baseline F1-score"],
        width,
        label="Baseline",
    )

    ax.barh(
        y + width / 2,
        ordered["Tuned F1-score"],
        width,
        label="Optuna Tuned",
    )

    ax.set_yticks(y)
    ax.set_yticklabels(ordered["Model"])
    ax.set_xlabel("Mean 5-Fold Macro F1-score")
    ax.set_title("MNIST — Baseline vs Optuna")
    ax.set_xlim(0, 1.05)
    ax.grid(axis="x", alpha=0.2)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / "baseline_vs_optuna.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(DATA_PATH)

    with np.load(DATA_PATH) as data:
        X_train = data["X_train"].astype(np.float32) / 255.0
        y_train = data["y_train"]

    X_tune, _, y_tune, _ = train_test_split(
        X_train,
        y_train,
        train_size=TUNING_SAMPLE_SIZE,
        stratify=y_train,
        random_state=RANDOM_STATE,
    )

    baseline_models = create_baseline_models()

    tuning_cv = StratifiedKFold(
        n_splits=CV_FOLDS_TUNING,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    final_cv = StratifiedKFold(
        n_splits=CV_FOLDS_FINAL,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    all_trials = []
    comparison_rows = []
    hyperparameter_rows = []
    fold_rows = []
    tuned_models = {}

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    for name in MODEL_NAMES:
        print(f"\n{'=' * 60}")
        print(f"OPTIMIZING: {name}", flush=True)

        baseline_model = baseline_models[name]
        start_time = time.perf_counter()

        def objective(trial):
            params = suggest_parameters(trial, name)

            model = clone(baseline_model)
            model.set_params(**params)

            scores = cross_validate(
                model,
                X_tune,
                y_tune,
                cv=tuning_cv,
                scoring="f1_macro",
                n_jobs=1,
                error_score="raise",
            )

            return float(np.mean(scores["test_score"]))

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=RANDOM_STATE
            ),
        )

        study.optimize(
            objective,
            n_trials=N_TRIALS,
            show_progress_bar=True,
        )

        best_params = suggest_parameters(
            optuna.trial.FixedTrial(study.best_params),
            name,
        )

        tuned_model = clone(baseline_model)
        tuned_model.set_params(**best_params)

        print("Running baseline 5-fold CV...", flush=True)

        baseline_metrics = calculate_cv_metrics(
            baseline_model,
            X_train,
            y_train,
            final_cv,
        )

        print("Running tuned 5-fold CV...", flush=True)

        tuned_metrics = calculate_cv_metrics(
            tuned_model,
            X_train,
            y_train,
            final_cv,
        )

        print("Training final tuned model...", flush=True)

        tuned_model.fit(X_train, y_train)

        model_path = (
            TUNED_DIR / f"{filename_for(name)}.joblib"
        )

        joblib.dump(tuned_model, model_path)
        tuned_models[name] = model_path

        elapsed = time.perf_counter() - start_time

        comparison_rows.append({
            "Model": name,
            "Baseline Accuracy": baseline_metrics["Accuracy Mean"],
            "Tuned Accuracy": tuned_metrics["Accuracy Mean"],
            "Baseline Precision": baseline_metrics["Precision Mean"],
            "Tuned Precision": tuned_metrics["Precision Mean"],
            "Baseline Recall": baseline_metrics["Recall Mean"],
            "Tuned Recall": tuned_metrics["Recall Mean"],
            "Baseline F1-score": baseline_metrics["F1-score Mean"],
            "Tuned F1-score": tuned_metrics["F1-score Mean"],
            "F1 Improvement": (
                tuned_metrics["F1-score Mean"]
                - baseline_metrics["F1-score Mean"]
            ),
            "Baseline F1 Std": baseline_metrics["F1-score Std"],
            "Tuned F1 Std": tuned_metrics["F1-score Std"],
            "Optimization Time (s)": round(elapsed, 2),
        })

        hyperparameter_rows.append({
            "Model": name,
            "Baseline Parameters": json.dumps(
                baseline_model.get_params(),
                default=str,
            ),
            "Search Space": json.dumps(
                {
                    "KNN": {
                        "n_neighbors": "3-25, odd",
                        "weights": ["uniform", "distance"],
                        "p": [1, 2],
                    },
                    "Logistic Regression": {
                        "C": "0.001-100, log scale",
                    },
                    "Naive Bayes": {
                        "alpha": "0.001-10, log scale",
                        "fit_prior": [True, False],
                    },
                    "Decision Tree": {
                        "max_depth": "5-40",
                        "min_samples_split": "2-20",
                        "min_samples_leaf": "1-10",
                        "criterion": ["gini", "entropy"],
                    },
                    "Random Forest": {
                        "n_estimators": "50-200, step 25",
                        "max_depth": "10-40",
                        "min_samples_split": "2-15",
                        "min_samples_leaf": "1-5",
                        "max_features": ["sqrt", "log2"],
                    },
                    "Linear SVM": {
                        "C": "0.001-10, log scale",
                    },
                }[name]
            ),
            "Best Parameters": json.dumps(
                study.best_params,
                default=str,
            ),
            "Best Tuning F1": study.best_value,
        })

        for stage, metrics in [
            ("Baseline", baseline_metrics),
            ("Optuna Tuned", tuned_metrics),
        ]:
            for fold_index, score in enumerate(
                metrics["F1-score Folds"], start=1
            ):
                fold_rows.append({
                    "Model": name,
                    "Stage": stage,
                    "Fold": fold_index,
                    "F1-score": score,
                    "Accuracy": metrics["Accuracy Folds"][fold_index - 1],
                    "Precision": metrics["Precision Folds"][fold_index - 1],
                    "Recall": metrics["Recall Folds"][fold_index - 1],
                })

        for trial in study.trials:
            all_trials.append({
                "Model": name,
                "Trial": trial.number + 1,
                "F1-score": trial.value,
                "State": trial.state.name,
                "Parameters": json.dumps(
                    trial.params,
                    default=str,
                ),
            })

        save_optimization_chart(study, name)

        pd.DataFrame(comparison_rows).to_csv(
            REPORTS_DIR / "optuna_comparison.csv",
            index=False,
        )

        pd.DataFrame(hyperparameter_rows).to_csv(
            REPORTS_DIR / "optuna_hyperparameters.csv",
            index=False,
        )

        pd.DataFrame(fold_rows).to_csv(
            REPORTS_DIR / "cv_fold_results.csv",
            index=False,
        )

        pd.DataFrame(all_trials).to_csv(
            REPORTS_DIR / "optuna_trials.csv",
            index=False,
        )

        print(
            f"Best tuning F1: {study.best_value:.4f}\n"
            f"Baseline 5-Fold F1: "
            f"{baseline_metrics['F1-score Mean']:.4f}\n"
            f"Tuned 5-Fold F1: "
            f"{tuned_metrics['F1-score Mean']:.4f}\n"
            f"Saved: {model_path}\n"
            f"Elapsed: {elapsed:.1f}s",
            flush=True,
        )

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df = comparison_df.sort_values(
        "Tuned F1-score",
        ascending=False,
    )

    save_comparison_chart(comparison_df)

    best_name = comparison_df.iloc[0]["Model"]

    print("\n=== FINAL OPTUNA COMPARISON ===")
    print(comparison_df.round(4).to_string(index=False))
    print(f"\nBest tuned model: {best_name}")
    print(f"Reports: {REPORTS_DIR}")
    print(f"Models: {TUNED_DIR}")
    print("\nOptimization completed successfully.")


if __name__ == "__main__":
    main()

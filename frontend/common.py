import io
import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit_drawable_canvas import st_canvas
from backend.ml.mnist.preprocessing import preprocess_digit
from backend.ml.titanic.predict import predict_survival, load_model
from frontend.backend_manager import API_URL
ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "titanic" / "figures"


def find_column(df, candidates):
    columns = {str(c).lower().replace("-", "_").replace(" ", "_"): c
               for c in df.columns}
    for candidate in candidates:
        key = candidate.lower().replace("-", "_").replace(" ", "_")
        if key in columns:
            return columns[key]
    return None


def display_figure(fig, caption=None, width=760):
    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=130,
        bbox_inches="tight",
        facecolor="white",
    )
    buffer.seek(0)
    st.image(buffer.getvalue(), caption=caption, width=width)
    plt.close(fig)


def display_saved_image(paths, caption=None, width=780):
    for path in paths:
        if path.is_file():
            st.image(str(path), caption=caption, width=width)
            return True
    return False


def display_compact_image(path, caption=None, width=520):
    if not path.is_file():
        st.info(f"Figure not found: {path.name}")
        return False
    st.image(str(path), caption=caption, width=width)
    return True


def display_model_comparison(df, dataset_name, preferred_model=None):
    if df.empty:
        st.warning("No model comparison data available.")
        return

    model_col = find_column(
        df, ["model", "model_name", "classifier", "algorithm"]
    )

    if model_col is None:
        st.warning("Model name column was not found.")
        st.dataframe(df, use_container_width=True, hide_index=True)
        return

    metric_aliases = {
        "Accuracy": ["accuracy", "accuracy_score", "acc"],
        "Precision": ["precision", "precision_score"],
        "Recall": ["recall", "recall_score"],
        "F1-score": ["f1_score", "f1", "f1_macro", "f1_weighted"],
        "AUROC": ["auroc", "roc_auc", "auc", "roc_auc_score"],
        "PR-AUC": ["pr_auc", "prauc", "average_precision", "ap"]
    }

    metric_colors = {
        "Accuracy": "#4472C4",
        "Precision": "#ED7D31",
        "Recall": "#2E8B57",
        "F1-score": "#9B59B6",
        "AUROC": "#17A2B8",
        "PR-AUC": "#D65A8A"
    }

    available = {}

    for label, aliases in metric_aliases.items():
        column = find_column(df, aliases)
        if column is not None:
            available[label] = column

    plot_df = df.copy()

    for column in available.values():
        plot_df[column] = pd.to_numeric(
            plot_df[column], errors="coerce"
        )

    best_metric = next(
        (m for m in ["F1-score", "Accuracy", "AUROC"] if m in available),
        None
    )

    best_model = preferred_model

    if best_metric:
        scores = plot_df[available[best_metric]]
        if scores.notna().any():
            best_index = scores.idxmax()
            best_model = str(plot_df.loc[best_index, model_col])

    if best_model:
        st.success(f"Best Model: {best_model}")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    if not available:
        st.info("No recognized evaluation metric columns were found.")
        return

    st.subheader("Model Performance Comparison")

    x = np.arange(len(plot_df))
    width = 0.8 / len(available)

    fig, ax = plt.subplots(figsize=(10, 4.5))

    for i, (label, column) in enumerate(available.items()):
        positions = x - 0.4 + width / 2 + i * width

        bars = ax.bar(
            positions,
            plot_df[column],
            width=width,
            color=metric_colors[label],
            label=label
        )

        for bar, model in zip(bars, plot_df[model_col]):
            if best_model and str(model).strip().lower() != best_model.strip().lower():
                bar.set_alpha(0.22)

    ax.set_title(
        f"{dataset_name} Machine Learning Model Comparison",
        fontsize=16,
        fontweight="bold",
        pad=18
    )
    ax.set_xlabel("Machine Learning Models")
    ax.set_ylabel("Evaluation Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(
        plot_df[model_col],
        rotation=20,
        ha="right"
    )
    ax.grid(axis="y", alpha=0.15)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, ncol=3)

    for label in ax.get_xticklabels():
        if best_model and label.get_text().strip().lower() == best_model.strip().lower():
            label.set_fontweight("bold")

    fig.tight_layout()
    display_figure(
        fig,
        f"{dataset_name}: Best model highlighted, other models faded"
    )

    st.caption(
        "The highlighted model achieved the highest available "
        f"{best_metric or 'evaluation'} score. "
        "Other models are shown with reduced opacity."
    )


def display_confusion_matrix(matrix, title):
    matrix = np.asarray(matrix)

    if matrix.ndim != 2:
        st.warning("Invalid confusion matrix.")
        return

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")

    fig.colorbar(image, ax=ax)

    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    ax.set_xticks(np.arange(matrix.shape[1]))
    ax.set_yticks(np.arange(matrix.shape[0]))

    threshold = matrix.max() / 2 if matrix.size else 0

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j, i, str(int(matrix[i, j])),
                ha="center",
                va="center",
                fontsize=9,
                color="white" if matrix[i, j] > threshold else "black"
            )

    fig.tight_layout()
    display_figure(fig, width=550)

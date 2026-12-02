
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse
import hashlib
import ipaddress
import socket
from io import BytesIO

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageOps

from frontend.common import REPORTS


ROOT = REPORTS.parent
CNN_REPORTS = REPORTS / "cnn"
DATA_DIR = ROOT / "data" / "cnn" / "processed"
MODEL_PATH = ROOT / "models" / "cnn" / "resnet18_best.pth"

IMAGE_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

CHART_WIDTH = 620
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


# --------------------------------------------------
# Cached model loading
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading ResNet-18 model...")
def load_cnn_model(path, modified_time):
    import torch
    from torch import nn
    from torchvision import models, transforms

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    classes = checkpoint["classes"]

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["model"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    return model, classes, transform, checkpoint


# --------------------------------------------------
# Cached dataset loading
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def load_eda_data(path, modified_time):
    root = Path(path)
    records = []
    samples = {"Cat": [], "Dog": []}

    for split in ("train", "val", "test"):
        for class_name in ("Cat", "Dog"):
            folder = root / split / class_name

            if not folder.is_dir():
                continue

            files = sorted(
                item for item in folder.iterdir()
                if item.is_file()
                and item.suffix.lower() in IMAGE_EXTENSIONS
            )

            records.append({
                "Split": split,
                "Class": class_name,
                "Images": len(files),
            })

            if split == "train":
                samples[class_name] = [
                    str(item) for item in files[:6]
                ]

    return pd.DataFrame(records), samples


@st.cache_data(show_spinner=False)
def load_image_dimensions(path, modified_time, max_per_class=250):
    root = Path(path)
    records = []

    for class_name in ("Cat", "Dog"):
        folder = root / "train" / class_name

        if not folder.is_dir():
            continue

        files = sorted(
            item for item in folder.iterdir()
            if item.is_file()
            and item.suffix.lower() in IMAGE_EXTENSIONS
        )

        if len(files) > max_per_class:
            indices = np.linspace(
                0,
                len(files) - 1,
                max_per_class,
                dtype=int,
            )
            files = [files[index] for index in indices]

        for file_path in files:
            try:
                with Image.open(file_path) as image:
                    width, height = image.size

                if height <= 0:
                    continue

                records.append({
                    "Class": class_name,
                    "Width": width,
                    "Height": height,
                    "Aspect Ratio": width / height,
                })
            except (OSError, ValueError):
                continue

    return pd.DataFrame(records)


# --------------------------------------------------
# Cached report loading
# --------------------------------------------------

@st.cache_data(show_spinner=False)
def read_cnn_report(path, modified_time):
    return pd.read_csv(path)


def get_csv(path):
    if not path.is_file():
        return None

    return read_cnn_report(
        str(path),
        path.stat().st_mtime_ns,
    )


@st.cache_data(show_spinner=False, ttl=600, max_entries=20)
def download_image(url):
    validate_public_url(url)

    response = requests.get(
        url,
        timeout=(5, 15),
        stream=True,
        allow_redirects=False,
        headers={"User-Agent": "Mozilla/5.0"},
    )

    try:
        response.raise_for_status()

        if 300 <= response.status_code < 400:
            raise ValueError(
                "Redirects are not supported. "
                "Provide a direct image URL."
            )

        content_type = response.headers.get(
            "Content-Type", ""
        ).lower()

        if not content_type.startswith("image/"):
            raise ValueError("The URL does not point to an image.")

        content = bytearray()

        for chunk in response.iter_content(chunk_size=65536):
            content.extend(chunk)

            if len(content) > 10 * 1024 * 1024:
                raise ValueError("Maximum image size is 10 MB.")

        return bytes(content)

    finally:
        response.close()


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def validate_public_url(url):
    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are supported.")

    if not parsed.hostname:
        raise ValueError("Invalid image URL.")

    if parsed.username or parsed.password:
        raise ValueError("URLs with credentials are not supported.")

    port = parsed.port

    if port not in (None, 80, 443):
        raise ValueError("Only standard ports are supported.")

    addresses = socket.getaddrinfo(
        parsed.hostname,
        port or (443 if parsed.scheme == "https" else 80),
        type=socket.SOCK_STREAM,
    )

    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])

        if not ip.is_global:
            raise ValueError(
                "Private and local network URLs are not allowed."
            )


def open_image(data):
    with Image.open(BytesIO(data)) as source:
        if source.width * source.height > 40_000_000:
            raise ValueError("Image resolution is too large.")

        image = ImageOps.exif_transpose(source).convert("RGB")
        image.load()

    return image


def metric_card(label, value):
    with st.container(border=True):
        st.metric(label, value)


def display_chart(filename, caption=None):
    path = CNN_REPORTS / filename

    if not path.is_file():
        st.info(f"Chart not found: {filename}")
        return

    st.image(str(path), width=CHART_WIDTH)

    if caption:
        st.caption(caption)


def get_dataset_modified_time():
    if not DATA_DIR.is_dir():
        return 0

    return DATA_DIR.stat().st_mtime_ns


# --------------------------------------------------
# Image classification
# --------------------------------------------------

def predict_image(image):
    import torch

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model, classes, transform, checkpoint = load_cnn_model(
        str(MODEL_PATH),
        MODEL_PATH.stat().st_mtime_ns,
    )

    tensor = transform(image).unsqueeze(0)

    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(
            logits,
            dim=1,
        )[0].cpu().tolist()

    results = pd.DataFrame({
        "Class": classes,
        "Probability": probabilities,
    }).sort_values(
        "Probability",
        ascending=False,
    )

    return results, checkpoint


def show_image_classification():
    st.subheader("Cat vs Dog Classification")

    source = st.radio(
        "Image Source",
        options=["Upload Image", "Image URL"],
        horizontal=True,
        key="cnn_image_source",
        label_visibility="collapsed",
    )

    image = None
    image_id = None

    if source == "Upload Image":
        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png", "webp"],
            key="cnn_image_upload",
        )

        if uploaded_file is not None:
            try:
                data = uploaded_file.getvalue()
                image = open_image(data)
                image_id = hashlib.sha256(data).hexdigest()
            except Exception as exc:
                st.error(f"Cannot open image: {exc}")
                return

    else:
        url = st.text_input(
            "Direct Image URL",
            placeholder="https://example.com/cat.jpg",
            key="cnn_image_url",
        ).strip()

        if url:
            try:
                data = download_image(url)
                image = open_image(data)
                image_id = hashlib.sha256(data).hexdigest()
            except Exception as exc:
                st.error(f"Cannot load image: {exc}")
                return

    if image is None:
        st.info("Upload an image or enter a direct image URL.")
        return

    image_col, result_col = st.columns(
        [1, 1],
        gap="large",
    )

    with image_col:
        st.image(
            image,
            caption="Selected Image",
            use_container_width=True,
        )

    with result_col:
        if st.button(
            "Classify Image",
            type="primary",
            use_container_width=True,
        ):
            try:
                with st.spinner("Running inference..."):
                    results, checkpoint = predict_image(image)

                st.session_state["cnn_prediction"] = {
                    "image_id": image_id,
                    "results": results,
                    "epoch": checkpoint.get("epoch"),
                }

            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                return

        prediction = st.session_state.get("cnn_prediction")

        if prediction is None:
            return

        if prediction["image_id"] != image_id:
            return

        results = prediction["results"]
        best = results.iloc[0]

        st.success(f"Prediction: {best['Class']}")
        st.metric(
            "Confidence",
            f"{float(best['Probability']):.2%}",
        )

        st.markdown("#### Class Probabilities")

        for _, row in results.iterrows():
            probability = float(row["Probability"])

            st.write(
                f"{row['Class']}: {probability:.2%}"
            )
            st.progress(probability)

        st.caption(
            "ResNet-18 | ImageNet pretrained | "
            f"Best checkpoint: epoch {prediction['epoch']}"
        )


# --------------------------------------------------
# EDA
# --------------------------------------------------

def show_class_distribution(summary):
    pivot = summary.pivot_table(
        index="Split",
        columns="Class",
        values="Images",
        aggfunc="sum",
        fill_value=0,
    ).reindex(["train", "val", "test"])

    st.bar_chart(pivot, width=CHART_WIDTH)

    st.dataframe(
        summary,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "The dataset is balanced between cats and dogs "
        "across training, validation and test splits."
    )


def show_sample_images(samples):
    for class_name in ("Cat", "Dog"):
        st.markdown(f"#### {class_name} Samples")

        columns = st.columns(3)

        for index, path in enumerate(samples[class_name]):
            try:
                with Image.open(path) as source:
                    image = ImageOps.exif_transpose(
                        source
                    ).convert("RGB")
                    image.thumbnail((350, 250))
                    image = image.copy()

                columns[index % 3].image(
                    image,
                    use_container_width=True,
                )

            except (OSError, ValueError):
                continue

    st.caption(
        "Training images show differences in lighting, "
        "background, appearance and camera angle."
    )


def show_dimensions(dimensions):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.8), dpi=100)

    for class_name in ("Cat", "Dog"):
        subset = dimensions[
            dimensions["Class"] == class_name
        ]

        ax.scatter(
            subset["Width"],
            subset["Height"],
            alpha=0.45,
            s=14,
            label=class_name,
        )

    ax.set_xlabel("Image Width (pixels)")
    ax.set_ylabel("Image Height (pixels)")
    ax.set_title("Original Image Dimensions", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    fig.tight_layout()

    st.image(fig_to_bytes(fig), width=600)
    plt.close(fig)


def show_aspect_ratio(dimensions):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 3.8), dpi=100)

    for class_name in ("Cat", "Dog"):
        subset = dimensions[
            dimensions["Class"] == class_name
        ]

        ax.hist(
            subset["Aspect Ratio"],
            bins=30,
            alpha=0.55,
            label=class_name,
        )

    ax.axvline(1, linestyle="--", color="gray")

    ax.set_xlabel("Width / Height")
    ax.set_ylabel("Number of Images")
    ax.set_title("Aspect Ratio Distribution", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)

    fig.tight_layout()

    st.image(fig_to_bytes(fig), width=600)
    plt.close(fig)


def fig_to_bytes(fig):

    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=100, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


def show_eda():
    st.subheader("Exploratory Data Analysis")

    eda_dir = CNN_REPORTS / "eda"
    summary = get_csv(eda_dir / "dataset_summary.csv")

    if summary is None or summary.empty:
        st.warning("EDA report not found.")
        return

    samples = {
        cls: [
            str(p) for p in sorted(
                (eda_dir / "samples" / cls).glob("*.jpg")
            )
        ]
        for cls in ("Cat", "Dog")
    }

    total = int(summary["Images"].sum())

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("Total Images", f"{total:,}")

    with c2:
        metric_card("Classes", "2")

    with c3:
        metric_card("Input Resolution", "224 × 224")

    chart = st.radio(
        "EDA Visualization",
        options=[
            "Class Distribution",
            "Sample Images",
            "Image Dimensions",
            "Aspect Ratio",
        ],
        horizontal=True,
        key="cnn_eda_chart",
        label_visibility="collapsed",
    )

    if chart == "Class Distribution":
        show_class_distribution(summary)

    elif chart == "Sample Images":
        show_sample_images(samples)

    elif chart in ("Image Dimensions", "Aspect Ratio"):
        dimensions = get_csv(
            eda_dir / "image_dimensions.csv"
        )

        if dimensions is None or dimensions.empty:
            st.warning("Image dimensions report not found.")
            return

        if chart == "Image Dimensions":
            show_dimensions(dimensions)
        else:
            show_aspect_ratio(dimensions)

        st.caption(
            f"Analysis based on {len(dimensions):,} "
            "sampled training images."
        )


# --------------------------------------------------
# Model diagnostics
# --------------------------------------------------

def show_roc_pr():
    from sklearn.metrics import (
        roc_curve,
        roc_auc_score,
        precision_recall_curve,
        average_precision_score,
    )
    import matplotlib.pyplot as plt

    predictions = get_csv(
        CNN_REPORTS / "test_predictions.csv"
    )

    if predictions is None or predictions.empty:
        st.warning("Test predictions not found.")
        return

    required = {
        "actual",
        "predicted",
        "confidence",
    }

    missing = required - set(predictions.columns)

    if missing:
        st.error(f"Missing columns: {sorted(missing)}")
        return

    data = predictions.copy()

    data["actual"] = (
        data["actual"].astype(str).str.strip().str.lower()
    )

    data["predicted"] = (
        data["predicted"].astype(str).str.strip().str.lower()
    )

    data["confidence"] = pd.to_numeric(
        data["confidence"],
        errors="coerce",
    )

    valid = (
        data["actual"].isin(["cat", "dog"])
        & data["predicted"].isin(["cat", "dog"])
        & data["confidence"].between(0, 1)
    )

    data = data.loc[valid]

    if data.empty or data["actual"].nunique() != 2:
        st.error("Valid predictions for both classes are required.")
        return

    y_true = (
        data["actual"] == "dog"
    ).astype(int).to_numpy()

    dog_scores = np.where(
        data["predicted"].eq("dog"),
        data["confidence"],
        1 - data["confidence"],
    )

    fpr, tpr, _ = roc_curve(
        y_true,
        dog_scores,
    )

    roc_auc = roc_auc_score(
        y_true,
        dog_scores,
    )

    precision, recall, _ = precision_recall_curve(
        y_true,
        dog_scores,
    )

    average_precision = average_precision_score(
        y_true,
        dog_scores,
    )

    c1, c2 = st.columns(2, gap="medium")

    with c1:
        st.markdown("**ROC Curve**")

        fig, ax = plt.subplots(figsize=(5, 4))

        ax.plot(
            fpr,
            tpr,
            label=f"AUROC = {roc_auc:.4f}",
        )

        ax.plot(
            [0, 1],
            [0, 1],
            "--",
            color="gray",
            label="Random classifier",
        )

        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=0.2)

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.caption(
            f"ROC-AUC: {roc_auc:.4f}"
        )

    with c2:
        st.markdown("**Precision–Recall Curve**")

        fig, ax = plt.subplots(figsize=(5, 4))

        ax.plot(
            recall,
            precision,
            label=f"AP = {average_precision:.4f}",
        )

        ax.axhline(
            y_true.mean(),
            linestyle="--",
            color="gray",
            label="Class prevalence",
        )

        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.legend(loc="lower left", fontsize=9)
        ax.grid(alpha=0.2)

        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.caption(
            f"Average Precision: {average_precision:.4f}"
        )

    st.caption(
        f"Evaluated images: {len(data):,} | "
        "Positive class: Dog"
    )


def show_confusion_matrix():
    st.markdown("#### Confusion Matrix")

    display_chart(
        "confusion_matrix.png",
        "The model correctly classified 3,702 out of "
        "3,752 test images.",
    )

    matrix = get_csv(
        CNN_REPORTS / "confusion_matrix.csv"
    )

    if matrix is not None:
        with st.expander("View Confusion Matrix Data"):
            st.dataframe(
                matrix,
                hide_index=True,
                use_container_width=True,
            )

    st.caption(
        "26 cats were classified as dogs, and "
        "24 dogs were classified as cats."
    )


def show_classification_report():
    st.markdown("#### Classification Report")

    report = get_csv(
        CNN_REPORTS / "classification_report.csv"
    )

    if report is None:
        st.warning("Classification report not found.")
        return

    st.dataframe(
        report,
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "Precision measures prediction reliability, "
        "recall measures the proportion of correctly "
        "identified examples, and F1-score balances both."
    )


def show_misclassified_images():
    st.markdown("#### Misclassified Examples")

    display_chart(
        "misclassified_examples.png",
        "Examples of incorrect predictions on the test set.",
    )


def show_training_history(history):
    st.markdown("#### Training History")

    display = history.copy()

    for column in ("train_accuracy", "val_accuracy"):
        display[column] = (
            display[column] * 100
        ).round(2)

    for column in ("train_loss", "val_loss"):
        display[column] = display[column].round(4)

    display["minutes"] = (
        display["seconds"] / 60
    ).round(1)

    display = display.drop(columns=["seconds"])

    st.dataframe(
        display,
        hide_index=True,
        use_container_width=True,
    )

    predictions_path = (
        CNN_REPORTS / "test_predictions.csv"
    )

    if predictions_path.is_file():
        st.download_button(
            "Download Test Predictions",
            data=predictions_path.read_bytes(),
            file_name="cnn_test_predictions.csv",
            mime="text/csv",
        )


# --------------------------------------------------
# Training results
# --------------------------------------------------

def show_training_results():
    st.subheader("Training Results")

    history = get_csv(
        CNN_REPORTS / "training_history.csv"
    )

    metrics = get_csv(
        CNN_REPORTS / "test_metrics.csv"
    )

    if history is None or history.empty:
        st.warning("Training history not found.")
        return

    head_epochs = int(
        (history["stage"] == "head").sum()
    )

    finetune_epochs = int(
        (history["stage"] == "finetune").sum()
    )

    st.markdown("#### Training Configuration")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("Architecture", "ResNet-18")

    with c2:
        metric_card(
            "Feature Extraction",
            f"{head_epochs} epochs",
        )

    with c3:
        metric_card(
            "Fine-Tuning",
            f"{finetune_epochs} epochs",
        )

    st.markdown("#### Dataset Split")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("Training Images", "17,498")

    with c2:
        metric_card("Validation Images", "3,748")

    with c3:
        metric_card("Test Images", "3,752")

    if metrics is not None and not metrics.empty:
        row = metrics.iloc[0]

        st.markdown("#### Model Performance")

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "Test Accuracy",
                f"{float(row['test_accuracy']):.2%}",
            )

        with c2:
            metric_card(
                "Test Loss",
                f"{float(row['test_loss']):.4f}",
            )

        with c3:
            metric_card(
                "Best Epoch",
                str(int(row["best_epoch"])),
            )

    st.markdown("#### Model Evaluation")

    section = st.radio(
        "Evaluation Section",
        options=[
            "Accuracy & Loss",
            "Model Diagnostics",
            "Training History",
        ],
        horizontal=True,
        key="cnn_evaluation_section",
        label_visibility="collapsed",
    )

    if section == "Accuracy & Loss":
        st.markdown("#### Training and Validation Accuracy")

        display_chart(
            "accuracy_curve.png",
            "Accuracy during feature extraction and fine-tuning.",
        )

        st.markdown("#### Training and Validation Loss")

        display_chart(
            "loss_curve.png",
            "Validation loss was used to select the best checkpoint.",
        )

        st.info(
            "The best model was saved at epoch 3. "
            "Later fine-tuning did not improve the best "
            "validation loss."
        )

    elif section == "Model Diagnostics":
        diagnostic = st.radio(
            "Diagnostic Visualization",
            options=[
                "Confusion Matrix",
                "ROC & Precision–Recall",
                "Classification Report",
                "Misclassified Images",
            ],
            horizontal=True,
            key="cnn_diagnostic_section",
        )

        if diagnostic == "Confusion Matrix":
            show_confusion_matrix()

        elif diagnostic == "ROC & Precision–Recall":
            show_roc_pr()

        elif diagnostic == "Classification Report":
            show_classification_report()

        elif diagnostic == "Misclassified Images":
            show_misclassified_images()

    elif section == "Training History":
        show_training_history(history)


# --------------------------------------------------
# Main navigation
# --------------------------------------------------

def render():
    st.header("CNN — Image Classification")

    section = st.radio(
        "CNN Navigation",
        options=[
            "Image Classification",
            "EDA",
            "Training Results",
        ],
        horizontal=True,
        key="cnn_active_section",
        label_visibility="collapsed",
    )

    if section == "Image Classification":
        show_image_classification()

    elif section == "EDA":
        show_eda()

    elif section == "Training Results":
        show_training_results()

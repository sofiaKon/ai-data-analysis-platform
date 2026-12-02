import os
import base64
import json
import hashlib
from pathlib import Path
from frontend.yolo_manager import (
    API_URL as YOLO_API_URL,
    check_service,
    start_service,
    stop_service,
    owns_service,
)

import pandas as pd
import requests
import streamlit as st
from frontend.sections.yolo_analysis import render_analysis


ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "data" / "yolo" / "samples"


MODES = {
    "General Detection": "general",
    "Fast Structural Inspection": "structural_fast",
    "Detailed Structural Inspection": "structural_detailed",
}

DESCRIPTIONS = {
    "general": "YOLOv8 Nano · 80 COCO object classes",
    "structural_fast": "Single-pass structural crack detection",
    "structural_detailed": "High-resolution tiled crack detection",
}


def run_detection(image_bytes, filename, mode, confidence):
    response = requests.post(
        f"{YOLO_API_URL}/detect",
        files={
            "file": (
                filename,
                image_bytes,
                "application/octet-stream"
            )
        },
        data={
            "mode": mode,
            "confidence": confidence
        },
        timeout=180
    )

    if not response.ok:
        raise RuntimeError(
            f"HTTP {response.status_code}: {response.text}"
        )

    return response.json()

    def evaluation_color(value):
        colors = {
            "Correct Detection": "#22C55E",
            "Good Detection": "#22C55E",
            "Partial Detection": "#F59E0B",
            "False Positives": "#EF4444",
        }

        return (
            f"color: {colors.get(value, '#888888')}; "
            "font-weight: bold;"
        )

    st.dataframe(
        df.style.map(
            evaluation_color,
            subset=["Evaluation"]
        ),
        hide_index=True,
        use_container_width=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Original Detections", 57)
    col2.metric("Optimized Detections", 38)
    col3.metric("Detection Count Reduction", "33.3%")

    st.caption(
        "Manual visual evaluation of six sample images. "
        "Detection counts do not represent measured accuracy."
    )

    st.markdown(
        ":red[**Model Limitations — Further Fine-Tuning Required**]"
    )

    st.caption(
        "The model requires additional fine-tuning to reduce "
        "false positives on stained surfaces and improve "
        "road damage detection."
    )


def render_results(result, original_image):
    annotated_image = base64.b64decode(
        result["annotated_image"]
    )

    st.divider()
    st.subheader("Inspection Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Detected Objects",
        result["total_detections"]
    )

    mean_confidence = result.get("mean_confidence")

    col2.metric(
        "Mean Confidence",
        f"{mean_confidence:.1%}"
        if mean_confidence is not None
        else "N/A"
    )

    col3.metric(
        "Inference Time",
        f'{result["inference_ms"]:.1f} ms'
    )

    col4.metric(
        "Tiles Processed",
        result["tiles"]
    )

    left, right = st.columns(2)

    with left:
        st.markdown("**Original Image**")
        st.image(
            original_image,
            use_container_width=True
        )

    with right:
        st.markdown("**Detection Results**")
        st.image(
            annotated_image,
            use_container_width=True
        )

    st.caption(
        "Green: confidence ≥ 50% · "
        "Orange: confidence below 50%"
    )

    if result["total_detections"] == 0:
        st.info(
            "No objects were detected at the selected "
            "confidence threshold."
        )

    with st.expander("Detection Statistics", expanded=True):
        counts = result.get("class_counts", {})

        if counts and result["mode"] == "general":
            count_df = pd.DataFrame(
                list(counts.items()),
                columns=["Class", "Count"]
            )

            st.bar_chart(
                count_df,
                x="Class",
                y="Count",
                horizontal=True,
                height=200,
                use_container_width=True
            )

        detections = result.get("detections", [])

        if detections:
            df = pd.DataFrame(detections)

            if "confidence" in df.columns:
                df["confidence"] = (
                    df["confidence"]
                    .map(lambda value: f"{value:.2%}")
                )

            st.dataframe(
                df,
                hide_index=True,
                use_container_width=True
            )

    with st.expander("Technical Details"):
        st.json({
            "Engine": result["engine"],
            "Device": result["device"],
            "Image Resolution": (
                f'{result["width"]} × {result["height"]}'
            ),
            "Confidence Threshold": (
                result["confidence_threshold"]
            ),
            "Model Loading Time (ms)": (
                result["model_load_ms"]
            ),
            "Inference Time (ms)": (
                result["inference_ms"]
            ),
            "Total Processing Time (ms)": (
                result.get("processing_ms")
            ),
        })

    export_data = {
        key: value
        for key, value in result.items()
        if key != "annotated_image"
    }

    col1, col2 = st.columns(2)

    col1.download_button(
        "Download Annotated Image",
        data=annotated_image,
        file_name="inspection_result.jpg",
        mime="image/jpeg",
        use_container_width=True
    )

    col2.download_button(
        "Download JSON Report",
        data=json.dumps(
            export_data,
            indent=2,
            ensure_ascii=False
        ),
        file_name="inspection_report.json",
        mime="application/json",
        use_container_width=True
    )


def render():
    st.header("YOLO Object Detection")

    st.caption(
        "Computer Vision · YOLOv8 Nano · "
        "Structural Inspection"
    )

    tab1, tab2 = st.tabs([
        "Live Inspection",
        "Model Analysis & Optimization",
    ])

    with tab1:
        health = check_service()

        status_col, control_col = st.columns([3, 1])

        with status_col:
            if health:
                st.success("YOLO Service Online")

                loaded = health.get("loaded_models", [])

                st.caption(
                    "Loaded models: "
                    + (", ".join(loaded) if loaded else "None")
                )
            else:
                st.info(
                    "YOLO Service Standby — starts on demand"
                )

        with control_col:
            if owns_service():
                if st.button(
                    "Stop YOLO Service",
                    use_container_width=True
                ):
                    stop_service()
                    st.session_state.pop("yolo_result", None)
                    st.rerun()

        settings, preview = st.columns([1, 2])

        image_bytes = None
        filename = None

        with settings:
            st.subheader("Inspection Settings")

            selected_mode = st.selectbox(
                "Detection Mode",
                list(MODES.keys())
            )

            mode = MODES[selected_mode]

            st.caption(DESCRIPTIONS[mode])

            confidence = st.slider(
                "Confidence Threshold",
                min_value=0.05,
                max_value=0.95,
                value=0.35,
                step=0.05
            )

            source = st.radio(
                "Image Source",
                ["Upload Image", "Sample Images"]
            )

            if source == "Upload Image":
                uploaded = st.file_uploader(
                    "Select Image",
                    type=["jpg", "jpeg", "png", "webp"]
                )

                if uploaded is not None:
                    image_bytes = uploaded.getvalue()
                    filename = uploaded.name

            else:
                samples = sorted(
                    path for path in SAMPLES.glob("*")
                    if path.suffix.lower() in {
                        ".jpg", ".jpeg", ".png", ".webp"
                    }
                )

                if samples:
                    sample = st.selectbox(
                        "Select Sample",
                        samples,
                        format_func=lambda path: (
                            path.stem
                            .replace("_", " ")
                            .title()
                        )
                    )

                    image_bytes = sample.read_bytes()
                    filename = sample.name
                else:
                    st.warning("No sample images found.")

            run = st.button(
                "Run Inspection",
                type="primary",
                use_container_width=True,
                disabled=image_bytes is None
            )

        with preview:
            st.subheader("Image Preview")

            if image_bytes is not None:
                st.image(
                    image_bytes,
                    use_container_width=True
                )
            else:
                st.info(
                    "Upload an image or select a sample."
                )

        signature = None

        if image_bytes is not None:
            signature = (
                hashlib.sha256(image_bytes).hexdigest(),
                mode,
                confidence,
                filename
            )

        if run and image_bytes is not None:
            st.session_state.pop("yolo_result", None)

            try:
                with st.spinner("Initializing YOLO service..."):
                    start_service()

                with st.spinner("Running YOLO inspection..."):
                    result = run_detection(
                        image_bytes,
                        filename,
                        mode,
                        confidence
                    )

                st.session_state["yolo_result"] = {
                    "signature": signature,
                    "result": result,
                }

                st.rerun()

            except (
                requests.RequestException,
                RuntimeError,
                ValueError,
                OSError
            ) as error:
                st.error(str(error))

        saved = st.session_state.get("yolo_result")

        if (
            saved
            and signature is not None
            and saved["signature"] == signature
        ):
            render_results(
                saved["result"],
                image_bytes
            )

        if mode != "general":
            st.caption(
                "Research prototype. Detection results "
                "must not be used as a structural "
                "safety assessment."
            )

    with tab2:
        render_analysis()

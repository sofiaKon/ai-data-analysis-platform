from pathlib import Path

import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports" / "yolo"
SAMPLES = ROOT / "data" / "yolo" / "samples"
BASELINE = REPORTS / "tiled_predictions_original"
OPTIMIZED = REPORTS / "tiled_predictions"


def render_methodology():
    st.subheader("Detection Methodology")

    fig, axes = plt.subplots(
        1, 3,
        figsize=(10, 3.6),
        facecolor="#191817"
    )

    titles = [
        "Fast Detection",
        "Overlapping Tiles",
        "Merged Results"
    ]

    for ax, title in zip(axes, titles):
        ax.set_facecolor("#D1D5DB")
        ax.set_xlim(0, 100)
        ax.set_ylim(100, 0)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.plot(
            [16, 33, 27, 59, 50, 79],
            [0, 21, 40, 62, 80, 100],
            color="#404040",
            linewidth=3
        )

        ax.plot(
            [30, 68, 100],
            [31, 25, 43],
            color="#404040",
            linewidth=3
        )

        ax.set_title(
            title,
            color="white",
            fontsize=12,
            pad=12
        )

    axes[0].add_patch(
        Rectangle(
            (5, 5), 90, 90,
            fill=False,
            edgecolor="#2563EB",
            linewidth=2.5
        )
    )

    for x in [0, 28, 56]:
        for y in [0, 28, 56]:
            axes[1].add_patch(
                Rectangle(
                    (x, y), 44, 44,
                    fill=False,
                    edgecolor="#2563EB",
                    linewidth=1.3,
                    linestyle="--"
                )
            )

    for x, y, w, h in [
        (10, 2, 28, 40),
        (28, 22, 68, 27),
        (23, 36, 43, 34),
        (44, 69, 40, 30)
    ]:
        axes[2].add_patch(
            Rectangle(
                (x, y), w, h,
                fill=False,
                edgecolor="#16A34A",
                linewidth=2
            )
        )

    fig.text(
        0.345, 0.48, "→",
        color="white",
        fontsize=26,
        ha="center"
    )

    fig.text(
        0.655, 0.48, "→",
        color="white",
        fontsize=26,
        ha="center"
    )

    fig.subplots_adjust(
        left=0.03,
        right=0.97,
        top=0.85,
        bottom=0.08,
        wspace=0.35
    )

    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown(
        """
        **Fast Detection** processes the entire image in a
        single inference pass.

        **Detailed Detection** divides the original image
        into overlapping 640 × 640 pixel tiles to preserve
        small structural features.

        **Global NMS** combines detections in the original
        image coordinate system and suppresses overlapping
        bounding boxes.
        """
    )


def render_optimization():
    st.subheader("Optimization Strategy")

    parameters = pd.DataFrame({
        "Parameter": [
            "Confidence Threshold",
            "Global NMS IoU",
            "Local NMS IoU",
            "Tile Size",
            "Tile Overlap",
            "Batch Size",
            "CPU Threads"
        ],
        "Before": [
            "0.25", "0.45", "0.45",
            "640 × 640", "15%", "4", "2"
        ],
        "After": [
            "0.35", "0.30", "0.45",
            "640 × 640", "15%", "4", "2"
        ]
    })

    def highlight_changes(row):
        if row["Before"] != row["After"]:
            return [
                "",
                "",
                "color: #22C55E; font-weight: bold"
            ]

        return ["", "", ""]

    st.dataframe(
        parameters.style.apply(
            highlight_changes,
            axis=1
        ),
        hide_index=True,
        use_container_width=True
    )

    st.markdown(
        """
        - **Confidence 0.25 → 0.35:** filters out more
          low-confidence predictions.
        - **Global NMS IoU 0.45 → 0.30:** applies stronger
          suppression of overlapping bounding boxes.
        - **Overlapping tiles:** preserve image details
          and reduce boundary-related detection problems.
        - **Batch processing:** processes multiple tiles
          together to improve inference efficiency.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Original Detections", 57)
    col2.metric("Optimized Detections", 38)
    col3.metric(
        "Bounding Box Reduction",
        "33.3%"
    )

    st.caption(
        "Fewer bounding boxes do not necessarily indicate "
        "higher detection accuracy."
    )


def show_image(path, caption):
    if path.is_file():
        st.image(
            str(path),
            caption=caption,
            use_container_width=True
        )
    else:
        st.warning(f"Image not found: {path.name}")


def render_visual_evaluation():
    st.subheader("Visual Model Evaluation")

    examples = {
        "Successful Detection": {
            "stem": "crack_multiple",
            "before": 30,
            "after": 22,
            "color": "green",
            "description": (
                "Optimization reduced the number of "
                "predicted boxes while retaining visible "
                "crack detections. Some fragmentation "
                "and overlapping detections remain."
            )
        },
        "Partial Detection": {
            "stem": "road_damage",
            "before": 12,
            "after": 6,
            "color": "orange",
            "description": (
                "The model detects some damaged road "
                "regions but does not consistently identify "
                "all visible defects. Additional training "
                "on road surfaces is required."
            )
        },
        "False Positives": {
            "stem": "surface_stains",
            "before": 7,
            "after": 5,
            "color": "red",
            "description": (
                "The model incorrectly identifies surface "
                "stains as cracks. Threshold optimization "
                "reduces but does not eliminate these "
                "false positives."
            )
        }
    }

    selected = st.radio(
        "Evaluation Example",
        list(examples.keys()),
        horizontal=True
    )

    example = examples[selected]
    stem = example["stem"]
    color = example["color"]

    st.markdown(
        f":{color}[**{selected}**]"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        show_image(
            SAMPLES / f"{stem}.jpg",
            "Original Image"
        )

    with col2:
        show_image(
            BASELINE / f"{stem}_detailed.jpg",
            f"Before: {example['before']} detections"
        )

    with col3:
        show_image(
            OPTIMIZED / f"{stem}_detailed.jpg",
            f"After: {example['after']} detections"
        )

    st.markdown(example["description"])

    st.caption(
        "Baseline predictions were reproduced using "
        "the original parameters. Detection counts "
        "matched all six original experimental results."
    )


def render_evaluation_table():
    st.subheader("Structural Model Evaluation")

    df = pd.DataFrame({
        "Test Image": [
            "No Defects",
            "Road Damage",
            "Surface Stains",
            "Large Crack",
            "Multiple Cracks",
            "Thin Crack"
        ],
        "Before Optimization": [0, 12, 7, 6, 30, 2],
        "After Optimization": [0, 6, 5, 3, 22, 2],
        "Evaluation": [
            "Correct Detection",
            "Partial Detection",
            "False Positives",
            "Good Detection",
            "Good Detection",
            "Good Detection"
        ]
    })

    def evaluation_color(value):
        colors = {
            "Correct Detection": "#22C55E",
            "Good Detection": "#22C55E",
            "Partial Detection": "#F59E0B",
            "False Positives": "#EF4444"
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

    st.caption(
        "Qualitative visual evaluation of six sample "
        "images. No ground-truth accuracy or mAP "
        "was calculated."
    )

    st.markdown(
        ":red[**Model Limitations — "
        "Further Fine-Tuning Required**]"
    )

    st.caption(
        "Additional fine-tuning is required to reduce "
        "false positives on stained surfaces and improve "
        "road damage detection."
    )


def render_benchmark():
    with st.expander(
        "Performance Benchmark — PyTorch vs ONNX",
        expanded=False
    ):
        df = pd.DataFrame({
            "Model": [
                "YOLOv8 Nano",
                "YOLOv8 Nano",
                "Structural Detection",
                "Structural Detection"
            ],
            "Engine": [
                "PyTorch", "ONNX",
                "PyTorch", "ONNX"
            ],
            "Latency (ms)": [
                67.09, 84.74,
                75.08, 105.48
            ],
            "FPS": [
                14.90, 11.80,
                13.32, 9.48
            ],
            "RAM (MB)": [
                375.73, 405.20,
                373.11, 404.81
            ]
        })

        st.dataframe(
            df,
            hide_index=True,
            use_container_width=True
        )

        st.bar_chart(
            df,
            x="Model",
            y="Latency (ms)",
            color="Engine",
            horizontal=True,
            stack=False,
            height=220,
            use_container_width=True
        )

        st.markdown(
            ":green[**Selected Engine: PyTorch CPU**]"
        )

        st.caption(
            "PyTorch achieved lower latency and memory "
            "consumption in the local CPU benchmark."
        )

    with st.expander(
        "Fast vs Detailed Inspection",
        expanded=False
    ):
        comparison = pd.DataFrame({
            "Mode": [
                "Fast Inspection",
                "Detailed Inspection"
            ],
            "Before Optimization (ms)": [
                146.12,
                1070.51
            ],
            "After Optimization (ms)": [
                109.15,
                1022.57
            ]
        })

        st.dataframe(
            comparison,
            hide_index=True,
            use_container_width=True
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Fast Inspection",
            "109.15 ms"
        )

        col2.metric(
            "Detailed Inspection",
            "1,022.57 ms"
        )

        st.caption(
            "Average inference times across six "
            "structural inspection samples. Detailed "
            "inspection requires additional computation "
            "because it processes multiple image tiles."
        )


def render_analysis():
    render_methodology()

    st.divider()
    render_optimization()

    st.divider()
    render_visual_evaluation()

    st.divider()
    render_evaluation_table()

    st.divider()
    render_benchmark()

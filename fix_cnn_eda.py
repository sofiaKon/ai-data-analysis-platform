from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/cnn/processed"
OUT = ROOT / "reports/cnn/eda"
FRONTEND = ROOT / "frontend/sections/cnn.py"

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

summary = []
dimensions = []

OUT.mkdir(parents=True, exist_ok=True)

for split in ("train", "val", "test"):
    for cls in ("Cat", "Dog"):
        folder = DATA / split / cls

        if not folder.is_dir():
            raise FileNotFoundError(folder)

        files = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in EXTENSIONS
        )

        summary.append({
            "Split": split,
            "Class": cls,
            "Images": len(files)
        })

        if split != "train":
            continue

        sample_dir = OUT / "samples" / cls
        sample_dir.mkdir(parents=True, exist_ok=True)

        for i, path in enumerate(files[:6], 1):
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((350, 250))
                image.save(sample_dir / f"{i:02d}.jpg", quality=90)

        selected = files

        if len(files) > 250:
            indices = np.linspace(
                0, len(files) - 1, 250, dtype=int
            )
            selected = [files[i] for i in indices]

        for path in selected:
            try:
                with Image.open(path) as image:
                    width, height = image.size

                if height > 0:
                    dimensions.append({
                        "Class": cls,
                        "Width": width,
                        "Height": height,
                        "Aspect Ratio": width / height
                    })
            except (OSError, ValueError):
                continue

pd.DataFrame(summary).to_csv(
    OUT / "dataset_summary.csv", index=False
)

pd.DataFrame(dimensions).to_csv(
    OUT / "image_dimensions.csv", index=False
)

code = FRONTEND.read_text(encoding="utf-8")

start = code.index("def show_eda():")
end = code.index("def show_roc_pr():", start)

replacement = '''def show_eda():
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

'''

updated = code[:start] + replacement + code[end:]

compile(updated, str(FRONTEND), "exec")

FRONTEND.write_text(updated, encoding="utf-8")

print(pd.DataFrame(summary).to_string(index=False))
print(f"Image dimensions: {len(dimensions)}")
print(f"Sample images: {len(list(OUT.rglob('*.jpg')))}")
print("CNN EDA successfully restored.")

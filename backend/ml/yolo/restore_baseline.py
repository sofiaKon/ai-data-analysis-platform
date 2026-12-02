from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from backend.ml.yolo import tiled_inference as ti


ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports" / "yolo"
OUTPUT = REPORTS / "tiled_predictions_original"

ti.CONFIDENCE = 0.25
ti.GLOBAL_IOU = 0.45

OUTPUT.mkdir(parents=True, exist_ok=True)


def main():
    model = YOLO(str(ti.MODEL_PATH))

    warmup = np.zeros(
        (ti.TILE_SIZE, ti.TILE_SIZE, 3),
        dtype=np.uint8
    )

    ti.fast_detect(model, warmup)
    ti.tiled_detect(model, warmup)

    images = [
        "crack_large.jpg",
        "crack_thin.jpg",
        "crack_multiple.jpg",
        "road_damage.jpg",
        "no_defects.jpg",
        "surface_stains.jpg",
    ]

    records = []

    for filename in images:
        image_path = ti.SAMPLES / filename
        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(
                f"Cannot read: {image_path}"
            )

        fast_boxes, fast_scores = ti.fast_detect(
            model, image
        )

        detailed_boxes, detailed_scores, tiles = (
            ti.tiled_detect(model, image)
        )

        fast_image = ti.draw_detections(
            image,
            fast_boxes,
            fast_scores
        )

        detailed_image = ti.draw_detections(
            image,
            detailed_boxes,
            detailed_scores
        )

        stem = image_path.stem

        fast_path = OUTPUT / f"{stem}_fast.jpg"
        detailed_path = OUTPUT / f"{stem}_detailed.jpg"

        if not cv2.imwrite(str(fast_path), fast_image):
            raise RuntimeError(f"Cannot save: {fast_path}")

        if not cv2.imwrite(str(detailed_path), detailed_image):
            raise RuntimeError(f"Cannot save: {detailed_path}")

        records.append({
            "Image": filename,
            "Fast_Detections": len(fast_boxes),
            "Detailed_Detections": len(detailed_boxes),
            "Tiles": tiles,
        })

        print(
            f"{filename:<25} | "
            f"Fast: {len(fast_boxes):>3} | "
            f"Detailed: {len(detailed_boxes):>3} | "
            f"Tiles: {tiles}"
        )

    restored = pd.DataFrame(records)

    original = pd.read_csv(
        REPORTS / "tiled_comparison_original.csv"
    )

    comparison = original[
        ["Image", "Detailed_Detections"]
    ].merge(
        restored[["Image", "Detailed_Detections"]],
        on="Image",
        how="outer",
        suffixes=("_Original", "_Restored")
    )

    comparison["Match"] = (
        comparison["Detailed_Detections_Original"]
        == comparison["Detailed_Detections_Restored"]
    )

    restored.to_csv(
        REPORTS / "baseline_restored.csv",
        index=False
    )

    print("\nBASELINE VERIFICATION")
    print(comparison.to_string(index=False))

    print(
        "\nAll results match:"
        f" {comparison['Match'].all()}"
    )

    print(f"\nImages saved to: {OUTPUT}")


if __name__ == "__main__":
    main()

import time
from pathlib import Path

import cv2
import pandas as pd
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
SAMPLES = ROOT / "data" / "yolo" / "samples"
MODELS = ROOT / "models" / "yolo"
REPORTS = ROOT / "reports" / "yolo"
OUTPUT = REPORTS / "predictions"

THRESHOLDS = [0.15, 0.25, 0.50, 0.75]
IMAGE_SIZE = 640

torch.set_num_threads(2)
cv2.setNumThreads(2)

TEST_GROUPS = {
    "General Detection": {
        "model": "yolov8n.pt",
        "images": ["bus.jpg"],
    },
    "Structural Inspection": {
        "model": "structural_defects.pt",
        "images": [
            "crack_large.jpg",
            "crack_thin.jpg",
            "crack_multiple.jpg",
            "road_damage.jpg",
            "no_defects.jpg",
            "surface_stains.jpg",
        ],
    },
}


def evaluate():
    REPORTS.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    records = []
    detections = []

    for task, config in TEST_GROUPS.items():
        model_path = MODELS / config["model"]

        if not model_path.is_file():
            raise FileNotFoundError(model_path)

        model = YOLO(str(model_path))

        task_dir = OUTPUT / task.lower().replace(" ", "_")
        task_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'=' * 70}")
        print(task)
        print(f"{'=' * 70}")

        for filename in config["images"]:
            image_path = SAMPLES / filename
            image = cv2.imread(str(image_path))

            if image is None:
                raise RuntimeError(f"Cannot read: {image_path}")

            model.predict(
                image,
                imgsz=IMAGE_SIZE,
                device="cpu",
                verbose=False,
            )

            for threshold in THRESHOLDS:
                start = time.perf_counter()

                result = model.predict(
                    source=image,
                    imgsz=IMAGE_SIZE,
                    conf=threshold,
                    iou=0.45,
                    device="cpu",
                    verbose=False,
                )[0]

                latency = (
                    time.perf_counter() - start
                ) * 1000

                boxes = result.boxes
                count = len(boxes)

                scores = (
                    boxes.conf.cpu().numpy()
                    if count
                    else []
                )

                mean_conf = (
                    float(scores.mean()) if count else None
                )

                max_conf = (
                    float(scores.max()) if count else None
                )

                output_path = (
                    task_dir
                    / f"{image_path.stem}_conf_{threshold:.2f}.jpg"
                )

                annotated = result.plot(
                    line_width=2,
                    font_size=12,
                    labels=True,
                    conf=True,
                )

                if not cv2.imwrite(
                    str(output_path), annotated
                ):
                    raise RuntimeError(
                        f"Cannot save: {output_path}"
                    )

                records.append({
                    "Task": task,
                    "Model": config["model"],
                    "Image": filename,
                    "Threshold": threshold,
                    "Detections": count,
                    "Mean_Confidence": (
                        round(mean_conf, 4)
                        if mean_conf is not None
                        else None
                    ),
                    "Max_Confidence": (
                        round(max_conf, 4)
                        if max_conf is not None
                        else None
                    ),
                    "Latency_ms": round(latency, 2),
                    "Inference_ms": round(
                        result.speed["inference"], 2
                    ),
                    "Output": output_path.relative_to(
                        ROOT
                    ).as_posix(),
                })

                for box in boxes:
                    class_id = int(box.cls.item())
                    x1, y1, x2, y2 = (
                        box.xyxy[0].cpu().tolist()
                    )

                    detections.append({
                        "Task": task,
                        "Image": filename,
                        "Threshold": threshold,
                        "Class": result.names[class_id],
                        "Confidence": round(
                            float(box.conf.item()), 4
                        ),
                        "X1": round(x1, 2),
                        "Y1": round(y1, 2),
                        "X2": round(x2, 2),
                        "Y2": round(y2, 2),
                    })

                print(
                    f"{filename:22s} | "
                    f"Conf: {threshold:.2f} | "
                    f"Objects: {count:3d} | "
                    f"Time: {latency:.2f} ms"
                )

        del model

    df = pd.DataFrame(records)

    details = pd.DataFrame(
        detections,
        columns=[
            "Task", "Image", "Threshold", "Class",
            "Confidence", "X1", "Y1", "X2", "Y2",
        ],
    )

    df.to_csv(
        REPORTS / "evaluation_results.csv",
        index=False,
    )

    details.to_csv(
        REPORTS / "detection_details.csv",
        index=False,
    )

    df.to_json(
        REPORTS / "evaluation_results.json",
        orient="records",
        indent=4,
        force_ascii=False,
    )

    summary = df.pivot(
        index=["Task", "Image"],
        columns="Threshold",
        values="Detections",
    )

    summary.to_csv(
        REPORTS / "confidence_comparison.csv"
    )

    print("\n" + "=" * 70)
    print("CONFIDENCE THRESHOLD COMPARISON")
    print("=" * 70)
    print(summary.to_string())

    print(f"\nTotal tests: {len(df)}")
    print(f"Total detections: {len(details)}")
    print(f"Results saved to: {REPORTS}")


if __name__ == "__main__":
    evaluate()

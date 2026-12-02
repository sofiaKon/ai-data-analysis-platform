import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision.ops import nms
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = ROOT / "models" / "yolo" / "structural_defects.pt"
SAMPLES = ROOT / "data" / "yolo" / "samples"
REPORTS = ROOT / "reports" / "yolo"
OUTPUT = REPORTS / "tiled_predictions"

TILE_SIZE = 640
OVERLAP = 0.15
CONFIDENCE = 0.35
IOU = 0.45
GLOBAL_IOU = 0.30
BATCH_SIZE = 4
THREADS = 2

torch.set_num_threads(THREADS)
cv2.setNumThreads(THREADS)


def tile_positions(length, tile_size, stride):
    if length <= tile_size:
        return [0]

    positions = list(
        range(0, length - tile_size + 1, stride)
    )

    last = length - tile_size

    if positions[-1] != last:
        positions.append(last)

    return positions


def create_tiles(image):
    height, width = image.shape[:2]
    stride = int(TILE_SIZE * (1 - OVERLAP))

    xs = tile_positions(width, TILE_SIZE, stride)
    ys = tile_positions(height, TILE_SIZE, stride)

    tiles = []
    offsets = []

    for y in ys:
        for x in xs:
            tile = image[
                y:min(y + TILE_SIZE, height),
                x:min(x + TILE_SIZE, width),
            ]

            tiles.append(tile)
            offsets.append((x, y))

    return tiles, offsets


def fast_detect(model, image):
    result = model.predict(
        source=image,
        imgsz=TILE_SIZE,
        conf=CONFIDENCE,
        iou=IOU,
        device="cpu",
        verbose=False,
    )[0]

    return (
        result.boxes.xyxy.cpu(),
        result.boxes.conf.cpu(),
    )


def tiled_detect(model, image):
    tiles, offsets = create_tiles(image)

    all_boxes = []
    all_scores = []

    for start in range(0, len(tiles), BATCH_SIZE):
        batch = tiles[start:start + BATCH_SIZE]

        results = model.predict(
            source=batch,
            imgsz=TILE_SIZE,
            conf=CONFIDENCE,
            iou=IOU,
            device="cpu",
            verbose=False,
        )

        for index, result in enumerate(results):
            x, y = offsets[start + index]

            if len(result.boxes) == 0:
                continue

            boxes = result.boxes.xyxy.cpu().clone()
            scores = result.boxes.conf.cpu()

            boxes[:, [0, 2]] += x
            boxes[:, [1, 3]] += y

            all_boxes.append(boxes)
            all_scores.append(scores)

    if not all_boxes:
        return (
            torch.empty((0, 4)),
            torch.empty(0),
            len(tiles),
        )

    boxes = torch.cat(all_boxes)
    scores = torch.cat(all_scores)

    keep = nms(boxes, scores, GLOBAL_IOU)

    return boxes[keep], scores[keep], len(tiles)


def draw_detections(image, boxes, scores):
    output = image.copy()
    height, width = image.shape[:2]

    thickness = max(2, round(max(height, width) / 700))
    font_scale = max(0.5, max(height, width) / 1800)

    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = map(int, box.tolist())

        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width - 1))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height - 1))

        confidence = float(score)

        color = (
            (40, 180, 40)
            if confidence >= 0.50
            else (0, 165, 255)
        )

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            thickness,
        )

        label = f"crack {confidence:.2f}"

        (tw, th), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            thickness,
        )

        label_y = max(th + baseline + 4, y1)

        cv2.rectangle(
            output,
            (x1, label_y - th - baseline - 4),
            (min(width - 1, x1 + tw + 8), label_y),
            color,
            -1,
        )

        cv2.putText(
            output,
            label,
            (x1 + 4, label_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return output


def evaluate():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH))

    images = [
        "crack_large.jpg",
        "crack_thin.jpg",
        "crack_multiple.jpg",
        "road_damage.jpg",
        "no_defects.jpg",
        "surface_stains.jpg",
    ]

    warmup = np.zeros(
        (TILE_SIZE, TILE_SIZE, 3),
        dtype=np.uint8,
    )

    fast_detect(model, warmup)
    tiled_detect(model, warmup)

    records = []

    for filename in images:
        image_path = SAMPLES / filename
        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(
                f"Cannot read: {image_path}"
            )

        print(f"\nProcessing: {filename}", flush=True)

        start = time.perf_counter()
        fast_boxes, fast_scores = fast_detect(
            model, image
        )
        fast_ms = (
            time.perf_counter() - start
        ) * 1000

        start = time.perf_counter()
        tiled_boxes, tiled_scores, tile_count = (
            tiled_detect(model, image)
        )
        tiled_ms = (
            time.perf_counter() - start
        ) * 1000

        fast_image = draw_detections(
            image, fast_boxes, fast_scores
        )

        tiled_image = draw_detections(
            image, tiled_boxes, tiled_scores
        )

        stem = image_path.stem

        fast_path = OUTPUT / f"{stem}_fast.jpg"
        tiled_path = OUTPUT / f"{stem}_detailed.jpg"

        if not cv2.imwrite(str(fast_path), fast_image):
            raise RuntimeError(f"Cannot save: {fast_path}")

        if not cv2.imwrite(str(tiled_path), tiled_image):
            raise RuntimeError(f"Cannot save: {tiled_path}")

        records.append({
            "Image": filename,
            "Width": image.shape[1],
            "Height": image.shape[0],
            "Tiles": tile_count,
            "Fast_Detections": len(fast_boxes),
            "Detailed_Detections": len(tiled_boxes),
            "Fast_ms": round(fast_ms, 2),
            "Detailed_ms": round(tiled_ms, 2),
            "Time_Ratio": round(tiled_ms / fast_ms, 2),
            "Fast_Mean_Confidence": (
                round(float(fast_scores.mean()), 4)
                if len(fast_scores)
                else None
            ),
            "Detailed_Mean_Confidence": (
                round(float(tiled_scores.mean()), 4)
                if len(tiled_scores)
                else None
            ),
        })

        print(
            f"Fast: {len(fast_boxes)} detections | "
            f"{fast_ms:.2f} ms"
        )

        print(
            f"Detailed: {len(tiled_boxes)} detections | "
            f"{tiled_ms:.2f} ms | "
            f"{tile_count} tiles"
        )

    df = pd.DataFrame(records)

    df.to_csv(
        REPORTS / "tiled_comparison.csv",
        index=False,
    )

    print("\n" + "=" * 100)
    print("FAST VS DETAILED INSPECTION")
    print("=" * 100)

    print(
        df[
            [
                "Image",
                "Tiles",
                "Fast_Detections",
                "Detailed_Detections",
                "Fast_ms",
                "Detailed_ms",
                "Time_Ratio",
            ]
        ].to_string(index=False)
    )

    print(
        f"\nAverage Fast: "
        f"{df['Fast_ms'].mean():.2f} ms"
    )

    print(
        f"Average Detailed: "
        f"{df['Detailed_ms'].mean():.2f} ms"
    )

    print(f"\nResults: {OUTPUT}")


if __name__ == "__main__":
    evaluate()

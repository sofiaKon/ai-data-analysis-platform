import time
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = ROOT / "models" / "yolo"

MODEL_PATHS = {
    "general": MODELS_DIR / "yolov8n.pt",
    "structural": MODELS_DIR / "structural_defects.pt",
}

TILE_SIZE = 640
OVERLAP = 0.15
BATCH_SIZE = 4
DEFAULT_CONFIDENCE = 0.35
LOCAL_IOU = 0.45
GLOBAL_IOU = 0.30
THREADS = 2

torch.set_num_threads(THREADS)
cv2.setNumThreads(THREADS)

MODELS = {}
LOCK = RLock()


def get_model(model_type):
    if model_type not in MODELS:
        path = MODEL_PATHS[model_type]

        if not path.is_file():
            raise FileNotFoundError(str(path))

        MODELS[model_type] = YOLO(str(path))

    return MODELS[model_type]


def tile_positions(length):
    if length <= TILE_SIZE:
        return [0]

    stride = int(TILE_SIZE * (1 - OVERLAP))
    last = length - TILE_SIZE

    positions = list(range(0, last + 1, stride))

    if positions[-1] != last:
        positions.append(last)

    return positions


def create_tiles(image):
    height, width = image.shape[:2]

    tiles = []
    offsets = []

    for y in tile_positions(height):
        for x in tile_positions(width):
            tiles.append(
                image[
                    y:min(y + TILE_SIZE, height),
                    x:min(x + TILE_SIZE, width)
                ]
            )
            offsets.append((x, y))

    return tiles, offsets


def predict(model, source, confidence):
    return model.predict(
        source=source,
        imgsz=TILE_SIZE,
        conf=confidence,
        iou=LOCAL_IOU,
        device="cpu",
        verbose=False,
    )


def standard_detection(model, image, confidence):
    result = predict(model, image, confidence)[0]

    return (
        result.boxes.xyxy.cpu(),
        result.boxes.conf.cpu(),
        result.boxes.cls.cpu().long(),
        1,
    )


def tiled_detection(model, image, confidence):
    tiles, offsets = create_tiles(image)

    all_boxes = []
    all_scores = []

    for start in range(0, len(tiles), BATCH_SIZE):
        batch = tiles[start:start + BATCH_SIZE]
        results = predict(model, batch, confidence)

        for index, result in enumerate(results):
            if len(result.boxes) == 0:
                continue

            x, y = offsets[start + index]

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
            torch.empty(0, dtype=torch.long),
            len(tiles),
        )

    boxes = torch.cat(all_boxes)
    scores = torch.cat(all_scores)

    keep = nms(boxes, scores, GLOBAL_IOU)

    return (
        boxes[keep],
        scores[keep],
        torch.zeros(len(keep), dtype=torch.long),
        len(tiles),
    )


def draw_detections(image, detections):
    output = image.copy()
    height, width = output.shape[:2]

    thickness = max(2, round(max(height, width) / 700))
    font_scale = max(0.5, max(height, width) / 1800)

    for detection in detections:
        x1, y1, x2, y2 = detection["bbox"]
        confidence = detection["confidence"]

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

        label = (
            f"{detection['class_name']} "
            f"{confidence:.2f}"
        )

        (tw, th), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            thickness,
        )

        label_x = max(0, min(x1, width - tw - 8))
        label_y = max(th + baseline + 4, y1)

        cv2.rectangle(
            output,
            (label_x, label_y - th - baseline - 4),
            (min(width - 1, label_x + tw + 8), label_y),
            color,
            -1,
        )

        cv2.putText(
            output,
            label,
            (label_x + 4, label_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return output


def detect(image, mode="general", confidence=DEFAULT_CONFIDENCE):
    valid_modes = {
        "general",
        "structural_fast",
        "structural_detailed",
    }

    if mode not in valid_modes:
        raise ValueError(f"Invalid mode: {mode}")

    if not 0.01 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0.01 and 1.0")

    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or image.size == 0
    ):
        raise ValueError("Invalid BGR image")

    model_type = (
        "general" if mode == "general" else "structural"
    )

    with LOCK:
        load_start = time.perf_counter()
        model = get_model(model_type)
        load_ms = (time.perf_counter() - load_start) * 1000

        start = time.perf_counter()

        if mode == "structural_detailed":
            boxes, scores, classes, tiles = tiled_detection(
                model, image, confidence
            )
        else:
            boxes, scores, classes, tiles = standard_detection(
                model, image, confidence
            )

        inference_ms = (time.perf_counter() - start) * 1000

        height, width = image.shape[:2]
        detections = []

        for index, (box, score, cls) in enumerate(
            zip(boxes, scores, classes), start=1
        ):
            class_id = int(cls)
            x1, y1, x2, y2 = map(int, box.tolist())

            x1 = max(0, min(x1, width - 1))
            x2 = max(0, min(x2, width - 1))
            y1 = max(0, min(y1, height - 1))
            y2 = max(0, min(y2, height - 1))

            detections.append({
                "id": index,
                "class_id": class_id,
                "class_name": model.names[class_id],
                "confidence": round(float(score), 4),
                "bbox": [x1, y1, x2, y2],
            })

    class_counts = {}

    for item in detections:
        name = item["class_name"]
        class_counts[name] = class_counts.get(name, 0) + 1

    annotated_image = draw_detections(image, detections)

    return {
        "mode": mode,
        "engine": "PyTorch",
        "device": "CPU",
        "width": width,
        "height": height,
        "confidence_threshold": confidence,
        "tiles": tiles,
        "total_detections": len(detections),
        "mean_confidence": (
            round(float(scores.mean()), 4)
            if len(scores)
            else None
        ),
        "max_confidence": (
            round(float(scores.max()), 4)
            if len(scores)
            else None
        ),
        "model_load_ms": round(load_ms, 2),
        "inference_ms": round(inference_ms, 2),
        "class_counts": class_counts,
        "detections": detections,
        "annotated_image": annotated_image,
    }


def loaded_models():
    with LOCK:
        return list(MODELS.keys())

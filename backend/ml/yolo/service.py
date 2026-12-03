import base64
import time

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from backend.ml.yolo.detector import detect, loaded_models
from backend.rag.service import router as rag_router

app = FastAPI(
    title="Computer Vision & RAG API",
    openapi_tags=[{"name": name} for name in ["System", "YOLO Object Detection", "RAG Document Q&A"]],
    version="1.0.0",
)

app.include_router(rag_router)

MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000

VALID_MODES = {
    "general",
    "structural_fast",
    "structural_detailed",
}

START_TIME = time.time()


@app.get("/health", tags=["System"])
def health():
    return {
        "status": "online",
        "service": "YOLO Inspection",
        "rag_enabled": True,
        "engine": "PyTorch",
        "device": "CPU",
        "loaded_models": loaded_models(),
        "uptime_seconds": round(time.time() - START_TIME, 2),
    }


@app.get("/modes", tags=["YOLO Object Detection"])
def modes():
    return {
        "general": {
            "name": "General Detection",
            "description": "80 COCO object classes",
        },
        "structural_fast": {
            "name": "Fast Structural Inspection",
            "description": "Single-pass crack detection",
        },
        "structural_detailed": {
            "name": "Detailed Structural Inspection",
            "description": "Optimized tiled crack detection",
        },
    }


@app.post("/detect", tags=["YOLO Object Detection"])
def detect_image(
    file: UploadFile = File(...),
    mode: str = Form("general"),
    confidence: float = Form(0.35),
):
    if mode not in VALID_MODES:
        raise HTTPException(
            status_code=400,
            detail="Invalid detection mode",
        )

    if not 0.01 <= confidence <= 1.0:
        raise HTTPException(
            status_code=400,
            detail="Invalid confidence threshold",
        )

    content = file.file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum file size is 20 MB",
        )

    try:
        buffer = np.frombuffer(content, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    except cv2.error:
        image = None

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file",
        )

    height, width = image.shape[:2]

    if height * width > MAX_IMAGE_PIXELS:
        raise HTTPException(
            status_code=413,
            detail="Maximum image resolution is 20 megapixels",
        )

    start = time.perf_counter()

    try:
        result = detect(
            image=image,
            mode=mode,
            confidence=confidence,
        )

        annotated = result.pop("annotated_image")

        success, encoded = cv2.imencode(
            ".jpg",
            annotated,
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )

        if not success:
            raise RuntimeError("Image encoding failed")

        result["annotated_image"] = base64.b64encode(
            encoded.tobytes()
        ).decode("ascii")

        result["filename"] = file.filename
        result["image_format"] = "jpeg"
        result["processing_ms"] = round(
            (time.perf_counter() - start) * 1000,
            2,
        )

        return result

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        ) from exc

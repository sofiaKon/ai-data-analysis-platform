import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODELS = ROOT / "models" / "yolo"
REPORTS = ROOT / "reports" / "yolo"

MODEL_FILES = [
    ("General Detection", "PyTorch", "yolov8n.pt"),
    ("General Detection", "ONNX", "yolov8n.onnx"),
    ("Structural Inspection", "PyTorch", "structural_defects.pt"),
    ("Structural Inspection", "ONNX", "structural_defects.onnx"),
]

WARMUP_RUNS = 3
TEST_RUNS = 20
IMAGE_SIZE = 640
THREADS = 2


def benchmark_worker(model_path, image_path):
    import psutil

    process = psutil.Process(os.getpid())
    baseline_ram = process.memory_info().rss / 1024**2

    import numpy as np
    import torch
    import cv2
    from ultralytics import YOLO

    torch.set_num_threads(THREADS)
    cv2.setNumThreads(THREADS)

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(f"Cannot read image: {image_path}")

    start = time.perf_counter()

    model = YOLO(str(model_path), task="detect")

    load_time = (time.perf_counter() - start) * 1000

    def predict():
        return model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=0.25,
            device="cpu",
            verbose=False,
        )

    start = time.perf_counter()
    results = predict()
    cold_time = (time.perf_counter() - start) * 1000

    for _ in range(WARMUP_RUNS):
        predict()

    timings = []

    for _ in range(TEST_RUNS):
        start = time.perf_counter()
        results = predict()
        timings.append(
            (time.perf_counter() - start) * 1000
        )

    mean_latency = float(np.mean(timings))
    current_ram = process.memory_info().rss / 1024**2

    result = {
        "Model": model_path.name,
        "Size_MB": round(
            model_path.stat().st_size / 1024**2, 2
        ),
        "Load_ms": round(load_time, 2),
        "Cold_ms": round(cold_time, 2),
        "Mean_ms": round(mean_latency, 2),
        "Median_ms": round(float(np.median(timings)), 2),
        "P95_ms": round(
            float(np.percentile(timings, 95)), 2
        ),
        "FPS": round(1000 / mean_latency, 2),
        "RAM_MB": round(current_ram, 2),
        "Additional_RAM_MB": round(
            current_ram - baseline_ram, 2
        ),
        "Objects": len(results[0].boxes),
        "Runs": TEST_RUNS,
    }

    print("BENCHMARK_RESULT=" + json.dumps(result))


def run_benchmark(image_path):
    import pandas as pd

    REPORTS.mkdir(parents=True, exist_ok=True)

    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    for _, _, filename in MODEL_FILES:
        if not (MODELS / filename).is_file():
            raise FileNotFoundError(MODELS / filename)

    records = []

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(THREADS)
    env["MKL_NUM_THREADS"] = str(THREADS)

    for task, engine, filename in MODEL_FILES:
        print("\n" + "=" * 60)
        print(f"Testing: {task} | {engine}")
        print("=" * 60, flush=True)

        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--model",
            str(MODELS / filename),
            "--image",
            str(image_path),
        ]

        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )

        if completed.returncode != 0:
            print(completed.stdout)
            print(completed.stderr)
            raise RuntimeError(f"Benchmark failed: {filename}")

        result = None

        for line in completed.stdout.splitlines():
            if line.startswith("BENCHMARK_RESULT="):
                result = json.loads(
                    line.split("=", 1)[1]
                )
                break

        if result is None:
            raise RuntimeError(
                f"No benchmark result: {filename}"
            )

        result["Task"] = task
        result["Engine"] = engine
        records.append(result)

        print(
            f"Mean: {result['Mean_ms']} ms | "
            f"FPS: {result['FPS']} | "
            f"RAM: {result['RAM_MB']} MB",
            flush=True,
        )

    df = pd.DataFrame(records)

    baseline = (
        df[df["Engine"] == "PyTorch"]
        .set_index("Task")["Mean_ms"]
        .to_dict()
    )

    df["Speedup"] = df.apply(
        lambda row: round(
            baseline[row["Task"]] / row["Mean_ms"], 3
        ),
        axis=1,
    )

    columns = [
        "Task",
        "Engine",
        "Model",
        "Size_MB",
        "Load_ms",
        "Cold_ms",
        "Mean_ms",
        "Median_ms",
        "P95_ms",
        "FPS",
        "RAM_MB",
        "Additional_RAM_MB",
        "Objects",
        "Runs",
        "Speedup",
    ]

    df = df[columns]

    csv_path = REPORTS / "benchmark_results.csv"
    json_path = REPORTS / "benchmark_results.json"

    df.to_csv(csv_path, index=False)

    df.to_json(
        json_path,
        orient="records",
        indent=4,
        force_ascii=False,
    )

    print("\n" + "=" * 100)
    print("FINAL BENCHMARK RESULTS")
    print("=" * 100)

    print(
        df[
            [
                "Task",
                "Engine",
                "Mean_ms",
                "P95_ms",
                "FPS",
                "RAM_MB",
                "Speedup",
            ]
        ].to_string(index=False)
    )

    print(f"\nCSV: {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--image", type=Path, required=True)

    args = parser.parse_args()

    if args.worker:
        benchmark_worker(
            args.model.resolve(),
            args.image.resolve(),
        )
    else:
        run_benchmark(args.image.resolve())

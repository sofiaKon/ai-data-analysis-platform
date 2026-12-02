
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "data" / "mnist" / "mnist.npz"
MODELS_DIR = ROOT / "models" / "mnist" / "tuned"
REPORTS_DIR = ROOT / "reports" / "mnist"

N_SAMPLES = 100
N_WARMUP = 10
N_REPEATS = 3

MODELS = {
    "KNN": "knn.joblib",
    "Random Forest": "random_forest.joblib",
}


def load_data():
    with np.load(DATA_PATH) as data:
        X = data["X_test"].astype(np.float32) / 255.0

    if X.ndim == 3:
        X = X.reshape(len(X), -1)

    if X.shape[1] != 784:
        raise ValueError(f"Unexpected input shape: {X.shape}")

    return X


def benchmark_model(model, X):
    for i in range(N_WARMUP):
        model.predict(X[i:i + 1])

    times = []

    for _ in range(N_REPEATS):
        for i in range(N_WARMUP, N_WARMUP + N_SAMPLES):
            sample = X[i:i + 1]

            start = time.perf_counter()
            model.predict(sample)
            elapsed = time.perf_counter() - start

            times.append(elapsed * 1000)

    return {
        "Mean (ms)": np.mean(times),
        "Median (ms)": np.median(times),
        "P95 (ms)": np.percentile(times, 95),
        "Min (ms)": np.min(times),
        "Max (ms)": np.max(times),
    }


def main():
    X = load_data()
    results = []

    for name, filename in MODELS.items():
        path = MODELS_DIR / filename

        if not path.exists():
            raise FileNotFoundError(path)

        model = joblib.load(path)

        print(f"Benchmarking {name}...", flush=True)

        metrics = benchmark_model(model, X)
        metrics["Model"] = name

        results.append(metrics)

    df = pd.DataFrame(results)

    df = df[
        [
            "Model",
            "Mean (ms)",
            "Median (ms)",
            "P95 (ms)",
            "Min (ms)",
            "Max (ms)",
        ]
    ]

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        REPORTS_DIR / "single_prediction_benchmark.csv",
        index=False,
    )

    print("\n=== SINGLE IMAGE BENCHMARK ===")
    print(df.round(3).to_string(index=False))
    print("\nBenchmark completed successfully.")


if __name__ == "__main__":
    main()

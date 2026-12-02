
import atexit
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import RLock

import requests


ROOT = Path(__file__).resolve().parents[1]

EXTERNAL_API = os.getenv("YOLO_API_URL", "").strip()
API_URL = (EXTERNAL_API or "http://127.0.0.1:8001").rstrip("/")

PROCESS = None
LOCK = RLock()


def check_service():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=2
        )

        response.raise_for_status()
        data = response.json()

        if data.get("service") == "YOLO Inspection":
            return data

    except (requests.RequestException, ValueError):
        pass

    return None


def start_service():
    global PROCESS

    with LOCK:
        health = check_service()

        if health:
            return health

        if EXTERNAL_API:
            raise RuntimeError(
                "External YOLO API is unavailable."
            )

        if PROCESS is None or PROCESS.poll() is not None:
            env = os.environ.copy()

            env["PYTHONUNBUFFERED"] = "1"
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"

            PROCESS = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "backend.ml.yolo.service:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8001",
                ],
                cwd=str(ROOT),
                env=env,
            )

        deadline = time.monotonic() + 120

        while time.monotonic() < deadline:
            exit_code = PROCESS.poll()

            if exit_code is not None:
                raise RuntimeError(
                    f"YOLO service failed to start. "
                    f"Exit code: {exit_code}. "
                    "Check application logs."
                )

            health = check_service()

            if health:
                return health

            time.sleep(0.5)

        stop_service()

        raise RuntimeError(
            "YOLO service startup timed out."
        )


def owns_service():
    with LOCK:
        return (
            PROCESS is not None
            and PROCESS.poll() is None
        )


def stop_service():
    global PROCESS

    with LOCK:
        if PROCESS is None:
            return False

        if PROCESS.poll() is None:
            PROCESS.terminate()

            try:
                PROCESS.wait(timeout=10)
            except subprocess.TimeoutExpired:
                PROCESS.kill()
                PROCESS.wait()

        PROCESS = None
        return True


atexit.register(stop_service)

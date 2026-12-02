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

API_URL = (
    EXTERNAL_API or "http://127.0.0.1:8001"
).rstrip("/")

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

        return None

    except (requests.RequestException, ValueError):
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
            log_path = ROOT / "reports" / "yolo" / "service.log"
            log_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            with log_path.open("a", encoding="utf-8") as log:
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
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    creationflags=getattr(
                        subprocess,
                        "CREATE_NO_WINDOW",
                        0
                    )
                )

        deadline = time.monotonic() + 60

        while time.monotonic() < deadline:
            if PROCESS.poll() is not None:
                raise RuntimeError(
                    "YOLO service failed to start. "
                    "Check reports/yolo/service.log."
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

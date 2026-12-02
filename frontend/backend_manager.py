
import atexit
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import RLock

import requests


ROOT = Path(__file__).resolve().parents[1]

EXTERNAL_API = os.getenv("BACKEND_API_URL", "").strip()
API_URL = (EXTERNAL_API or "http://127.0.0.1:8000").rstrip("/")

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

        if (
            isinstance(data, dict)
            and data.get("status") == "ok"
            and data.get("worker_running") is True
        ):
            return data

    except (requests.RequestException, ValueError):
        pass

    return None


def start_service():
    global PROCESS

    with LOCK:
        health = check_service()

        if health is not None:
            return health

        if EXTERNAL_API:
            raise RuntimeError("External backend API is unavailable.")

        if PROCESS is None or PROCESS.poll() is not None:
            PROCESS = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "backend.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    "8000",
                ],
                cwd=str(ROOT),
                env=os.environ.copy()
            )

        deadline = time.monotonic() + 120

        while time.monotonic() < deadline:
            if PROCESS.poll() is not None:
                raise RuntimeError(
                    "Backend startup failed. Check application logs."
                )

            health = check_service()

            if health is not None:
                return health

            time.sleep(0.5)

        stop_service()
        raise RuntimeError("Backend startup timed out.")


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

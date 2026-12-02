import os
import subprocess
import sys
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
API_URL = "http://127.0.0.1:8000"
processes = []


def backend_ready():
    try:
        response = requests.get(f"{API_URL}/health", timeout=2)
        response.raise_for_status()
        data = response.json()
        return data.get("status") == "ok" and data.get("worker_running") is True
    except (requests.RequestException, ValueError):
        return False


def main():
    env = os.environ.copy()
    env["BACKEND_API_URL"] = API_URL
    env["PYTHONUNBUFFERED"] = "1"

    try:
        if not backend_ready():
            print("[1/3] Starting FastAPI...")

            backend = subprocess.Popen(
                [
                    sys.executable, "-m", "uvicorn",
                    "backend.main:app",
                    "--host", "127.0.0.1",
                    "--port", "8000"
                ],
                cwd=ROOT,
                env=env
            )

            processes.append(backend)
            deadline = time.monotonic() + 120

            while not backend_ready():
                if backend.poll() is not None:
                    raise RuntimeError("FastAPI startup failed.")

                if time.monotonic() >= deadline:
                    raise RuntimeError("FastAPI startup timed out.")

                time.sleep(1)

        print("[2/3] Backend is ready.")
        print("[3/3] Starting Streamlit...")

        frontend = subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run",
                "frontend/app.py",
                "--server.port", "8501"
            ],
            cwd=ROOT,
            env=env
        )

        processes.append(frontend)
        frontend.wait()

    except KeyboardInterrupt:
        print("\nStopping project...")

    except RuntimeError as error:
        print(f"\nERROR: {error}")
        return 1

    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()

                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

        print("Project stopped.")

    return 0


if __name__ == "__main__":
    sys.exit(main())

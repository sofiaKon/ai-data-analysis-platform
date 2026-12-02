
import os

import requests


API_URL = (
    os.getenv("BACKEND_API_URL", "").strip()
    or "http://127.0.0.1:8000"
).rstrip("/")


def check_service():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=2,
        )

        response.raise_for_status()
        data = response.json()

        if (
            isinstance(data, dict)
            and data.get("status") == "ok"
            and data.get("worker_running") is True
        ):
            return data

        return None

    except (requests.RequestException, ValueError):
        return None


def start_service():
    health = check_service()

    if health is None:
        raise RuntimeError(
            "Backend is unavailable. Start the project "
            "using python run_project.py"
        )

    return health

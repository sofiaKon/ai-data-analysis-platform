
import logging
import random
import threading

from google.genai.errors import APIError

from backend.gemini_service import (
    generate_reply,
    GeminiUnavailableError,
)

from backend.storage import (
    claim_next_comment,
    complete_comment,
    fail_comment,
    record_attempt,
    recover_processing,
)

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
RETRY_CODES = {429, 500, 502, 503, 504}


class AgentWorker:
    def __init__(self):
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        if self.thread and self.thread.is_alive():
            return

        recovered = recover_processing()

        logger.info(
            "Recovered %d interrupted comments",
            recovered,
        )

        self.stop_event.clear()

        self.thread = threading.Thread(
            target=self._run,
            name="gemini-worker",
            daemon=True,
        )

        self.thread.start()

    def stop(self):
        self.stop_event.set()

        if self.thread:
            self.thread.join(timeout=3)

    def _run(self):
        while not self.stop_event.is_set():
            try:
                comment = claim_next_comment()

                if comment is None:
                    self.stop_event.wait(2)
                    continue

                self._process(comment)

            except Exception:
                logger.exception("Worker database error")
                self.stop_event.wait(5)

    def _process(self, comment):
        comment_id = comment["comment_id"]

        for attempt in range(1, MAX_ATTEMPTS + 1):
            if self.stop_event.is_set():
                return

            record_attempt(comment_id, attempt, None)

            try:
                reply = generate_reply(comment["content"])

            except Exception as exc:
                code = getattr(exc, "code", None)

                if code is None:
                    code = getattr(exc, "status_code", None)

                retryable = isinstance(
                    exc,
                    (
                        GeminiUnavailableError,
                        TimeoutError,
                        ConnectionError,
                    ),
                ) or (
                    isinstance(exc, APIError)
                    and code in RETRY_CODES
                )

                error = f"{type(exc).__name__}: {str(exc)[:500]}"

                logger.warning(
                    "Gemini attempt %s/%s failed for %s: %s",
                    attempt,
                    MAX_ATTEMPTS,
                    comment_id,
                    error,
                )

                record_attempt(comment_id, attempt, error)

                if not retryable or attempt == MAX_ATTEMPTS:
                    fail_comment(comment_id, error)
                    return

                delay = min(
                    30,
                    2 ** attempt + random.uniform(0, 1),
                )

                if self.stop_event.wait(delay):
                    return

                continue

            complete_comment(comment_id, reply)

            logger.info(
                "Completed AI reply: %s",
                comment_id,
            )

            return

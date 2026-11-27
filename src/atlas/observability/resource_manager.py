"""Serialize heavyweight local model operations to protect constrained hardware."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

logger = logging.getLogger(__name__)


class ResourceBusyError(TimeoutError):
    pass


class GPUJobManager:
    """Single-slot scheduler; the initial policy deliberately allows one GPU job."""

    def __init__(self) -> None:
        self._semaphore = threading.BoundedSemaphore(value=1)

    @contextmanager
    def acquire(self, job_name: str, timeout_seconds: float = 1.0) -> Iterator[None]:
        started = time.perf_counter()
        acquired = self._semaphore.acquire(timeout=timeout_seconds)
        if not acquired:
            raise ResourceBusyError(f"GPU resource busy; could not start {job_name}")
        waited_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "resource_acquired",
            extra={
                "event": "resource_acquired",
                "tool_name": job_name,
                "duration_ms": round(waited_ms, 2),
            },
        )
        try:
            yield
        finally:
            self._semaphore.release()

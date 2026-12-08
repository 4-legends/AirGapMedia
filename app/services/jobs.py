"""Lightweight thread-backed background job tracker."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable
from typing import Any


class JobStore:
    """In-memory thread-safe store tracking background ML scan and upscale jobs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}

    def create(self, kind: str) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        record = {
            "job_id": job_id,
            "kind": kind,
            "status": "queued",
            "stage": "Queued",
            "current": 0,
            "total": 0,
            "result": None,
            "error": None,
        }
        with self._lock:
            self._jobs[job_id] = record
        return dict(record)

    def update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def run_in_background(
        self,
        kind: str,
        fn: Callable[[Callable[..., None]], Any],
    ) -> dict[str, Any]:
        job = self.create(kind)
        job_id = job["job_id"]

        def _progress(**fields: Any) -> None:
            self.update(job_id, **fields)

        def _worker() -> None:
            self.update(job_id, status="running", stage="Starting")
            try:
                result = fn(_progress)
                self.update(job_id, status="done", stage="Completed", result=result)
            except Exception as exc:
                self.update(job_id, status="error", stage="Failed", error=str(exc))

        thread = threading.Thread(target=_worker, daemon=True, name=f"job-{kind}-{job_id}")
        thread.start()
        return job


_job_store = JobStore()


def get_job_store() -> JobStore:
    return _job_store

"""Lightweight thread-backed background job tracker enforcing 1 exclusive GPU/CPU job at a time."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any


class JobBusyError(RuntimeError):
    """Raised when a heavy task is requested while another task is already running."""


class JobStore:
    """In-memory thread-safe store enforcing single-job exclusivity so each task uses all GPUs/CPUs."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._active_job_id: str | None = None

    def get_active(self) -> dict[str, Any] | None:
        with self._lock:
            if self._active_job_id is None:
                return None
            job = self._jobs.get(self._active_job_id)
            if job is None or job["status"] not in {"queued", "running"}:
                self._active_job_id = None
                return None
            return {
                "job_id": job["job_id"],
                "kind": job["kind"],
                "status": job["status"],
                "stage": job["stage"],
            }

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
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active["status"] in {"queued", "running"}:
                    raise JobBusyError(
                        f"Another task ({active['kind']}) is already running. "
                        "Wait for it to finish before starting a new operation."
                    )
            self._jobs[job_id] = record
            self._active_job_id = job_id
        return dict(record)

    def update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)
                if fields.get("status") in {"done", "error"} and self._active_job_id == job_id:
                    self._active_job_id = None

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    @contextmanager
    def exclusive_task(self, kind: str) -> Iterator[str]:
        """Acquire the global single-job lock for synchronous heavy operations (e.g. single upscale)."""
        job = self.create(kind)
        job_id = job["job_id"]
        self.update(job_id, status="running", stage=f"Running {kind}")
        try:
            yield job_id
        except Exception as exc:
            self.update(job_id, status="error", stage="Failed", error=str(exc))
            raise
        else:
            self.update(job_id, status="done", stage="Completed")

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

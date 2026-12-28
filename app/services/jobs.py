"""Lightweight thread-backed background job tracker enforcing 1 exclusive GPU/CPU job at a time."""

from __future__ import annotations

import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any


class JobBusyError(RuntimeError):
    """Raised when a heavy task is requested while another task is already running."""


class JobCancelledError(RuntimeError):
    """Raised inside a worker when the user requests graceful cancellation."""


class JobStore:
    """In-memory thread-safe store enforcing single-job exclusivity and graceful cancellation."""

    MAX_JOBS = 50

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_job_id: str | None = None

    def _evict_old_locked(self) -> None:
        if len(self._jobs) <= self.MAX_JOBS:
            return
        for jid in list(self._jobs.keys()):
            if len(self._jobs) <= self.MAX_JOBS:
                break
            if jid != self._active_job_id and self._jobs[jid]["status"] not in {"queued", "running"}:
                self._jobs.pop(jid, None)
                self._cancel_events.pop(jid, None)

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
                "cancellable": bool(job.get("cancellable", True)),
                "cancel_requested": bool(job.get("cancel_requested", False)),
            }

    def create(self, kind: str, cancellable: bool = True) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        record = {
            "job_id": job_id,
            "kind": kind,
            "status": "queued",
            "stage": "Queued",
            "current": 0,
            "total": 0,
            "cancellable": cancellable,
            "cancel_requested": False,
            "result": None,
            "error": None,
        }
        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and active["status"] in {"queued", "running"}:
                    raise JobBusyError(
                        f"Another task ({active['kind']}) is already running. "
                        "Wait for it to finish or click Stop before starting a new operation."
                    )
            self._jobs[job_id] = record
            self._cancel_events[job_id] = threading.Event()
            self._active_job_id = job_id
            self._evict_old_locked()
        return dict(record)

    def update(self, job_id: str, **fields: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)
                if fields.get("status") in {"done", "error", "cancelled"} and self._active_job_id == job_id:
                    self._active_job_id = None

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job is not None else None

    def get_cancel_event(self, job_id: str) -> threading.Event:
        with self._lock:
            return self._cancel_events[job_id]

    def request_cancel(self, job_id: str | None = None) -> dict[str, Any] | None:
        """Signal a running job (or the currently active job) to stop after its current item."""
        with self._lock:
            target_id = job_id or self._active_job_id
            if target_id is None or target_id not in self._jobs:
                return None
            job = self._jobs[target_id]
            if job["status"] not in {"queued", "running"}:
                return dict(job)
            self._cancel_events[target_id].set()
            job["cancel_requested"] = True
            job["stage"] = "Stopping after current item..."
            return dict(job)

    @contextmanager
    def exclusive_task(self, kind: str) -> Iterator[str]:
        """Acquire the global single-job lock for synchronous heavy operations (e.g. single upscale)."""
        job = self.create(kind, cancellable=False)
        job_id = job["job_id"]
        self.update(job_id, status="running", stage=f"Running {kind}")
        try:
            yield job_id
        except JobCancelledError:
            self.update(job_id, status="cancelled", stage="Stopped by user")
            raise
        except Exception as exc:
            self.update(job_id, status="error", stage="Failed", error=str(exc))
            raise
        else:
            self.update(job_id, status="done", stage="Completed")

    def run_in_background(
        self,
        kind: str,
        fn: Callable[..., Any],
    ) -> dict[str, Any]:
        job = self.create(kind)
        job_id = job["job_id"]
        cancel_event = self.get_cancel_event(job_id)

        def _progress(**fields: Any) -> None:
            if cancel_event.is_set() and "stage" in fields:
                fields["stage"] = "Stopping after current item..."
            self.update(job_id, **fields)

        _progress.cancel_event = cancel_event  # type: ignore[attr-defined]
        _progress.is_cancelled = cancel_event.is_set  # type: ignore[attr-defined]

        def _worker() -> None:
            self.update(job_id, status="running", stage="Starting")
            try:
                result = fn(_progress)
                if cancel_event.is_set():
                    self.update(job_id, status="cancelled", stage="Stopped by user", result=result)
                else:
                    self.update(job_id, status="done", stage="Completed", result=result)
            except JobCancelledError:
                self.update(job_id, status="cancelled", stage="Stopped by user")
            except Exception as exc:
                self.update(job_id, status="error", stage="Failed", error=str(exc))

        thread = threading.Thread(target=_worker, daemon=True, name=f"job-{kind}-{job_id}")
        thread.start()
        return job


_job_store = JobStore()


def get_job_store() -> JobStore:
    return _job_store

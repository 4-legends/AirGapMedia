import threading
import time

import pytest

from app.services.jobs import JobBusyError, JobCancelledError, JobStore


def test_only_one_job_runs_at_a_time() -> None:
    store = JobStore()
    first = store.create("triage")
    with pytest.raises(JobBusyError):
        store.create("duplicates")
    with pytest.raises(JobBusyError):
        with store.exclusive_task("upscale_single"):
            pass

    store.update(first["job_id"], status="done")
    assert store.get_active() is None
    with store.exclusive_task("upscale_single"):
        assert store.get_active()["kind"] == "upscale_single"
    assert store.get_active() is None


def test_request_cancel_stops_job_and_releases_lock() -> None:
    store = JobStore()
    started = threading.Event()

    def _worker(cb):
        started.set()
        for i in range(100):
            if cb.is_cancelled():
                raise JobCancelledError("Stopped by user")
            time.sleep(0.01)
        return {"finished": True}

    job = store.run_in_background("upscale_batch", _worker)
    assert started.wait(timeout=2.0)

    cancelled = store.request_cancel(job["job_id"])
    assert cancelled is not None and cancelled["cancel_requested"] is True

    for _ in range(50):
        st = store.get(job["job_id"])
        if st["status"] == "cancelled":
            break
        time.sleep(0.02)

    assert store.get(job["job_id"])["status"] == "cancelled"
    assert store.get_active() is None
    # Lock is released so a new job can start immediately.
    next_job = store.create("triage")
    assert next_job["status"] == "queued"

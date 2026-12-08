import pytest

from app.services.jobs import JobBusyError, JobStore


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

import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app, get_allowed_roots
from app.services.jobs import get_job_store

client = TestClient(app)


def test_index_has_no_external_cdns() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.text
    assert "http://" not in html and "https://" not in html


def test_status_reports_local_privacy_and_models() -> None:
    resp = client.get("/api/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["telemetry_disabled"] is True
    assert set(data["models"].keys()) == {
        "triage_siglip2",
        "dedup_dinov2",
        "quality_musiq",
        "upscaler_realesrgan",
        "video_fast_realesrgan",
        "deblur_1x",
        "face_gfpgan",
        "diffusion_rescue",
    }


def test_image_endpoint_blocks_path_traversal() -> None:
    resp = client.get("/api/image", params={"path": "/etc/passwd", "thumb": 1})
    assert resp.status_code == 403


def test_triage_scan_thumbnail_and_quarantine_api_roundtrip(tmp_path: Path) -> None:
    root = tmp_path / "backup"
    root.mkdir()
    img_path = root / "photo.png"
    Image.new("RGB", (120, 80), (40, 90, 160)).save(img_path, format="PNG")
    junk_path = root / "trash.tmp"
    junk_path.write_bytes(b"junk-data")

    scan_resp = client.post("/api/triage/scan", json={"root_dir": str(root), "run_ai_vision": False})
    assert scan_resp.status_code == 200
    job_id = scan_resp.json()["job_id"]

    job_data = None
    for _ in range(40):
        poll = client.get(f"/api/jobs/{job_id}")
        assert poll.status_code == 200
        job_data = poll.json()
        if job_data["status"] in {"done", "error"}:
            break
        time.sleep(0.05)

    assert job_data is not None and job_data["status"] == "done"
    assert job_data["result"]["total_files"] == 2

    # Registered root now allows thumbnail fetch.
    thumb_resp = client.get("/api/image", params={"path": str(img_path), "thumb": 1})
    assert thumb_resp.status_code == 200
    assert thumb_resp.headers["content-type"].startswith("image/jpeg")

    # Quarantine round-trip via API.
    mv = client.post(
        "/api/quarantine/move",
        json={"root_dir": str(root), "paths": [str(junk_path)], "reasons": {str(junk_path): "Temp"}},
    )
    assert mv.status_code == 200
    assert mv.json()["moved_count"] == 1
    assert not junk_path.exists()

    listed = client.get("/api/quarantine/list", params={"root_dir": str(root)})
    assert listed.status_code == 200
    assert listed.json()["count"] == 1
    entry_id = listed.json()["items"][0]["id"]

    # Purge without confirm=true must be rejected.
    bad_purge = client.post("/api/quarantine/purge", json={"root_dir": str(root), "entry_ids": [entry_id], "confirm": False})
    assert bad_purge.status_code == 400

    # Restore via API.
    restored = client.post("/api/quarantine/restore", json={"root_dir": str(root), "entry_ids": [entry_id]})
    assert restored.status_code == 200
    assert restored.json()["restored_count"] == 1
    assert junk_path.is_file()


def test_quarantine_list_does_not_expand_allowed_roots(tmp_path: Path) -> None:
    unregistered = tmp_path / "private_dir"
    unregistered.mkdir()
    resp = client.get("/api/quarantine/list", params={"root_dir": str(unregistered)})
    assert resp.status_code == 200
    assert unregistered.resolve() not in get_allowed_roots()


def test_job_busy_409_and_cancel_endpoint() -> None:
    store = get_job_store()
    started = threading.Event()
    release = threading.Event()

    def _slow_job(cb):
        started.set()
        while not cb.is_cancelled() and not release.is_set():
            time.sleep(0.02)
        return {"ok": True}

    job = store.run_in_background("test_slow", _slow_job)
    assert started.wait(timeout=2.0)

    try:
        # Starting another scan while active must return 409.
        busy = client.post("/api/triage/scan", json={"root_dir": "/tmp", "run_ai_vision": False})
        assert busy.status_code == 409

        # Cancel via API endpoint.
        cancel = client.post(f"/api/jobs/{job['job_id']}/cancel")
        assert cancel.status_code == 200
        assert cancel.json()["cancel_requested"] is True

        for _ in range(50):
            st = client.get(f"/api/jobs/{job['job_id']}").json()
            if st["status"] == "cancelled":
                break
            time.sleep(0.02)
        assert st["status"] == "cancelled"
    finally:
        release.set()


def test_video_upload_and_folder_endpoints(tmp_path: Path, monkeypatch) -> None:
    folder = tmp_path / "vids"
    folder.mkdir()

    monkeypatch.setattr(
        "app.main.upscale_video",
        lambda src, **kw: {"input_path": str(src), "output_path": str(kw.get("output_path") or src), "skipped": False},
    )
    monkeypatch.setattr(
        "app.main.upscale_video_folder",
        lambda root, **kw: {"folder_path": str(root), "output_dir": str(root / "_upscaled_4k"), "total_videos": 0, "upscaled_count": 0, "skipped_count": 0, "error_count": 0, "results": [], "errors": []},
    )

    # Single video upload
    up = client.post(
        "/api/upscale/video/upload",
        files={"file": ("clip.mp4", b"fake-mp4-bytes", "video/mp4")},
        data={"preset": "fast", "mode": "4k", "codec": "libx264"},
    )
    assert up.status_code == 200
    assert up.json()["mode"] == "video"
    jid = up.json()["job_id"]
    for _ in range(40):
        st = client.get(f"/api/jobs/{jid}").json()
        if st["status"] in {"done", "error"}:
            break
        time.sleep(0.02)
    assert st["status"] == "done"

    # Batch video folder
    batch = client.post("/api/upscale/video", json={"path": str(folder), "preset": "fast", "mode": "4k", "codec": "libx264"})
    assert batch.status_code == 200
    assert batch.json()["mode"] == "video_batch"
    jid2 = batch.json()["job_id"]
    for _ in range(40):
        st2 = client.get(f"/api/jobs/{jid2}").json()
        if st2["status"] in {"done", "error"}:
            break
        time.sleep(0.02)
    assert st2["status"] == "done"

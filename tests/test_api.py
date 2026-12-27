import time
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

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

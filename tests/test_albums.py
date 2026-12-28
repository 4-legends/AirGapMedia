import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import ALBUM_MANIFEST_NAME
from app.main import app
from app.media import iter_files
from app.services.albums import (
    cluster_media_items,
    export_albums,
    extract_image_metadata,
    extract_video_metadata,
    get_albums_page,
    recluster_albums,
    sanitize_folder_name,
    scan_albums,
    validate_target_dir,
)

client = TestClient(app)


def _save_jpeg_with_exif(
    path: Path,
    dt_orig: str | None = None,
    gps: tuple[float, float] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 48), (60, 120, 180))
    exif = Image.Exif()
    if dt_orig is not None:
        exif[0x8769] = {0x9003: dt_orig}
    if gps is not None:
        lat, lon = gps
        lat_ref = "N" if lat >= 0 else "S"
        lon_ref = "E" if lon >= 0 else "W"
        alat, alon = abs(lat), abs(lon)
        d1, m1 = int(alat), int((alat % 1) * 60)
        s1 = ((alat % 1) * 60 - m1) * 60
        d2, m2 = int(alon), int((alon % 1) * 60)
        s2 = ((alon % 1) * 60 - m2) * 60
        exif[0x8825] = {1: lat_ref, 2: (d1, m1, round(s1, 3)), 3: lon_ref, 4: (d2, m2, round(s2, 3))}
    img.save(path, format="JPEG", exif=exif)


def test_exif_and_video_metadata_extraction_and_sentinels(tmp_path: Path, monkeypatch) -> None:
    good = tmp_path / "seattle.jpg"
    _save_jpeg_with_exif(good, dt_orig="2024:07:14 15:30:00", gps=(47.6062, -122.3321))
    dt, src, lat, lon = extract_image_metadata(good)
    assert dt == datetime(2024, 7, 14, 15, 30, 0)
    assert src == "exif"
    assert lat is not None and abs(lat - 47.6062) < 0.01
    assert lon is not None and abs(lon - (-122.3321)) < 0.01

    sentinel = tmp_path / "bad.jpg"
    _save_jpeg_with_exif(sentinel, dt_orig="0000:00:00 00:00:00", gps=(0.0, 0.0))
    dt2, src2, lat2, lon2 = extract_image_metadata(sentinel)
    assert dt2 is None and src2 is None and lat2 is None and lon2 is None

    # Video ISO6709 + creation_time parsing via mocked ffprobe
    vid = tmp_path / "clip.mov"
    vid.write_bytes(b"fake")
    payload = {
        "format": {
            "tags": {
                "com.apple.quicktime.creationdate": "2024-07-14T16:00:00-07:00",
                "com.apple.quicktime.location.ISO6709": "+51.1784-115.5708+1383.0/",
            }
        },
        "streams": [],
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr=""),
    )
    vdt, vsrc, vlat, vlon = extract_video_metadata(vid, "/usr/bin/ffprobe")
    assert vdt is not None and vdt.year == 2024 and vsrc == "ffprobe"
    assert vlat is not None and abs(vlat - 51.1784) < 0.001
    assert vlon is not None and abs(vlon - (-115.5708)) < 0.001


def test_clustering_concurrent_trips_long_span_split_and_mtime_guard() -> None:
    def _item(name, ts, lat=None, lon=None, place=None, ts_source="exif"):
        return {
            "path": f"/src/{name}",
            "rel_path": name,
            "name": name,
            "size_bytes": 1000,
            "is_video": False,
            "ts": ts,
            "timestamp": ts.isoformat(),
            "ts_source": ts_source,
            "lat": lat,
            "lon": lon,
            "place_label": place,
        }

    # Concurrent multi-device trips (Seattle and Tokyo interleaved in time) must stay 2 clean clusters.
    items = [
        _item("s1.jpg", datetime(2024, 7, 1, 10, 0), 47.6062, -122.3321, "Seattle, Washington"),
        _item("t1.jpg", datetime(2024, 7, 1, 11, 0), 35.6762, 139.6503, "Tokyo, Tokyo"),
        _item("s2.jpg", datetime(2024, 7, 1, 12, 0), 47.6090, -122.3350, "Seattle, Washington"),
        _item("t2.jpg", datetime(2024, 7, 1, 13, 0), 35.6800, 139.6550, "Tokyo, Tokyo"),
        # Real-EXIF unlocated photo within Seattle's time bounds attaches to Seattle; mtime-only does NOT attach.
        _item("exif_noloc.jpg", datetime(2024, 7, 1, 10, 30), None, None, None, ts_source="exif"),
        _item("mtime_only.jpg", datetime(2024, 7, 1, 10, 30), None, None, None, ts_source="mtime"),
    ]
    albums = cluster_media_items(items, max_gap_hours=48, max_distance_km=50, max_span_days=21)
    by_place = {a["place"]: a for a in albums}
    assert set(by_place.keys()) == {"Seattle, Washington", "Tokyo, Tokyo", "Unlocated"}
    assert by_place["Seattle, Washington"]["total_count"] == 3  # s1, s2, exif_noloc
    assert by_place["Tokyo, Tokyo"]["total_count"] == 2
    assert by_place["Unlocated"]["total_count"] == 1  # mtime_only stayed unlocated

    # Long home cluster spanning 2 months splits by calendar month when > max_span_days.
    home_items = [
        _item(f"h{d}.jpg", datetime(2024, 1, 1) + (datetime(2024, 1, 2) - datetime(2024, 1, 1)) * d, 47.6, -122.3, "Seattle, Washington")
        for d in range(0, 45, 1)
    ]
    home_albums = cluster_media_items(home_items, max_gap_hours=48, max_distance_km=50, max_span_days=21)
    assert len(home_albums) == 2  # Jan 2024 + Feb 2024


def test_hardlink_export_collision_pruning_and_skip_reingestion(tmp_path: Path) -> None:
    src = tmp_path / "Photos"
    # Two subfolders with identical filename IMG_0001.jpg in the same Seattle trip.
    p1 = src / "PhoneA" / "IMG_0001.jpg"
    p2 = src / "PhoneB" / "IMG_0001.jpg"
    p3 = src / "PhoneA" / "banff.jpg"
    _save_jpeg_with_exif(p1, dt_orig="2024:05:03 10:00:00", gps=(47.6062, -122.3321))
    _save_jpeg_with_exif(p2, dt_orig="2024:05:03 11:00:00", gps=(47.6065, -122.3325))
    _save_jpeg_with_exif(p3, dt_orig="2024:07:14 10:00:00", gps=(51.1784, -115.5708))

    cache_db = tmp_path / "cache.sqlite3"
    scan_res = scan_albums(src, cache_db_path=cache_db)
    assert scan_res["total_media"] == 3
    assert scan_res["album_count"] == 2

    page = get_albums_page(src, page=1, page_size=24)
    albums = page["items"]
    assert len(albums) == 2

    # Export inside src/PlexLibraries/Shared (allowed because PlexLibraries is in SKIP_DIRS).
    target = src / "PlexLibraries" / "Shared"
    # Place an unmanaged user file in target to verify pruning never touches it.
    target.mkdir(parents=True)
    unmanaged = target / "manual_note.txt"
    unmanaged.write_text("keep", encoding="utf-8")

    exp1 = export_albums(
        src,
        target,
        [{"album_id": a["album_id"], "folder_name": a["folder_name"]} for a in albums],
        mode="hardlink",
    )
    assert exp1["exported_count"] == 3
    assert exp1["error_count"] == 0
    assert (target / ALBUM_MANIFEST_NAME).is_file()

    # Verify hardlinks match source inodes and both colliding IMG_0001.jpg files exist.
    manifest = json.loads((target / ALBUM_MANIFEST_NAME).read_text(encoding="utf-8"))
    assert len(manifest) == 3
    exported_files = [target / m["target_rel_path"] for m in manifest]
    assert all(f.is_file() for f in exported_files)
    assert {f.stat().st_ino for f in exported_files} == {p1.stat().st_ino, p2.stat().st_ino, p3.stat().st_ino}

    # Re-scanning src must skip PlexLibraries/ (zero self-ingestion).
    assert len(iter_files(src, skip_junk_dirs=True)) == 3

    # Re-exporting with only the first album prunes the excluded album's link without touching unmanaged files.
    exp2 = export_albums(
        src,
        target,
        [{"album_id": albums[0]["album_id"], "folder_name": albums[0]["folder_name"]}],
        mode="hardlink",
    )
    assert exp2["skipped_count"] >= 1
    assert exp2["pruned_count"] >= 1
    assert unmanaged.is_file()


def test_folder_sanitization_and_target_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        sanitize_folder_name("../escape")
    with pytest.raises(ValueError):
        sanitize_folder_name(".hidden")
    with pytest.raises(ValueError):
        sanitize_folder_name("a/b")
    assert sanitize_folder_name("2024-07-14 Banff, AB") == "2024-07-14_Banff_AB"

    root = tmp_path / "src"
    root.mkdir()
    with pytest.raises(ValueError):
        validate_target_dir(root, Path("/"))
    with pytest.raises(ValueError):
        validate_target_dir(root, root)
    with pytest.raises(ValueError):
        validate_target_dir(root, root / "nested_unskipped")
    # Allowed under PlexLibraries
    assert validate_target_dir(root, root / "PlexLibraries" / "Group") == (root / "PlexLibraries" / "Group").resolve()


def test_albums_api_end_to_end(tmp_path: Path) -> None:
    src = tmp_path / "media"
    target = tmp_path / "plex_out"
    _save_jpeg_with_exif(src / "a.jpg", dt_orig="2024:08:01 09:00:00", gps=(47.6062, -122.3321))
    _save_jpeg_with_exif(src / "b.jpg", dt_orig="2024:08:01 10:00:00", gps=(47.6065, -122.3325))

    scan = client.post("/api/albums/scan", json={"root_dir": str(src)})
    assert scan.status_code == 200
    jid = scan.json()["job_id"]
    for _ in range(60):
        st = client.get(f"/api/jobs/{jid}").json()
        if st["status"] in {"done", "error"}:
            break
        time.sleep(0.05)
    assert st["status"] == "done"
    assert st["result"]["album_count"] == 1

    re = client.post("/api/albums/recluster", json={"root_dir": str(src), "max_gap_hours": 24, "max_distance_km": 20})
    assert re.status_code == 200
    assert re.json()["album_count"] == 1

    pg = client.get("/api/albums/page", params={"root_dir": str(src), "page": 1, "page_size": 24})
    assert pg.status_code == 200
    alb = pg.json()["items"][0]

    items_resp = client.get(f"/api/albums/{alb['album_id']}/items", params={"root_dir": str(src)})
    assert items_resp.status_code == 200
    assert items_resp.json()["total"] == 2

    exp = client.post(
        "/api/albums/export",
        json={"root_dir": str(src), "target_dir": str(target), "mode": "hardlink", "albums": [{"album_id": alb["album_id"]}]},
    )
    assert exp.status_code == 200
    jid2 = exp.json()["job_id"]
    for _ in range(60):
        st2 = client.get(f"/api/jobs/{jid2}").json()
        if st2["status"] in {"done", "error"}:
            break
        time.sleep(0.05)
    assert st2["status"] == "done"
    assert st2["result"]["exported_count"] == 2

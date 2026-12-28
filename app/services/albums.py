"""Option 4: Offline Plex Albums organizer (EXIF/ffprobe metadata, SQLite WAL cache, reverse geocoding, spatio-temporal clustering, managed hardlink/copy export)."""

from __future__ import annotations

import errno
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import uuid
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from app.config import (
    ALBUM_MANIFEST_NAME,
    IMAGE_EXTENSIONS,
    OUTPUTS_DIR,
    SKIP_DIRS,
    VIDEO_EXTENSIONS,
)
from app.media import is_path_within, iter_files
from app.models.manager import resolve_resource_budget
from app.services.jobs import JobCancelledError

_CACHE_DB_PATH = OUTPUTS_DIR / "albums_cache.sqlite3"
_SESSION_LOCK = threading.Lock()
_ALBUM_SESSIONS: dict[str, dict[str, Any]] = {}

_FILENAME_TS_RE = re.compile(
    r"(?<!\d)((?:19|20)\d{2})[-_]?(0[1-9]|1[0-2])[-_]?(0[1-9]|[12]\d|3[01])"
    r"(?:[T_\-\s]?([01]\d|2[0-3])[-_:]?([0-5]\d)(?:[-_:]?([0-5]\d))?)?(?!\d)"
)
_ISO6709_RE = re.compile(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)")
_SAFE_FOLDER_CHARS_RE = re.compile(r"[^\w\-. ]+", re.UNICODE)

_DANGEROUS_TARGETS = frozenset({
    Path("/"),
    Path("/etc"),
    Path("/usr"),
    Path("/var"),
    Path("/home"),
    Path("/bin"),
    Path("/sbin"),
    Path("/lib"),
    Path("/root"),
})


class CrossDeviceExportError(RuntimeError):
    """Raised when hardlink export is requested across different filesystems (EXDEV)."""


def is_album_media(path: Path) -> bool:
    ext = path.suffix.lower()
    return ext in IMAGE_EXTENSIONS or ext in VIDEO_EXTENSIONS


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def _is_valid_gps(lat: float | None, lon: float | None) -> bool:
    if lat is None or lon is None:
        return False
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return False
    if abs(lat) < 1e-5 and abs(lon) < 1e-5:
        return False
    return True


def _is_valid_timestamp(dt: datetime | None) -> bool:
    if dt is None:
        return False
    if dt.year < 1971 or dt.year > 2100:
        return False
    return True


def _to_local_naive(dt: datetime) -> datetime:
    """Normalize timezone-aware datetimes into host local naive wall-clock time to align EXIF and UTC video tags."""
    if dt.tzinfo is not None:
        return dt.astimezone().replace(tzinfo=None)
    return dt


def _parse_exif_datetime(raw: str | None, offset_str: str | None = None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip().strip("\x00")
    if not s or s.startswith("0000:00:00") or s.startswith("1904:01:01") or s.startswith("1970:01:01"):
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y:%m:%d %H:%M"):
        try:
            dt = datetime.strptime(s[:19], fmt)
            if offset_str and isinstance(offset_str, str):
                off = offset_str.strip().strip("\x00")
                m = re.match(r"^([+-])(\d{2}):?(\d{2})$", off)
                if m:
                    sign = 1 if m.group(1) == "+" else -1
                    tz = timezone(timedelta(hours=sign * int(m.group(2)), minutes=sign * int(m.group(3))))
                    dt = _to_local_naive(dt.replace(tzinfo=tz))
            return dt if _is_valid_timestamp(dt) else None
        except ValueError:
            continue
    return None


def _parse_iso_datetime(raw: str | None) -> datetime | None:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s or s.startswith("0000") or s.startswith("1904-01-01") or s.startswith("1970-01-01"):
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = _to_local_naive(datetime.fromisoformat(s))
        return dt if _is_valid_timestamp(dt) else None
    except ValueError:
        return None


def _parse_filename_datetime(name: str) -> datetime | None:
    m = _FILENAME_TS_RE.search(name)
    if not m:
        return None
    try:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        hh = int(m.group(4)) if m.group(4) else 12
        mm = int(m.group(5)) if m.group(5) else 0
        ss = int(m.group(6)) if m.group(6) else 0
        dt = datetime(y, mo, d, hh, mm, ss)
        return dt if _is_valid_timestamp(dt) else None
    except ValueError:
        return None


def _dms_to_deg(dms: Any, ref: Any) -> float | None:
    try:
        if isinstance(dms, (tuple, list)) and len(dms) == 3:
            deg = float(dms[0]) + float(dms[1]) / 60.0 + float(dms[2]) / 3600.0
        else:
            deg = float(dms)
        if math.isnan(deg) or math.isinf(deg):
            return None
        r = str(ref or "").strip().upper()
        if r in {"S", "W"}:
            deg = -abs(deg)
        return deg
    except Exception:
        return None


def extract_image_metadata(path: Path) -> tuple[datetime | None, str | None, float | None, float | None]:
    """Extract capture timestamp and GPS from image EXIF sub-IFDs (0x8769 / 0x8825) via Pillow + pillow-heif."""
    dt: datetime | None = None
    ts_source: str | None = None
    lat: float | None = None
    lon: float | None = None
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if exif:
                exif_ifd = exif.get_ifd(0x8769) or {}
                offset_orig = exif_ifd.get(0x9011) or exif_ifd.get(36881)
                for tag_id, src_name in ((0x9003, "exif"), (0x9004, "exif")):
                    dt = _parse_exif_datetime(exif_ifd.get(tag_id), offset_orig)
                    if dt is not None:
                        ts_source = src_name
                        break
                if dt is None:
                    dt = _parse_exif_datetime(exif.get(0x0132), offset_orig)
                    if dt is not None:
                        ts_source = "exif"

                gps_ifd = exif.get_ifd(0x8825) or {}
                if gps_ifd:
                    lat_v = _dms_to_deg(gps_ifd.get(2), gps_ifd.get(1))
                    lon_v = _dms_to_deg(gps_ifd.get(4), gps_ifd.get(3))
                    if _is_valid_gps(lat_v, lon_v):
                        lat, lon = lat_v, lon_v
    except Exception:
        pass
    return dt, ts_source, lat, lon


def extract_video_metadata(
    path: Path,
    ffprobe_bin: str | None,
) -> tuple[datetime | None, str | None, float | None, float | None]:
    """Extract video creation timestamp (UTC -> local) and ISO6709 GPS via ffprobe (timeout=10s)."""
    if not ffprobe_bin:
        return None, None, None, None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        if proc.returncode != 0 or not proc.stdout:
            return None, None, None, None
        info = json.loads(proc.stdout)
    except (subprocess.TimeoutExpired, OSError, json.JSONDecodeError):
        return None, None, None, None

    tags: dict[str, Any] = {}
    fmt_tags = (info.get("format") or {}).get("tags") or {}
    for k, v in fmt_tags.items():
        tags[str(k).lower()] = v
    for st in info.get("streams") or []:
        for k, v in (st.get("tags") or {}).items():
            tags.setdefault(str(k).lower(), v)

    dt: datetime | None = None
    ts_source: str | None = None
    for key in ("com.apple.quicktime.creationdate", "creation_time"):
        dt = _parse_iso_datetime(tags.get(key))
        if dt is not None:
            ts_source = "ffprobe"
            break

    lat: float | None = None
    lon: float | None = None
    for key in ("com.apple.quicktime.location.iso6709", "location", "location-eng"):
        raw_loc = tags.get(key)
        if isinstance(raw_loc, str):
            m = _ISO6709_RE.search(raw_loc.strip())
            if m:
                try:
                    lat_v, lon_v = float(m.group(1)), float(m.group(2))
                    if _is_valid_gps(lat_v, lon_v):
                        lat, lon = lat_v, lon_v
                        break
                except ValueError:
                    continue
    return dt, ts_source, lat, lon


def _init_cache_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS media_meta (
            path TEXT PRIMARY KEY,
            st_dev INTEGER NOT NULL,
            st_ino INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL,
            size_bytes INTEGER NOT NULL,
            is_video INTEGER NOT NULL,
            timestamp_iso TEXT NOT NULL,
            ts_source TEXT NOT NULL,
            lat REAL,
            lon REAL,
            place_label TEXT
        )
        """
    )
    conn.commit()
    return conn


def _reverse_geocode_batch(coords: list[tuple[float, float]]) -> list[str]:
    """Offline reverse geocoding strictly using mode=1 (single-threaded, zero fork() deadlocks)."""
    if not coords:
        return []
    import reverse_geocoder as rg

    results = rg.search(coords, mode=1)
    labels: list[str] = []
    for r in results:
        name = (r.get("name") or "").strip()
        admin1 = (r.get("admin1") or "").strip()
        cc = (r.get("cc") or "").strip()
        if name and admin1:
            labels.append(f"{name}, {admin1}")
        elif name and cc:
            labels.append(f"{name}, {cc}")
        else:
            labels.append(name or "Unknown")
    return labels


def sanitize_folder_name(name: str) -> str:
    """Sanitize an album folder name, rejecting traversal characters, leading dots, or empty strings."""
    if not isinstance(name, str):
        raise ValueError("Album folder name must be a string")
    raw = name.strip()
    if not raw or "/" in raw or "\\" in raw or ".." in raw or raw.startswith("."):
        raise ValueError(f"Invalid album folder name: {name!r}")
    if any(ord(ch) < 32 for ch in raw):
        raise ValueError(f"Control characters not allowed in folder name: {name!r}")
    cleaned = _SAFE_FOLDER_CHARS_RE.sub("_", raw)
    cleaned = re.sub(r"[\s_]+", "_", cleaned).strip("_")
    if not cleaned or cleaned.startswith(".") or ".." in cleaned:
        raise ValueError(f"Album folder name cannot be empty after sanitization: {name!r}")
    return cleaned[:120]


def _make_album_names(start_dt: datetime, end_dt: datetime, place: str | None) -> tuple[str, str]:
    s_date = start_dt.strftime("%Y-%m-%d")
    e_date = end_dt.strftime("%Y-%m-%d")
    if not place:
        ym = start_dt.strftime("%Y-%m")
        return f"{ym} — Unlocated", sanitize_folder_name(f"{ym}_Unlocated")

    if s_date == e_date:
        display = f"{s_date} — {place}"
        raw_folder = f"{s_date}_{place}"
    elif start_dt.year == end_dt.year:
        display = f"{s_date} to {end_dt.strftime('%m-%d')} — {place}"
        raw_folder = f"{s_date}_to_{end_dt.strftime('%m-%d')}_{place}"
    else:
        display = f"{s_date} to {e_date} — {place}"
        raw_folder = f"{s_date}_to_{e_date}_{place}"
    return display, sanitize_folder_name(raw_folder)


def cluster_media_items(
    items: list[dict[str, Any]],
    max_gap_hours: float = 48.0,
    max_distance_km: float = 50.0,
    max_span_days: int = 21,
) -> list[dict[str, Any]]:
    """Group media items into dated location-named albums using open spatio-temporal clusters."""
    located: list[dict[str, Any]] = []
    unlocated: list[dict[str, Any]] = []
    for it in items:
        if _is_valid_gps(it.get("lat"), it.get("lon")):
            located.append(it)
        else:
            unlocated.append(it)

    located.sort(key=lambda x: x["ts"])
    gap_delta = timedelta(hours=max_gap_hours)
    span_delta = timedelta(days=max_span_days)

    # Open-cluster spatio-temporal grouping prevents concurrent multi-device trips from shattering.
    open_clusters: list[dict[str, Any]] = []
    closed_clusters: list[dict[str, Any]] = []

    for it in located:
        ts: datetime = it["ts"]
        still_open: list[dict[str, Any]] = []
        best_cluster: dict[str, Any] | None = None
        best_dist = float("inf")

        for cl in open_clusters:
            if ts - cl["last_ts"] > gap_delta:
                closed_clusters.append(cl)
                continue
            still_open.append(cl)
            n = len(cl["items"])
            dist = haversine_km(cl["lat_sum"] / n, cl["lon_sum"] / n, it["lat"], it["lon"])
            if dist <= max_distance_km and dist < best_dist:
                best_dist = dist
                best_cluster = cl

        open_clusters = still_open
        if best_cluster is not None:
            best_cluster["items"].append(it)
            best_cluster["last_ts"] = ts
            best_cluster["lat_sum"] += it["lat"]
            best_cluster["lon_sum"] += it["lon"]
        else:
            open_clusters.append({
                "items": [it],
                "start_ts": ts,
                "last_ts": ts,
                "lat_sum": it["lat"],
                "lon_sum": it["lon"],
            })

    all_located_clusters = closed_clusters + open_clusters

    # Split long-span clusters (e.g. home photos) by calendar month so they don't merge into year-long albums.
    split_located: list[dict[str, Any]] = []
    for cl in all_located_clusters:
        if cl["last_ts"] - cl["start_ts"] > span_delta:
            by_month: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
            for it in cl["items"]:
                by_month[(it["ts"].year, it["ts"].month)].append(it)
            for m_items in by_month.values():
                m_items.sort(key=lambda x: x["ts"])
                split_located.append({
                    "items": m_items,
                    "start_ts": m_items[0]["ts"],
                    "last_ts": m_items[-1]["ts"],
                })
        else:
            split_located.append({
                "items": cl["items"],
                "start_ts": cl["start_ts"],
                "last_ts": cl["last_ts"],
            })

    # Attach non-mtime unlocated items to nearest-in-time located cluster within +-12h.
    attach_window = timedelta(hours=12)
    remaining_unlocated: list[dict[str, Any]] = []
    for it in unlocated:
        if it.get("ts_source") == "mtime" or not split_located:
            remaining_unlocated.append(it)
            continue
        ts = it["ts"]
        best_cl: dict[str, Any] | None = None
        best_gap = attach_window + timedelta(seconds=1)
        for cl in split_located:
            if cl["start_ts"] <= ts <= cl["last_ts"]:
                gap = timedelta(0)
            elif ts < cl["start_ts"]:
                gap = cl["start_ts"] - ts
            else:
                gap = ts - cl["last_ts"]
            if gap <= attach_window and gap < best_gap:
                best_gap = gap
                best_cl = cl
        if best_cl is not None:
            best_cl["items"].append(it)
            if ts < best_cl["start_ts"]:
                best_cl["start_ts"] = ts
            if ts > best_cl["last_ts"]:
                best_cl["last_ts"] = ts
        else:
            remaining_unlocated.append(it)

    # Group remaining unlocated items into monthly buckets.
    unlocated_buckets: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for it in remaining_unlocated:
        unlocated_buckets[(it["ts"].year, it["ts"].month)].append(it)

    albums: list[dict[str, Any]] = []
    used_folders: set[str] = set()

    def _unique_folder(base: str) -> str:
        cand = base
        idx = 2
        while cand in used_folders:
            cand = f"{base}_{idx}"
            idx += 1
        used_folders.add(cand)
        return cand

    raw_groups: list[tuple[list[dict[str, Any]], bool]] = [(cl["items"], True) for cl in split_located]
    raw_groups.extend((m_items, False) for m_items in unlocated_buckets.values())

    # Sort newest-first before assigning album IDs and deduplicated folder names.
    for g_items, _ in raw_groups:
        g_items.sort(key=lambda x: x["ts"])
    raw_groups.sort(key=lambda pair: pair[0][-1]["ts"], reverse=True)

    for idx, (g_items, is_located) in enumerate(raw_groups, start=1):
        start_dt = g_items[0]["ts"]
        end_dt = g_items[-1]["ts"]
        place: str | None = None
        if is_located:
            place_counts = Counter(it["place_label"] for it in g_items if it.get("place_label"))
            place = place_counts.most_common(1)[0][0] if place_counts else "Unknown"

        display_name, base_folder = _make_album_names(start_dt, end_dt, place)
        folder_name = _unique_folder(base_folder)
        photo_count = sum(1 for it in g_items if not it["is_video"])
        video_count = len(g_items) - photo_count
        total_bytes = sum(int(it["size_bytes"]) for it in g_items)
        preview_paths = [it["path"] for it in g_items if not it["is_video"]][:4]

        albums.append({
            "album_id": f"album_{idx:04d}",
            "name": display_name,
            "folder_name": folder_name,
            "start_date": start_dt.strftime("%Y-%m-%d"),
            "end_date": end_dt.strftime("%Y-%m-%d"),
            "place": place or "Unlocated",
            "is_unlocated": not is_located,
            "photo_count": photo_count,
            "video_count": video_count,
            "total_count": len(g_items),
            "total_bytes": total_bytes,
            "preview_paths": preview_paths,
            "items": g_items,
        })

    return albums


def _album_summary(album: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in album.items() if k != "items"}


def scan_albums(
    root_dir: Path | str,
    max_gap_hours: float = 48.0,
    max_distance_km: float = 50.0,
    max_span_days: int = 21,
    progress_cb: Callable[..., None] | None = None,
    cache_db_path: Path | None = None,
) -> dict[str, Any]:
    """Scan root_dir, extract/cache photo+video date & GPS metadata, reverse geocode offline, and cluster albums."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"Directory does not exist: {root}")

    cancel_event = getattr(progress_cb, "cancel_event", None)

    def _report(stage: str, current: int = 0, total: int = 0) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Stopped by user")
        if progress_cb is not None:
            progress_cb(stage=stage, current=current, total=total)

    _report("Discovering media files", 0, 0)
    raw_files = [p for p in iter_files(root, skip_junk_dirs=True) if is_album_media(p)]

    # Deduplicate by (st_dev, st_ino) so existing hardlinks inside root_dir are only counted once.
    dedup_files: list[tuple[Path, os.stat_result]] = []
    seen_inodes: set[tuple[int, int]] = set()
    for p in raw_files:
        try:
            st = p.stat()
        except OSError:
            continue
        key = (st.st_dev, st.st_ino)
        if key in seen_inodes:
            continue
        seen_inodes.add(key)
        dedup_files.append((p, st))

    total = len(dedup_files)
    ffprobe_bin = shutil.which("ffprobe")
    warnings: list[str] = []
    has_videos = any(p.suffix.lower() in VIDEO_EXTENSIONS for p, _ in dedup_files)
    if has_videos and not ffprobe_bin:
        warnings.append("ffprobe not found on PATH; video timestamps will fall back to filename/mtime.")

    db_path = cache_db_path or _CACHE_DB_PATH
    conn = _init_cache_db(db_path)
    try:
        cached_rows: dict[str, tuple[Any, ...]] = {}
        cur = conn.execute(
            "SELECT path, st_dev, st_ino, mtime_ns, size_bytes, is_video, timestamp_iso, ts_source, lat, lon, place_label "
            "FROM media_meta"
        )
        for row in cur.fetchall():
            cached_rows[row[0]] = row

        items: list[dict[str, Any]] = []
        to_extract: list[tuple[Path, os.stat_result]] = []
        for p, st in dedup_files:
            p_str = str(p)
            row = cached_rows.get(p_str)
            if row is not None and row[3] == st.st_mtime_ns and row[4] == st.st_size:
                dt = datetime.fromisoformat(row[6])
                items.append({
                    "path": p_str,
                    "rel_path": p.relative_to(root).as_posix(),
                    "name": p.name,
                    "st_dev": st.st_dev,
                    "st_ino": st.st_ino,
                    "mtime_ns": st.st_mtime_ns,
                    "size_bytes": st.st_size,
                    "is_video": bool(row[5]),
                    "ts": dt,
                    "timestamp": row[6],
                    "ts_source": row[7],
                    "lat": row[8],
                    "lon": row[9],
                    "place_label": row[10],
                })
            else:
                to_extract.append((p, st))

        def _extract_one(pair: tuple[Path, os.stat_result]) -> dict[str, Any]:
            p, st = pair
            is_vid = p.suffix.lower() in VIDEO_EXTENSIONS
            if is_vid:
                dt, ts_source, lat, lon = extract_video_metadata(p, ffprobe_bin)
            else:
                dt, ts_source, lat, lon = extract_image_metadata(p)
            if dt is None:
                dt = _parse_filename_datetime(p.name)
                if dt is not None:
                    ts_source = "filename"
            if dt is None:
                dt = datetime.fromtimestamp(st.st_mtime)
                ts_source = "mtime"
            ts_iso = dt.isoformat(timespec="seconds")
            return {
                "path": str(p),
                "rel_path": p.relative_to(root).as_posix(),
                "name": p.name,
                "st_dev": st.st_dev,
                "st_ino": st.st_ino,
                "mtime_ns": st.st_mtime_ns,
                "size_bytes": st.st_size,
                "is_video": is_vid,
                "ts": dt,
                "timestamp": ts_iso,
                "ts_source": ts_source or "mtime",
                "lat": lat,
                "lon": lon,
                "place_label": None,
            }

        newly_extracted: list[dict[str, Any]] = []
        if to_extract:
            cpu_workers = resolve_resource_budget()["cpu_workers"]
            _report("Extracting photo & video metadata", len(items), total)
            with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
                for idx, rec in enumerate(pool.map(_extract_one, to_extract), start=1):
                    newly_extracted.append(rec)
                    if idx % 100 == 0 or idx == len(to_extract):
                        _report("Extracting photo & video metadata", len(items) + idx, total)

        # Offline reverse geocode any items with valid GPS and missing place_label.
        need_geo = [it for it in (items + newly_extracted) if _is_valid_gps(it["lat"], it["lon"]) and not it["place_label"]]
        if need_geo:
            _report("Offline reverse geocoding (mode=1)", 0, len(need_geo))
            coords = [(float(it["lat"]), float(it["lon"])) for it in need_geo]
            labels = _reverse_geocode_batch(coords)
            for it, lbl in zip(need_geo, labels):
                it["place_label"] = lbl

        # Persist newly extracted / newly geocoded rows into SQLite WAL cache.
        to_upsert = list({it["path"]: it for it in (newly_extracted + need_geo)}.values())
        if to_upsert:
            conn.executemany(
                """
                INSERT OR REPLACE INTO media_meta
                (path, st_dev, st_ino, mtime_ns, size_bytes, is_video, timestamp_iso, ts_source, lat, lon, place_label)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        it["path"],
                        it["st_dev"],
                        it["st_ino"],
                        it["mtime_ns"],
                        it["size_bytes"],
                        int(it["is_video"]),
                        it["timestamp"],
                        it["ts_source"],
                        it["lat"],
                        it["lon"],
                        it["place_label"],
                    )
                    for it in to_upsert
                ],
            )
            conn.commit()
    finally:
        conn.close()

    all_items = items + newly_extracted
    _report("Clustering albums by date & location", total, total)
    albums = cluster_media_items(
        all_items,
        max_gap_hours=max_gap_hours,
        max_distance_km=max_distance_km,
        max_span_days=max_span_days,
    )

    session = {
        "root_dir": str(root),
        "items": all_items,
        "albums": albums,
        "albums_by_id": {a["album_id"]: a for a in albums},
        "max_gap_hours": max_gap_hours,
        "max_distance_km": max_distance_km,
        "max_span_days": max_span_days,
    }
    with _SESSION_LOCK:
        _ALBUM_SESSIONS[str(root)] = session

    unlocated_count = sum(a["total_count"] for a in albums if a["is_unlocated"])
    return {
        "root_dir": str(root),
        "total_media": len(all_items),
        "album_count": len(albums),
        "unlocated_count": unlocated_count,
        "page_size": 24,
        "warnings": warnings,
    }


def recluster_albums(
    root_dir: Path | str,
    max_gap_hours: float = 48.0,
    max_distance_km: float = 50.0,
    max_span_days: int = 21,
) -> dict[str, Any]:
    """Re-cluster in-memory cached metadata for root_dir without re-reading EXIF/ffprobe."""
    root_key = str(Path(root_dir).resolve())
    with _SESSION_LOCK:
        session = _ALBUM_SESSIONS.get(root_key)
    if session is None:
        raise KeyError(f"No scanned album session for {root_key}. Run Build Albums first.")

    live_items = [it for it in session["items"] if Path(it["path"]).is_file()]
    albums = cluster_media_items(
        live_items,
        max_gap_hours=max_gap_hours,
        max_distance_km=max_distance_km,
        max_span_days=max_span_days,
    )
    updated = {
        "root_dir": root_key,
        "items": live_items,
        "albums": albums,
        "albums_by_id": {a["album_id"]: a for a in albums},
        "max_gap_hours": max_gap_hours,
        "max_distance_km": max_distance_km,
        "max_span_days": max_span_days,
    }
    with _SESSION_LOCK:
        _ALBUM_SESSIONS[root_key] = updated

    unlocated_count = sum(a["total_count"] for a in albums if a["is_unlocated"])
    return {
        "root_dir": root_key,
        "total_media": len(live_items),
        "album_count": len(albums),
        "unlocated_count": unlocated_count,
    }


def get_albums_page(root_dir: Path | str, page: int = 1, page_size: int = 24) -> dict[str, Any]:
    root_key = str(Path(root_dir).resolve())
    with _SESSION_LOCK:
        session = _ALBUM_SESSIONS.get(root_key)
    if session is None:
        raise KeyError(f"No scanned album session for {root_key}. Run Build Albums first.")
    albums = session["albums"]
    safe_size = max(1, min(page_size, 100))
    safe_page = max(1, page)
    start = (safe_page - 1) * safe_size
    page_items = [_album_summary(a) for a in albums[start : start + safe_size]]
    return {
        "root_dir": root_key,
        "items": page_items,
        "total": len(albums),
        "page": safe_page,
        "page_size": safe_size,
    }


def get_album_items_page(
    root_dir: Path | str,
    album_id: str,
    page: int = 1,
    page_size: int = 100,
) -> dict[str, Any]:
    root_key = str(Path(root_dir).resolve())
    with _SESSION_LOCK:
        session = _ALBUM_SESSIONS.get(root_key)
    if session is None:
        raise KeyError(f"No scanned album session for {root_key}.")
    album = session["albums_by_id"].get(album_id)
    if album is None:
        raise KeyError(f"Unknown album_id: {album_id}")
    all_items = album["items"]
    safe_size = max(1, min(page_size, 500))
    safe_page = max(1, page)
    start = (safe_page - 1) * safe_size
    slice_items = [
        {
            "path": it["path"],
            "rel_path": it["rel_path"],
            "name": it["name"],
            "is_video": it["is_video"],
            "timestamp": it["timestamp"],
            "size_bytes": it["size_bytes"],
            "place": it.get("place_label"),
        }
        for it in all_items[start : start + safe_size]
    ]
    return {
        "album_id": album_id,
        "name": album["name"],
        "folder_name": album["folder_name"],
        "items": slice_items,
        "total": len(all_items),
        "page": safe_page,
        "page_size": safe_size,
    }


def validate_target_dir(root_dir: Path, target_dir: Path) -> Path:
    """Validate export target_dir against dangerous system paths and source/target nesting hazards."""
    root = root_dir.resolve()
    target = target_dir.expanduser().resolve()
    home = Path.home().resolve()

    if target in _DANGEROUS_TARGETS or target == home:
        raise ValueError(f"Refusing to export into protected system/home root: {target}")
    if target == root or root.is_relative_to(target):
        raise ValueError(f"Target directory cannot be equal to or an ancestor of source root_dir: {target}")
    if target.is_relative_to(root):
        rel_parts = target.relative_to(root).parts
        if not any(part in SKIP_DIRS or part.lower() in SKIP_DIRS for part in rel_parts):
            raise ValueError(
                "Target directory inside source root_dir must be under a skipped directory "
                "(e.g. <root>/PlexLibraries/<library_name>)."
            )
    return target


def _load_export_manifest(target_root: Path) -> list[dict[str, Any]]:
    mpath = target_root / ALBUM_MANIFEST_NAME
    if not mpath.exists():
        return []
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(f"Corrupt album export manifest ({mpath}): {exc}") from exc
    if not isinstance(data, list):
        raise RuntimeError(f"Invalid album export manifest format ({mpath})")
    return data


def _save_export_manifest(target_root: Path, entries: list[dict[str, Any]]) -> None:
    target_root.mkdir(parents=True, exist_ok=True)
    mpath = target_root / ALBUM_MANIFEST_NAME
    tmp = target_root / f"{ALBUM_MANIFEST_NAME}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    os.replace(tmp, mpath)


def _prune_empty_dirs(start: Path, stop_at: Path) -> None:
    cur = start
    stop = stop_at.resolve()
    while cur.exists() and cur.resolve() != stop:
        try:
            cur.rmdir()
        except OSError:
            break
        cur = cur.parent


def export_albums(
    root_dir: Path | str,
    target_dir: Path | str,
    albums_spec: list[dict[str, Any]],
    mode: str = "hardlink",
    progress_cb: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Export selected albums into target_dir via hardlinks or copies with source_root-scoped manifest pruning."""
    if mode not in {"hardlink", "copy"}:
        raise ValueError("mode must be 'hardlink' or 'copy'")

    root = Path(root_dir).resolve()
    target = validate_target_dir(root, Path(target_dir))
    with _SESSION_LOCK:
        session = _ALBUM_SESSIONS.get(str(root))
    if session is None:
        raise KeyError(f"No scanned album session for {root}. Run Build Albums first.")

    cancel_event = getattr(progress_cb, "cancel_event", None)

    # Validate album folder names & gather planned (src, dest, album_folder, st) items.
    planned: list[tuple[Path, Path, str, os.stat_result]] = []
    seen_folders: set[str] = set()
    for spec in albums_spec:
        album_id = spec.get("album_id")
        album = session["albums_by_id"].get(album_id)
        if album is None:
            continue
        folder_name = sanitize_folder_name(spec.get("folder_name") or album["folder_name"])
        if folder_name in seen_folders:
            raise ValueError(f"Duplicate album folder name in export selection: {folder_name}")
        seen_folders.add(folder_name)

        album_dir = (target / folder_name).resolve()
        if not is_path_within(album_dir, [target]):
            raise ValueError(f"Unsafe album destination outside target_dir: {folder_name}")

        excluded = set(spec.get("excluded_paths") or [])
        used_names: set[str] = set()
        for it in album["items"]:
            if it["path"] in excluded:
                continue
            src = Path(it["path"])
            try:
                st = src.stat()
            except OSError:
                continue
            cand_name = src.name
            if cand_name in used_names:
                suffix_hex = f"{st.st_ino & 0xFFFF:04x}"
                cand_name = f"{src.stem}_{suffix_hex}{src.suffix}"
                idx = 2
                while cand_name in used_names:
                    cand_name = f"{src.stem}_{suffix_hex}_{idx}{src.suffix}"
                    idx += 1
            used_names.add(cand_name)
            dest = (album_dir / cand_name).resolve()
            if not is_path_within(dest, [target]):
                raise ValueError(f"Unsafe file destination outside target_dir: {dest}")
            planned.append((src, dest, folder_name, st))

    # Preflight cross-filesystem check before writing any files.
    target.mkdir(parents=True, exist_ok=True)
    target_dev = target.stat().st_dev
    if mode == "hardlink":
        for src, _, _, st in planned:
            if st.st_dev != target_dev:
                raise CrossDeviceExportError(
                    f"Source ({root}) and target ({target}) are on different filesystems. "
                    "Hardlinks require the same filesystem. Switch Export Mode to 'Copy' to proceed."
                )

    existing_manifest = _load_export_manifest(target)
    other_root_entries = [e for e in existing_manifest if e.get("source_root") != str(root)]
    prev_same_root = [e for e in existing_manifest if e.get("source_root") == str(root)]

    new_same_root: list[dict[str, Any]] = []
    desired_rel_paths: set[str] = set()
    exported_count = 0
    skipped_count = 0
    errors: list[dict[str, str]] = []
    total = len(planned)

    if progress_cb is not None:
        progress_cb(stage=f"Exporting {len(seen_folders)} albums ({mode})", current=0, total=total)

    aborted_enospc = False
    for idx, (src, dest, folder_name, st) in enumerate(planned, start=1):
        if cancel_event is not None and cancel_event.is_set():
            break
        rel_str = dest.relative_to(target).as_posix()
        desired_rel_paths.add(rel_str)
        dest.parent.mkdir(parents=True, exist_ok=True)

        try:
            if dest.exists():
                dst_st = dest.stat()
                same_inode = dst_st.st_dev == st.st_dev and dst_st.st_ino == st.st_ino
                same_copy = mode == "copy" and dst_st.st_size == st.st_size and abs(dst_st.st_mtime - st.st_mtime) < 1.0
                if same_inode or same_copy:
                    skipped_count += 1
                else:
                    dest.unlink()
                    if mode == "hardlink":
                        os.link(src, dest)
                    else:
                        shutil.copy2(src, dest)
                    exported_count += 1
            else:
                if mode == "hardlink":
                    os.link(src, dest)
                else:
                    shutil.copy2(src, dest)
                exported_count += 1

            dst_final = dest.stat()
            new_same_root.append({
                "source_root": str(root),
                "album_name": folder_name,
                "source_path": str(src),
                "target_rel_path": rel_str,
                "st_dev": dst_final.st_dev,
                "st_ino": dst_final.st_ino,
            })
        except OSError as exc:
            errors.append({"path": str(src), "error": str(exc)})
            if exc.errno == errno.ENOSPC:
                aborted_enospc = True
                break

        if progress_cb is not None and (idx % 50 == 0 or idx == total):
            progress_cb(stage=f"Exporting {len(seen_folders)} albums ({mode})", current=idx, total=total)

    # Prune stale managed links belonging strictly to this source_root (skip pruning if cancelled or ENOSPC).
    pruned_count = 0
    was_cancelled = bool(cancel_event is not None and cancel_event.is_set())
    if not was_cancelled and not aborted_enospc:
        for entry in prev_same_root:
            rel_str = entry.get("target_rel_path", "")
            if rel_str in desired_rel_paths:
                continue
            stale_path = (target / rel_str).resolve()
            if not is_path_within(stale_path, [target]):
                continue
            try:
                if stale_path.is_file():
                    stale_path.unlink()
                    pruned_count += 1
                    _prune_empty_dirs(stale_path.parent, target)
            except OSError as exc:
                errors.append({"path": str(stale_path), "error": str(exc)})
        _save_export_manifest(target, other_root_entries + new_same_root)
    else:
        # Preserve previous manifest entries for unvisited files plus newly written ones.
        merged = {e["target_rel_path"]: e for e in prev_same_root}
        for e in new_same_root:
            merged[e["target_rel_path"]] = e
        _save_export_manifest(target, other_root_entries + list(merged.values()))

    return {
        "root_dir": str(root),
        "target_dir": str(target),
        "mode": mode,
        "album_count": len(seen_folders),
        "exported_count": exported_count,
        "skipped_count": skipped_count,
        "pruned_count": pruned_count,
        "error_count": len(errors),
        "cancelled": was_cancelled,
        "errors": errors,
    }

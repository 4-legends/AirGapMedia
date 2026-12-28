"""Reversible _quarantine management with atomic JSON manifest updates."""

from __future__ import annotations

import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import QUARANTINE_DIR_NAME
from app.media import is_path_within, unique_path

MANIFEST_NAME = "manifest.json"


def _quarantine_dir(root_dir: Path) -> Path:
    return root_dir.resolve() / QUARANTINE_DIR_NAME


def _manifest_path(root_dir: Path) -> Path:
    return _quarantine_dir(root_dir) / MANIFEST_NAME


def _load_manifest(root_dir: Path) -> list[dict[str, Any]]:
    mpath = _manifest_path(root_dir)
    if not mpath.exists():
        return []
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(f"Corrupt or unreadable quarantine manifest ({mpath}): {exc}") from exc
    if not isinstance(data, list):
        raise RuntimeError(f"Invalid quarantine manifest format ({mpath}): expected JSON list")
    return data


def _save_manifest(root_dir: Path, entries: list[dict[str, Any]]) -> None:
    qdir = _quarantine_dir(root_dir)
    qdir.mkdir(parents=True, exist_ok=True)
    mpath = qdir / MANIFEST_NAME
    tmp_path = qdir / f"{MANIFEST_NAME}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    os.replace(tmp_path, mpath)


def _resolve_meta(
    meta: list[str] | dict[str, str] | None,
    idx: int,
    raw_path: str,
    resolved_path: Path,
    default: str,
) -> str:
    if meta is None:
        return default
    if isinstance(meta, dict):
        return meta.get(raw_path) or meta.get(str(resolved_path)) or default
    if idx < len(meta):
        return meta[idx]
    return default


def _prune_empty_dirs(start_dir: Path, stop_at: Path) -> None:
    current = start_dir
    stop_resolved = stop_at.resolve()
    while current.exists() and current.resolve() != stop_resolved:
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def move_to_quarantine(
    root_dir: Path | str,
    file_paths: list[Path | str],
    reasons: list[str] | dict[str, str] | None = None,
    categories: list[str] | dict[str, str] | None = None,
) -> dict[str, Any]:
    """Safely move selected files inside root_dir into <root_dir>/_quarantine/<batch_id>/."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"Root directory does not exist: {root}")

    qdir = _quarantine_dir(root)
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    batch_dir = qdir / batch_id
    entries = _load_manifest(root)

    moved: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    total_bytes = 0

    for idx, fp_in in enumerate(file_paths):
        raw_str = str(fp_in)
        raw_path = Path(fp_in)
        if raw_path.is_symlink():
            errors.append({"path": raw_str, "error": "Refusing to quarantine symlink"})
            continue
        try:
            fp = raw_path.resolve()
        except OSError as exc:
            errors.append({"path": raw_str, "error": str(exc)})
            continue

        if not is_path_within(fp, [root]) or is_path_within(fp, [qdir]):
            errors.append({"path": raw_str, "error": "Path outside root_dir or already in _quarantine"})
            continue
        if not fp.is_file():
            errors.append({"path": raw_str, "error": "File does not exist or is not a regular file"})
            continue

        rel = fp.relative_to(root)
        dest = unique_path(batch_dir / rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        size_bytes = fp.stat().st_size

        try:
            shutil.move(str(fp), str(dest))
        except OSError as exc:
            errors.append({"path": raw_str, "error": str(exc)})
            continue

        entry = {
            "id": uuid.uuid4().hex[:12],
            "original_path": str(fp),
            "quarantine_path": str(dest),
            "rel_path": rel.as_posix(),
            "size_bytes": size_bytes,
            "reason": _resolve_meta(reasons, idx, raw_str, fp, "User selected"),
            "category": _resolve_meta(categories, idx, raw_str, fp, "manual"),
            "moved_at": datetime.now(timezone.utc).isoformat(),
            "batch_id": batch_id,
        }
        entries.append(entry)
        moved.append(entry)
        total_bytes += size_bytes

    if moved or not _manifest_path(root).exists():
        _save_manifest(root, entries)

    return {
        "batch_id": batch_id,
        "quarantine_dir": str(qdir),
        "moved": moved,
        "moved_count": len(moved),
        "total_bytes": total_bytes,
        "errors": errors,
    }


def list_quarantine(
    root_dir: Path | str,
    category: str | None = None,
    page: int | None = None,
    page_size: int = 100,
) -> dict[str, Any]:
    """List quarantined items for root_dir from _quarantine/manifest.json with optional pagination."""
    from collections import Counter

    root = Path(root_dir).resolve()
    qdir = _quarantine_dir(root)
    entries = _load_manifest(root)

    counts_by_category = dict(Counter(item.get("category", "manual") for item in entries))
    if category and category != "all":
        filtered = [item for item in entries if item.get("category") == category]
    else:
        filtered = entries

    total_bytes = sum(int(item.get("size_bytes", 0)) for item in filtered)
    if page is not None:
        safe_size = max(1, min(page_size, 500))
        safe_page = max(1, page)
        start = (safe_page - 1) * safe_size
        slice_items = filtered[start : start + safe_size]
    else:
        safe_page = 1
        safe_size = len(filtered) or 100
        slice_items = filtered

    active: list[dict[str, Any]] = []
    for item in slice_items:
        qpath = Path(item.get("quarantine_path", ""))
        item_copy = dict(item)
        item_copy["exists"] = qpath.is_file()
        active.append(item_copy)

    return {
        "root_dir": str(root),
        "quarantine_dir": str(qdir),
        "items": active,
        "count": len(filtered),
        "total_count": len(entries),
        "counts_by_category": counts_by_category,
        "page": safe_page,
        "page_size": safe_size,
        "total_bytes": total_bytes,
    }


def restore_from_quarantine(
    root_dir: Path | str,
    entry_ids: list[str] | None = None,
    category: str | None = None,
    restore_all: bool = False,
) -> dict[str, Any]:
    """Restore matching quarantine entries back to original_path without overwriting newer files."""
    root = Path(root_dir).resolve()
    qdir = _quarantine_dir(root)
    entries = _load_manifest(root)
    wanted = set(entry_ids) if entry_ids is not None else None

    kept_entries: list[dict[str, Any]] = []
    restored: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for item in entries:
        should_restore = False
        if wanted is not None:
            should_restore = item.get("id") in wanted
        elif category and category != "all":
            should_restore = item.get("category") == category
        elif restore_all:
            should_restore = True

        if not should_restore:
            kept_entries.append(item)
            continue

        qpath = Path(item["quarantine_path"]).resolve()
        orig = Path(item["original_path"])
        if not is_path_within(qpath, [qdir]) or not is_path_within(orig, [root]):
            errors.append({"id": item["id"], "error": "Invalid quarantine or original path"})
            kept_entries.append(item)
            continue
        if not qpath.is_file():
            errors.append({"id": item["id"], "error": "Quarantined file missing on disk"})
            continue

        dest = orig
        if dest.exists():
            dest = unique_path(orig.with_name(f"{orig.stem}_restored{orig.suffix}"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.move(str(qpath), str(dest))
        except OSError as exc:
            errors.append({"id": item["id"], "error": str(exc)})
            kept_entries.append(item)
            continue

        _prune_empty_dirs(qpath.parent, qdir)
        restored.append({"id": item["id"], "restored_path": str(dest), "original_path": str(orig)})

    _save_manifest(root, kept_entries)
    return {
        "restored": restored,
        "restored_count": len(restored),
        "errors": errors,
    }


def purge_quarantine(
    root_dir: Path | str,
    entry_ids: list[str] | None = None,
    category: str | None = None,
    purge_all: bool = False,
) -> dict[str, Any]:
    """Permanently delete specified, category-matched, or explicitly all quarantined files."""
    root = Path(root_dir).resolve()
    qdir = _quarantine_dir(root)
    entries = _load_manifest(root)
    wanted = set(entry_ids) if entry_ids is not None else None

    kept_entries: list[dict[str, Any]] = []
    purged_count = 0
    purged_bytes = 0
    errors: list[dict[str, str]] = []

    for item in entries:
        should_purge = False
        if wanted is not None:
            should_purge = item.get("id") in wanted
        elif category and category != "all":
            should_purge = item.get("category") == category
        elif purge_all:
            should_purge = True

        if not should_purge:
            kept_entries.append(item)
            continue

        qpath = Path(item["quarantine_path"]).resolve()
        if not is_path_within(qpath, [qdir]):
            errors.append({"id": item.get("id", ""), "error": "Quarantine path outside _quarantine"})
            kept_entries.append(item)
            continue

        try:
            if qpath.is_file():
                size = qpath.stat().st_size
                qpath.unlink()
                purged_bytes += size
                _prune_empty_dirs(qpath.parent, qdir)
            purged_count += 1
        except OSError as exc:
            errors.append({"id": item.get("id", ""), "error": str(exc)})
            kept_entries.append(item)

    _save_manifest(root, kept_entries)
    return {
        "purged_count": purged_count,
        "purged_bytes": purged_bytes,
        "errors": errors,
    }

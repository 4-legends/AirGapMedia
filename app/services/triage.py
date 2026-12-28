"""Option 1: Phone backup triage service (junk rules, exact SHA-256 dedup, SigLIP2 vision)."""

from __future__ import annotations

import os
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from app.config import (
    INSTALLER_EXTENSIONS,
    JUNK_DIR_NAMES,
    JUNK_EXTENSIONS,
    JUNK_FILE_NAMES,
)
from app.media import hash_file, is_image_file, iter_files, probe_image
from app.models.manager import ModelManager, get_model_manager, get_vision_batch_size, resolve_resource_budget
from app.services.jobs import JobCancelledError

_COPY_NAME_RE = re.compile(r"(?:\(\d+\)|copy|duplicate|_\d+)$", re.IGNORECASE)

_ACTION_ORDER = {"discard": 0, "review": 1, "keep": 2}


def _safe_hash(path: Path, partial: bool = False) -> str | None:
    try:
        return hash_file(path, partial=partial)
    except OSError:
        return None


def _keeper_sort_key(path: Path, root: Path) -> tuple[int, int, int, float, str]:
    rel = path.relative_to(root).as_posix()
    has_copy_marker = 1 if _COPY_NAME_RE.search(path.stem) else 0
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    return (
        has_copy_marker,
        len(path.relative_to(root).parts),
        len(rel),
        mtime,
        rel,
    )


def _classify_deterministic(path: Path, root: Path, size_bytes: int) -> tuple[str, str, str] | None:
    """Return (category, action, reason) for deterministic junk/installer/corrupt files, else None."""
    rel_parts = [p.lower() for p in path.relative_to(root).parts[:-1]]
    name_low = path.name.lower()
    suffix_low = path.suffix.lower()

    if size_bytes == 0:
        return ("empty_zero_byte", "discard", "Empty 0-byte file")

    if any(part in JUNK_DIR_NAMES or part.startswith(".trashed-") for part in rel_parts):
        return ("system_junk", "discard", "Located inside phone thumbnail/trash directory")

    if name_low in JUNK_FILE_NAMES or name_low.startswith(".trashed-") or name_low.startswith("._"):
        return ("system_junk", "discard", "OS or phone cache/metadata junk file")

    if suffix_low in JUNK_EXTENSIONS:
        return ("temp_cache", "discard", f"Temporary or partial cache file ({suffix_low})")

    if suffix_low in INSTALLER_EXTENSIONS:
        return ("app_installer", "review", f"Mobile app installer package ({suffix_low})")

    return None


def scan_backup(
    root_dir: Path | str,
    run_ai_vision: bool = True,
    progress_cb: Callable[..., None] | None = None,
    manager: ModelManager | None = None,
) -> dict[str, Any]:
    """Scan a phone backup folder and categorize files into keep / review / discard."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"Directory does not exist: {root}")

    cancel_event = getattr(progress_cb, "cancel_event", None)

    def _report(stage: str, current: int = 0, total: int = 0) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Stopped by user")
        if progress_cb is not None:
            progress_cb(stage=stage, current=current, total=total)

    _report("Walking backup directory", 0, 0)
    all_files = iter_files(root, skip_junk_dirs=False)
    total_files = len(all_files)

    items: list[dict[str, Any]] = []
    candidates_for_dedup: list[Path] = []
    sizes_by_path: dict[Path, int] = {}
    dims_by_path: dict[Path, tuple[int, int]] = {}
    total_bytes = 0

    for fpath in all_files:
        try:
            size_bytes = fpath.stat().st_size
        except OSError:
            continue
        sizes_by_path[fpath] = size_bytes
        total_bytes += size_bytes

        det = _classify_deterministic(fpath, root, size_bytes)
        if det is not None:
            cat, action, reason = det
            items.append(_make_item(fpath, root, size_bytes, cat, action, reason, 1.0))
            continue
        candidates_for_dedup.append(fpath)

    # Probe image integrity on active CPU budget (PIL releases the GIL while decoding).
    cpu_workers = resolve_resource_budget(manager)["cpu_workers"]
    image_candidates = [p for p in candidates_for_dedup if is_image_file(p)]
    corrupt: set[Path] = set()
    with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
        for idx, (p, dims) in enumerate(zip(image_candidates, pool.map(probe_image, image_candidates)), start=1):
            if dims is None:
                corrupt.add(p)
                items.append(
                    _make_item(p, root, sizes_by_path[p], "corrupt_media", "discard", "Corrupt or unreadable image file", 1.0)
                )
            else:
                dims_by_path[p] = dims
            if idx % 200 == 0 or idx == len(image_candidates):
                _report("Checking image integrity", idx, len(image_candidates))
    candidates_for_dedup = [p for p in candidates_for_dedup if p not in corrupt]

    # Pass 2: Size + partial/full SHA-256 exact duplicate detection across all remaining files.
    _report("Detecting exact duplicate files", 0, len(candidates_for_dedup))
    by_size: dict[int, list[Path]] = defaultdict(list)
    for fpath in candidates_for_dedup:
        by_size[sizes_by_path[fpath]].append(fpath)

    keepers: list[Path] = [g[0] for g in by_size.values() if len(g) == 1]
    multi = [p for g in by_size.values() if len(g) > 1 for p in g]

    with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
        partial_hashes = dict(zip(multi, pool.map(lambda p: _safe_hash(p, partial=True), multi)))
        by_partial: dict[tuple[int, str], list[Path]] = defaultdict(list)
        for p in multi:
            ph = partial_hashes[p]
            if ph is None:
                continue
            by_partial[(sizes_by_path[p], ph)].append(p)

        need_full = [p for g in by_partial.values() if len(g) > 1 for p in g]
        keepers.extend(g[0] for g in by_partial.values() if len(g) == 1)
        full_hashes = dict(zip(need_full, pool.map(lambda p: _safe_hash(p, partial=False), need_full)))

    by_full: dict[tuple[int, str], list[Path]] = defaultdict(list)
    for p in need_full:
        fh = full_hashes[p]
        if fh is None:
            continue
        by_full[(sizes_by_path[p], fh)].append(p)

    for dup_group in by_full.values():
        ordered = sorted(dup_group, key=lambda p: _keeper_sort_key(p, root))
        keeper = ordered[0]
        keepers.append(keeper)
        keeper_rel = keeper.relative_to(root).as_posix()
        for redundant in ordered[1:]:
            items.append(
                _make_item(
                    redundant,
                    root,
                    sizes_by_path[redundant],
                    "exact_duplicate",
                    "discard",
                    f"Exact duplicate of {keeper_rel}",
                    1.0,
                    dims=dims_by_path.get(redundant),
                )
            )

    # Pass 3: Dedicated SigLIP2 + OpenCV diagnostics on valid non-duplicate images.
    valid_images = [p for p in keepers if p in dims_by_path]
    other_files = [p for p in keepers if p not in dims_by_path]

    for p in other_files:
        items.append(_make_item(p, root, sizes_by_path[p], "other_media", "keep", "Non-junk media or document file", 1.0))

    if valid_images and run_ai_vision:
        mgr = manager or get_model_manager()
        mgr.unload_all(except_key="triage")
        classifier = mgr.get_triage_classifier()
        _report("Running SigLIP2 AI vision triage", 0, len(valid_images))
        vision_results = classifier.classify_paths(
            valid_images,
            batch_size=get_vision_batch_size(mgr),
            progress_cb=lambda done, tot: _report("Running SigLIP2 AI vision triage", done, tot),
        )
        for p in valid_images:
            res = vision_results.get(p)
            if res is None:
                items.append(
                    _make_item(p, root, sizes_by_path[p], "corrupt_media", "discard", "Unreadable image during decode", 1.0)
                )
                continue
            cat, action, reason = _decide_vision_triage(res)
            items.append(
                _make_item(
                    p,
                    root,
                    sizes_by_path[p],
                    cat,
                    action,
                    reason,
                    float(res["confidence"]),
                    dims=dims_by_path.get(p),
                    diagnostics=res["diagnostics"],
                )
            )
    else:
        for p in valid_images:
            items.append(
                _make_item(
                    p,
                    root,
                    sizes_by_path[p],
                    "personal_photo",
                    "keep",
                    "Valid image (AI vision triage skipped)",
                    1.0,
                    dims=dims_by_path.get(p),
                )
            )

    items.sort(key=lambda it: (_ACTION_ORDER.get(it["action"], 9), -it["size_bytes"], it["rel_path"]))

    counts_by_category = dict(Counter(it["category"] for it in items))
    counts_by_action = dict(Counter(it["action"] for it in items))
    reclaimable_bytes = sum(it["size_bytes"] for it in items if it["action"] == "discard")
    review_bytes = sum(it["size_bytes"] for it in items if it["action"] == "review")

    return {
        "root_dir": str(root),
        "total_files": total_files,
        "total_bytes": total_bytes,
        "reclaimable_bytes": reclaimable_bytes,
        "review_bytes": review_bytes,
        "counts_by_category": counts_by_category,
        "counts_by_action": counts_by_action,
        "items": items,
    }


def _decide_vision_triage(res: dict[str, Any]) -> tuple[str, str, str]:
    diag = res["diagnostics"]
    cat = res["category"]
    if diag["is_blank"]:
        return ("accidental_blank", "discard", f"Blank or uniform frame (luma std {diag['std_luma']})")
    if diag["is_dark"]:
        return ("accidental_blank", "discard", f"Dark pocket shot (mean luma {diag['mean_luma']})")
    if diag["is_severe_blur"]:
        return ("accidental_blank", "discard", f"Severely blurred shot (sharpness {diag['sharpness']})")
    if cat == "accidental_blank":
        return ("accidental_blank", "discard", "SigLIP2 flagged accidental or unusable photo")
    if cat == "screenshot":
        return ("screenshot", "review", "Phone screenshot detected by SigLIP2")
    if cat == "meme_graphic":
        return ("meme_graphic", "review", "Meme or forwarded graphic detected by SigLIP2")
    if cat == "document_receipt":
        return ("document_receipt", "keep", "Protected document or receipt detected by SigLIP2")
    return ("personal_photo", "keep", "Personal photograph detected by SigLIP2")


def _make_item(
    path: Path,
    root: Path,
    size_bytes: int,
    category: str,
    action: str,
    reason: str,
    confidence: float,
    dims: tuple[int, int] | None = None,
    diagnostics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "path": str(path),
        "rel_path": path.relative_to(root).as_posix(),
        "name": path.name,
        "size_bytes": size_bytes,
        "is_image": is_image_file(path),
        "width": dims[0] if dims else None,
        "height": dims[1] if dims else None,
        "category": category,
        "action": action,
        "reason": reason,
        "confidence": round(confidence, 3),
        "diagnostics": diagnostics,
    }

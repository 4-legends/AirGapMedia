"""Option 2: Duplicate & near-duplicate photo clustering and AI quality/aesthetic best-photo picker."""

from __future__ import annotations

import os
import threading
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from app.media import hash_file, is_image_file, iter_files, probe_image
from app.models.dedup_model import cluster_embeddings
from app.models.manager import ModelManager, get_model_manager, get_vision_batch_size, resolve_resource_budget
from app.models.quality_model import rank_duplicate_group
from app.services.jobs import JobCancelledError

_CACHE_LOCK = threading.Lock()
_EMBEDDING_CACHE: dict[str, dict[str, Any]] = {}


def _safe_hash(path: Path, partial: bool = False) -> str | None:
    try:
        return hash_file(path, partial=partial)
    except OSError:
        return None


def _size_grouped_hashes(
    paths: list[Path],
    sizes: list[int],
    cancel_event: threading.Event | None = None,
    cpu_workers: int | None = None,
) -> list[str | None]:
    """Hash only files sharing a byte size (unique-sized files cannot be exact duplicates)."""
    hashes: list[str | None] = [None] * len(paths)
    by_size: dict[int, list[int]] = defaultdict(list)
    for idx, sz in enumerate(sizes):
        by_size[sz].append(idx)

    multi_indices = [i for grp in by_size.values() if len(grp) > 1 for i in grp]
    if not multi_indices:
        return hashes
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelledError("Stopped by user")

    workers = cpu_workers or resolve_resource_budget()["cpu_workers"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        partials = list(pool.map(lambda i: _safe_hash(paths[i], partial=True), multi_indices))
        by_partial: dict[tuple[int, str], list[int]] = defaultdict(list)
        for idx, ph in zip(multi_indices, partials):
            if ph is not None:
                by_partial[(sizes[idx], ph)].append(idx)

        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Stopped by user")

        need_full = [i for grp in by_partial.values() if len(grp) > 1 for i in grp]
        if need_full:
            fulls = list(pool.map(lambda i: _safe_hash(paths[i], partial=False), need_full))
            for idx, fh in zip(need_full, fulls):
                hashes[idx] = fh
    return hashes


def _merge_exact_and_visual_clusters(
    embeddings: np.ndarray,
    hashes: list[str | None],
    threshold: float,
) -> list[list[tuple[int, float]]]:
    """Ensure identical-byte photos always cluster together alongside DINOv2 visual clusters."""
    visual_clusters = cluster_embeddings(embeddings, threshold=threshold)
    clustered = {idx for group in visual_clusters for idx, _ in group}

    by_hash: dict[str, list[int]] = defaultdict(list)
    for idx, digest in enumerate(hashes):
        if digest is not None and idx not in clustered:
            by_hash[digest].append(idx)

    exact_clusters: list[list[tuple[int, float]]] = []
    for indices in by_hash.values():
        if len(indices) >= 2:
            exact_clusters.append([(i, 1.0) for i in indices])

    return exact_clusters + visual_clusters


def _score_and_rank_clusters(
    cache_entry: dict[str, Any],
    threshold: float,
    manager: ModelManager,
    progress_cb: Callable[..., None] | None = None,
) -> dict[str, Any]:
    paths: list[Path] = cache_entry["paths"]
    dims: list[tuple[int, int]] = cache_entry["dims"]
    sizes: list[int] = cache_entry["sizes"]
    hashes: list[str] = cache_entry["hashes"]
    embeddings: np.ndarray = cache_entry["embeddings"]
    cached_scores: dict[Path, dict[str, Any]] = cache_entry["scores"]

    raw_clusters = _merge_exact_and_visual_clusters(embeddings, hashes, threshold=threshold)
    needed_indices = sorted({idx for group in raw_clusters for idx, _ in group if paths[idx] not in cached_scores})

    if needed_indices:
        cancel_event = getattr(progress_cb, "cancel_event", None)
        manager.unload_all(except_key="quality")
        scorer = manager.get_quality_scorer()
        needed_paths = [paths[idx] for idx in needed_indices]

        def _q_progress(done: int, tot: int) -> None:
            if cancel_event is not None and cancel_event.is_set():
                raise JobCancelledError("Stopped by user")
            if progress_cb is not None:
                progress_cb(stage="Scoring duplicate photos (MUSIQ + AVA)", current=done, total=tot)

        scored = scorer.score_paths(
            needed_paths,
            progress_cb=_q_progress if (progress_cb is not None or cancel_event is not None) else None,
        )
        for idx in needed_indices:
            p = paths[idx]
            if p in scored:
                cached_scores[p] = scored[p]
            else:
                w, h = dims[idx]
                cached_scores[p] = {
                    "musiq_tech": 0.0,
                    "musiq_ava": 1.0,
                    "sharpness": 0.0,
                    "mean_luma": 0.0,
                    "std_luma": 0.0,
                    "exposure_score": 0.0,
                    "width": w,
                    "height": h,
                }

    root = Path(cache_entry["root_dir"])
    clusters: list[dict[str, Any]] = []
    duplicate_image_count = 0
    reclaimable_bytes = 0

    for group_idx, member_pairs in enumerate(raw_clusters, start=1):
        anchor_hash = hashes[member_pairs[0][0]]
        group_items: list[dict[str, Any]] = []
        for idx, sim in member_pairs:
            p = paths[idx]
            w, h = dims[idx]
            q = cached_scores[p]
            group_items.append({
                "path": str(p),
                "rel_path": p.relative_to(root).as_posix(),
                "name": p.name,
                "size_bytes": sizes[idx],
                "width": w,
                "height": h,
                "similarity": round(sim, 4),
                "is_exact_match": anchor_hash is not None and hashes[idx] == anchor_hash and idx != member_pairs[0][0],
                "musiq_tech": q["musiq_tech"],
                "musiq_ava": q["musiq_ava"],
                "sharpness": q["sharpness"],
                "exposure_score": q["exposure_score"],
            })

        ranked = rank_duplicate_group(group_items)
        duplicate_image_count += len(ranked)
        reclaimable_bytes += sum(it["size_bytes"] for it in ranked if not it["recommended_keep"])
        avg_sim = sum(it["similarity"] for it in ranked) / len(ranked)
        is_exact_group = anchor_hash is not None and all(hashes[idx] == anchor_hash for idx, _ in member_pairs)
        clusters.append({
            "cluster_id": f"group_{group_idx}",
            "count": len(ranked),
            "avg_similarity": round(avg_sim, 4),
            "is_exact_group": is_exact_group,
            "reclaimable_bytes": sum(it["size_bytes"] for it in ranked if not it["recommended_keep"]),
            "items": ranked,
        })

    # Safest first: byte-identical groups, then near-duplicates by descending similarity.
    clusters.sort(key=lambda c: (not c["is_exact_group"], -c["avg_similarity"], -c["reclaimable_bytes"], c["cluster_id"]))
    exact_group_count = sum(1 for c in clusters if c["is_exact_group"])

    return {
        "root_dir": cache_entry["root_dir"],
        "total_images": len(paths),
        "cluster_count": len(clusters),
        "exact_group_count": exact_group_count,
        "near_group_count": len(clusters) - exact_group_count,
        "duplicate_image_count": duplicate_image_count,
        "reclaimable_bytes": reclaimable_bytes,
        "threshold": threshold,
        "clusters": clusters,
    }


def scan_duplicates(
    root_dir: Path | str,
    threshold: float = 0.88,
    progress_cb: Callable[..., None] | None = None,
    manager: ModelManager | None = None,
) -> dict[str, Any]:
    """Embed images with DINOv2, cluster duplicates, and rank each group with MUSIQ + MUSIQ-AVA."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        raise ValueError(f"Directory does not exist: {root}")

    mgr = manager or get_model_manager()
    cancel_event = getattr(progress_cb, "cancel_event", None)

    def _report(stage: str, current: int = 0, total: int = 0) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Stopped by user")
        if progress_cb is not None:
            progress_cb(stage=stage, current=current, total=total)

    _report("Collecting images", 0, 0)

    all_images = [p for p in iter_files(root, skip_junk_dirs=True) if is_image_file(p)]
    cpu_workers = resolve_resource_budget(mgr)["cpu_workers"]
    readable_paths: list[Path] = []
    dims_map: dict[Path, tuple[int, int]] = {}
    with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
        for idx, (p, dims) in enumerate(zip(all_images, pool.map(probe_image, all_images)), start=1):
            if dims is not None:
                readable_paths.append(p)
                dims_map[p] = dims
            if idx % 200 == 0 or idx == len(all_images):
                _report("Checking image integrity", idx, len(all_images))

    if len(readable_paths) < 2:
        surviving: list[Path] = []
        surviving_sizes: list[int] = []
        for p in readable_paths:
            try:
                surviving_sizes.append(p.stat().st_size)
                surviving.append(p)
            except OSError:
                continue
        entry = {
            "root_dir": str(root),
            "paths": surviving,
            "dims": [dims_map[p] for p in surviving],
            "sizes": surviving_sizes,
            "hashes": _size_grouped_hashes(surviving, surviving_sizes, cancel_event=cancel_event),
            "embeddings": np.empty((len(surviving), 768), dtype=np.float32),
            "scores": {},
        }
        with _CACHE_LOCK:
            _EMBEDDING_CACHE[str(root)] = entry
        return _score_and_rank_clusters(entry, threshold=threshold, manager=mgr, progress_cb=progress_cb)

    mgr.unload_all(except_key="dedup")
    embedder = mgr.get_dedup_embedder()
    _report("Extracting DINOv2 embeddings (all GPUs)", 0, len(readable_paths))

    valid_paths, embeddings = embedder.embed_paths(
        readable_paths,
        batch_size=get_vision_batch_size(mgr),
        progress_cb=lambda done, tot: _report("Extracting DINOv2 embeddings (all GPUs)", done, tot),
    )

    _report("Checking exact byte duplicates", 0, len(valid_paths))
    keep_idx: list[int] = []
    sizes: list[int] = []
    for idx, p in enumerate(valid_paths):
        try:
            sizes.append(p.stat().st_size)
            keep_idx.append(idx)
        except OSError:
            continue
    if len(keep_idx) != len(valid_paths):
        valid_paths = [valid_paths[i] for i in keep_idx]
        embeddings = embeddings[keep_idx]

    entry = {
        "root_dir": str(root),
        "paths": valid_paths,
        "dims": [dims_map[p] for p in valid_paths],
        "sizes": sizes,
        "hashes": _size_grouped_hashes(valid_paths, sizes, cancel_event=cancel_event),
        "embeddings": embeddings,
        "scores": {},
    }
    with _CACHE_LOCK:
        _EMBEDDING_CACHE[str(root)] = entry

    return _score_and_rank_clusters(entry, threshold=threshold, manager=mgr, progress_cb=progress_cb)


def recluster_cached(
    root_dir: Path | str,
    threshold: float = 0.88,
    manager: ModelManager | None = None,
) -> dict[str, Any]:
    """Re-cluster already-embedded images at a new similarity threshold without re-running DINOv2."""
    root_key = str(Path(root_dir).resolve())
    with _CACHE_LOCK:
        entry = _EMBEDDING_CACHE.get(root_key)
    if entry is None:
        raise KeyError(f"No cached embeddings found for {root_key}. Run a duplicate scan first.")

    # Drop files that were quarantined or deleted since the initial scan.
    live_idx = [i for i, p in enumerate(entry["paths"]) if p.is_file()]
    if len(live_idx) != len(entry["paths"]):
        live_paths = [entry["paths"][i] for i in live_idx]
        live_set = set(live_paths)
        entry = {
            "root_dir": entry["root_dir"],
            "paths": live_paths,
            "dims": [entry["dims"][i] for i in live_idx],
            "sizes": [entry["sizes"][i] for i in live_idx],
            "hashes": [entry["hashes"][i] for i in live_idx],
            "embeddings": entry["embeddings"][live_idx],
            "scores": {p: s for p, s in entry["scores"].items() if p in live_set},
        }
        with _CACHE_LOCK:
            _EMBEDDING_CACHE[root_key] = entry

    mgr = manager or get_model_manager()
    return _score_and_rank_clusters(entry, threshold=threshold, manager=mgr)

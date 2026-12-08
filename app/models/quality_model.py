"""Dedicated multi-GPU image quality & aesthetic scorers (MUSIQ + MUSIQ-AVA) and group ranking."""

from __future__ import annotations

import math
import os
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyiqa
import torch
from PIL import Image

from app.config import LOCAL_ONLY, QUALITY_AVA_MODEL, QUALITY_TECH_MODEL
from app.media import load_image_rgb
from app.models.manager import are_pyiqa_weights_cached
from app.models.triage_model import compute_image_diagnostics


STREAMS_PER_GPU = 3


def _compute_exposure_score(mean_luma: float, std_luma: float) -> float:
    """Rate exposure balance and tonal contrast on a 0..100 scale."""
    if mean_luma < 70.0:
        luma_penalty = (70.0 - mean_luma) * 1.1
    elif mean_luma > 185.0:
        luma_penalty = (mean_luma - 185.0) * 1.1
    else:
        luma_penalty = 0.0
    contrast_score = min(100.0, (std_luma / 50.0) * 100.0)
    raw = max(0.0, 100.0 - luma_penalty) * 0.65 + contrast_score * 0.35
    return round(float(np.clip(raw, 0.0, 100.0)), 2)


def _describe_pick_reason(best: dict[str, Any], runner_up: dict[str, Any] | None) -> str:
    if runner_up is None:
        return "Highest overall quality score"
    reasons: list[str] = []
    if best["sharpness"] > runner_up["sharpness"] * 1.12:
        reasons.append("sharper focus")
    if best["musiq_tech"] > runner_up["musiq_tech"] + 2.0:
        reasons.append("cleaner technical quality")
    if best["musiq_ava"] > runner_up["musiq_ava"] + 0.25:
        reasons.append("stronger composition/aesthetics")
    best_px = best["width"] * best["height"]
    run_px = runner_up["width"] * runner_up["height"]
    if best_px > run_px * 1.15:
        reasons.append("higher resolution")
    if not reasons:
        return "Best combined quality, sharpness & exposure"
    return "Best pick: " + ", ".join(reasons)


def rank_duplicate_group(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank images within a duplicate group by transparent weighted quality criteria."""
    if not items:
        return []

    max_sharp = max(float(it.get("sharpness", 0.0)) for it in items)
    log_pixels = [math.log10(max(1, int(it.get("width", 1)) * int(it.get("height", 1)))) for it in items]
    min_log = min(log_pixels)
    max_log = max(log_pixels)

    ranked: list[dict[str, Any]] = []
    for it, log_px in zip(items, log_pixels):
        norm_tech = float(np.clip(float(it.get("musiq_tech", 0.0)) / 100.0, 0.0, 1.0))
        norm_ava = float(np.clip((float(it.get("musiq_ava", 1.0)) - 1.0) / 9.0, 0.0, 1.0))
        norm_sharp = float(it.get("sharpness", 0.0)) / max_sharp if max_sharp > 0.0 else 1.0
        norm_res = (log_px - min_log) / (max_log - min_log) if max_log > min_log else 1.0
        norm_exp = float(np.clip(float(it.get("exposure_score", 50.0)) / 100.0, 0.0, 1.0))

        composite = 100.0 * (
            0.35 * norm_tech
            + 0.25 * norm_ava
            + 0.20 * norm_sharp
            + 0.15 * norm_res
            + 0.05 * norm_exp
        )
        entry = dict(it)
        entry["composite_score"] = round(composite, 2)
        entry["recommended_keep"] = False
        entry["pick_reason"] = ""
        ranked.append(entry)

    ranked.sort(
        key=lambda x: (
            x["composite_score"],
            int(x.get("width", 0)) * int(x.get("height", 0)),
            float(x.get("sharpness", 0.0)),
            -len(str(x.get("name", x.get("path", "")))),
        ),
        reverse=True,
    )

    ranked[0]["recommended_keep"] = True
    runner_up = ranked[1] if len(ranked) > 1 else None
    ranked[0]["pick_reason"] = _describe_pick_reason(ranked[0], runner_up)
    return ranked


class ImageQualityScorer:
    """Evaluates technical quality (MUSIQ KonIQ-10k) and aesthetics (MUSIQ AVA) across all GPUs."""

    def __init__(
        self,
        device: torch.device | None = None,
        devices: list[torch.device] | None = None,
    ) -> None:
        if devices:
            self.devices = list(devices)
        elif device is not None:
            self.devices = [device]
        elif torch.cuda.is_available():
            self.devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        else:
            self.devices = [torch.device("cpu")]

        self.device = self.devices[0]
        if LOCAL_ONLY and not are_pyiqa_weights_cached():
            raise FileNotFoundError(
                "pyiqa MUSIQ weights are missing in local cache while AIRGAP_MODE=1. "
                "Run `uv run python scripts/download_models.py` first."
            )

        self._replicas: list[tuple[torch.device, Any, Any]] = []
        for dev in self.devices:
            tech = pyiqa.create_metric(QUALITY_TECH_MODEL, device=dev)
            ava = pyiqa.create_metric(QUALITY_AVA_MODEL, device=dev)
            self._replicas.append((dev, tech, ava))

        self.tech_metric = self._replicas[0][1]
        self.ava_metric = self._replicas[0][2]

    @staticmethod
    def _prepare(img_rgb: Image.Image) -> tuple[np.ndarray, dict[str, Any]]:
        """CPU-side work: diagnostics + resize to <=1024px uint8 array (runs in the prefetch pool)."""
        diag = compute_image_diagnostics(img_rgb)
        work = img_rgb
        if max(work.size) > 1024:
            work = work.copy()
            work.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
        return np.ascontiguousarray(np.asarray(work, dtype=np.uint8)), diag

    def _prepare_path(self, path: Path) -> tuple[np.ndarray, dict[str, Any], int, int] | None:
        try:
            img = load_image_rgb(path, draft_size=1024)
            arr, diag = self._prepare(img)
            return arr, diag, img.width, img.height
        except Exception:
            return None

    def _gpu_score(self, replica_idx: int, arr: np.ndarray, diag: dict[str, Any]) -> dict[str, float]:
        dev, tech_metric, ava_metric = self._replicas[replica_idx]
        tensor = torch.from_numpy(arr).to(dev, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        with torch.inference_mode():
            tech_score = float(tech_metric(tensor).squeeze().item())
            ava_score = float(ava_metric(tensor).squeeze().item())
        return {
            "musiq_tech": round(tech_score, 2),
            "musiq_ava": round(ava_score, 2),
            "sharpness": diag["sharpness"],
            "mean_luma": diag["mean_luma"],
            "std_luma": diag["std_luma"],
            "exposure_score": _compute_exposure_score(diag["mean_luma"], diag["std_luma"]),
        }

    def score_image(self, img_rgb: Image.Image) -> dict[str, float]:
        """Score an EXIF-transposed RGB PIL image without ever passing raw paths to pyiqa."""
        arr, diag = self._prepare(img_rgb)
        return self._gpu_score(0, arr, diag)

    def score_path(self, path: Path, replica_idx: int = 0) -> dict[str, Any]:
        """Load an image path (supporting HEIC/EXIF) and compute all quality scores."""
        prepared = self._prepare_path(path)
        if prepared is None:
            raise ValueError(f"Cannot decode image: {path}")
        arr, diag, w, h = prepared
        scores = self._gpu_score(replica_idx, arr, diag)
        scores["width"] = w
        scores["height"] = h
        return scores

    def score_paths(
        self,
        paths: list[Path],
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> dict[Path, dict[str, Any]]:
        """Score many images: all CPU cores decode/resize ahead while every GPU runs MUSIQ."""
        total = len(paths)
        if total == 0:
            return {}

        num_gpus = min(len(self._replicas), total)
        cpu_threads = max(2, os.cpu_count() or 4)
        out: dict[Path, dict[str, Any]] = {}
        lock = threading.Lock()
        done = 0

        def _gpu_worker(replica_idx: int, shard: list[Path], cpu_pool: ThreadPoolExecutor) -> None:
            nonlocal done
            # Bounded sliding window keeps RAM flat (~3 MB per prefetched 1024px image).
            window = max(4, cpu_threads)
            pending: deque = deque()
            it = iter(shard)
            for p in it:
                pending.append((p, cpu_pool.submit(self._prepare_path, p)))
                if len(pending) >= window:
                    break
            while pending:
                p, fut = pending.popleft()
                nxt = next(it, None)
                if nxt is not None:
                    pending.append((nxt, cpu_pool.submit(self._prepare_path, nxt)))
                prepared = fut.result()
                sc = None
                if prepared is not None:
                    arr, diag, w, h = prepared
                    try:
                        sc = self._gpu_score(replica_idx, arr, diag)
                        sc["width"] = w
                        sc["height"] = h
                    except Exception:
                        sc = None
                with lock:
                    if sc is not None:
                        out[p] = sc
                    done += 1
                    cur = done
                if progress_cb is not None and (cur % 4 == 0 or cur == total):
                    progress_cb(cur, total)

        # Two streams per GPU hide MUSIQ's per-image Python/launch overhead.
        n_streams = min(total, num_gpus * STREAMS_PER_GPU)
        shards = [paths[i::n_streams] for i in range(n_streams)]
        with ThreadPoolExecutor(max_workers=cpu_threads) as cpu_pool, ThreadPoolExecutor(max_workers=n_streams) as gpu_pool:
            futs = [gpu_pool.submit(_gpu_worker, i % num_gpus, shard, cpu_pool) for i, shard in enumerate(shards)]
            for f in futs:
                f.result()

        return out

"""Dedicated image quality & aesthetic scorers (MUSIQ + MUSIQ-AVA) and group ranking."""

from __future__ import annotations

import math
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
    """Evaluates technical quality (MUSIQ KonIQ-10k) and aesthetics (MUSIQ AVA) via RGB tensors."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if LOCAL_ONLY and not are_pyiqa_weights_cached():
            raise FileNotFoundError(
                "pyiqa MUSIQ weights are missing in local cache while AIRGAP_MODE=1. "
                "Run `uv run python scripts/download_models.py` first."
            )
        self.tech_metric = pyiqa.create_metric(QUALITY_TECH_MODEL, device=self.device)
        self.ava_metric = pyiqa.create_metric(QUALITY_AVA_MODEL, device=self.device)

    def score_image(self, img_rgb: Image.Image) -> dict[str, float]:
        """Score an EXIF-transposed RGB PIL image without ever passing raw paths to pyiqa."""
        diag = compute_image_diagnostics(img_rgb)

        work = img_rgb
        if max(work.size) > 1024:
            work = work.copy()
            work.thumbnail((1024, 1024), Image.Resampling.LANCZOS)

        arr = np.asarray(work, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            tech_score = float(self.tech_metric(tensor).squeeze().item())
            ava_score = float(self.ava_metric(tensor).squeeze().item())

        return {
            "musiq_tech": round(tech_score, 2),
            "musiq_ava": round(ava_score, 2),
            "sharpness": diag["sharpness"],
            "mean_luma": diag["mean_luma"],
            "std_luma": diag["std_luma"],
            "exposure_score": _compute_exposure_score(diag["mean_luma"], diag["std_luma"]),
        }

    def score_path(self, path: Path) -> dict[str, Any]:
        """Load an image path (supporting HEIC/EXIF) and compute all quality scores."""
        img = load_image_rgb(path)
        scores = self.score_image(img)
        scores["width"] = img.width
        scores["height"] = img.height
        return scores

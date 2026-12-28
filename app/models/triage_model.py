"""Dedicated multi-GPU image triage classifier (SigLIP2) and OpenCV image diagnostics."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from app.config import LOCAL_ONLY, TRIAGE_MODEL_ID
from app.media import load_image_rgb

# Lowercase prompts designed for SigLIP2 zero-shot image classification.
TRIAGE_PROMPTS: list[tuple[str, str]] = [
    (
        "personal_photo",
        "a real candid photograph of people, family, nature, food, pets, travel, or everyday life",
    ),
    (
        "screenshot",
        "a phone screenshot showing a mobile app interface, chat messages, webpage, or settings screen",
    ),
    (
        "meme_graphic",
        "an internet meme, forwarded social media graphic, sticker, or picture with overlaid caption text",
    ),
    (
        "document_receipt",
        "a photo or scan of a paper document, receipt, invoice, id card, ticket, or printed text page",
    ),
    (
        "accidental_blank",
        "an accidental pocket shot, pitch black frame, solid blank screen, or severely blurry unusable photo",
    ),
]


def compute_image_diagnostics(img_rgb: Image.Image) -> dict[str, Any]:
    """Compute Laplacian sharpness and luminance statistics on an RGB PIL image."""
    arr = np.asarray(img_rgb, dtype=np.uint8)
    h, w = arr.shape[:2]
    max_side = max(h, w)
    if max_side > 512:
        scale = 512.0 / max_side
        arr = cv2.resize(
            arr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_luma = float(gray.mean())
    std_luma = float(gray.std())

    is_blank = std_luma < 8.0
    is_dark = mean_luma < 14.0 and std_luma < 18.0
    is_severe_blur = sharpness < 18.0 and not is_blank

    return {
        "sharpness": round(sharpness, 2),
        "mean_luma": round(mean_luma, 2),
        "std_luma": round(std_luma, 2),
        "is_blank": is_blank,
        "is_dark": is_dark,
        "is_severe_blur": is_severe_blur,
    }


def _decode_for_triage(path: Path) -> tuple[Path, Image.Image, dict[str, Any]] | None:
    try:
        # 512px draft decode is 5-10x faster on large phone JPEGs while preserving 384px SigLIP2 detail.
        img = load_image_rgb(path, draft_size=512)
        return (path, img, compute_image_diagnostics(img))
    except Exception:
        return None


class ImageTriageClassifier:
    """Zero-shot SigLIP2 classifier running across all available CUDA GPUs in parallel."""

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

        self.labels = [lbl for lbl, _ in TRIAGE_PROMPTS]
        self.prompts = [prompt for _, prompt in TRIAGE_PROMPTS]
        self._replicas: list[tuple[torch.device, Any, Any]] = []
        for dev in self.devices:
            dtype = torch.float16 if dev.type == "cuda" else torch.float32
            proc = AutoProcessor.from_pretrained(TRIAGE_MODEL_ID, local_files_only=LOCAL_ONLY)
            mdl = AutoModel.from_pretrained(
                TRIAGE_MODEL_ID,
                dtype=dtype,
                local_files_only=LOCAL_ONLY,
            ).to(dev)
            mdl.eval()
            self._replicas.append((dev, proc, mdl))

    def classify_paths(
        self,
        paths: list[Path],
        batch_size: int = 64,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> dict[Path, dict[str, Any]]:
        """Classify valid images across all GPUs with parallel CPU pre-decoding."""
        total = len(paths)
        if total == 0:
            return {}

        from app.models.manager import resolve_resource_budget

        num_workers = min(len(self._replicas), total)
        cpu_cap = resolve_resource_budget()["cpu_workers"]
        decode_threads = max(1, cpu_cap // num_workers)
        results: dict[Path, dict[str, Any]] = {}
        lock = threading.Lock()
        processed = 0

        def _run_shard(replica_idx: int, shard_paths: list[Path]) -> None:
            nonlocal processed
            dev, processor, model = self._replicas[replica_idx]
            with ThreadPoolExecutor(max_workers=decode_threads) as pool:
                batches = [shard_paths[i : i + batch_size] for i in range(0, len(shard_paths), batch_size)]
                nxt = [pool.submit(_decode_for_triage, x) for x in batches[0]] if batches else []
                for bi, batch_paths in enumerate(batches):
                    cur_futs = nxt
                    # Decode the next batch on CPU while this batch runs on the GPU.
                    nxt = [pool.submit(_decode_for_triage, x) for x in batches[bi + 1]] if bi + 1 < len(batches) else []
                    decoded = [d for d in (f.result() for f in cur_futs) if d is not None]

                    batch_out: dict[Path, dict[str, Any]] = {}
                    if decoded:
                        valid_paths = [d[0] for d in decoded]
                        images = [d[1] for d in decoded]
                        diags = [d[2] for d in decoded]
                        inputs = processor(
                            text=self.prompts,
                            images=images,
                            padding="max_length",
                            max_length=64,
                            truncation=True,
                            return_tensors="pt",
                        )
                        inputs = {k: v.to(dev, non_blocking=True) for k, v in inputs.items()}
                        with torch.inference_mode():
                            outputs = model(**inputs)
                            logits = outputs.logits_per_image.float()
                            sig_probs = torch.sigmoid(logits).cpu().numpy()
                            rel_probs = torch.softmax(logits, dim=-1).cpu().numpy()

                        for p, diag, s_row, r_row in zip(valid_paths, diags, sig_probs, rel_probs):
                            best_idx = int(np.argmax(r_row))
                            probs_map = {lbl: round(float(s_row[i]), 4) for i, lbl in enumerate(self.labels)}
                            batch_out[p] = {
                                "category": self.labels[best_idx],
                                "confidence": round(float(r_row[best_idx]), 4),
                                "sigmoid_probs": probs_map,
                                "diagnostics": diag,
                            }

                    with lock:
                        results.update(batch_out)
                        processed += len(batch_paths)
                        cur = processed
                    if progress_cb is not None:
                        progress_cb(cur, total)

        if num_workers == 1:
            _run_shard(0, paths)
        else:
            shards = [paths[i::num_workers] for i in range(num_workers)]
            with ThreadPoolExecutor(max_workers=num_workers) as gpu_pool:
                futs = [gpu_pool.submit(_run_shard, i, shard) for i, shard in enumerate(shards)]
                for f in futs:
                    f.result()

        return results

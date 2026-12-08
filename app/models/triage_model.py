"""Dedicated image triage classifier (SigLIP2) and OpenCV image diagnostics."""

from __future__ import annotations

from collections.abc import Callable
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
        arr = cv2.resize(arr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)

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


class ImageTriageClassifier:
    """Zero-shot SigLIP2 classifier categorizing phone photos into backup triage buckets."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(TRIAGE_MODEL_ID, local_files_only=LOCAL_ONLY)
        self.model = AutoModel.from_pretrained(
            TRIAGE_MODEL_ID,
            dtype=dtype,
            local_files_only=LOCAL_ONLY,
        ).to(self.device)
        self.model.eval()
        self.labels = [lbl for lbl, _ in TRIAGE_PROMPTS]
        self.prompts = [prompt for _, prompt in TRIAGE_PROMPTS]

    def classify_paths(
        self,
        paths: list[Path],
        batch_size: int = 16,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> dict[Path, dict[str, Any]]:
        """Classify valid images and return category, confidence, probabilities, and diagnostics."""
        results: dict[Path, dict[str, Any]] = {}
        total = len(paths)
        processed = 0

        for start in range(0, total, batch_size):
            batch_paths = paths[start : start + batch_size]
            images: list[Image.Image] = []
            valid_paths: list[Path] = []
            diagnostics_list: list[dict[str, Any]] = []

            for p in batch_paths:
                try:
                    img = load_image_rgb(p)
                except Exception:
                    continue
                images.append(img)
                valid_paths.append(p)
                diagnostics_list.append(compute_image_diagnostics(img))

            if images:
                inputs = self.processor(
                    text=self.prompts,
                    images=images,
                    padding="max_length",
                    max_length=64,
                    truncation=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.inference_mode():
                    outputs = self.model(**inputs)
                    logits = outputs.logits_per_image.float()
                    sig_probs = torch.sigmoid(logits).cpu().numpy()
                    rel_probs = torch.softmax(logits, dim=-1).cpu().numpy()

                for p, diag, s_row, r_row in zip(valid_paths, diagnostics_list, sig_probs, rel_probs):
                    best_idx = int(np.argmax(r_row))
                    probs_map = {lbl: round(float(s_row[i]), 4) for i, lbl in enumerate(self.labels)}
                    results[p] = {
                        "category": self.labels[best_idx],
                        "confidence": round(float(r_row[best_idx]), 4),
                        "sigmoid_probs": probs_map,
                        "diagnostics": diag,
                    }

            processed += len(batch_paths)
            if progress_cb is not None:
                progress_cb(processed, total)

        return results

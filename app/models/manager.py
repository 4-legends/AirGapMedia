"""Singleton model lifecycle manager, VRAM cleanup, and local cache status."""

from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import try_to_load_from_cache

from app.config import (
    DEDUP_MODEL_ID,
    LOCAL_ONLY,
    MODELS_DIR,
    TRIAGE_MODEL_ID,
    UPSCALER_FILENAME,
)

PYIQA_REQUIRED_FILES = {
    "musiq": "musiq_koniq_ckpt-e95806b9.pth",
    "musiq-ava": "musiq_ava_ckpt-e8d3f067.pth",
}


def pyiqa_cache_dir() -> Path:
    from pyiqa.utils.download_util import DEFAULT_CACHE_DIR

    return Path(DEFAULT_CACHE_DIR)


def is_hf_model_cached(repo_id: str) -> bool:
    """Return True if config.json for repo_id exists in the local HuggingFace cache."""
    cached = try_to_load_from_cache(repo_id=repo_id, filename="config.json")
    return isinstance(cached, str) and Path(cached).is_file()


def are_pyiqa_weights_cached() -> bool:
    """Return True if both MUSIQ and MUSIQ-AVA checkpoints exist in the local pyiqa cache."""
    cdir = pyiqa_cache_dir()
    return all((cdir / fname).is_file() for fname in PYIQA_REQUIRED_FILES.values())


def is_upscaler_cached() -> bool:
    """Return True if RealESRGAN_x4plus.safetensors exists under MODELS_DIR."""
    return (MODELS_DIR / "realesrgan" / UPSCALER_FILENAME).is_file()


class ModelManager:
    """Thread-safe lazy loader and memory manager for the 4 task-specific local models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._models: dict[str, Any] = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def unload_all(self, except_key: str | None = None) -> None:
        """Unload cached models (optionally keeping except_key) and release GPU memory."""
        with self._lock:
            keys = [k for k in self._models if k != except_key]
            for k in keys:
                self._models.pop(k, None)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def get_triage_classifier(self) -> Any:
        with self._lock:
            if "triage" not in self._models:
                from app.models.triage_model import ImageTriageClassifier

                self._models["triage"] = ImageTriageClassifier(device=self.device)
            return self._models["triage"]

    def get_dedup_embedder(self) -> Any:
        with self._lock:
            if "dedup" not in self._models:
                from app.models.dedup_model import DuplicateEmbedder

                self._models["dedup"] = DuplicateEmbedder(device=self.device)
            return self._models["dedup"]

    def get_quality_scorer(self) -> Any:
        with self._lock:
            if "quality" not in self._models:
                from app.models.quality_model import ImageQualityScorer

                self._models["quality"] = ImageQualityScorer(device=self.device)
            return self._models["quality"]

    def get_upscaler(self) -> Any:
        with self._lock:
            if "upscaler" not in self._models:
                from app.models.upscaler_model import Upscaler4K

                self._models["upscaler"] = Upscaler4K(device=self.device)
            return self._models["upscaler"]

    def get_system_status(self) -> dict[str, Any]:
        """Report local compute hardware, privacy mode, and local model cache readiness."""
        gpu_info: dict[str, Any] = {
            "available": torch.cuda.is_available(),
            "device": str(self.device),
            "name": None,
            "vram_free_mb": None,
            "vram_total_mb": None,
        }
        if torch.cuda.is_available():
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                gpu_info["name"] = torch.cuda.get_device_name(0)
                gpu_info["vram_free_mb"] = round(free_b / (1024 * 1024))
                gpu_info["vram_total_mb"] = round(total_b / (1024 * 1024))
            except Exception:
                gpu_info["name"] = torch.cuda.get_device_name(0)

        with self._lock:
            loaded_keys = list(self._models.keys())

        models_status = {
            "triage_siglip2": {
                "model_id": TRIAGE_MODEL_ID,
                "task": "Phone Backup Image Triage",
                "cached": is_hf_model_cached(TRIAGE_MODEL_ID),
                "loaded": "triage" in loaded_keys,
            },
            "dedup_dinov2": {
                "model_id": DEDUP_MODEL_ID,
                "task": "Duplicate & Near-Duplicate Detection",
                "cached": is_hf_model_cached(DEDUP_MODEL_ID),
                "loaded": "dedup" in loaded_keys,
            },
            "quality_musiq": {
                "model_id": "pyiqa: musiq + musiq-ava",
                "task": "Best-Photo Quality & Aesthetic Scoring",
                "cached": are_pyiqa_weights_cached(),
                "loaded": "quality" in loaded_keys,
            },
            "upscaler_realesrgan": {
                "model_id": UPSCALER_FILENAME,
                "task": "4K Image Super-Resolution",
                "cached": is_upscaler_cached(),
                "loaded": "upscaler" in loaded_keys,
            },
        }
        return {
            "airgap_mode": LOCAL_ONLY,
            "telemetry_disabled": True,
            "gpu": gpu_info,
            "models": models_status,
            "all_models_cached": all(m["cached"] for m in models_status.values()),
        }


_manager: ModelManager | None = None
_manager_lock = threading.Lock()


def get_model_manager() -> ModelManager:
    global _manager
    with _manager_lock:
        if _manager is None:
            _manager = ModelManager()
        return _manager

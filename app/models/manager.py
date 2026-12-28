"""Singleton multi-GPU model lifecycle manager, VRAM cleanup, and local cache status."""

from __future__ import annotations

import gc
import os
import threading
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import try_to_load_from_cache

from app.config import (
    DEBLUR_FILENAME,
    DEDUP_MODEL_ID,
    DIFFUSION_RESCUE_MODEL_ID,
    FACE_DETECTOR_FILENAME,
    FACE_RESTORER_FILENAME,
    LOCAL_ONLY,
    MODELS_DIR,
    TRIAGE_MODEL_ID,
    UPSCALER_FILENAME,
    VIDEO_FAST_MODEL_FILENAME,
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


def is_video_fast_upscaler_cached() -> bool:
    """Return True if realesr-general-x4v3.pth exists under MODELS_DIR."""
    return (MODELS_DIR / "realesrgan" / VIDEO_FAST_MODEL_FILENAME).is_file()


def is_deblur_cached() -> bool:
    """Return True if NAFNet-REDS-width64.pth exists under MODELS_DIR."""
    return (MODELS_DIR / "deblur" / DEBLUR_FILENAME).is_file()


def is_face_restorer_cached() -> bool:
    """Return True if YuNet face detector and GFPGANv1.4 exist under MODELS_DIR."""
    fdir = MODELS_DIR / "face"
    return (fdir / FACE_DETECTOR_FILENAME).is_file() and (fdir / FACE_RESTORER_FILENAME).is_file()


def is_diffusion_rescue_cached() -> bool:
    """Return True if stabilityai/stable-diffusion-x4-upscaler is cached locally."""
    cached = try_to_load_from_cache(repo_id=DIFFUSION_RESCUE_MODEL_ID, filename="model_index.json")
    return isinstance(cached, str) and Path(cached).is_file()


VALID_RESOURCE_PROFILES: frozenset[str] = frozenset({"balanced", "max_speed", "background"})


def get_device_vram_gb(device: torch.device | None) -> float:
    """Return total VRAM in GiB for a CUDA device, or 0.0 for CPU/unknown."""
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    try:
        idx = device.index if device.index is not None else 0
        return float(torch.cuda.get_device_properties(idx).total_memory) / (1024**3)
    except Exception:
        return 0.0


def get_vision_batch_size(manager: Any | None = None) -> int:
    """Pick a safe SigLIP2/DINOv2 batch size based on the smallest active GPU's VRAM."""
    if manager is not None and hasattr(manager, "get_active_devices"):
        devs = manager.get_active_devices()
    elif manager is None:
        devs = get_model_manager().get_active_devices()
    else:
        devs = list(getattr(manager, "devices", [torch.device("cpu")]))
    cuda_vrams = [get_device_vram_gb(d) for d in devs if getattr(d, "type", None) == "cuda"]
    if not cuda_vrams:
        return 8
    min_gb = min(cuda_vrams)
    if min_gb >= 12.0:
        return 64
    if min_gb >= 6.0:
        return 32
    return 16


def resolve_resource_budget(manager: Any | None = None) -> dict[str, Any]:
    """Read active CPU/GPU/ffmpeg budget from manager (with safe fallback for test stubs)."""
    if manager is not None and hasattr(manager, "get_resource_budget"):
        return manager.get_resource_budget()
    if manager is None:
        return get_model_manager().get_resource_budget()
    # Stub manager fallback for unit tests
    total_cpus = max(1, os.cpu_count() or 4)
    devs = list(getattr(manager, "devices", [torch.device("cpu")])) or [torch.device("cpu")]
    return {
        "profile": "balanced",
        "active_devices": [str(d) for d in devs],
        "cpu_workers": max(1, total_cpus - 2),
        "ffmpeg_threads": max(1, (total_cpus - 2) // max(1, len(devs))),
        "ffmpeg_nice": 10,
    }


class ModelManager:
    """Thread-safe lazy loader and multi-GPU memory manager for the 8 task-specific local models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._profile_lock = threading.Lock()
        self._resource_profile: str = "balanced"
        self._models: dict[str, Any] = {}
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            self.devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        else:
            self.devices = [torch.device("cpu")]
        self.device = self.devices[0]
        self.cpu_workers = max(2, os.cpu_count() or 4)

    def _compute_active_devices(self, profile: str) -> list[torch.device]:
        if profile == "background" and len(self.devices) >= 2:
            return list(self.devices[1:])
        return list(self.devices)

    def get_active_devices(self) -> list[torch.device]:
        with self._profile_lock:
            profile = self._resource_profile
        return self._compute_active_devices(profile)

    def get_default_device(self) -> torch.device:
        return self.get_active_devices()[0]

    def get_resource_budget(self) -> dict[str, Any]:
        with self._profile_lock:
            profile = self._resource_profile
        active = self._compute_active_devices(profile)
        total_cpus = max(1, os.cpu_count() or 4)
        n_gpus = max(1, len(active))
        if profile == "max_speed":
            cpu_workers = total_cpus
            ffmpeg_threads = max(1, total_cpus // n_gpus)
            ffmpeg_nice = 0
        elif profile == "background":
            cpu_workers = max(1, total_cpus // 2)
            ffmpeg_threads = max(1, total_cpus // 4)
            ffmpeg_nice = 15
        else:
            cpu_workers = max(1, total_cpus - 2)
            ffmpeg_threads = max(1, cpu_workers // n_gpus)
            ffmpeg_nice = 10
        return {
            "profile": profile,
            "active_devices": [str(d) for d in active],
            "cpu_workers": cpu_workers,
            "ffmpeg_threads": ffmpeg_threads,
            "ffmpeg_nice": ffmpeg_nice,
        }

    def set_resource_profile(self, profile: str) -> dict[str, Any]:
        if profile not in VALID_RESOURCE_PROFILES:
            raise ValueError(f"Unsupported resource profile: {profile!r}. Choose from {sorted(VALID_RESOURCE_PROFILES)}")
        with self._profile_lock:
            old_active = self._compute_active_devices(self._resource_profile)
            self._resource_profile = profile
            new_active = self._compute_active_devices(profile)
        if old_active != new_active:
            # Invalidate multi-GPU cached models so switching to/from background mode respects active_devices.
            with self._lock:
                for key in ("triage", "dedup", "quality"):
                    self._models.pop(key, None)
            gc.collect()
            if torch.cuda.is_available():
                for idx in range(torch.cuda.device_count()):
                    with torch.cuda.device(idx):
                        torch.cuda.empty_cache()
        return self.get_resource_budget()

    def unload_all(self, except_key: str | None = None) -> None:
        """Unload cached models (keeping keys prefixed by except_key) and release VRAM across all GPUs."""
        with self._lock:
            keys = [k for k in self._models if not (except_key and k.startswith(except_key))]
            for k in keys:
                self._models.pop(k, None)
        gc.collect()
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                with torch.cuda.device(idx):
                    torch.cuda.empty_cache()

    def get_triage_classifier(self) -> Any:
        active = self.get_active_devices()
        with self._lock:
            if "triage" not in self._models:
                from app.models.triage_model import ImageTriageClassifier

                self._models["triage"] = ImageTriageClassifier(devices=active)
            return self._models["triage"]

    def get_dedup_embedder(self) -> Any:
        active = self.get_active_devices()
        with self._lock:
            if "dedup" not in self._models:
                from app.models.dedup_model import DuplicateEmbedder

                self._models["dedup"] = DuplicateEmbedder(devices=active)
            return self._models["dedup"]

    def get_quality_scorer(self) -> Any:
        active = self.get_active_devices()
        with self._lock:
            if "quality" not in self._models:
                from app.models.quality_model import ImageQualityScorer

                self._models["quality"] = ImageQualityScorer(devices=active)
            return self._models["quality"]

    def get_upscaler(self, device: torch.device | None = None, variant: str = "quality") -> Any:
        dev = device or self.get_default_device()
        key = f"upscaler:{variant}:{dev}"
        with self._lock:
            if key not in self._models:
                from app.models.upscaler_model import Upscaler4K

                self._models[key] = Upscaler4K(device=dev, variant=variant)
            return self._models[key]

    def get_upscalers(self, variant: str = "quality") -> list[Any]:
        """Return one Upscaler4K replica per active GPU for parallel batch/video upscaling."""
        return [self.get_upscaler(dev, variant=variant) for dev in self.get_active_devices()]

    def get_face_restorer(self, device: torch.device | None = None) -> Any:
        dev = device or self.get_default_device()
        key = f"upscaler:face:{dev}"
        with self._lock:
            if key not in self._models:
                from app.models.restoration_model import FaceRestorer

                self._models[key] = FaceRestorer(device=dev)
            return self._models[key]

    def get_face_restorers(self) -> list[Any]:
        return [self.get_face_restorer(dev) for dev in self.get_active_devices()]

    def get_diffusion_rescuer(self, device: torch.device | None = None) -> Any:
        dev = device or self.get_default_device()
        key = f"upscaler:diffusion:{dev}"
        # On <12 GB GPUs, free other models first so Diffusion Rescue (~5-6 GB) does not OOM.
        if 0.0 < get_device_vram_gb(dev) < 12.0:
            self.unload_all(except_key=key)
        with self._lock:
            if key not in self._models:
                from app.models.restoration_model import DiffusionRescue

                self._models[key] = DiffusionRescue(device=dev)
            return self._models[key]

    def get_system_status(self) -> dict[str, Any]:
        """Report local compute hardware, privacy mode, active job, and local model cache readiness."""
        from app.services.jobs import get_job_store

        gpus: list[dict[str, Any]] = []
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                entry: dict[str, Any] = {"index": idx, "name": torch.cuda.get_device_name(idx)}
                try:
                    free_b, total_b = torch.cuda.mem_get_info(idx)
                    entry["vram_free_mb"] = round(free_b / (1024 * 1024))
                    entry["vram_total_mb"] = round(total_b / (1024 * 1024))
                except Exception:
                    entry["vram_free_mb"] = None
                    entry["vram_total_mb"] = None
                gpus.append(entry)

        gpu_info: dict[str, Any] = {
            "available": bool(gpus),
            "count": len(gpus),
            "device": str(self.device),
            "name": gpus[0]["name"] if gpus else None,
            "vram_free_mb": sum(g["vram_free_mb"] or 0 for g in gpus) if gpus else None,
            "vram_total_mb": sum(g["vram_total_mb"] or 0 for g in gpus) if gpus else None,
            "gpus": gpus,
        }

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
                "task": "4K Image & Slow Video Restoration",
                "cached": is_upscaler_cached(),
                "loaded": any(k.startswith("upscaler:quality:") for k in loaded_keys),
            },
            "video_fast_realesrgan": {
                "model_id": VIDEO_FAST_MODEL_FILENAME,
                "task": "Fast 4K Video Super-Resolution",
                "cached": is_video_fast_upscaler_cached(),
                "loaded": any(k.startswith("upscaler:fast:") for k in loaded_keys),
            },
            "deblur_1x": {
                "model_id": DEBLUR_FILENAME,
                "task": "Motion Blur & Shake Restoration (NAFNet)",
                "cached": is_deblur_cached(),
                "loaded": any(k.startswith("upscaler:deblur:") for k in loaded_keys),
            },
            "face_gfpgan": {
                "model_id": FACE_RESTORER_FILENAME,
                "task": "Blurry Face Restoration (YuNet + GFPGANv1.4)",
                "cached": is_face_restorer_cached(),
                "loaded": any(k.startswith("upscaler:face:") for k in loaded_keys),
            },
            "diffusion_rescue": {
                "model_id": DIFFUSION_RESCUE_MODEL_ID,
                "task": "Heavy Out-of-Focus Diffusion Rescue (Step 2)",
                "cached": is_diffusion_rescue_cached(),
                "loaded": any(k.startswith("upscaler:diffusion:") for k in loaded_keys),
            },
        }
        from app.services.video_upscale import detect_video_codecs

        budget = self.get_resource_budget()
        video_caps = detect_video_codecs()
        return {
            "airgap_mode": LOCAL_ONLY,
            "telemetry_disabled": True,
            "cpu_workers": budget["cpu_workers"],
            "resource_profile": budget["profile"],
            "resource_budget": budget,
            "ffmpeg_available": video_caps["ffmpeg_available"],
            "default_video_codec": video_caps["default"],
            "available_video_codecs": video_caps["available"],
            "gpu": gpu_info,
            "active_job": get_job_store().get_active(),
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

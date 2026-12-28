"""Application configuration, privacy controls, and model identifiers."""

from __future__ import annotations

import os
from pathlib import Path

# Disable telemetry and tracking before importing HuggingFace / Transformers libraries.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

LOCAL_ONLY: bool = os.environ.get("AIRGAP_MODE", "").strip().lower() in {"1", "true", "yes"}
if LOCAL_ONLY:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = PROJECT_ROOT / "models"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
STATIC_DIR: Path = PROJECT_ROOT / "static"

QUARANTINE_DIR_NAME: str = "_quarantine"
UPSCALED_DIR_NAME: str = "_upscaled_4k"
DEBLURRED_DIR_NAME: str = "_deblurred"
ALBUM_MANIFEST_NAME: str = ".airgap_album_manifest.json"

SKIP_DIRS: frozenset[str] = frozenset({
    QUARANTINE_DIR_NAME,
    UPSCALED_DIR_NAME,
    DEBLURRED_DIR_NAME,
    "PlexLibraries",
    "plexlibraries",
    ".git",
    "__pycache__",
    ".venv",
    ".pytest_cache",
    "node_modules",
})

IMAGE_EXTENSIONS: frozenset[str] = frozenset({
    ".heic",
    ".heif",
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
})

VIDEO_EXTENSIONS: frozenset[str] = frozenset({
    ".mp4",
    ".mov",
    ".m4v",
    ".mkv",
    ".avi",
    ".webm",
    ".3gp",
})

JUNK_DIR_NAMES: frozenset[str] = frozenset({
    ".thumbnails",
    ".thumbdata",
    "__macosx",
})

JUNK_FILE_NAMES: frozenset[str] = frozenset({
    ".ds_store",
    "thumbs.db",
    "desktop.ini",
    ".nomedia",
})

JUNK_EXTENSIONS: frozenset[str] = frozenset({
    ".tmp",
    ".temp",
    ".log",
    ".cache",
    ".bak",
    ".old",
    ".part",
    ".crdownload",
    ".download",
    ".swp",
})

INSTALLER_EXTENSIONS: frozenset[str] = frozenset({
    ".apk",
    ".xapk",
    ".ipa",
})

TRIAGE_MODEL_ID: str = "google/siglip2-base-patch16-384"
DEDUP_MODEL_ID: str = "facebook/dinov2-base"
QUALITY_TECH_MODEL: str = "musiq"
QUALITY_AVA_MODEL: str = "musiq-ava"
UPSCALER_REPO_ID: str = "Comfy-Org/Real-ESRGAN"
UPSCALER_FILENAME: str = "RealESRGAN_x4plus.safetensors"
VIDEO_FAST_MODEL_FILENAME: str = "realesr-general-x4v3.pth"
VIDEO_FAST_MODEL_URL: str = (
    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
)
DEBLUR_REPO_ID: str = "nyanko7/nafnet-models"
DEBLUR_FILENAME: str = "NAFNet-REDS-width64.pth"
FACE_DETECTOR_REPO_ID: str = "opencv/face_detection_yunet"
FACE_DETECTOR_FILENAME: str = "face_detection_yunet_2023mar.onnx"
FACE_RESTORER_FILENAME: str = "GFPGANv1.4.pth"
FACE_RESTORER_URL: str = (
    "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"
)
DIFFUSION_RESCUE_MODEL_ID: str = "stabilityai/stable-diffusion-x4-upscaler"

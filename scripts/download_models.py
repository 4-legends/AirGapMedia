"""One-time model prefetch script for completely offline local execution."""

from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

# Allow running directly as `uv run python scripts/download_models.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pyiqa
from diffusers import StableDiffusionUpscalePipeline
from huggingface_hub import hf_hub_download
from spandrel import ModelLoader
from transformers import AutoImageProcessor, AutoModel, AutoProcessor

from app.config import (
    DEBLUR_FILENAME,
    DEBLUR_REPO_ID,
    DEDUP_MODEL_ID,
    DIFFUSION_RESCUE_MODEL_ID,
    FACE_DETECTOR_FILENAME,
    FACE_DETECTOR_REPO_ID,
    FACE_RESTORER_FILENAME,
    FACE_RESTORER_URL,
    LOCAL_ONLY,
    MODELS_DIR,
    QUALITY_AVA_MODEL,
    QUALITY_TECH_MODEL,
    TRIAGE_MODEL_ID,
    UPSCALER_FILENAME,
    UPSCALER_REPO_ID,
    VIDEO_FAST_MODEL_FILENAME,
    VIDEO_FAST_MODEL_URL,
)
from app.models.manager import get_model_manager


def main() -> int:
    if LOCAL_ONLY:
        print("ERROR: AIRGAP_MODE=1 is active. Unset AIRGAP_MODE to download models once.")
        return 1

    print(f"[1/8] Downloading backup triage model: {TRIAGE_MODEL_ID}")
    AutoProcessor.from_pretrained(TRIAGE_MODEL_ID)
    AutoModel.from_pretrained(TRIAGE_MODEL_ID)

    print(f"[2/8] Downloading duplicate similarity embedder: {DEDUP_MODEL_ID}")
    AutoImageProcessor.from_pretrained(DEDUP_MODEL_ID)
    AutoModel.from_pretrained(DEDUP_MODEL_ID)

    print(f"[3/8] Downloading image quality & aesthetic scorers: {QUALITY_TECH_MODEL}, {QUALITY_AVA_MODEL}")
    pyiqa.create_metric(QUALITY_TECH_MODEL, device="cpu")
    pyiqa.create_metric(QUALITY_AVA_MODEL, device="cpu")

    realesrgan_dir = MODELS_DIR / "realesrgan"
    realesrgan_dir.mkdir(parents=True, exist_ok=True)
    print(f"[4/8] Downloading 4K upscaler weights: {UPSCALER_REPO_ID}/{UPSCALER_FILENAME}")
    weights_path = hf_hub_download(
        repo_id=UPSCALER_REPO_ID,
        filename=UPSCALER_FILENAME,
        local_dir=str(realesrgan_dir),
    )
    ModelLoader(device="cpu").load_from_file(Path(weights_path))

    fast_path = realesrgan_dir / VIDEO_FAST_MODEL_FILENAME
    print(f"[5/8] Downloading fast 4K video model: {VIDEO_FAST_MODEL_FILENAME}")
    if not fast_path.is_file():
        tmp = fast_path.with_suffix(".tmp")
        with urllib.request.urlopen(VIDEO_FAST_MODEL_URL, timeout=60) as resp, tmp.open("wb") as dst:
            shutil.copyfileobj(resp, dst)
        tmp.replace(fast_path)
    ModelLoader(device="cpu").load_from_file(fast_path)

    deblur_dir = MODELS_DIR / "deblur"
    deblur_dir.mkdir(parents=True, exist_ok=True)
    print(f"[6/8] Downloading motion deblur model: {DEBLUR_REPO_ID}/{DEBLUR_FILENAME}")
    deblur_path = hf_hub_download(
        repo_id=DEBLUR_REPO_ID,
        filename=DEBLUR_FILENAME,
        local_dir=str(deblur_dir),
    )
    ModelLoader(device="cpu").load_from_file(Path(deblur_path))

    face_dir = MODELS_DIR / "face"
    face_dir.mkdir(parents=True, exist_ok=True)
    print(f"[7/8] Downloading face detector & GFPGANv1.4: {FACE_DETECTOR_FILENAME}, {FACE_RESTORER_FILENAME}")
    hf_hub_download(
        repo_id=FACE_DETECTOR_REPO_ID,
        filename=FACE_DETECTOR_FILENAME,
        local_dir=str(face_dir),
    )
    gfpgan_path = face_dir / FACE_RESTORER_FILENAME
    if not gfpgan_path.is_file():
        tmp = gfpgan_path.with_suffix(".tmp")
        with urllib.request.urlopen(FACE_RESTORER_URL, timeout=60) as resp, tmp.open("wb") as dst:
            shutil.copyfileobj(resp, dst)
        tmp.replace(gfpgan_path)
    ModelLoader(device="cpu").load_from_file(gfpgan_path)

    print(f"[8/8] Downloading Step 2 heavy out-of-focus diffusion model: {DIFFUSION_RESCUE_MODEL_ID} (fp16)")
    StableDiffusionUpscalePipeline.from_pretrained(DIFFUSION_RESCUE_MODEL_ID, variant="fp16")

    status = get_model_manager().get_system_status()
    print("\nCache verification:")
    for key, info in status["models"].items():
        print(f"  - {key}: cached={info['cached']} ({info['model_id']})")

    if not status["all_models_cached"]:
        print("\nWARNING: Some models did not register as cached.")
        return 1

    print("\nAll 8 task-specific models are cached locally.")
    print("Run standard local UI:")
    print("  uv run uvicorn app.main:app --host 127.0.0.1 --port 8000")
    print("Run strict offline / air-gapped UI (zero outbound network calls):")
    print("  AIRGAP_MODE=1 uv run uvicorn app.main:app --host 127.0.0.1 --port 8000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

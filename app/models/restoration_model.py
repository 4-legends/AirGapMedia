"""Local blur classification, face restoration (YuNet + GFPGANv1.4), and heavy out-of-focus diffusion rescue."""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from spandrel import ImageModelDescriptor, ModelLoader

from app.config import (
    DIFFUSION_RESCUE_MODEL_ID,
    FACE_DETECTOR_FILENAME,
    FACE_DETECTOR_REPO_ID,
    FACE_RESTORER_FILENAME,
    FACE_RESTORER_URL,
    LOCAL_ONLY,
    MODELS_DIR,
)

HEAVY_BLUR_THRESHOLD = 25.0
MILD_BLUR_THRESHOLD = 95.0


def classify_blur_level(img_rgb: Image.Image) -> tuple[str, float]:
    """Classify blur severity using median-denoised Laplacian variance so ISO grain does not masquerade as sharpness.

    Returns (level, denoised_sharpness) where level is 'heavy_blur', 'mild_blur', or 'sharp'.
    """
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
    # 3x3 median filter suppresses high-ISO sensor grain while preserving genuine edges.
    denoised = cv2.medianBlur(gray, 3)
    score = round(float(cv2.Laplacian(denoised, cv2.CV_64F).var()), 2)
    if score < HEAVY_BLUR_THRESHOLD:
        return ("heavy_blur", score)
    if score < MILD_BLUR_THRESHOLD:
        return ("mild_blur", score)
    return ("sharp", score)


def _feathered_ellipse_mask(h: int, w: int) -> np.ndarray:
    """Create a smooth [0, 1] elliptical blending mask to paste restored faces without box seams."""
    mask = np.zeros((h, w), dtype=np.float32)
    center = (w // 2, h // 2)
    axes = (max(1, int(w * 0.42)), max(1, int(h * 0.46)))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 1.0, -1)
    k = max(3, (min(h, w) // 6) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    return mask[:, :, None]


class FaceRestorer:
    """100% local face detection (OpenCV YuNet) + restoration (GFPGANv1.4 via spandrel)."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.face_dir = MODELS_DIR / "face"
        self.detector_path = self.face_dir / FACE_DETECTOR_FILENAME
        self.gfpgan_path = self.face_dir / FACE_RESTORER_FILENAME

        if not self.detector_path.is_file():
            if LOCAL_ONLY:
                raise FileNotFoundError(
                    f"Missing {self.detector_path} while AIRGAP_MODE=1. "
                    "Run `uv run python scripts/download_models.py` first."
                )
            self.face_dir.mkdir(parents=True, exist_ok=True)
            hf_hub_download(
                repo_id=FACE_DETECTOR_REPO_ID,
                filename=FACE_DETECTOR_FILENAME,
                local_dir=str(self.face_dir),
            )

        if not self.gfpgan_path.is_file():
            if LOCAL_ONLY:
                raise FileNotFoundError(
                    f"Missing {self.gfpgan_path} while AIRGAP_MODE=1. "
                    "Run `uv run python scripts/download_models.py` first."
                )
            self.face_dir.mkdir(parents=True, exist_ok=True)
            tmp = self.gfpgan_path.with_suffix(".tmp")
            with urllib.request.urlopen(FACE_RESTORER_URL, timeout=60) as resp, tmp.open("wb") as dst:
                shutil.copyfileobj(resp, dst)
            tmp.replace(self.gfpgan_path)

        descriptor = ModelLoader(device=self.device).load_from_file(self.gfpgan_path)
        if not isinstance(descriptor, ImageModelDescriptor):
            raise TypeError(f"Expected ImageModelDescriptor for GFPGAN, got {type(descriptor).__name__}")
        self.model = descriptor.model.eval()
        # Keep GFPGAN in FP32 for numerical stability in StyleGAN2 modulation layers.
        self.use_half = False

    def restore_faces(self, img_rgb: Image.Image) -> tuple[Image.Image, int]:
        """Detect faces with YuNet, restore each at 512x512 with GFPGANv1.4, and blend back seamlessly."""
        rgb = np.asarray(img_rgb, dtype=np.uint8).copy()
        h, w = rgb.shape[:2]

        # Run YuNet on a bounded copy so very large 4K images detect fast and reliably.
        det_scale = min(1.0, 1280.0 / max(h, w))
        det_w = max(1, int(round(w * det_scale)))
        det_h = max(1, int(round(h * det_scale)))
        bgr_small = cv2.cvtColor(
            cv2.resize(rgb, (det_w, det_h), interpolation=cv2.INTER_AREA) if det_scale < 1.0 else rgb,
            cv2.COLOR_RGB2BGR,
        )
        detector = cv2.FaceDetectorYN.create(str(self.detector_path), "", (det_w, det_h), score_threshold=0.7)
        _, faces = detector.detect(bgr_small)
        if faces is None or len(faces) == 0:
            return img_rgb, 0

        restored_count = 0
        for det in faces:
            fx, fy, fw, fh = [float(v) / det_scale for v in det[:4]]
            if min(fw, fh) < 24:
                continue
            cx, cy = fx + fw * 0.5, fy + fh * 0.5
            side = max(fw, fh) * 1.65
            x1 = max(0, int(round(cx - side * 0.5)))
            y1 = max(0, int(round(cy - side * 0.5)))
            x2 = min(w, int(round(cx + side * 0.5)))
            y2 = min(h, int(round(cy + side * 0.5)))
            cw, ch = x2 - x1, y2 - y1
            if cw < 24 or ch < 24:
                continue

            crop = rgb[y1:y2, x1:x2]
            crop_512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_CUBIC)
            tensor = torch.from_numpy(crop_512.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                out = self.model(tensor).float().clamp(0.0, 1.0).cpu()
            out_512 = (out.squeeze(0).permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            out_crop = cv2.resize(out_512, (cw, ch), interpolation=cv2.INTER_AREA)

            mask = _feathered_ellipse_mask(ch, cw)
            blended = (out_crop.astype(np.float32) * mask + crop.astype(np.float32) * (1.0 - mask)).round().clip(0, 255)
            rgb[y1:y2, x1:x2] = blended.astype(np.uint8)
            restored_count += 1

        return Image.fromarray(rgb, mode="RGB"), restored_count


class DiffusionRescue:
    """Step 2 local generative restorer (stabilityai/stable-diffusion-x4-upscaler) for heavy out-of-focus photos."""

    PROMPT = "sharp, crisp focus, high resolution photograph, natural realistic details"
    NEGATIVE_PROMPT = "blurry, out of focus, motion blur, smear, artifacts, plastic, overprocessed"

    def __init__(self, device: torch.device | None = None) -> None:
        from diffusers import StableDiffusionUpscalePipeline

        from app.models.manager import get_device_vram_gb

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        # Always load the prefetched fp16 variant (PyTorch upcasts cleanly on CPU) so AIRGAP_MODE=1 never breaks on CPU.
        pipe = StableDiffusionUpscalePipeline.from_pretrained(
            DIFFUSION_RESCUE_MODEL_ID,
            variant="fp16",
            torch_dtype=dtype,
            local_files_only=LOCAL_ONLY,
        )
        pipe.set_progress_bar_config(disable=True)
        pipe.enable_vae_tiling()
        if self.device.type == "cuda":
            pipe.enable_attention_slicing()
            if 0.0 < get_device_vram_gb(self.device) < 12.0:
                pipe.enable_model_cpu_offload(gpu_id=self.device.index or 0)
            else:
                pipe = pipe.to(self.device)
        self.pipe = pipe

    def rescue_image(self, img_rgb: Image.Image, target_size: tuple[int, int]) -> Image.Image:
        """Reconstruct sharp focus on a heavily out-of-focus photo and resize to target_size."""
        w, h = img_rgb.size
        # sd-x4-upscaler outputs 4x; cap input long edge to 512px (2048px native diffusion output).
        scale = min(1.0, 512.0 / max(w, h))
        in_w = max(64, (int(round(w * scale)) // 8) * 8)
        in_h = max(64, (int(round(h * scale)) // 8) * 8)
        small = img_rgb.resize((in_w, in_h), Image.Resampling.LANCZOS)

        gen = torch.Generator(device=self.device).manual_seed(42)
        with torch.inference_mode():
            out_img: Image.Image = self.pipe(
                prompt=self.PROMPT,
                negative_prompt=self.NEGATIVE_PROMPT,
                image=small,
                noise_level=20,
                num_inference_steps=25,
                guidance_scale=5.0,
                generator=gen,
            ).images[0]

        if out_img.size != target_size:
            out_img = out_img.resize(target_size, Image.Resampling.LANCZOS)
        return out_img

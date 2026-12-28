"""Dedicated 4K image upscaler using RealESRGAN_x4plus via spandrel."""

from __future__ import annotations

import math
import shutil
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps
from spandrel import ImageModelDescriptor, ModelLoader

from app.config import (
    DEBLUR_FILENAME,
    DEBLUR_REPO_ID,
    LOCAL_ONLY,
    MODELS_DIR,
    UPSCALER_FILENAME,
    UPSCALER_REPO_ID,
    VIDEO_FAST_MODEL_FILENAME,
    VIDEO_FAST_MODEL_URL,
)
from app.models.manager import get_device_vram_gb
from app.models.restoration_model import classify_blur_level
from app.models.triage_model import compute_image_diagnostics


def compute_target_size(
    width: int,
    height: int,
    mode: str = "4k",
    target_long_edge: int = 3840,
) -> tuple[int, int]:
    """Compute aspect-ratio-preserving target dimensions for '4k', '4x', or '1x' mode."""
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions: {width}x{height}")
    if mode == "1x":
        return (width, height)
    if mode == "4x":
        return (width * 4, height * 4)
    scale = target_long_edge / float(max(width, height))
    return (max(1, round(width * scale)), max(1, round(height * scale)))


def tiled_upscale_tensor(
    model: Any,
    img_tensor: torch.Tensor,
    scale: int = 4,
    tile_size: int = 512,
    tile_pad: int = 32,
    use_half: bool = True,
) -> torch.Tensor:
    """Upscale a (1, C, H, W) tensor in [0, 1] using overlapping tiles to prevent seams and VRAM OOM."""
    if img_tensor.ndim != 4 or img_tensor.shape[0] != 1:
        raise ValueError(f"Expected tensor shape (1, C, H, W), got {tuple(img_tensor.shape)}")

    _, channels, height, width = img_tensor.shape

    # Single-pass fast path when image fits inside one tile.
    if height <= tile_size and width <= tile_size:
        inp = img_tensor.half() if use_half else img_tensor.float()
        with torch.inference_mode():
            out = model(inp).float().clamp(0.0, 1.0).cpu()
        return out

    output = torch.empty((1, channels, height * scale, width * scale), dtype=torch.float32)
    tiles_x = math.ceil(width / tile_size)
    tiles_y = math.ceil(height / tile_size)

    with torch.inference_mode():
        for ty in range(tiles_y):
            for tx in range(tiles_x):
                ofs_x = tx * tile_size
                ofs_y = ty * tile_size

                in_start_x = ofs_x
                in_end_x = min(ofs_x + tile_size, width)
                in_start_y = ofs_y
                in_end_y = min(ofs_y + tile_size, height)

                pad_start_x = max(in_start_x - tile_pad, 0)
                pad_end_x = min(in_end_x + tile_pad, width)
                pad_start_y = max(in_start_y - tile_pad, 0)
                pad_end_y = min(in_end_y + tile_pad, height)

                tile = img_tensor[:, :, pad_start_y:pad_end_y, pad_start_x:pad_end_x]
                tile = tile.half() if use_half else tile.float()

                upscaled_tile = model(tile).float().clamp(0.0, 1.0).cpu()

                crop_start_x = (in_start_x - pad_start_x) * scale
                crop_end_x = crop_start_x + (in_end_x - in_start_x) * scale
                crop_start_y = (in_start_y - pad_start_y) * scale
                crop_end_y = crop_start_y + (in_end_y - in_start_y) * scale

                out_start_x = in_start_x * scale
                out_end_x = in_end_x * scale
                out_start_y = in_start_y * scale
                out_end_y = in_end_y * scale

                output[:, :, out_start_y:out_end_y, out_start_x:out_end_x] = upscaled_tile[
                    :, :, crop_start_y:crop_end_y, crop_start_x:crop_end_x
                ]

    return output


class Upscaler4K:
    """Restoration & super-resolution loader via spandrel ('quality'=RealESRGAN_x4plus, 'fast'=realesr-general-x4v3, 'deblur'=1x_DeBLR)."""

    def __init__(self, device: torch.device | None = None, variant: str = "quality") -> None:
        if variant not in {"quality", "fast", "deblur"}:
            raise ValueError(f"Unsupported upscaler variant: {variant}")
        self.variant = variant
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if variant == "deblur":
            self.weights_dir = MODELS_DIR / "deblur"
            filename = DEBLUR_FILENAME
        else:
            self.weights_dir = MODELS_DIR / "realesrgan"
            filename = VIDEO_FAST_MODEL_FILENAME if variant == "fast" else UPSCALER_FILENAME
        self.weights_path = self.weights_dir / filename

        if not self.weights_path.is_file():
            if LOCAL_ONLY:
                raise FileNotFoundError(
                    f"Missing {self.weights_path} while AIRGAP_MODE=1. "
                    "Run `uv run python scripts/download_models.py` first."
                )
            self.weights_dir.mkdir(parents=True, exist_ok=True)
            if variant == "fast":
                tmp_path = self.weights_path.with_suffix(".tmp")
                with urllib.request.urlopen(VIDEO_FAST_MODEL_URL, timeout=60) as resp, tmp_path.open("wb") as dst:
                    shutil.copyfileobj(resp, dst)
                tmp_path.replace(self.weights_path)
            elif variant == "deblur":
                hf_hub_download(
                    repo_id=DEBLUR_REPO_ID,
                    filename=DEBLUR_FILENAME,
                    local_dir=str(self.weights_dir),
                )
            else:
                hf_hub_download(
                    repo_id=UPSCALER_REPO_ID,
                    filename=UPSCALER_FILENAME,
                    local_dir=str(self.weights_dir),
                )

        descriptor = ModelLoader(device=self.device).load_from_file(self.weights_path)
        if not isinstance(descriptor, ImageModelDescriptor):
            raise TypeError(f"Expected ImageModelDescriptor, got {type(descriptor).__name__}")
        self.descriptor = descriptor
        self.scale = descriptor.scale
        self.model = descriptor.model.eval()
        self.use_half = self.device.type == "cuda"
        self.vram_gb = get_device_vram_gb(self.device)
        if self.use_half:
            torch.backends.cudnn.benchmark = True
            self.model = self.model.half()

    @staticmethod
    def _resize_gpu_batch(out: torch.Tensor, target_w: int, target_h: int) -> torch.Tensor:
        """Resize (N, C, H, W) tensor on GPU before transferring uint8 bytes to CPU."""
        if out.shape[3] == target_w and out.shape[2] == target_h:
            return out
        if out.shape[3] > target_w or out.shape[2] > target_h:
            return torch.nn.functional.interpolate(out, size=(target_h, target_w), mode="area")
        return torch.nn.functional.interpolate(out, size=(target_h, target_w), mode="bicubic", align_corners=False)

    def upscale_rgb_frames(
        self,
        frames_rgb: list[np.ndarray],
        target_size: tuple[int, int],
    ) -> list[np.ndarray]:
        """Upscale a batch of HxWx3 uint8 RGB frames on GPU and resize on GPU to target_size (w, h)."""
        if not frames_rgb:
            return []
        target_w, target_h = target_size
        h, w = frames_rgb[0].shape[:2]
        max_side = max(h, w)
        is_fast = getattr(self, "variant", "quality") == "fast"
        vram_gb = getattr(self, "vram_gb", 0.0)

        # Tier batch/tile limits by GPU VRAM so 6-8 GB cards never OOM while >=16 GB cards run at full speed.
        if self.use_half and vram_gb >= 16.0:
            max_full_side = 1920 if is_fast else 720
            sub_batch = 8 if max_side <= 512 else (4 if max_side <= 1280 else 2)
            tile_sz = 1024
        elif self.use_half and vram_gb >= 8.0:
            max_full_side = 720 if is_fast else 512
            sub_batch = 4 if (is_fast and max_side <= 512) else 2
            tile_sz = 512
        else:
            max_full_side = 512
            sub_batch = 1
            tile_sz = 512

        if max_side <= max_full_side:
            results: list[np.ndarray] = []
            for start in range(0, len(frames_rgb), sub_batch):
                chunk = frames_rgb[start : start + sub_batch]
                batch_np = np.stack(chunk, axis=0)
                tensor = torch.from_numpy(batch_np).to(self.device, non_blocking=True)
                tensor = tensor.permute(0, 3, 1, 2).float().div_(255.0)
                if self.use_half:
                    tensor = tensor.half()
                with torch.inference_mode():
                    out = self.model(tensor).float().clamp(0.0, 1.0)
                    out = self._resize_gpu_batch(out, target_w, target_h)
                    out_u8 = out.clamp(0.0, 1.0).mul_(255.0).round().byte().permute(0, 2, 3, 1).cpu().numpy()
                for frame in out_u8:
                    results.append(np.ascontiguousarray(frame))
            return results

        # Tiled inference for larger frames to keep VRAM bounded.
        results = []
        for frame_rgb in frames_rgb:
            tensor = torch.from_numpy(np.ascontiguousarray(frame_rgb)).to(self.device, non_blocking=True)
            tensor = tensor.permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
            up_tensor = tiled_upscale_tensor(
                self.model,
                tensor,
                scale=self.scale,
                tile_size=tile_sz,
                tile_pad=32,
                use_half=self.use_half,
            )
            up_gpu = up_tensor.to(self.device, non_blocking=True) if self.use_half else up_tensor
            with torch.inference_mode():
                resized = self._resize_gpu_batch(up_gpu, target_w, target_h)
                frame = resized.clamp(0.0, 1.0).mul_(255.0).round().byte().squeeze(0).permute(1, 2, 0).cpu().numpy()
            results.append(np.ascontiguousarray(frame))
        return results

    def upscale_image(
        self,
        input_path: Path,
        output_path: Path,
        mode: str = "4k",
        target_long_edge: int = 3840,
        output_format: str | None = None,
        deblur_upscaler: Any | None = None,
        blur_correction: str = "off",
        diffusion_getter: Any | None = None,
        face_restorer: Any | None = None,
    ) -> dict[str, Any]:
        """Upscale/deblur input_path and save to output_path without ever overwriting input_path."""
        in_resolved = input_path.resolve()
        out_resolved = output_path.resolve()
        if in_resolved == out_resolved:
            raise ValueError("Refusing to overwrite input image; output_path must differ from input_path")

        with Image.open(in_resolved) as raw:
            raw.load()
            img = ImageOps.exif_transpose(raw)

        has_alpha = "A" in img.getbands()
        alpha_band = img.getchannel("A") if has_alpha else None
        rgb = img.convert("RGB")
        orig_w, orig_h = rgb.size
        sharp_before = compute_image_diagnostics(rgb)["sharpness"]
        blur_level, denoised_sharpness = classify_blur_level(rgb)
        target_w, target_h = compute_target_size(orig_w, orig_h, mode=mode, target_long_edge=target_long_edge)

        # Decide Step 1 (NAFNet) vs Step 2 (Diffusion Rescue) vs direct pass.
        is_standalone_deblur = getattr(self, "variant", "quality") == "deblur"
        use_diffusion = False
        use_nafnet_prepass = False
        if blur_correction == "diffusion":
            use_diffusion = True
        elif blur_correction == "auto":
            if blur_level == "heavy_blur" and diffusion_getter is not None:
                use_diffusion = True
            elif blur_level == "mild_blur" and not is_standalone_deblur and deblur_upscaler is not None:
                use_nafnet_prepass = True
        elif blur_correction == "always" and not is_standalone_deblur and deblur_upscaler is not None:
            use_nafnet_prepass = True

        blur_action = "none"
        if use_diffusion and diffusion_getter is not None:
            rescuer = diffusion_getter() if callable(diffusion_getter) else diffusion_getter
            result = rescuer.rescue_image(rgb, (target_w, target_h))
            blur_action = "diffusion"
        else:
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)

            if use_nafnet_prepass and deblur_upscaler is not None:
                deblur_tensor = tiled_upscale_tensor(
                    deblur_upscaler.model,
                    tensor,
                    scale=deblur_upscaler.scale,
                    tile_size=512,
                    tile_pad=32,
                    use_half=deblur_upscaler.use_half,
                )
                tensor = deblur_tensor.to(self.device)
                blur_action = "nafnet"
            elif is_standalone_deblur:
                blur_action = "nafnet"

            up_tensor = tiled_upscale_tensor(
                self.model,
                tensor,
                scale=self.scale,
                tile_size=512,
                tile_pad=32,
                use_half=self.use_half,
            )
            up_arr = (up_tensor.squeeze(0).permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
            result = Image.fromarray(up_arr, mode="RGB")

            if result.size != (target_w, target_h):
                result = result.resize((target_w, target_h), Image.Resampling.LANCZOS)

        faces_restored = 0
        if face_restorer is not None:
            result, faces_restored = face_restorer.restore_faces(result)

        fmt = (output_format or out_resolved.suffix.lstrip(".") or "png").upper()
        if fmt == "JPG":
            fmt = "JPEG"

        if alpha_band is not None and fmt in {"PNG", "WEBP", "TIFF"}:
            alpha_resized = alpha_band.resize((target_w, target_h), Image.Resampling.LANCZOS)
            result = result.convert("RGBA")
            result.putalpha(alpha_resized)

        out_resolved.parent.mkdir(parents=True, exist_ok=True)
        save_kwargs: dict[str, Any] = {}
        if fmt == "PNG":
            # compress_level=1 is 100% lossless and ~4-5x faster on CPU than default level 6.
            save_kwargs = {"compress_level": 1}
        elif fmt == "JPEG":
            save_kwargs = {"quality": 95, "optimize": True}
        elif fmt == "WEBP":
            save_kwargs = {"quality": 95, "method": 4}
        result.save(out_resolved, format=fmt, **save_kwargs)

        sharp_after = compute_image_diagnostics(result.convert("RGB"))["sharpness"]

        return {
            "input_path": str(in_resolved),
            "output_path": str(out_resolved),
            "input_width": orig_w,
            "input_height": orig_h,
            "output_width": target_w,
            "output_height": target_h,
            "output_bytes": out_resolved.stat().st_size,
            "sharpness_before": sharp_before,
            "sharpness_after": sharp_after,
            "denoised_sharpness": denoised_sharpness,
            "blur_level": blur_level,
            "blur_action": blur_action,
            "deblurred": blur_action != "none",
            "faces_restored": faces_restored,
            "mode": mode,
            "variant": getattr(self, "variant", "quality"),
            "format": fmt,
        }

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from app.models.upscaler_model import Upscaler4K, compute_target_size, tiled_upscale_tensor


class _Dummy2xUpscaler(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)


def test_compute_target_size_aspect_ratio() -> None:
    assert compute_target_size(640, 480, mode="4k", target_long_edge=3840) == (3840, 2880)
    assert compute_target_size(480, 640, mode="4k", target_long_edge=3840) == (2880, 3840)
    assert compute_target_size(640, 480, mode="4x") == (2560, 1920)
    assert compute_target_size(640, 480, mode="1x") == (640, 480)


def test_tiled_upscale_tensor_matches_full_pass_without_seams() -> None:
    rng = np.random.default_rng(42)
    img = torch.from_numpy(rng.random((1, 3, 70, 90), dtype=np.float32))
    model = _Dummy2xUpscaler().eval()

    full = model(img)
    tiled = tiled_upscale_tensor(model, img, scale=2, tile_size=32, tile_pad=8, use_half=False)

    assert tiled.shape == (1, 3, 140, 180)
    assert torch.allclose(full, tiled, atol=1e-5)


def test_upscaler_preserves_rgba_and_never_overwrites_input(tmp_path: Path) -> None:
    src = tmp_path / "sticker.png"
    out = tmp_path / "sticker_4k.png"

    rgba = Image.new("RGBA", (32, 24), (100, 180, 240, 128))
    rgba.save(src, format="PNG")

    dummy = object.__new__(Upscaler4K)
    dummy.device = torch.device("cpu")
    dummy.scale = 2
    dummy.model = _Dummy2xUpscaler().eval()
    dummy.use_half = False

    res = dummy.upscale_image(src, out, mode="4x", output_format="png")
    assert res["output_width"] == 128
    assert res["output_height"] == 96
    with Image.open(out) as saved:
        assert saved.mode == "RGBA"
        assert saved.size == (128, 96)
        assert saved.getpixel((0, 0))[3] == 128

    try:
        dummy.upscale_image(src, src, mode="4k")
        assert False, "Expected ValueError when overwriting input"
    except ValueError:
        pass


def test_deblur_1x_keeps_original_size_and_reports_sharpness(tmp_path: Path) -> None:
    src = tmp_path / "blurry.png"
    out = tmp_path / "blurry_deblurred.png"
    Image.new("RGB", (64, 48), (120, 140, 160)).save(src, format="PNG")

    dummy = object.__new__(Upscaler4K)
    dummy.device = torch.device("cpu")
    dummy.scale = 1
    dummy.variant = "deblur"
    dummy.model = nn.Identity().eval()
    dummy.use_half = False

    res = dummy.upscale_image(src, out, mode="1x", output_format="png")
    assert (res["output_width"], res["output_height"]) == (64, 48)
    assert res["variant"] == "deblur"
    assert "sharpness_before" in res and "sharpness_after" in res

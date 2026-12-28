import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from app.models.upscaler_model import Upscaler4K, compute_target_size, tiled_upscale_tensor
from app.services.upscale import upscale_folder, upscale_single_file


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


class _StubFolderManager:
    def __init__(self, upscaler: Upscaler4K) -> None:
        self._upscaler = upscaler

    def unload_all(self, except_key=None) -> None:
        pass

    def get_upscaler(self, device=None, variant="quality"):
        return self._upscaler

    def get_upscalers(self, variant="quality"):
        return [self._upscaler, self._upscaler]


def test_upscale_folder_handles_stem_collisions_and_cancel(tmp_path: Path) -> None:
    folder = tmp_path / "photos"
    folder.mkdir()
    Image.new("RGB", (32, 24), (10, 20, 30)).save(folder / "IMG_001.png", format="PNG")
    Image.new("RGB", (32, 24), (40, 50, 60)).save(folder / "IMG_001.jpg", format="JPEG")

    dummy = object.__new__(Upscaler4K)
    dummy.device = torch.device("cpu")
    dummy.scale = 2
    dummy.variant = "quality"
    dummy.model = _Dummy2xUpscaler().eval()
    dummy.use_half = False

    res = upscale_folder(folder, mode="4x", output_format="png", manager=_StubFolderManager(dummy))
    assert res["upscaled_count"] == 2
    assert res["error_count"] == 0
    out_paths = {r["output_path"] for r in res["results"]}
    assert len(out_paths) == 2
    assert all(Path(p).is_file() for p in out_paths)

    # Pre-cancelled event stops immediately with 0 items processed.
    cancel_ev = threading.Event()
    cancel_ev.set()

    def _cb(**_fields):
        pass

    _cb.cancel_event = cancel_ev  # type: ignore[attr-defined]
    cancelled_res = upscale_folder(folder, mode="4x", output_format="png", progress_cb=_cb, manager=_StubFolderManager(dummy))
    assert cancelled_res["cancelled"] is True
    assert cancelled_res["upscaled_count"] == 0


def test_4x_mode_does_not_skip_existing_4k_image(tmp_path: Path, monkeypatch) -> None:
    src = tmp_path / "big.png"
    Image.new("RGB", (64, 48), (90, 90, 90)).save(src, format="PNG")
    # Simulate a 4000x3000 image via probe_image without allocating huge RAM.
    monkeypatch.setattr("app.services.upscale.probe_image", lambda _p: (4000, 3000))

    class _FakeUpscaler:
        def upscale_image(self, input_path, output_path, mode="4k", target_long_edge=3840, output_format="png"):
            return {"input_path": str(input_path), "output_path": str(output_path), "mode": mode}

    # In 4k mode with enhance_existing_4k=False, it skips.
    r4k = upscale_single_file(src, mode="4k", enhance_existing_4k=False, upscaler=_FakeUpscaler(), manager=_StubFolderManager(_FakeUpscaler()))
    assert r4k["skipped"] is True

    # In 4x mode with enhance_existing_4k=False, it must NOT skip.
    r4x = upscale_single_file(src, mode="4x", enhance_existing_4k=False, upscaler=_FakeUpscaler(), manager=_StubFolderManager(_FakeUpscaler()))
    assert r4x["skipped"] is False
    assert r4x["mode"] == "4x"


def test_blur_correction_off_auto_and_always(tmp_path: Path) -> None:
    heavy_blur = tmp_path / "heavy_blur.png"
    sharp = tmp_path / "sharp.png"
    # Solid image has denoised sharpness 0.0 (heavy_blur); high-contrast wide stripes survive 3x3 median (sharp).
    Image.new("RGB", (64, 64), (100, 100, 100)).save(heavy_blur, format="PNG")
    stripes = ((np.indices((64, 64))[1] // 4) % 2 * 255).astype(np.uint8)
    Image.fromarray(np.stack([stripes, stripes, stripes], axis=-1), mode="RGB").save(sharp, format="PNG")

    calls = {"nafnet": 0, "diffusion": 0, "face": 0}

    class _CountingDeblur(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            calls["nafnet"] += 1
            return x

    class _CountingDiffusion:
        def rescue_image(self, img_rgb: Image.Image, target_size: tuple[int, int]) -> Image.Image:
            calls["diffusion"] += 1
            return img_rgb.resize(target_size, Image.Resampling.LANCZOS)

    class _CountingFace:
        def restore_faces(self, img_rgb: Image.Image) -> tuple[Image.Image, int]:
            calls["face"] += 1
            return img_rgb, 2

    up = object.__new__(Upscaler4K)
    up.device = torch.device("cpu")
    up.scale = 2
    up.variant = "quality"
    up.model = _Dummy2xUpscaler().eval()
    up.use_half = False

    deb = object.__new__(Upscaler4K)
    deb.device = torch.device("cpu")
    deb.scale = 1
    deb.variant = "deblur"
    deb.model = _CountingDeblur().eval()
    deb.use_half = False

    # Off: never runs deblur or diffusion
    r_off = up.upscale_image(
        heavy_blur, tmp_path / "o1.png", mode="4x",
        deblur_upscaler=deb, diffusion_getter=_CountingDiffusion, blur_correction="off",
    )
    assert r_off["blur_action"] == "none"
    assert calls["nafnet"] == 0 and calls["diffusion"] == 0

    # Auto on heavy_blur: routes directly to Step 2 Diffusion Rescue
    r_auto_heavy = up.upscale_image(
        heavy_blur, tmp_path / "o2.png", mode="4x",
        deblur_upscaler=deb, diffusion_getter=_CountingDiffusion, blur_correction="auto",
    )
    assert r_auto_heavy["blur_level"] == "heavy_blur"
    assert r_auto_heavy["blur_action"] == "diffusion"
    assert calls["diffusion"] == 1 and calls["nafnet"] == 0

    # Auto on sharp: skips both NAFNet and Diffusion
    r_auto_sharp = up.upscale_image(
        sharp, tmp_path / "o3.png", mode="4x",
        deblur_upscaler=deb, diffusion_getter=_CountingDiffusion, blur_correction="auto",
    )
    assert r_auto_sharp["blur_level"] == "sharp"
    assert r_auto_sharp["blur_action"] == "none"
    assert calls["diffusion"] == 1 and calls["nafnet"] == 0

    # Always (Step 1 NAFNet) + Face Restoration: runs NAFNet + face restorer
    r_always = up.upscale_image(
        sharp, tmp_path / "o4.png", mode="4x",
        deblur_upscaler=deb, blur_correction="always", face_restorer=_CountingFace(),
    )
    assert r_always["blur_action"] == "nafnet"
    assert r_always["faces_restored"] == 2
    assert calls["nafnet"] == 1 and calls["face"] == 1

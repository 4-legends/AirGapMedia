import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.models.manager import ModelManager, get_model_manager, get_vision_batch_size
from app.models.upscaler_model import Upscaler4K
from app.services.upscale import upscale_media_folder
from app.services.video_upscale import _codec_args, _nice_prefix, detect_video_codecs

client = TestClient(app)


def _make_sample_video(path: Path, size: str = "160x120", duration: str = "0.2") -> None:
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=duration={duration}:size={size}:rate=10",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )


def test_resource_profiles_and_gpu0_isolation_and_invalidation() -> None:
    mgr = ModelManager()
    # Simulate a 2-GPU host without touching actual CUDA devices.
    mgr.devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    mgr.device = mgr.devices[0]
    mgr._models["triage"] = object()

    bal = mgr.get_resource_budget()
    assert bal["profile"] == "balanced"
    assert bal["active_devices"] == ["cuda:0", "cuda:1"]
    assert bal["ffmpeg_nice"] == 10
    assert bal["cpu_workers"] >= 1

    bg = mgr.set_resource_profile("background")
    assert bg["profile"] == "background"
    assert bg["active_devices"] == ["cuda:1"]  # GPU 0 left completely free
    assert bg["ffmpeg_nice"] == 15
    assert mgr.get_default_device() == torch.device("cuda:1")
    # Switching active_devices must invalidate cached multi-GPU models.
    assert "triage" not in mgr._models

    mx = mgr.set_resource_profile("max_speed")
    assert mx["profile"] == "max_speed"
    assert mx["active_devices"] == ["cuda:0", "cuda:1"]
    assert mx["ffmpeg_nice"] == 0

    # Single-GPU host fallback in background mode must still return its 1 device.
    mgr.devices = [torch.device("cpu")]
    bg_single = mgr.set_resource_profile("background")
    assert bg_single["active_devices"] == ["cpu"]

    with pytest.raises(ValueError):
        mgr.set_resource_profile("turbo_invalid")


def test_codec_args_nvenc_gpu_pinning_and_nice_prefix() -> None:
    hevc = _codec_args("hevc_nvenc", "fast", gpu_index=1, threads=3)
    assert "-gpu" in hevc and hevc[hevc.index("-gpu") + 1] == "1"

    x264 = _codec_args("libx264", "fast", gpu_index=1, threads=3)
    assert "-gpu" not in x264
    assert "-threads" in x264 and x264[x264.index("-threads") + 1] == "3"

    assert _nice_prefix(0) == []
    pref = _nice_prefix(10)
    if pref:
        assert pref[-2:] == ["-n", "10"]


def test_dynamic_work_stealing_lpt_empty_folder_and_cancel(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()

    class _Dummy2x(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    order_log: list[str] = []
    order_lock = threading.Lock()

    class _TrackingImgUp(Upscaler4K):
        def upscale_image(self, input_path, output_path, **kw):
            with order_lock:
                order_log.append(f"img:{input_path.name}")
            return super().upscale_image(input_path, output_path, **kw)

    class _TrackingVidUp:
        def __init__(self, dev):
            self.device = dev

        def upscale_rgb_frames(self, frames_rgb, target_size):
            w, h = target_size
            return [np.ascontiguousarray(cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC)) for f in frames_rgb]

    def _make_img_up(dev):
        u = object.__new__(_TrackingImgUp)
        u.device = dev
        u.scale = 2
        u.variant = "quality"
        u.model = _Dummy2x().eval()
        u.use_half = False
        return u

    class _TwoSlotMgr:
        devices = [torch.device("cpu"), torch.device("cpu")]

        def unload_all(self, except_key=None) -> None:
            pass

        def get_active_devices(self):
            return list(self.devices)

        def get_upscaler(self, device=None, variant="quality"):
            return _TrackingVidUp(device) if variant == "fast" else _make_img_up(device)

    # Empty folder returns cleanly without ValueError(max_workers=0).
    res_empty = upscale_media_folder(empty, manager=_TwoSlotMgr())
    assert res_empty["total_images"] == 0 and res_empty["total_videos"] == 0 and res_empty["error_count"] == 0

    # Mixed folder: 1 video + 3 photos -> all 4 processed via dynamic shared queue.
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    _make_sample_video(mixed / "v1.mp4", duration="0.2")
    for i in range(3):
        Image.new("RGB", (32, 24), (20 * i, 100, 150)).save(mixed / f"p{i}.png", format="PNG")

    res = upscale_media_folder(mixed, mode="4x", video_codec="libx264", manager=_TwoSlotMgr())
    assert res["total_images"] == 3
    assert res["total_videos"] == 1
    assert res["upscaled_count"] == 4
    assert res["error_count"] == 0

    # Pre-cancelled mixed folder exits cleanly with 0 errors.
    ev = threading.Event()
    ev.set()

    def _cb(**_f):
        pass

    _cb.cancel_event = ev  # type: ignore[attr-defined]
    res_c = upscale_media_folder(mixed, mode="4x", video_codec="libx264", progress_cb=_cb, manager=_TwoSlotMgr())
    assert res_c["cancelled"] is True
    assert res_c["error_count"] == 0


def test_resource_profile_api_roundtrip() -> None:
    orig = get_model_manager().get_resource_budget()["profile"]
    try:
        bad = client.post("/api/settings/resources", json={"profile": "bogus"})
        assert bad.status_code == 400

        ok = client.post("/api/settings/resources", json={"profile": "max_speed"})
        assert ok.status_code == 200
        assert ok.json()["profile"] == "max_speed"
        assert ok.json()["ffmpeg_nice"] == 0

        st = client.get("/api/status").json()
        assert st["resource_profile"] == "max_speed"
        assert st["cpu_workers"] == ok.json()["cpu_workers"]
        assert st["default_video_codec"] in {"hevc_nvenc", "h264_nvenc", "libx264"}
    finally:
        get_model_manager().set_resource_profile(orig)


def test_vram_batch_sizing_and_codec_detection(monkeypatch) -> None:
    class _CpuMgr:
        devices = [torch.device("cpu")]

        def get_active_devices(self):
            return self.devices

    assert get_vision_batch_size(_CpuMgr()) == 8

    # Simulate no-CUDA machine: detect_video_codecs must fall back to libx264.
    detect_video_codecs.cache_clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    caps = detect_video_codecs()
    assert caps["default"] == "libx264"
    assert caps["available"] == ["libx264"]
    detect_video_codecs.cache_clear()

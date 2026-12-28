import json
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from app.services.video_upscale import (
    compute_video_target_size,
    probe_video,
    upscale_video,
    upscale_video_folder,
)


class _StubVideoUpscaler:
    def upscale_rgb_frames(self, frames_rgb: list[np.ndarray], target_size: tuple[int, int]) -> list[np.ndarray]:
        w, h = target_size
        return [np.ascontiguousarray(cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC)) for f in frames_rgb]


class _StubManager:
    def unload_all(self, except_key=None) -> None:
        pass

    def get_upscalers(self, variant: str = "quality"):
        return [_StubVideoUpscaler(), _StubVideoUpscaler()]


def _make_sample_video(path: Path, size: str = "160x120", duration: str = "0.5") -> None:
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
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(path),
        ],
        check=True,
    )


def test_compute_video_target_size_always_even() -> None:
    w, h = compute_video_target_size(333, 221, mode="4k", target_long_edge=3840)
    assert w % 2 == 0 and h % 2 == 0
    assert w == 3840


def test_probe_and_upscale_video_fast_and_slow_preserves_audio(tmp_path: Path) -> None:
    src = tmp_path / "old_clip.mp4"
    _make_sample_video(src, size="160x120", duration="0.5")

    meta = probe_video(src)
    assert meta["width"] == 160
    assert meta["height"] == 120
    assert meta["has_audio"] is True

    for preset in ("fast", "slow"):
        out = tmp_path / f"out_{preset}.mp4"
        res = upscale_video(
            src,
            output_path=out,
            preset=preset,
            mode="4x",
            codec="libx264",
            manager=_StubManager(),
        )
        assert res["skipped"] is False
        assert res["output_width"] == 640
        assert res["output_height"] == 480
        assert res["frames_processed"] >= 4
        out_meta = probe_video(out)
        assert (out_meta["width"], out_meta["height"]) == (640, 480)
        assert out_meta["has_audio"] is True


def test_probe_video_falls_back_from_zero_avg_frame_rate(tmp_path: Path, monkeypatch) -> None:
    dummy = tmp_path / "vfr.mp4"
    dummy.write_bytes(b"fake")
    payload = {
        "streams": [
            {
                "codec_type": "video",
                "width": 640,
                "height": 480,
                "avg_frame_rate": "0/0",
                "r_frame_rate": "24000/1001",
                "duration": "2.0",
            }
        ],
        "format": {"duration": "2.0"},
    }
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr=""),
    )
    meta = probe_video(dummy)
    assert meta["fps_str"] == "24000/1001"
    assert abs(meta["fps"] - 23.976) < 0.01


def test_upscale_video_folder_batch_and_cancel(tmp_path: Path) -> None:
    folder = tmp_path / "videos"
    folder.mkdir()
    _make_sample_video(folder / "clip1.mp4", size="160x120", duration="0.3")
    _make_sample_video(folder / "clip2.mp4", size="160x120", duration="0.3")

    res = upscale_video_folder(
        folder,
        preset="fast",
        mode="4x",
        codec="libx264",
        manager=_StubManager(),
    )
    assert res["total_videos"] == 2
    assert res["upscaled_count"] == 2
    assert res["error_count"] == 0
    assert all(Path(r["output_path"]).is_file() for r in res["results"])

    # Pre-cancelled event skips remaining videos cleanly.
    cancel_ev = threading.Event()
    cancel_ev.set()

    def _cb(**_fields):
        pass

    _cb.cancel_event = cancel_ev  # type: ignore[attr-defined]
    cancelled = upscale_video_folder(
        folder,
        preset="fast",
        mode="4x",
        codec="libx264",
        progress_cb=_cb,
        manager=_StubManager(),
    )
    assert cancelled["cancelled"] is True
    assert cancelled["upscaled_count"] == 0

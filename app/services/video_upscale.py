"""Streaming dual-GPU 4K video upscaler with Fast and Slow (Old Video Restoration) presets."""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.config import OUTPUTS_DIR, UPSCALED_DIR_NAME, VIDEO_EXTENSIONS
from app.media import iter_files, unique_path
from app.models.manager import ModelManager, get_model_manager, resolve_resource_budget
from app.models.upscaler_model import compute_target_size
from app.services.jobs import JobCancelledError

_MP4_COPYABLE_AUDIO = frozenset({"aac", "mp3", "ac3", "eac3", "opus", "alac", "flac"})


def is_video_file(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def compute_video_target_size(
    width: int,
    height: int,
    mode: str = "4k",
    target_long_edge: int = 3840,
) -> tuple[int, int]:
    """Compute aspect-ratio-preserving even (width, height) required by YUV420P video encoders."""
    w, h = compute_target_size(width, height, mode=mode, target_long_edge=target_long_edge)
    return (max(2, w & ~1), max(2, h & ~1))


def _ensure_ffmpeg() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError(
            "ffmpeg and ffprobe must be installed on PATH "
            "(Ubuntu: `sudo apt install ffmpeg`, macOS: `brew install ffmpeg`, Windows: `winget install Gyan.FFmpeg`)."
        )
    return ffmpeg, ffprobe


@lru_cache(maxsize=1)
def detect_video_codecs() -> dict[str, Any]:
    """Probe available video encoders once so non-NVIDIA / CPU PCs fall back cleanly to libx264."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        return {"ffmpeg_available": False, "available": ["libx264"], "default": "libx264"}
    has_cuda = torch.cuda.is_available()
    encoders_out = ""
    try:
        proc = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=5, check=False)
        encoders_out = proc.stdout or ""
    except Exception:
        pass
    avail: list[str] = []
    if has_cuda and "hevc_nvenc" in encoders_out:
        avail.append("hevc_nvenc")
    if has_cuda and "h264_nvenc" in encoders_out:
        avail.append("h264_nvenc")
    avail.append("libx264")
    return {"ffmpeg_available": True, "available": avail, "default": avail[0]}


def probe_video(path: Path | str) -> dict[str, Any]:
    """Inspect video stream metadata via ffprobe, accounting for phone portrait rotation."""
    _, ffprobe = _ensure_ffmpeg()
    src = Path(path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")

    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(src),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    if proc.returncode != 0:
        raise ValueError(f"ffprobe failed on {src.name}: {proc.stderr.strip()}")

    info = json.loads(proc.stdout)
    streams = info.get("streams", [])
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if vstream is None:
        raise ValueError(f"No video stream found in {src.name}")

    width = int(vstream["width"])
    height = int(vstream["height"])

    # ffmpeg auto-rotates frames on decode; match decoded dimensions when rotation is +-90/270.
    rotation = 0
    tags = vstream.get("tags") or {}
    if "rotate" in tags:
        try:
            rotation = int(float(tags["rotate"]))
        except ValueError:
            rotation = 0
    for sd in vstream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                rotation = int(float(sd["rotation"]))
            except ValueError:
                pass
    if abs(rotation) % 180 == 90:
        width, height = height, width

    fps_str = "30/1"
    fps = 30.0
    for cand in (vstream.get("avg_frame_rate"), vstream.get("r_frame_rate")):
        if not cand or cand == "0/0":
            continue
        try:
            fps_frac = Fraction(cand)
            val = float(fps_frac)
        except (ValueError, ZeroDivisionError):
            continue
        if 0 < val <= 240:
            fps_str = cand
            fps = val
            break

    duration = float((info.get("format") or {}).get("duration") or vstream.get("duration") or 0.0)
    nb_frames_raw = vstream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        est_frames = int(nb_frames_raw)
    else:
        est_frames = max(1, int(round(duration * fps))) if duration > 0 else 0

    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    audio_codec = (astream.get("codec_name") or "").lower() if astream else None

    return {
        "path": str(src),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "fps_str": fps_str,
        "duration": round(duration, 2),
        "est_frames": est_frames,
        "has_audio": astream is not None,
        "audio_codec": audio_codec,
    }


def _nice_prefix(nice_val: int) -> list[str]:
    if nice_val > 0:
        nice_bin = shutil.which("nice")
        if nice_bin:
            return [nice_bin, "-n", str(int(nice_val))]
    return []


def _codec_args(
    codec: str,
    preset: str,
    gpu_index: int | None = None,
    threads: int | None = None,
) -> list[str]:
    cq = "17" if preset == "slow" else "19"
    nv_preset = "p6" if preset == "slow" else "p5"
    if codec == "hevc_nvenc":
        args = ["-c:v", "hevc_nvenc", "-preset", nv_preset, "-rc", "vbr", "-cq", cq, "-b:v", "0", "-tag:v", "hvc1"]
        if gpu_index is not None:
            args += ["-gpu", str(gpu_index)]
        return args
    if codec == "h264_nvenc":
        args = ["-c:v", "h264_nvenc", "-preset", nv_preset, "-rc", "vbr", "-cq", cq, "-b:v", "0"]
        if gpu_index is not None:
            args += ["-gpu", str(gpu_index)]
        return args
    args = ["-c:v", "libx264", "-preset", "medium", "-crf", cq]
    if threads is not None and threads >= 1:
        args += ["-threads", str(threads)]
    return args


def upscale_video(
    input_path: Path | str,
    output_path: Path | str | None = None,
    preset: str = "fast",
    mode: str = "4k",
    codec: str = "hevc_nvenc",
    enhance_existing_4k: bool = False,
    stabilize: bool = False,
    night_denoise: bool = False,
    progress_cb: Callable[..., None] | None = None,
    manager: ModelManager | None = None,
    upscalers: list[Any] | None = None,
) -> dict[str, Any]:
    """Stream-upscale a video to 4K across all GPUs with optional 2-pass stabilization and night denoise."""
    if preset not in {"fast", "slow"}:
        raise ValueError("preset must be 'fast' or 'slow'")
    if mode not in {"4k", "4x"}:
        raise ValueError("mode must be '4k' or '4x'")
    if codec not in {"hevc_nvenc", "h264_nvenc", "libx264"}:
        raise ValueError("codec must be 'hevc_nvenc', 'h264_nvenc', or 'libx264'")
    # Silently fall back to a working encoder if NVENC is requested on a non-NVIDIA / CPU PC.
    caps = detect_video_codecs()
    if codec not in caps["available"]:
        codec = caps["default"]

    ffmpeg, _ = _ensure_ffmpeg()
    src = Path(input_path).resolve()
    meta = probe_video(src)
    in_w, in_h = meta["width"], meta["height"]

    if mode == "4k" and not enhance_existing_4k and max(in_w, in_h) >= 3840:
        return {
            "input_path": str(src),
            "output_path": None,
            "input_width": in_w,
            "input_height": in_h,
            "output_width": in_w,
            "output_height": in_h,
            "frames_processed": 0,
            "preset": preset,
            "codec": codec,
            "stabilized": False,
            "night_denoised": False,
            "media_type": "video",
            "skipped": True,
            "reason": "Already >= 4K resolution (3840px+)",
            "elapsed_sec": 0.0,
        }

    out_w, out_h = compute_video_target_size(in_w, in_h, mode=mode, target_long_edge=3840)
    if output_path is None:
        out_dir = src.parent / UPSCALED_DIR_NAME
        if not out_dir.parent.is_dir():
            out_dir = OUTPUTS_DIR / "upscaled_4k"
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{mode}_{preset}"
        dest = unique_path(out_dir / f"{src.stem}_{tag}.mp4")
    else:
        dest = Path(output_path).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)

    if dest == src:
        raise ValueError("Refusing to overwrite input video; output_path must differ from input_path")

    budget = resolve_resource_budget(manager)
    ff_threads = max(1, int(budget["ffmpeg_threads"]))
    ff_nice = int(budget["ffmpeg_nice"])
    nice_prefix = _nice_prefix(ff_nice)

    cancel_event = getattr(progress_cb, "cancel_event", None)
    trf_path: Path | None = None
    if stabilize:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelledError("Stopped by user")
        if progress_cb is not None:
            progress_cb(stage="Analyzing camera shake (vidstab pass 1/2)", current=0, total=meta["est_frames"])
        trf_fd, trf_name = tempfile.mkstemp(prefix="airgap_vidstab_", suffix=".trf")
        os.close(trf_fd)
        trf_path = Path(trf_name)
        safe_trf = str(trf_path).replace("\\", "/").replace(":", "\\:")
        detect_cmd = nice_prefix + [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-threads",
            str(ff_threads),
            "-i",
            str(src),
            "-filter_threads",
            str(ff_threads),
            "-vf",
            f"vidstabdetect=shakiness=6:accuracy=10:result='{safe_trf}'",
            "-f",
            "null",
            "-",
        ]
        detect_proc = subprocess.Popen(detect_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            while detect_proc.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    detect_proc.terminate()
                    try:
                        detect_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        detect_proc.kill()
                        detect_proc.wait(timeout=5)
                    raise JobCancelledError("Stopped by user")
                time.sleep(0.2)
            _, detect_err = detect_proc.communicate()
            if detect_proc.returncode != 0:
                raise RuntimeError(f"ffmpeg vidstabdetect failed: {(detect_err or '').strip()}")
        except Exception:
            trf_path.unlink(missing_ok=True)
            raise

    variant = "fast" if preset == "fast" else "quality"
    if upscalers is None:
        mgr = manager or get_model_manager()
        mgr.unload_all(except_key=f"upscaler:{variant}:")
        if progress_cb is not None:
            progress_cb(stage=f"Loading {preset} video model", current=0, total=meta["est_frames"])
        upscalers = mgr.get_upscalers(variant=variant)

    # Pin NVENC session to the primary GPU running this video so background mode never touches GPU 0.
    nvenc_gpu_index: int | None = None
    first_dev = getattr(upscalers[0], "device", None) if upscalers else None
    if first_dev is not None and getattr(first_dev, "type", None) == "cuda":
        nvenc_gpu_index = first_dev.index if first_dev.index is not None else 0

    dec_filters: list[str] = []
    if trf_path is not None:
        safe_trf = str(trf_path).replace("\\", "/").replace(":", "\\:")
        dec_filters.append(f"vidstabtransform=input='{safe_trf}':smoothing=15:optzoom=1:interpol=bicubic")
    if night_denoise:
        # Clean night ISO grain, temporal shimmer, and mild softness at low input res before SR.
        dec_filters.append(
            "deblock=filter=weak:block=4,"
            "hqdn3d=3:2:5:4,"
            "atadenoise=0a=0.04:0b=0.08:1a=0.04:1b=0.08:2a=0.04:2b=0.08,"
            "unsharp=3:3:0.5:3:3:0.0"
        )
    elif preset == "slow":
        # Clean old compression blocks and temporal grain before SR to minimize flicker.
        dec_filters.append("deblock=filter=weak:block=4,atadenoise=0a=0.03:0b=0.06:1a=0.03:1b=0.06:2a=0.03:2b=0.06")

    dec_cmd = nice_prefix + [ffmpeg, "-v", "error", "-threads", str(ff_threads), "-i", str(src)]
    if dec_filters:
        dec_cmd += ["-filter_threads", str(ff_threads), "-vf", ",".join(dec_filters)]
    dec_cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]

    enc_cmd = nice_prefix + [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        meta["fps_str"],
        "-i",
        "pipe:0",
        "-i",
        str(src),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
    ]
    # Skip slow CPU-only 4K post-filters (atadenoise/hqdn3d at 3840x2160 bottlenecks GPUs to ~4 fps).
    # In 'slow' mode, temporal pre-cleaning already runs on the low-res input stream above (16x faster).
    enc_cmd += _codec_args(codec, preset, gpu_index=nvenc_gpu_index, threads=ff_threads)
    enc_cmd += ["-pix_fmt", "yuv420p"]
    if meta["has_audio"]:
        if meta["audio_codec"] in _MP4_COPYABLE_AUDIO:
            enc_cmd += ["-c:a", "copy"]
        else:
            enc_cmd += ["-c:a", "aac", "-b:a", "192k"]
    enc_cmd += ["-movflags", "+faststart", str(dest)]

    frame_bytes = in_w * in_h * 3
    per_gpu_batch = 8 if max(in_w, in_h) <= 512 else 4
    chunk_limit = per_gpu_batch * len(upscalers)
    est_frames = meta["est_frames"]
    cancel_event = getattr(progress_cb, "cancel_event", None)
    frames_done = 0
    t0 = time.perf_counter()

    dec_err = tempfile.TemporaryFile(mode="w+b")
    enc_err = tempfile.TemporaryFile(mode="w+b")
    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=dec_err)
    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=enc_err)

    stop_flag = threading.Event()
    in_queue: queue.Queue[list[np.ndarray] | None] = queue.Queue(maxsize=3)
    out_queue: queue.Queue[list[np.ndarray] | None] = queue.Queue(maxsize=3)
    io_errors: list[BaseException] = []

    def _reader() -> None:
        assert dec_proc.stdout is not None
        try:
            while not stop_flag.is_set():
                raw_frames: list[np.ndarray] = []
                for _ in range(chunk_limit):
                    if stop_flag.is_set():
                        break
                    buf = dec_proc.stdout.read(frame_bytes)
                    if len(buf) < frame_bytes:
                        break
                    raw_frames.append(np.frombuffer(buf, dtype=np.uint8).reshape((in_h, in_w, 3)))
                if not raw_frames:
                    break
                while not stop_flag.is_set():
                    try:
                        in_queue.put(raw_frames, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            io_errors.append(exc)
            stop_flag.set()
        finally:
            try:
                in_queue.put_nowait(None)
            except queue.Full:
                pass

    def _writer() -> None:
        assert enc_proc.stdin is not None
        try:
            while True:
                if stop_flag.is_set() and out_queue.empty():
                    break
                try:
                    batch = out_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                if batch is None:
                    break
                for frame in batch:
                    enc_proc.stdin.write(memoryview(frame))
        except BaseException as exc:
            io_errors.append(exc)
            stop_flag.set()

    reader_t = threading.Thread(target=_reader, daemon=True, name="vid-reader")
    writer_t = threading.Thread(target=_writer, daemon=True, name="vid-writer")

    try:
        assert dec_proc.stdout is not None and enc_proc.stdin is not None
        reader_t.start()
        writer_t.start()
        with ThreadPoolExecutor(max_workers=len(upscalers)) as pool:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    stop_flag.set()
                    raise JobCancelledError("Stopped by user")
                if io_errors:
                    raise io_errors[0]
                try:
                    raw_frames = in_queue.get(timeout=0.2)
                except queue.Empty:
                    if not reader_t.is_alive() and in_queue.empty():
                        break
                    continue
                if raw_frames is None:
                    break

                if len(upscalers) == 1 or len(raw_frames) == 1:
                    out_frames = upscalers[0].upscale_rgb_frames(raw_frames, (out_w, out_h))
                else:
                    n = len(upscalers)
                    step = (len(raw_frames) + n - 1) // n
                    futs = [
                        pool.submit(upscalers[i].upscale_rgb_frames, raw_frames[i * step : (i + 1) * step], (out_w, out_h))
                        for i in range(n)
                        if raw_frames[i * step : (i + 1) * step]
                    ]
                    out_frames = [frame for f in futs for frame in f.result()]

                while not stop_flag.is_set():
                    if cancel_event is not None and cancel_event.is_set():
                        stop_flag.set()
                        raise JobCancelledError("Stopped by user")
                    try:
                        out_queue.put(out_frames, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                if io_errors:
                    raise io_errors[0]

                frames_done += len(out_frames)
                if progress_cb is not None:
                    progress_cb(
                        stage=f"Upscaling video ({preset}, {len(upscalers)} GPU)",
                        current=frames_done,
                        total=max(est_frames, frames_done),
                    )

        out_queue.put(None)
        reader_t.join(timeout=10)
        writer_t.join(timeout=30)
        if io_errors:
            raise io_errors[0]

        enc_proc.stdin.close()
        dec_rc = dec_proc.wait()
        enc_rc = enc_proc.wait()

        if dec_rc != 0 or enc_rc != 0:
            dec_err.seek(0)
            enc_err.seek(0)
            err_msg = (dec_err.read().decode("utf-8", "ignore") + "\n" + enc_err.read().decode("utf-8", "ignore")).strip()
            dest.unlink(missing_ok=True)
            raise RuntimeError(f"ffmpeg video upscale failed (dec={dec_rc}, enc={enc_rc}): {err_msg}")
    except Exception as exc:
        stop_flag.set()
        for pipe in (dec_proc.stdout, enc_proc.stdin):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        for proc in (dec_proc, enc_proc):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        reader_t.join(timeout=2)
        writer_t.join(timeout=2)
        dest.unlink(missing_ok=True)
        if isinstance(exc, BrokenPipeError):
            dec_err.seek(0)
            enc_err.seek(0)
            err_msg = (dec_err.read().decode("utf-8", "ignore") + "\n" + enc_err.read().decode("utf-8", "ignore")).strip()
            raise RuntimeError(f"ffmpeg video encoder exited early: {err_msg or exc}") from exc
        raise
    finally:
        dec_err.close()
        enc_err.close()
        if trf_path is not None:
            trf_path.unlink(missing_ok=True)

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "input_path": str(src),
        "output_path": str(dest),
        "input_width": in_w,
        "input_height": in_h,
        "output_width": out_w,
        "output_height": out_h,
        "fps": meta["fps"],
        "duration": meta["duration"],
        "frames_processed": frames_done,
        "output_bytes": dest.stat().st_size,
        "preset": preset,
        "codec": codec,
        "mode": mode,
        "stabilized": stabilize,
        "night_denoised": night_denoise,
        "media_type": "video",
        "skipped": False,
        "elapsed_sec": elapsed,
    }


def upscale_video_folder(
    folder_path: Path | str,
    preset: str = "fast",
    mode: str = "4k",
    codec: str = "hevc_nvenc",
    enhance_existing_4k: bool = False,
    stabilize: bool = False,
    night_denoise: bool = False,
    progress_cb: Callable[..., None] | None = None,
    manager: ModelManager | None = None,
    upscalers: list[Any] | None = None,
) -> dict[str, Any]:
    """Batch upscale all videos inside folder_path into <folder>/_upscaled_4k/."""
    root = Path(folder_path).resolve()
    if not root.is_dir():
        raise ValueError(f"Directory does not exist: {root}")

    out_root = root / UPSCALED_DIR_NAME
    out_root.mkdir(parents=True, exist_ok=True)

    video_files = [p for p in iter_files(root, skip_junk_dirs=True) if is_video_file(p)]
    total = len(video_files)
    if progress_cb is not None:
        progress_cb(stage="Scanning videos in folder", current=0, total=total)

    reserved: set[Path] = set()
    tag = f"{mode}_{preset}"
    work_pairs: list[tuple[Path, Path]] = []
    for src in video_files:
        rel = src.relative_to(root)
        cand = (out_root / rel).with_name(f"{rel.stem}_{tag}.mp4")
        work_pairs.append((src, unique_path(cand, reserved)))

    mgr = manager or get_model_manager()
    cancel_event = getattr(progress_cb, "cancel_event", None)
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    t0 = time.perf_counter()

    for idx, (src, dest) in enumerate(work_pairs, start=1):
        if cancel_event is not None and cancel_event.is_set():
            break

        def _vid_progress(**fields: Any) -> None:
            if progress_cb is None:
                return
            sub_stage = fields.get("stage", "Upscaling video")
            sub_cur = fields.get("current", 0)
            sub_tot = fields.get("total", 0)
            frame_info = f" · frame {sub_cur}/{sub_tot}" if sub_tot else ""
            progress_cb(
                stage=f"Video {idx}/{total}: {src.name} ({sub_stage}{frame_info})",
                current=idx - 1,
                total=total,
            )

        if cancel_event is not None:
            _vid_progress.cancel_event = cancel_event  # type: ignore[attr-defined]
            _vid_progress.is_cancelled = cancel_event.is_set  # type: ignore[attr-defined]

        try:
            res = upscale_video(
                src,
                output_path=dest,
                preset=preset,
                mode=mode,
                codec=codec,
                enhance_existing_4k=enhance_existing_4k,
                stabilize=stabilize,
                night_denoise=night_denoise,
                progress_cb=_vid_progress,
                manager=mgr,
                upscalers=upscalers,
            )
            results.append(res)
        except JobCancelledError:
            break
        except Exception as exc:
            errors.append({"path": str(src), "error": str(exc)})

        if progress_cb is not None:
            progress_cb(stage=f"Completed video {idx}/{total}: {src.name}", current=idx, total=total)

    skipped_count = sum(1 for r in results if r.get("skipped"))
    upscaled_count = len(results) - skipped_count
    return {
        "folder_path": str(root),
        "output_dir": str(out_root),
        "total_videos": total,
        "upscaled_count": upscaled_count,
        "skipped_count": skipped_count,
        "error_count": len(errors),
        "cancelled": bool(cancel_event is not None and cancel_event.is_set()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "results": results,
        "errors": errors,
    }

"""Option 3: 4K image upscaling workflows (single path, uploaded image, and batch folder)."""

from __future__ import annotations

import queue
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from app.config import DEBLURRED_DIR_NAME, OUTPUTS_DIR, UPSCALED_DIR_NAME
from app.media import is_image_file, iter_files, probe_image, unique_path
from app.models.manager import ModelManager, get_model_manager
from app.services.jobs import JobCancelledError

_FORMAT_EXT = {
    "png": ".png",
    "jpg": ".jpg",
    "jpeg": ".jpg",
    "webp": ".webp",
}


def _resolve_ext(output_format: str) -> str:
    fmt = output_format.strip().lower().lstrip(".")
    if fmt not in _FORMAT_EXT:
        raise ValueError(f"Unsupported output format: {output_format}")
    return _FORMAT_EXT[fmt]


_VALID_BLUR_MODES = frozenset({"off", "auto", "always", "diffusion"})


def upscale_single_file(
    input_path: Path | str,
    output_path: Path | str | None = None,
    mode: str = "4k",
    output_format: str = "png",
    enhance_existing_4k: bool = True,
    manager: ModelManager | None = None,
    upscaler: Any | None = None,
    variant: str = "quality",
    blur_correction: str = "off",
    deblur_upscaler: Any | None = None,
    restore_faces: bool = False,
    face_restorer: Any | None = None,
    diffusion_getter: Any | None = None,
) -> dict[str, Any]:
    """Upscale or deblur one image file via spandrel (+ optional GFPGAN faces & Diffusion Rescue)."""
    if blur_correction not in _VALID_BLUR_MODES:
        raise ValueError("blur_correction must be 'off', 'auto', 'always', or 'diffusion'")
    src = Path(input_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input image not found: {src}")

    dims = probe_image(src)
    if dims is None:
        raise ValueError(f"File is corrupt or not a supported image: {src}")
    orig_w, orig_h = dims

    is_deblur = variant == "deblur"
    effective_mode = "1x" if is_deblur else mode
    # In standalone Fix Blurry Image mode, 'off' defaults to 'auto' so heavy blur routes to Step 2 Diffusion.
    effective_blur = ("auto" if blur_correction == "off" else blur_correction) if is_deblur else blur_correction
    ext = _resolve_ext(output_format)
    suffix_tag = "deblurred" if is_deblur else ("4x" if effective_mode == "4x" else "4k")
    if output_path is None:
        dest_dir = OUTPUTS_DIR / ("deblurred" if is_deblur else "upscaled_4k")
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = unique_path(dest_dir / f"{src.stem}_{suffix_tag}{ext}")
    else:
        dest = Path(output_path).resolve()

    if effective_mode == "4k" and not enhance_existing_4k and max(orig_w, orig_h) >= 3840:
        return {
            "input_path": str(src),
            "output_path": None,
            "input_width": orig_w,
            "input_height": orig_h,
            "output_width": orig_w,
            "output_height": orig_h,
            "skipped": True,
            "reason": "Already >= 4K resolution (3840px+)",
            "elapsed_sec": 0.0,
        }

    mgr = manager or get_model_manager()
    multi_stage = effective_blur != "off" or restore_faces
    if upscaler is None:
        keep_prefix = "upscaler:" if multi_stage else f"upscaler:{variant}:"
        mgr.unload_all(except_key=keep_prefix)
        upscaler = mgr.get_upscaler(variant=variant)
    dev = getattr(upscaler, "device", None)
    if not is_deblur and effective_blur in {"auto", "always"} and deblur_upscaler is None:
        deblur_upscaler = mgr.get_upscaler(device=dev, variant="deblur")
    if restore_faces and face_restorer is None:
        face_restorer = mgr.get_face_restorer(device=dev)
    if effective_blur in {"auto", "diffusion"} and diffusion_getter is None and hasattr(mgr, "get_diffusion_rescuer"):
        diffusion_getter = lambda: mgr.get_diffusion_rescuer(device=dev)

    t0 = time.perf_counter()
    extra_kwargs: dict[str, Any] = {}
    if effective_blur != "off" or face_restorer is not None:
        extra_kwargs = {
            "deblur_upscaler": deblur_upscaler,
            "blur_correction": effective_blur,
            "diffusion_getter": diffusion_getter,
            "face_restorer": face_restorer,
        }
    res = upscaler.upscale_image(
        src,
        dest,
        mode=effective_mode,
        target_long_edge=3840,
        output_format=output_format,
        **extra_kwargs,
    )
    res["media_type"] = "image"
    res["skipped"] = False
    res["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    return res


def upscale_uploaded_bytes(
    filename: str,
    content: bytes,
    mode: str = "4k",
    output_format: str = "png",
    enhance_existing_4k: bool = True,
    manager: ModelManager | None = None,
    variant: str = "quality",
    blur_correction: str = "off",
    restore_faces: bool = False,
) -> dict[str, Any]:
    """Persist uploaded image bytes under OUTPUTS_DIR/uploads and return upscale/deblur metadata."""
    safe_name = Path(filename or "upload.png").name
    uploads_dir = OUTPUTS_DIR / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    saved_input = uploads_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
    saved_input.write_bytes(content)

    if probe_image(saved_input) is None:
        saved_input.unlink(missing_ok=True)
        raise ValueError("Uploaded file is corrupt or not a supported image format")

    return upscale_single_file(
        saved_input,
        mode=mode,
        output_format=output_format,
        enhance_existing_4k=enhance_existing_4k,
        manager=manager,
        variant=variant,
        blur_correction=blur_correction,
        restore_faces=restore_faces,
    )


def _active_devices_for(mgr: Any) -> list[Any]:
    if hasattr(mgr, "get_active_devices"):
        return list(mgr.get_active_devices())
    devs = getattr(mgr, "devices", None)
    if devs:
        return list(devs)
    return [None]


def _file_size_safe(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def _run_media_queue(
    root: Path,
    out_root: Path,
    work_items: list[tuple[str, Path, Path, int]],
    *,
    mode: str,
    output_format: str,
    enhance_existing_4k: bool,
    variant: str,
    blur_correction: str,
    restore_faces: bool,
    video_preset: str,
    video_codec: str,
    stabilize: bool,
    night_denoise: bool,
    stage_label: str,
    progress_cb: Callable[..., None] | None,
    mgr: Any,
    preloaded_img_upscalers: list[Any] | None = None,
) -> dict[str, Any]:
    """Dynamic LPT shared work-stealing queue across all active GPUs (zero idle tail)."""
    from app.services.video_upscale import upscale_video

    cancel_event = getattr(progress_cb, "cancel_event", None)
    t0 = time.perf_counter()
    total_images = sum(1 for k, _, _, _ in work_items if k == "image")
    total_videos = sum(1 for k, _, _, _ in work_items if k == "video")
    total = len(work_items)

    if total == 0:
        return {
            "folder_path": str(root),
            "output_dir": str(out_root),
            "total_images": 0,
            "total_videos": 0,
            "upscaled_count": 0,
            "deblurred_count": 0,
            "diffusion_count": 0,
            "faces_restored_total": 0,
            "skipped_count": 0,
            "error_count": 0,
            "cancelled": bool(cancel_event is not None and cancel_event.is_set()),
            "elapsed_sec": 0.0,
            "results": [],
            "errors": [],
        }

    if progress_cb is not None:
        progress_cb(stage=stage_label, current=0, total=total)

    is_deblur = variant == "deblur"
    effective_blur = ("auto" if blur_correction == "off" else blur_correction) if is_deblur else blur_correction
    vid_variant = "fast" if video_preset == "fast" else "quality"

    if preloaded_img_upscalers is not None:
        worker_slots: list[tuple[Any, Any | None]] = [
            (getattr(up, "device", None), up) for up in preloaded_img_upscalers
        ]
    else:
        mgr.unload_all(except_key="upscaler:")
        active_devs = _active_devices_for(mgr)
        worker_slots = [(dev, None) for dev in active_devs]

    # LPT (Longest Processing Time First): videos before photos, largest files first.
    ordered = sorted(work_items, key=lambda item: (0 if item[0] == "video" else 1, -item[3]))
    work_q: queue.Queue[tuple[str, Path, Path, int]] = queue.Queue()
    for item in ordered:
        work_q.put(item)

    num_workers = min(max(1, len(worker_slots)), total)
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    lock = threading.Lock()
    done = 0

    def _gpu_worker(dev: Any, preloaded_img: Any | None) -> None:
        nonlocal done
        img_up = preloaded_img
        deblur_up: Any | None = None
        face_up: Any | None = None
        vid_up: Any | None = None
        diff_getter = (
            (lambda d=dev: mgr.get_diffusion_rescuer(device=d))
            if (effective_blur in {"auto", "diffusion"} and hasattr(mgr, "get_diffusion_rescuer"))
            else None
        )

        while True:
            if cancel_event is not None and cancel_event.is_set():
                break
            try:
                kind, src, dest, _ = work_q.get_nowait()
            except queue.Empty:
                break

            res: dict[str, Any] | None = None
            err: dict[str, str] | None = None
            try:
                if kind == "video":
                    if vid_up is None:
                        vid_up = mgr.get_upscaler(device=dev, variant=vid_variant)

                    def _vid_cb(**fields: Any) -> None:
                        if progress_cb is None:
                            return
                        with lock:
                            cur_done = done
                        sub_cur = fields.get("current", 0)
                        sub_tot = fields.get("total", 0)
                        frame_txt = f" · frame {sub_cur}/{sub_tot}" if sub_tot else ""
                        progress_cb(
                            stage=f"{stage_label} ({num_workers} GPU): {src.name}{frame_txt}",
                            current=cur_done,
                            total=total,
                        )

                    if cancel_event is not None:
                        _vid_cb.cancel_event = cancel_event  # type: ignore[attr-defined]
                        _vid_cb.is_cancelled = cancel_event.is_set  # type: ignore[attr-defined]

                    res = upscale_video(
                        src,
                        output_path=dest,
                        preset=video_preset,
                        mode=mode if mode in {"4k", "4x"} else "4k",
                        codec=video_codec,
                        enhance_existing_4k=enhance_existing_4k,
                        stabilize=stabilize,
                        night_denoise=night_denoise,
                        progress_cb=_vid_cb,
                        manager=mgr,
                        upscalers=[vid_up],
                    )
                    res.setdefault("media_type", "video")
                else:
                    if img_up is None:
                        img_up = mgr.get_upscaler(device=dev, variant=variant)
                    if not is_deblur and effective_blur in {"auto", "always"} and deblur_up is None:
                        deblur_up = mgr.get_upscaler(device=dev, variant="deblur")
                    if restore_faces and face_up is None:
                        face_up = mgr.get_face_restorer(device=dev)

                    res = upscale_single_file(
                        src,
                        output_path=dest,
                        mode=mode,
                        output_format=output_format,
                        enhance_existing_4k=enhance_existing_4k,
                        manager=mgr,
                        upscaler=img_up,
                        variant=variant,
                        blur_correction=effective_blur,
                        deblur_upscaler=deblur_up,
                        restore_faces=restore_faces,
                        face_restorer=face_up,
                        diffusion_getter=diff_getter,
                    )
                    res.setdefault("media_type", "image")
            except JobCancelledError:
                break
            except Exception as exc:
                err = {"path": str(src), "error": str(exc)}

            with lock:
                if res is not None:
                    results.append(res)
                if err is not None:
                    errors.append(err)
                done += 1
                cur = done
            if progress_cb is not None:
                progress_cb(stage=f"{stage_label} ({num_workers} GPU)", current=cur, total=total)

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futs = [pool.submit(_gpu_worker, dev, up) for dev, up in worker_slots[:num_workers]]
        for f in futs:
            f.result()

    results.sort(key=lambda r: r["input_path"])
    skipped_count = sum(1 for r in results if r.get("skipped"))
    upscaled_count = len(results) - skipped_count
    deblurred_count = sum(1 for r in results if r.get("deblurred"))
    diffusion_count = sum(1 for r in results if r.get("blur_action") == "diffusion")
    faces_restored_total = sum(int(r.get("faces_restored", 0)) for r in results)

    return {
        "folder_path": str(root),
        "output_dir": str(out_root),
        "total_images": total_images,
        "total_videos": total_videos,
        "upscaled_count": upscaled_count,
        "deblurred_count": deblurred_count,
        "diffusion_count": diffusion_count,
        "faces_restored_total": faces_restored_total,
        "skipped_count": skipped_count,
        "error_count": len(errors),
        "cancelled": bool(cancel_event is not None and cancel_event.is_set()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "results": results,
        "errors": errors,
    }


def upscale_folder(
    folder_path: Path | str,
    mode: str = "4k",
    output_format: str = "png",
    enhance_existing_4k: bool = False,
    progress_cb: Callable[..., None] | None = None,
    manager: ModelManager | None = None,
    variant: str = "quality",
    blur_correction: str = "off",
    restore_faces: bool = False,
    upscalers: list[Any] | None = None,
) -> dict[str, Any]:
    """Batch upscale or deblur all images inside folder_path into _upscaled_4k/ or _deblurred/."""
    if blur_correction not in _VALID_BLUR_MODES:
        raise ValueError("blur_correction must be 'off', 'auto', 'always', or 'diffusion'")
    root = Path(folder_path).resolve()
    if not root.is_dir():
        raise ValueError(f"Directory does not exist: {root}")

    is_deblur = variant == "deblur"
    ext = _resolve_ext(output_format)
    out_root = root / (DEBLURRED_DIR_NAME if is_deblur else UPSCALED_DIR_NAME)
    out_root.mkdir(parents=True, exist_ok=True)

    image_files = [p for p in iter_files(root, skip_junk_dirs=True) if is_image_file(p)]
    reserved: set[Path] = set()
    work_items: list[tuple[str, Path, Path, int]] = []
    for src in image_files:
        rel = src.relative_to(root)
        cand = (out_root / rel).with_suffix(ext)
        if cand.resolve() == src.resolve():
            cand = cand.with_name(f"{cand.stem}_{'deblurred' if is_deblur else '4k'}{cand.suffix}")
        work_items.append(("image", src, unique_path(cand, reserved), _file_size_safe(src)))

    mgr = manager or get_model_manager()
    stage_label = "Fixing blurry images" if is_deblur else "Upscaling images to 4K"
    return _run_media_queue(
        root,
        out_root,
        work_items,
        mode=mode,
        output_format=output_format,
        enhance_existing_4k=enhance_existing_4k,
        variant=variant,
        blur_correction=blur_correction,
        restore_faces=restore_faces,
        video_preset="fast",
        video_codec="hevc_nvenc",
        stabilize=False,
        night_denoise=False,
        stage_label=stage_label,
        progress_cb=progress_cb,
        mgr=mgr,
        preloaded_img_upscalers=upscalers,
    )


def upscale_media_folder(
    folder_path: Path | str,
    mode: str = "4k",
    output_format: str = "png",
    enhance_existing_4k: bool = False,
    blur_correction: str = "off",
    restore_faces: bool = False,
    video_preset: str = "fast",
    video_codec: str = "hevc_nvenc",
    stabilize: bool = False,
    night_denoise: bool = False,
    progress_cb: Callable[..., None] | None = None,
    manager: ModelManager | None = None,
) -> dict[str, Any]:
    """Auto-detect photos and videos inside folder_path and schedule them dynamically across all active GPUs."""
    from app.services.video_upscale import is_video_file, upscale_video_folder

    if blur_correction not in _VALID_BLUR_MODES:
        raise ValueError("blur_correction must be 'off', 'auto', 'always', or 'diffusion'")
    root = Path(folder_path).resolve()
    if not root.is_dir():
        raise ValueError(f"Directory does not exist: {root}")

    all_files = iter_files(root, skip_junk_dirs=True)
    image_files = [p for p in all_files if is_image_file(p)]
    video_files = [p for p in all_files if is_video_file(p)]
    mgr = manager or get_model_manager()

    # Video-only fast path: all active GPUs collaborate frame-by-frame on each video.
    if not image_files and video_files:
        vid_res = upscale_video_folder(
            root,
            preset=video_preset,
            mode=mode if mode in {"4k", "4x"} else "4k",
            codec=video_codec,
            enhance_existing_4k=enhance_existing_4k,
            stabilize=stabilize,
            night_denoise=night_denoise,
            progress_cb=progress_cb,
            manager=mgr,
        )
        vid_res["total_images"] = 0
        vid_res["deblurred_count"] = 0
        vid_res["diffusion_count"] = 0
        vid_res["faces_restored_total"] = 0
        return vid_res

    ext = _resolve_ext(output_format)
    out_root = root / UPSCALED_DIR_NAME
    out_root.mkdir(parents=True, exist_ok=True)
    reserved: set[Path] = set()
    work_items: list[tuple[str, Path, Path, int]] = []

    for src in image_files:
        rel = src.relative_to(root)
        cand = (out_root / rel).with_suffix(ext)
        if cand.resolve() == src.resolve():
            cand = cand.with_name(f"{cand.stem}_4k{cand.suffix}")
        work_items.append(("image", src, unique_path(cand, reserved), _file_size_safe(src)))

    vid_mode = mode if mode in {"4k", "4x"} else "4k"
    vid_tag = f"{vid_mode}_{video_preset}"
    for src in video_files:
        rel = src.relative_to(root)
        cand = (out_root / rel).with_name(f"{rel.stem}_{vid_tag}.mp4")
        work_items.append(("video", src, unique_path(cand, reserved), _file_size_safe(src)))

    return _run_media_queue(
        root,
        out_root,
        work_items,
        mode=mode,
        output_format=output_format,
        enhance_existing_4k=enhance_existing_4k,
        variant="quality",
        blur_correction=blur_correction,
        restore_faces=restore_faces,
        video_preset=video_preset,
        video_codec=video_codec,
        stabilize=stabilize,
        night_denoise=night_denoise,
        stage_label="Auto 4K (Dynamic GPU Queue)",
        progress_cb=progress_cb,
        mgr=mgr,
    )

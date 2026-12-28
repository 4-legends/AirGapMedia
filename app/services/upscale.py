"""Option 3: 4K image upscaling workflows (single path, uploaded image, and batch folder)."""

from __future__ import annotations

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
    effective_blur = ("auto" if blur_correction == "off" else blur_correction) if is_deblur else blur_correction
    ext = _resolve_ext(output_format)
    out_root = root / (DEBLURRED_DIR_NAME if is_deblur else UPSCALED_DIR_NAME)
    out_root.mkdir(parents=True, exist_ok=True)

    image_files = [p for p in iter_files(root, skip_junk_dirs=True) if is_image_file(p)]
    total = len(image_files)
    stage_label = "Fixing blurry images" if is_deblur else "Upscaling images to 4K"
    if progress_cb is not None:
        progress_cb(stage=stage_label, current=0, total=total)

    mgr = manager or get_model_manager()
    if upscalers is None:
        multi_stage = effective_blur != "off" or restore_faces
        keep_prefix = "upscaler:" if multi_stage else f"upscaler:{variant}:"
        mgr.unload_all(except_key=keep_prefix)
        upscalers = mgr.get_upscalers(variant=variant)
    deblur_upscalers = (
        [mgr.get_upscaler(device=getattr(u, "device", None), variant="deblur") for u in upscalers]
        if (not is_deblur and effective_blur in {"auto", "always"})
        else [None] * len(upscalers)
    )
    face_restorers = (
        [mgr.get_face_restorer(device=getattr(u, "device", None)) for u in upscalers]
        if restore_faces
        else [None] * len(upscalers)
    )
    cancel_event = getattr(progress_cb, "cancel_event", None)
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    lock = threading.Lock()
    done = 0
    t0 = time.perf_counter()

    # Pre-assign unique destination paths sequentially so stem collisions (e.g. IMG_001.heic + IMG_001.jpg)
    # never race across dual-GPU worker threads.
    reserved: set[Path] = set()
    work_pairs: list[tuple[Path, Path]] = []
    for src in image_files:
        rel = src.relative_to(root)
        cand = (out_root / rel).with_suffix(ext)
        if cand.resolve() == src.resolve():
            cand = cand.with_name(f"{cand.stem}_{'deblurred' if is_deblur else '4k'}{cand.suffix}")
        work_pairs.append((src, unique_path(cand, reserved)))

    def _worker(
        upscaler: Any,
        deblur_up: Any | None,
        face_up: Any | None,
        shard: list[tuple[Path, Path]],
    ) -> None:
        nonlocal done
        dev = getattr(upscaler, "device", None)
        diff_getter = (
            (lambda d=dev: mgr.get_diffusion_rescuer(device=d))
            if (effective_blur in {"auto", "diffusion"} and hasattr(mgr, "get_diffusion_rescuer"))
            else None
        )
        for src, dest in shard:
            if cancel_event is not None and cancel_event.is_set():
                break
            res: dict[str, Any] | None = None
            err: dict[str, str] | None = None
            try:
                res = upscale_single_file(
                    src,
                    output_path=dest,
                    mode=mode,
                    output_format=output_format,
                    enhance_existing_4k=enhance_existing_4k,
                    manager=mgr,
                    upscaler=upscaler,
                    variant=variant,
                    blur_correction=effective_blur,
                    deblur_upscaler=deblur_up,
                    restore_faces=restore_faces,
                    face_restorer=face_up,
                    diffusion_getter=diff_getter,
                )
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
                progress_cb(stage=f"{stage_label} ({len(upscalers)} GPU)", current=cur, total=total)

    # One worker thread per GPU, each with its own model replicas.
    shards = [work_pairs[i :: len(upscalers)] for i in range(len(upscalers))]
    with ThreadPoolExecutor(max_workers=len(upscalers)) as pool:
        futs = [
            pool.submit(_worker, up, deb, face, shard)
            for up, deb, face, shard in zip(upscalers, deblur_upscalers, face_restorers, shards)
            if shard
        ]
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
        "total_images": total,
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
    """Auto-detect photos and videos inside folder_path and run each through its optimal 4K pipeline."""
    from app.services.video_upscale import is_video_file, upscale_video_folder

    root = Path(folder_path).resolve()
    if not root.is_dir():
        raise ValueError(f"Directory does not exist: {root}")

    all_files = iter_files(root, skip_junk_dirs=True)
    img_count = sum(1 for p in all_files if is_image_file(p))
    vid_count = sum(1 for p in all_files if is_video_file(p))
    has_images = img_count > 0
    has_videos = vid_count > 0
    cancel_event = getattr(progress_cb, "cancel_event", None)
    t0 = time.perf_counter()

    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    total_images = 0
    total_videos = 0
    deblurred_count = 0
    diffusion_count = 0
    faces_restored_total = 0

    mgr = manager or get_model_manager()
    devices = getattr(mgr, "devices", [])

    # When a folder has BOTH photos and videos on a multi-GPU host, split GPUs to run both simultaneously!
    if has_images and has_videos and len(devices) >= 2:
        mgr.unload_all(except_key="upscaler:")
        img_devs = devices[::2]
        vid_devs = devices[1::2]
        vid_variant = "fast" if video_preset == "fast" else "quality"
        img_upscalers = [mgr.get_upscaler(device=d, variant="quality") for d in img_devs]
        vid_upscalers = [mgr.get_upscaler(device=d, variant=vid_variant) for d in vid_devs]

        prog_lock = threading.Lock()
        prog_state = {"img_cur": 0, "vid_cur": 0}
        grand_total = img_count + vid_count

        def _make_sub_cb(kind: str) -> Callable[..., None]:
            def _cb(**fields: Any) -> None:
                if progress_cb is None:
                    return
                with prog_lock:
                    if "current" in fields:
                        prog_state[f"{kind}_cur"] = int(fields["current"])
                    cur = prog_state["img_cur"] + prog_state["vid_cur"]
                    stage = (
                        f"Parallel 4K ({len(devices)} GPUs): "
                        f"Photos {prog_state['img_cur']}/{img_count} · Videos {prog_state['vid_cur']}/{vid_count}"
                    )
                progress_cb(stage=stage, current=cur, total=grand_total)

            if cancel_event is not None:
                _cb.cancel_event = cancel_event  # type: ignore[attr-defined]
                _cb.is_cancelled = cancel_event.is_set  # type: ignore[attr-defined]
            return _cb

        with ThreadPoolExecutor(max_workers=2) as pool:
            img_fut = pool.submit(
                upscale_folder,
                root,
                mode=mode,
                output_format=output_format,
                enhance_existing_4k=enhance_existing_4k,
                progress_cb=_make_sub_cb("img"),
                manager=mgr,
                variant="quality",
                blur_correction=blur_correction,
                restore_faces=restore_faces,
                upscalers=img_upscalers,
            )
            vid_fut = pool.submit(
                upscale_video_folder,
                root,
                preset=video_preset,
                mode=mode if mode in {"4k", "4x"} else "4k",
                codec=video_codec,
                enhance_existing_4k=enhance_existing_4k,
                stabilize=stabilize,
                night_denoise=night_denoise,
                progress_cb=_make_sub_cb("vid"),
                manager=mgr,
                upscalers=vid_upscalers,
            )
            img_res = img_fut.result()
            vid_res = vid_fut.result()

        total_images = img_res["total_images"]
        deblurred_count = img_res["deblurred_count"]
        diffusion_count = img_res["diffusion_count"]
        faces_restored_total = img_res["faces_restored_total"]
        for r in img_res["results"]:
            r.setdefault("media_type", "image")
            results.append(r)
        errors.extend(img_res["errors"])

        total_videos = vid_res["total_videos"]
        for r in vid_res["results"]:
            r.setdefault("media_type", "video")
            results.append(r)
        errors.extend(vid_res["errors"])
    else:
        if has_images:
            img_res = upscale_folder(
                root,
                mode=mode,
                output_format=output_format,
                enhance_existing_4k=enhance_existing_4k,
                progress_cb=progress_cb,
                manager=mgr,
                variant="quality",
                blur_correction=blur_correction,
                restore_faces=restore_faces,
            )
            total_images = img_res["total_images"]
            deblurred_count = img_res["deblurred_count"]
            diffusion_count = img_res["diffusion_count"]
            faces_restored_total = img_res["faces_restored_total"]
            for r in img_res["results"]:
                r.setdefault("media_type", "image")
                results.append(r)
            errors.extend(img_res["errors"])

        if has_videos and not (cancel_event is not None and cancel_event.is_set()):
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
            total_videos = vid_res["total_videos"]
            for r in vid_res["results"]:
                r.setdefault("media_type", "video")
                results.append(r)
            errors.extend(vid_res["errors"])

    skipped_count = sum(1 for r in results if r.get("skipped"))
    upscaled_count = len(results) - skipped_count
    return {
        "folder_path": str(root),
        "output_dir": str(root / UPSCALED_DIR_NAME),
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

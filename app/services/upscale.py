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
) -> dict[str, Any]:
    """Upscale or deblur one image file via spandrel without overwriting the original."""
    if blur_correction not in {"off", "auto", "always"}:
        raise ValueError("blur_correction must be 'off', 'auto', or 'always'")
    src = Path(input_path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Input image not found: {src}")

    dims = probe_image(src)
    if dims is None:
        raise ValueError(f"File is corrupt or not a supported image: {src}")
    orig_w, orig_h = dims

    is_deblur = variant == "deblur"
    effective_mode = "1x" if is_deblur else mode
    effective_blur = "off" if is_deblur else blur_correction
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
    if upscaler is None:
        keep_prefix = "upscaler:" if effective_blur != "off" else f"upscaler:{variant}:"
        mgr.unload_all(except_key=keep_prefix)
        upscaler = mgr.get_upscaler(variant=variant)
    if effective_blur != "off" and deblur_upscaler is None:
        deblur_upscaler = mgr.get_upscaler(device=getattr(upscaler, "device", None), variant="deblur")

    t0 = time.perf_counter()
    extra_kwargs: dict[str, Any] = {}
    if effective_blur != "off":
        extra_kwargs = {"deblur_upscaler": deblur_upscaler, "blur_correction": effective_blur}
    res = upscaler.upscale_image(
        src,
        dest,
        mode=effective_mode,
        target_long_edge=3840,
        output_format=output_format,
        **extra_kwargs,
    )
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
) -> dict[str, Any]:
    """Batch upscale or deblur all images inside folder_path into _upscaled_4k/ or _deblurred/."""
    if blur_correction not in {"off", "auto", "always"}:
        raise ValueError("blur_correction must be 'off', 'auto', or 'always'")
    root = Path(folder_path).resolve()
    if not root.is_dir():
        raise ValueError(f"Directory does not exist: {root}")

    is_deblur = variant == "deblur"
    effective_blur = "off" if is_deblur else blur_correction
    ext = _resolve_ext(output_format)
    out_root = root / (DEBLURRED_DIR_NAME if is_deblur else UPSCALED_DIR_NAME)
    out_root.mkdir(parents=True, exist_ok=True)

    image_files = [p for p in iter_files(root, skip_junk_dirs=True) if is_image_file(p)]
    total = len(image_files)
    stage_label = "Fixing blurry images" if is_deblur else "Upscaling images to 4K"
    if progress_cb is not None:
        progress_cb(stage=stage_label, current=0, total=total)

    mgr = manager or get_model_manager()
    keep_prefix = "upscaler:" if effective_blur != "off" else f"upscaler:{variant}:"
    mgr.unload_all(except_key=keep_prefix)
    upscalers = mgr.get_upscalers(variant=variant)
    deblur_upscalers = mgr.get_upscalers(variant="deblur") if effective_blur != "off" else [None] * len(upscalers)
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

    def _worker(upscaler: Any, deblur_up: Any | None, shard: list[tuple[Path, Path]]) -> None:
        nonlocal done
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

    # One worker thread per GPU, each with its own RealESRGAN replica.
    shards = [work_pairs[i :: len(upscalers)] for i in range(len(upscalers))]
    with ThreadPoolExecutor(max_workers=len(upscalers)) as pool:
        futs = [
            pool.submit(_worker, up, deb, shard)
            for up, deb, shard in zip(upscalers, deblur_upscalers, shards)
            if shard
        ]
        for f in futs:
            f.result()

    results.sort(key=lambda r: r["input_path"])
    skipped_count = sum(1 for r in results if r.get("skipped"))
    upscaled_count = len(results) - skipped_count
    deblurred_count = sum(1 for r in results if r.get("deblurred"))

    return {
        "folder_path": str(root),
        "output_dir": str(out_root),
        "total_images": total,
        "upscaled_count": upscaled_count,
        "deblurred_count": deblurred_count,
        "skipped_count": skipped_count,
        "error_count": len(errors),
        "cancelled": bool(cancel_event is not None and cancel_event.is_set()),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "results": results,
        "errors": errors,
    }

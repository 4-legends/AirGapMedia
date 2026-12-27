"""FastAPI application and local API endpoints for triage, duplicates, 4K upscaling, and quarantine."""

from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import OUTPUTS_DIR, STATIC_DIR
from app.media import is_path_within, load_image_rgb, make_thumbnail_bytes
from app.models.manager import get_model_manager
from app.quarantine import (
    list_quarantine,
    move_to_quarantine,
    purge_quarantine,
    restore_from_quarantine,
)
from app.services.duplicates import recluster_cached, scan_duplicates
from app.services.jobs import JobBusyError, get_job_store
from app.services.triage import scan_backup
from app.services.upscale import upscale_folder, upscale_single_file, upscale_uploaded_bytes
from app.services.video_upscale import is_video_file, upscale_video

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="AirGapMedia", version="0.1.0")

_ROOTS_LOCK = threading.Lock()
_ALLOWED_ROOTS: set[Path] = {OUTPUTS_DIR.resolve()}


@app.exception_handler(JobBusyError)
async def _job_busy_handler(_request: Any, exc: JobBusyError) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": str(exc)})


async def _run_exclusive(kind: str, fn: Any, *args: Any) -> Any:
    """Run a synchronous heavy operation under the global one-task-at-a-time lock."""
    def _wrapped() -> Any:
        with get_job_store().exclusive_task(kind):
            return fn(*args)

    return await run_in_threadpool(_wrapped)


def register_allowed_root(path: Path) -> Path:
    resolved = path.resolve()
    with _ROOTS_LOCK:
        _ALLOWED_ROOTS.add(resolved)
    return resolved


def get_allowed_roots() -> list[Path]:
    with _ROOTS_LOCK:
        return list(_ALLOWED_ROOTS)


def _require_dir(raw_path: str) -> Path:
    p = Path(raw_path).expanduser()
    if not p.is_dir():
        raise HTTPException(status_code=400, detail=f"Directory does not exist: {raw_path}")
    return register_allowed_root(p)


class TriageScanRequest(BaseModel):
    root_dir: str
    run_ai_vision: bool = True


class DuplicateScanRequest(BaseModel):
    root_dir: str
    threshold: float = Field(default=0.88, ge=0.50, le=0.995)


class UpscalePathRequest(BaseModel):
    path: str
    mode: str = Field(default="4k", pattern="^(4k|4x|1x)$")
    output_format: str = Field(default="png", pattern="^(png|jpg|jpeg|webp)$")
    enhance_existing_4k: bool = False
    variant: str = Field(default="quality", pattern="^(quality|deblur)$")


class UpscaleVideoRequest(BaseModel):
    path: str
    preset: str = Field(default="fast", pattern="^(fast|slow)$")
    mode: str = Field(default="4k", pattern="^(4k|4x)$")
    codec: str = Field(default="hevc_nvenc", pattern="^(hevc_nvenc|h264_nvenc|libx264)$")
    enhance_existing_4k: bool = False


class QuarantineMoveRequest(BaseModel):
    root_dir: str
    paths: list[str]
    reasons: dict[str, str] | list[str] | None = None
    categories: dict[str, str] | list[str] | None = None


class QuarantineRestoreRequest(BaseModel):
    root_dir: str
    entry_ids: list[str] | None = None
    category: str | None = None
    restore_all: bool = False


class QuarantinePurgeRequest(BaseModel):
    root_dir: str
    entry_ids: list[str] | None = None
    category: str | None = None
    confirm: bool = False


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    return get_model_manager().get_system_status()


@app.get("/api/jobs/{job_id}")
async def api_job_status(job_id: str) -> dict[str, Any]:
    job = get_job_store().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id: {job_id}")
    return job


@app.post("/api/jobs/cancel")
async def api_cancel_active_job() -> dict[str, Any]:
    job = get_job_store().request_cancel(None)
    if job is None:
        raise HTTPException(status_code=404, detail="No active task to stop")
    return job


@app.post("/api/jobs/{job_id}/cancel")
async def api_cancel_job(job_id: str) -> dict[str, Any]:
    job = get_job_store().request_cancel(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Unknown job_id: {job_id}")
    return job


@app.post("/api/triage/scan")
async def api_triage_scan(req: TriageScanRequest) -> dict[str, Any]:
    root = _require_dir(req.root_dir)
    job = get_job_store().run_in_background(
        "triage",
        lambda cb: scan_backup(root, run_ai_vision=req.run_ai_vision, progress_cb=cb),
    )
    return job


@app.post("/api/duplicates/scan")
async def api_duplicates_scan(req: DuplicateScanRequest) -> dict[str, Any]:
    root = _require_dir(req.root_dir)
    job = get_job_store().run_in_background(
        "duplicates",
        lambda cb: scan_duplicates(root, threshold=req.threshold, progress_cb=cb),
    )
    return job


@app.post("/api/duplicates/recluster")
async def api_duplicates_recluster(req: DuplicateScanRequest) -> dict[str, Any]:
    root = _require_dir(req.root_dir)
    try:
        return await _run_exclusive("recluster", recluster_cached, root, req.threshold)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/upscale/upload")
async def api_upscale_upload(
    file: UploadFile = File(...),
    mode: str = Form("4k"),
    output_format: str = Form("png"),
    enhance_existing_4k: bool = Form(True),
    variant: str = Form("quality"),
) -> dict[str, Any]:
    if mode not in {"4k", "4x", "1x"}:
        raise HTTPException(status_code=400, detail="mode must be '4k', '4x', or '1x'")
    if variant not in {"quality", "deblur"}:
        raise HTTPException(status_code=400, detail="variant must be 'quality' or 'deblur'")
    if output_format.lower() not in {"png", "jpg", "jpeg", "webp"}:
        raise HTTPException(status_code=400, detail="output_format must be png, jpg, jpeg, or webp")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    try:
        kind = "deblur_single" if variant == "deblur" else "upscale_single"
        result = await _run_exclusive(
            kind,
            upscale_uploaded_bytes,
            file.filename or "upload.png",
            content,
            mode,
            output_format,
            enhance_existing_4k,
            None,
            variant,
        )
        return {"mode": "single", "result": result}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/upscale/path")
async def api_upscale_path(req: UpscalePathRequest) -> dict[str, Any]:
    target = Path(req.path).expanduser()
    if target.is_dir():
        root = register_allowed_root(target)
        kind = "deblur_batch" if req.variant == "deblur" else "upscale_batch"
        job = get_job_store().run_in_background(
            kind,
            lambda cb: upscale_folder(
                root,
                mode=req.mode,
                output_format=req.output_format,
                enhance_existing_4k=req.enhance_existing_4k,
                progress_cb=cb,
                variant=req.variant,
            ),
        )
        return {"mode": "batch", **job}

    if target.is_file():
        resolved = target.resolve()
        register_allowed_root(resolved.parent)
        try:
            kind = "deblur_single" if req.variant == "deblur" else "upscale_single"
            res = await _run_exclusive(
                kind,
                upscale_single_file,
                resolved,
                None,
                req.mode,
                req.output_format,
                req.enhance_existing_4k,
                None,
                None,
                req.variant,
            )
            return {"mode": "single", "result": res}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    raise HTTPException(status_code=400, detail=f"Path does not exist: {req.path}")


@app.post("/api/upscale/video")
async def api_upscale_video(req: UpscaleVideoRequest) -> dict[str, Any]:
    target = Path(req.path).expanduser()
    if not target.is_file():
        raise HTTPException(status_code=400, detail=f"Video file does not exist: {req.path}")
    resolved = target.resolve()
    if not is_video_file(resolved):
        raise HTTPException(status_code=400, detail=f"Unsupported video extension: {resolved.suffix}")
    register_allowed_root(resolved.parent)
    job = get_job_store().run_in_background(
        "upscale_video",
        lambda cb: upscale_video(
            resolved,
            preset=req.preset,
            mode=req.mode,
            codec=req.codec,
            enhance_existing_4k=req.enhance_existing_4k,
            progress_cb=cb,
        ),
    )
    return {"mode": "video", **job}


@app.get("/api/image")
async def api_image(
    path: str = Query(...),
    thumb: int = Query(1),
) -> Response:
    target = Path(path).expanduser()
    if not is_path_within(target, get_allowed_roots()):
        raise HTTPException(status_code=403, detail="Access denied: path is outside allowed roots")
    resolved = target.resolve()
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Image not found")

    if thumb:
        try:
            data = await run_in_threadpool(make_thumbnail_bytes, resolved, 240)
            return Response(
                content=data,
                media_type="image/jpeg",
                headers={"Cache-Control": "private, max-age=3600"},
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Cannot render thumbnail: {exc}") from exc

    # Convert HEIC/HEIF/TIFF/BMP to browser-compatible JPEG for full-resolution preview.
    if resolved.suffix.lower() in {".heic", ".heif", ".tif", ".tiff", ".bmp"}:
        def _render_jpeg() -> bytes:
            img = load_image_rgb(resolved)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=92)
            return buf.getvalue()

        data = await run_in_threadpool(_render_jpeg)
        return Response(content=data, media_type="image/jpeg")

    return FileResponse(resolved)


@app.get("/api/download")
async def api_download(path: str = Query(...)) -> FileResponse:
    target = Path(path).expanduser()
    if not is_path_within(target, get_allowed_roots()):
        raise HTTPException(status_code=403, detail="Access denied: path is outside allowed roots")
    resolved = target.resolve()
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(resolved, filename=resolved.name)


@app.post("/api/quarantine/move")
async def api_quarantine_move(req: QuarantineMoveRequest) -> dict[str, Any]:
    root = _require_dir(req.root_dir)
    return await _run_exclusive(
        "quarantine_move",
        move_to_quarantine,
        root,
        req.paths,
        req.reasons,
        req.categories,
    )


@app.get("/api/quarantine/list")
async def api_quarantine_list(
    root_dir: str = Query(...),
    category: str | None = Query(None),
    page: int | None = Query(None, ge=1),
    page_size: int = Query(100, ge=1, le=500),
) -> dict[str, Any]:
    root = _require_dir(root_dir)
    return await run_in_threadpool(list_quarantine, root, category, page, page_size)


@app.post("/api/quarantine/restore")
async def api_quarantine_restore(req: QuarantineRestoreRequest) -> dict[str, Any]:
    root = _require_dir(req.root_dir)
    return await _run_exclusive(
        "quarantine_restore",
        restore_from_quarantine,
        root,
        req.entry_ids,
        req.category,
        req.restore_all,
    )


@app.post("/api/quarantine/purge")
async def api_quarantine_purge(req: QuarantinePurgeRequest) -> dict[str, Any]:
    if not req.confirm:
        raise HTTPException(status_code=400, detail="Explicit confirm=true is required to permanently delete files")
    root = _require_dir(req.root_dir)
    return await _run_exclusive("quarantine_purge", purge_quarantine, root, req.entry_ids, req.category)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

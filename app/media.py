"""Media loading, HEIC/EXIF handling, thumbnail generation, and path safety."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from app.config import ALBUM_MANIFEST_NAME, IMAGE_EXTENSIONS, JUNK_DIR_NAMES, SKIP_DIRS

register_heif_opener()


def is_image_file(path: Path) -> bool:
    """Return True if path has a supported image extension."""
    return path.suffix.lower() in IMAGE_EXTENSIONS


def _load_transposed(path: Path, mode: str, draft_size: int | None = None) -> Image.Image:
    with Image.open(path) as img:
        if draft_size is not None and img.format == "JPEG":
            img.draft("RGB", (draft_size, draft_size))
        img.load()
        transposed = ImageOps.exif_transpose(img)
        return transposed.convert(mode)


def load_image_rgb(path: Path, draft_size: int | None = None) -> Image.Image:
    """Load an image with EXIF orientation applied and convert to RGB.

    When draft_size is provided, JPEGs use fast libjpeg subsampled decoding.
    """
    return _load_transposed(path, "RGB", draft_size=draft_size)


def unique_path(dest: Path, reserved: set[Path] | None = None) -> Path:
    """Return dest or dest_N that does not exist on disk and is not in reserved."""
    cand = dest
    idx = 1
    while cand.exists() or (reserved is not None and cand in reserved):
        cand = dest.with_name(f"{dest.stem}_{idx}{dest.suffix}")
        idx += 1
    if reserved is not None:
        reserved.add(cand)
    return cand


def hash_file(path: Path, partial: bool = False) -> str:
    """Compute SHA-256 digest (or 128 KB head+tail partial digest for fast pre-filtering)."""
    h = hashlib.sha256()
    size = path.stat().st_size
    with path.open("rb") as f:
        if partial and size > 131072:
            h.update(f.read(65536))
            f.seek(size - 65536)
            h.update(f.read(65536))
        else:
            while chunk := f.read(1024 * 1024):
                h.update(chunk)
    return h.hexdigest()


def probe_image(path: Path) -> tuple[int, int] | None:
    """Verify image readability and return EXIF-adjusted (width, height), or None if corrupt."""
    try:
        with Image.open(path) as img:
            width, height = img.size
            exif = img.getexif()
            orientation = exif.get(274) if exif else None
            if orientation in (5, 6, 7, 8):
                width, height = height, width
            # Fast subsampled decode for JPEGs; full decode for other formats to catch truncation.
            if img.format == "JPEG":
                img.draft("RGB", (256, 256))
            img.load()
        if width <= 0 or height <= 0:
            return None
        return (width, height)
    except Exception:
        return None


@lru_cache(maxsize=2048)
def _cached_thumbnail_bytes(path_str: str, mtime_ns: int, max_size: int) -> bytes:
    with Image.open(path_str) as img:
        # Use libjpeg subsampled decode for large JPEGs (5-10x faster thumbnails).
        if img.format == "JPEG":
            img.draft("RGB", (max_size * 2, max_size * 2))
        img.load()
        transposed = ImageOps.exif_transpose(img).convert("RGB")
    transposed.thumbnail((max_size, max_size), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    transposed.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def make_thumbnail_bytes(path: Path, max_size: int = 240) -> bytes:
    """Generate a fast JPEG thumbnail with EXIF orientation applied, cached by path and mtime."""
    stat = path.stat()
    return _cached_thumbnail_bytes(str(path.resolve()), stat.st_mtime_ns, max_size)


def is_path_within(path: Path, roots: Iterable[Path]) -> bool:
    """Return True if resolved path is inside any resolved root directory."""
    try:
        resolved = path.resolve()
    except OSError:
        return False
    for root in roots:
        try:
            resolved_root = root.resolve()
            if resolved.is_relative_to(resolved_root):
                return True
        except OSError:
            continue
    return False


def iter_files(root_dir: Path, skip_junk_dirs: bool = False) -> list[Path]:
    """Walk root_dir returning sorted regular file paths while skipping managed/hidden directories."""
    import os

    root = root_dir.resolve()
    if not root.is_dir():
        raise ValueError(f"Directory does not exist: {root}")

    collected: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        base = Path(dirpath)
        # Skip managed album export libraries so exported hardlinks are never re-ingested.
        if base != root and ALBUM_MANIFEST_NAME in filenames:
            dirnames[:] = []
            continue

        pruned: list[str] = []
        for d in sorted(dirnames):
            low = d.lower()
            if d in SKIP_DIRS or low in SKIP_DIRS:
                continue
            if skip_junk_dirs and (low in JUNK_DIR_NAMES or low.startswith(".trashed-")):
                continue
            pruned.append(d)
        dirnames[:] = pruned

        for fname in sorted(filenames):
            fpath = base / fname
            if fpath.is_symlink():
                continue
            if fpath.is_file():
                collected.append(fpath)
    return collected


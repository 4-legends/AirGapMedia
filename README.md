# AirGapMedia

A 100% local, privacy-preserving Web UI (`127.0.0.1:8000`) for cleaning phone backups, picking the sharpest duplicate photos, and upscaling images to 4K on your own GPU—with zero outbound telemetry, zero cloud APIs, and zero external browser CDNs.

## 3 Dedicated Tools & Task-Specific Models

| Tool | Dedicated Local Model / Engine | Purpose |
| :--- | :--- | :--- |
| **1. Backup Triage** | `google/siglip2-base-patch16-384` + OpenCV + SHA-256 | Finds 0-byte/corrupt files, `.thumbnails`/`.trashed-*`/`.tmp` junk, `.apk` installers, exact SHA-256 duplicates, dark/blurry pocket shots, screenshots, and memes while protecting personal photos and receipts/documents. |
| **2. Duplicate Image Picker** | `facebook/dinov2-base` + `pyiqa` (`musiq` & `musiq-ava`) | Clusters visually similar & burst shots (plus exact duplicates), scores technical quality + photographic aesthetics + sharpness + resolution + exposure, tags `#1 ★ AI Best Pick`, and lets you visually choose Keep vs. Discard. |
| **3. 4K Image Upscaler** | `RealESRGAN_x4plus.safetensors` (`spandrel` tiled FP16 CUDA) | Upscales single uploads, single file paths, or whole folders (`_upscaled_4k/`) to 4K (`3840px` long edge) or native `4x`, preserving RGBA transparency and EXIF orientation without overwriting originals. |

## Phone Backup Format & Privacy Guarantees

- **Full phone format support**: Handles iPhone `.heic`/`.heif` (via `pillow-heif`), Android `.jpg`/`.webp`, `.png`, `.bmp`, `.tiff`, `.apk`/`.xapk` installers, videos, and documents.
- **Reversible `_quarantine` safety**: Discarded files are moved into `<backup_root>/_quarantine/<batch_id>/` with an atomic `manifest.json` so any file can be restored in one click without overwriting newer files. Permanent purge requires explicit confirmation.
- **Offline air-gap support**: Launch with `AIRGAP_MODE=1` after prefetching weights so `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and local-only cache checks forbid any outbound network lookups.

## Setup & Launch

1. Install Python dependencies (`uv` + Python 3.12):
   ```bash
   uv sync
   ```

2. Prefetch all 4 task-specific local models once:
   ```bash
   uv run python scripts/download_models.py
   ```

3. Start the local Web UI:
   ```bash
   AIRGAP_MODE=1 uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
   Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Tests

```bash
uv run pytest -v
```

## License

MIT with a No-AI-Training restriction: this code may not be used to train or improve AI models (including Anthropic's Claude) without written permission. See [LICENSE](LICENSE).

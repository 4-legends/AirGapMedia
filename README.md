# AirGapMedia

A 100% local, privacy-preserving Web UI (`127.0.0.1:8000`) for cleaning phone backups, picking the sharpest duplicate photos, deblurring blurry photos, and upscaling images and videos to 4K across all local GPUs—with zero outbound telemetry, zero cloud APIs, and zero external browser CDNs.

## 3 Dedicated Tools & 8 Task-Specific Local Models

| Tool | Dedicated Local Model / Engine | Purpose |
| :--- | :--- | :--- |
| **1. Backup Triage** | `google/siglip2-base-patch16-384` + OpenCV + SHA-256 | Finds 0-byte/corrupt files, `.thumbnails`/`.trashed-*`/`.tmp` junk, `.apk` installers, exact SHA-256 duplicates, dark/blurry pocket shots, screenshots, and memes while protecting personal photos and receipts/documents. |
| **2. Duplicate Image Picker** | `facebook/dinov2-base` + `pyiqa` (`musiq` & `musiq-ava`) | Clusters visually similar & burst shots (plus exact duplicates), scores technical quality + photographic aesthetics + sharpness + resolution + exposure, tags `#1 ★ AI Best Pick`, and lets you visually choose Keep vs. Discard. |
| **3. 4K Upscaler & Deblur** | `RealESRGAN_x4plus`, `realesr-general-x4v3`, `NAFNet-REDS-width64`, `YuNet` + `GFPGANv1.4`, `stable-diffusion-x4-upscaler` + `ffmpeg` | Upscales images (`_upscaled_4k/`) and videos to 4K, auto-routes motion blur to Step 1 (`NAFNet`) and heavy out-of-focus blur to Step 2 (`Diffusion Rescue`), and optionally restores blurry faces (`GFPGANv1.4`). All tasks support single upload, file path, batch folder, and graceful Stop. |
| **4. Plex Albums** | Offline EXIF/`ffprobe` + SQLite WAL cache + `reverse_geocoder` (`mode=1`) | Groups photos and videos into dated location-named event/trip albums (`YYYY-MM-DD — City, Region`), lets you rename/exclude/inspect, and exports zero-extra-space hardlinks (or copies) into Plex Photo Library folders with managed manifest pruning. |

## Phone Backup Format & Privacy Guarantees

- **Full phone format support**: Handles iPhone `.heic`/`.heif` (via `pillow-heif`), Android `.jpg`/`.webp`, `.png`, `.bmp`, `.tiff`, `.apk`/`.xapk` installers, videos (`.mp4`, `.mov`, `.m4v`, `.mkv`, `.avi`, `.webm`, `.3gp`), and documents.
- **Reversible `_quarantine` safety**: Discarded files are moved into `<backup_root>/_quarantine/<batch_id>/` with an atomic `manifest.json` so any file can be restored in one click without overwriting newer files. Permanent purge requires explicit confirmation.
- **Offline air-gap support**: Launch with `AIRGAP_MODE=1` after prefetching weights so `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and local-only cache checks forbid any outbound network lookups.
- **Multi-GPU & graceful Stop**: Enforces one heavy task at a time so scans/upscales use all GPUs and CPU cores; click **Stop** at any time to finish the current item/frame chunk and keep partial batch outputs.

## Setup & Launch

1. Install Python dependencies (`uv` + Python 3.12) and `ffmpeg` (required for video upscaling):
   ```bash
   sudo apt install ffmpeg
   uv sync
   ```

2. Prefetch all 8 task-specific local models once:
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

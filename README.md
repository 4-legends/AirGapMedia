# AirGapMedia

**100% local, offline, privacy-first AI toolkit for cleaning phone backups, finding duplicate photos, fixing blurry photos, upscaling images & videos to 4K, and organizing Plex photo/video albums — zero cloud uploads, zero telemetry, zero external CDNs.**

> Built for people who want a self-hosted, air-gapped alternative to cloud photo cleaners, online 4K AI upscalers, and cloud album organizers on their own Linux or Windows PC.

## What It Does (4 Integrated Tools · 8 Local Models)

| Tool | Local Models / Engines | What It Solves |
| :--- | :--- | :--- |
| **1. Backup Triage (Phone Backup Cleaner)** | `google/siglip2-base-patch16-384` + OpenCV + SHA-256 | Scans iPhone/Android backups for 0-byte/corrupt files, `.thumbnails`/`.trashed-*`/`.tmp` junk, `.apk` installers, exact SHA-256 duplicates, dark/blurry pocket shots, screenshots, and memes while protecting personal photos and receipts/documents. |
| **2. Duplicate Photo Picker (Best-Shot Selector)** | `facebook/dinov2-base` + `pyiqa` (`musiq` & `musiq-ava`) | Finds exact copies and near-duplicate burst shots, scores technical quality, aesthetics, sharpness, resolution, and exposure, tags `#1 ★ AI Best Pick`, and lets you review visually before moving discards to `_quarantine`. |
| **3. 4K Photo & Video Upscaler + Blur & Face Restoration** | `RealESRGAN_x4plus`, `realesr-general-x4v3`, `NAFNet-REDS-width64`, `YuNet` + `GFPGANv1.4`, `stable-diffusion-x4-upscaler` + `ffmpeg` | Auto-detects mixed photo + video folders and scales dynamically across all local GPUs (LPT work-stealing queue). Includes **Auto 2-tier blur fix** (`NAFNet` for camera shake → `Diffusion Rescue` for heavy out-of-focus), **GFPGANv1.4 face restoration**, **Fast / Slow 4K video upscaling**, **2-pass `vidstab` video stabilization**, and **night/low-light video denoise**. |
| **4. Plex Albums Organizer** | Offline EXIF/`ffprobe` + SQLite WAL cache + `reverse_geocoder` (`mode=1`) | Groups mixed photos and videos (`.heic`, `.jpg`, `.mp4`, `.mov`, etc.) into dated, city-named trip/event folders (`2024-07-14_to_07-18_Banff_AB`) and exports zero-extra-space **hardlinks** (or copies) directly into Plex Photo Library folders with managed manifest pruning. |

## Privacy, Safety & Host Responsiveness

- **Strict Offline / Air-Gap Mode (`AIRGAP_MODE=1`):** After one-time model prefetch, sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `local_files_only=True` across all 8 models and offline GeoNames reverse geocoding. Zero external browser CDNs.
- **Reversible `_quarantine` Trash:** Nothing is permanently deleted during cleanup. Discarded files move to `<root>/_quarantine/<batch_id>/` with an atomic `manifest.json` for one-click restore; permanent purge requires explicit confirmation.
- **Keep Your PC Responsive:** Top-bar **Resource Profile** (`Balanced` default reserves 2 CPU cores + `nice 10` on `ffmpeg`; `Max Speed` uses all cores/GPUs; `Background` leaves GPU 0 free on multi-GPU PCs).
- **Graceful Stop:** Every long-running scan, upscale, or export has a **Stop** button that halts cleanly after the current item/frame chunk and preserves completed batch outputs.

## Hardware & OS Requirements

AirGapMedia automatically adapts batch/tile sizes to your GPU VRAM and falls back from NVENC to `libx264` when no NVIDIA encoder is present.

| Tier | Hardware | Supported Workflows |
| :--- | :--- | :--- |
| **Recommended (Best Experience)** | NVIDIA CUDA GPU with **12–24 GB VRAM** (1 or multiple GPUs), 6+ CPU cores, `ffmpeg` | All 4 tabs at full speed — multi-GPU 4K video upscaling, `Diffusion Rescue`, `NAFNet`, `GFPGAN`, Triage, Dedup, Plex Albums |
| **Minimum GPU** | NVIDIA CUDA GPU with **6–8 GB VRAM** (e.g., RTX 3060 / 4060), `ffmpeg` | All 4 tabs (auto-tiles at `512px`, smaller vision batches, CPU offload for Diffusion Rescue on `<12 GB` VRAM) |
| **CPU-Only** | Any modern multi-core CPU | **Backup Triage**, **Duplicate Picker**, **Plex Albums**, and occasional single-photo upscaling *(4K video upscaling and Diffusion Rescue are not practical on CPU)* |
| **Not Officially Supported** | Apple Silicon (MPS), AMD ROCm, Intel Arc/XPU | Falls back to CPU mode; non-NVENC hardware video encoders are not targeted |

- **OS Support:** **Linux (Ubuntu 22.04/24.04)** is primary and fully tested. **Windows** works with `uv` + `ffmpeg`, provided PyTorch is installed with CUDA wheels (see below).

## Setup & Launch

1. **Install `ffmpeg` and Python dependencies** ([`uv`](https://docs.astral.sh/uv/) + Python 3.11–3.13):
   - **Ubuntu / Debian:**
     ```bash
     sudo apt install ffmpeg
     uv sync
     ```
   - **Windows (PowerShell):**
     ```powershell
     winget install Gyan.FFmpeg
     uv sync
     # Windows PyPI torch defaults to CPU-only; install CUDA wheels for NVIDIA GPUs:
     uv pip install --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124
     ```
   - **macOS (CPU-only):**
     ```bash
     brew install ffmpeg
     uv sync
     ```

2. **Prefetch all 8 local models once** (requires internet once; ~8 GB total disk):
   ```bash
   uv run python scripts/download_models.py
   ```

3. **Start the local Web UI in strict offline mode:**
   ```bash
   AIRGAP_MODE=1 uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Tests

```bash
AIRGAP_MODE=1 uv run pytest -v
```
*(If your shell exports an unrelated `PYTHONPATH` such as ROS 2, run `AIRGAP_MODE=1 env -u PYTHONPATH uv run pytest -v`.)*

## License

MIT with a No-AI-Training restriction: this code may not be used to train or improve AI models (including Anthropic's Claude) without written permission. See [LICENSE](LICENSE).

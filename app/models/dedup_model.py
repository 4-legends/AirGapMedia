"""Dedicated multi-GPU visual similarity embedder (DINOv2) and anchor clustering."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from app.config import DEDUP_MODEL_ID, LOCAL_ONLY
from app.media import load_image_rgb


def cluster_embeddings(
    embeddings: np.ndarray,
    threshold: float = 0.88,
    device: torch.device | None = None,
) -> list[list[tuple[int, float]]]:
    """Group L2-normalized embeddings via greedy anchor clustering without transitive chaining.

    Returns clusters of size >= 2 as lists of (index, similarity_to_anchor) sorted descending.
    """
    n = len(embeddings)
    if n < 2:
        return []

    emb = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.maximum(norms, 1e-12)

    chunk_size = 512
    assigned = np.zeros(n, dtype=bool)
    clusters: list[list[tuple[int, float]]] = []

    if device is None and torch.cuda.is_available() and n >= 128:
        from app.models.manager import get_model_manager

        target_dev = get_model_manager().get_default_device()
    elif device is not None and n >= 128:
        target_dev = device
    else:
        target_dev = torch.device("cpu")
    emb_tensor = torch.from_numpy(emb).to(target_dev)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        with torch.inference_mode():
            sims_chunk = (emb_tensor[start:end] @ emb_tensor.T).cpu().numpy()

        for local_i, anchor in enumerate(range(start, end)):
            if assigned[anchor]:
                continue
            sims = sims_chunk[local_i]
            matches = np.where((sims >= threshold) & (~assigned))[0]
            if len(matches) < 2:
                continue
            group = [(int(idx), float(min(1.0, sims[idx]))) for idx in matches]
            group.sort(key=lambda pair: (pair[0] != anchor, -pair[1], pair[0]))
            for idx, _ in group:
                assigned[idx] = True
            clusters.append(group)

    return clusters


def _decode_for_dedup(item: tuple[int, Path]) -> tuple[int, Path, Image.Image] | None:
    idx, path = item
    try:
        return (idx, path, load_image_rgb(path, draft_size=512))
    except Exception:
        return None


class DuplicateEmbedder:
    """Extracts L2-normalized DINOv2 CLS embeddings across all available CUDA GPUs."""

    def __init__(
        self,
        device: torch.device | None = None,
        devices: list[torch.device] | None = None,
    ) -> None:
        if devices:
            self.devices = list(devices)
        elif device is not None:
            self.devices = [device]
        elif torch.cuda.is_available():
            self.devices = [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        else:
            self.devices = [torch.device("cpu")]

        self._replicas: list[tuple[torch.device, Any, Any]] = []
        for dev in self.devices:
            dtype = torch.float16 if dev.type == "cuda" else torch.float32
            proc = AutoImageProcessor.from_pretrained(DEDUP_MODEL_ID, local_files_only=LOCAL_ONLY)
            mdl = AutoModel.from_pretrained(
                DEDUP_MODEL_ID,
                dtype=dtype,
                local_files_only=LOCAL_ONLY,
            ).to(dev)
            mdl.eval()
            self._replicas.append((dev, proc, mdl))

    def embed_paths(
        self,
        paths: list[Path],
        batch_size: int = 64,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> tuple[list[Path], np.ndarray]:
        """Compute L2-normalized embeddings for readable image paths across all GPUs."""
        total = len(paths)
        if total == 0:
            return [], np.empty((0, 768), dtype=np.float32)

        from app.models.manager import resolve_resource_budget

        indexed = list(enumerate(paths))
        num_workers = min(len(self._replicas), total)
        cpu_cap = resolve_resource_budget()["cpu_workers"]
        decode_threads = max(1, cpu_cap // num_workers)
        collected: list[tuple[int, Path, np.ndarray]] = []
        lock = threading.Lock()
        processed = 0

        def _run_shard(replica_idx: int, shard: list[tuple[int, Path]]) -> None:
            nonlocal processed
            dev, processor, model = self._replicas[replica_idx]
            with ThreadPoolExecutor(max_workers=decode_threads) as pool:
                batches = [shard[i : i + batch_size] for i in range(0, len(shard), batch_size)]
                nxt = [pool.submit(_decode_for_dedup, x) for x in batches[0]] if batches else []
                for bi, batch in enumerate(batches):
                    cur_futs = nxt
                    # Decode the next batch on CPU while this batch runs on the GPU.
                    nxt = [pool.submit(_decode_for_dedup, x) for x in batches[bi + 1]] if bi + 1 < len(batches) else []
                    decoded = [d for d in (f.result() for f in cur_futs) if d is not None]

                    batch_rows: list[tuple[int, Path, np.ndarray]] = []
                    if decoded:
                        images = [d[2] for d in decoded]
                        inputs = processor(images=images, return_tensors="pt")
                        inputs = {k: v.to(dev, non_blocking=True) for k, v in inputs.items()}
                        with torch.inference_mode():
                            outputs = model(**inputs)
                            cls_emb = outputs.last_hidden_state[:, 0].float()
                            cls_emb = F.normalize(cls_emb, p=2, dim=-1).cpu().numpy()
                        for (orig_idx, p, _), vec in zip(decoded, cls_emb):
                            batch_rows.append((orig_idx, p, vec))

                    with lock:
                        collected.extend(batch_rows)
                        processed += len(batch)
                        cur = processed
                    if progress_cb is not None:
                        progress_cb(cur, total)

        if num_workers == 1:
            _run_shard(0, indexed)
        else:
            shards = [indexed[i::num_workers] for i in range(num_workers)]
            with ThreadPoolExecutor(max_workers=num_workers) as gpu_pool:
                futs = [gpu_pool.submit(_run_shard, i, shard) for i, shard in enumerate(shards)]
                for f in futs:
                    f.result()

        if not collected:
            return [], np.empty((0, 768), dtype=np.float32)

        collected.sort(key=lambda row: row[0])
        valid_paths = [row[1] for row in collected]
        embeddings = np.vstack([row[2] for row in collected]).astype(np.float32, copy=False)
        return valid_paths, embeddings

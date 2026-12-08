"""Dedicated visual similarity embedder (DINOv2) and anchor clustering."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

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

    # Compute row similarity in chunks to avoid O(N^2) memory spikes on large photo backups.
    chunk_size = 512
    assigned = np.zeros(n, dtype=bool)
    clusters: list[list[tuple[int, float]]] = []

    use_cuda = torch.cuda.is_available() and n >= 128
    emb_tensor = torch.from_numpy(emb).to("cuda" if use_cuda else "cpu")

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
            # Anchor always first, remaining sorted by descending similarity then index.
            group.sort(key=lambda pair: (pair[0] != anchor, -pair[1], pair[0]))
            for idx, _ in group:
                assigned[idx] = True
            clusters.append(group)

    return clusters


class DuplicateEmbedder:
    """Extracts L2-normalized DINOv2 CLS embeddings for near-duplicate photo clustering."""

    def __init__(self, device: torch.device | None = None) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.processor = AutoImageProcessor.from_pretrained(DEDUP_MODEL_ID, local_files_only=LOCAL_ONLY)
        self.model = AutoModel.from_pretrained(
            DEDUP_MODEL_ID,
            dtype=dtype,
            local_files_only=LOCAL_ONLY,
        ).to(self.device)
        self.model.eval()

    def embed_paths(
        self,
        paths: list[Path],
        batch_size: int = 32,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> tuple[list[Path], np.ndarray]:
        """Compute L2-normalized embeddings for readable image paths, skipping corrupt files."""
        valid_paths: list[Path] = []
        embedding_chunks: list[np.ndarray] = []
        total = len(paths)
        processed = 0

        for start in range(0, total, batch_size):
            batch_paths = paths[start : start + batch_size]
            images: list[Image.Image] = []
            batch_valid: list[Path] = []

            for p in batch_paths:
                try:
                    images.append(load_image_rgb(p))
                    batch_valid.append(p)
                except Exception:
                    continue

            if images:
                inputs = self.processor(images=images, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.inference_mode():
                    outputs = self.model(**inputs)
                    cls_emb = outputs.last_hidden_state[:, 0].float()
                    cls_emb = F.normalize(cls_emb, p=2, dim=-1)
                valid_paths.extend(batch_valid)
                embedding_chunks.append(cls_emb.cpu().numpy())

            processed += len(batch_paths)
            if progress_cb is not None:
                progress_cb(processed, total)

        if not embedding_chunks:
            return [], np.empty((0, 768), dtype=np.float32)
        return valid_paths, np.vstack(embedding_chunks)

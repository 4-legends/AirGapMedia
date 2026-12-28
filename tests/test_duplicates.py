from pathlib import Path

import numpy as np
from PIL import Image

from app.models.dedup_model import cluster_embeddings
from app.models.quality_model import rank_duplicate_group
from app.services.duplicates import recluster_cached, scan_duplicates


def test_anchor_clustering_prevents_transitive_chaining() -> None:
    # Construct 3 unit vectors where sim(A, B) >= 0.88 and sim(B, C) >= 0.88,
    # while sim(A, C) < 0.88 so C does NOT chain into A's cluster.
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b2 = np.array([np.cos(0.42), np.sin(0.42), 0.0], dtype=np.float32)  # cos(A,B) ~ 0.913
    c2 = np.array([np.cos(0.78), np.sin(0.78), 0.0], dtype=np.float32)  # cos(B,C)=cos(0.36)~0.936, cos(A,C)=cos(0.78)~0.711
    d2 = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    emb = np.vstack([a, b2, c2, d2])
    clusters = cluster_embeddings(emb, threshold=0.88)

    assert len(clusters) == 1
    member_indices = [idx for idx, _ in clusters[0]]
    assert member_indices == [0, 1]  # A and B clustered; C did NOT chain via B; D singleton excluded.


def test_rank_duplicate_group_picks_sharp_high_res_high_iqa() -> None:
    items = [
        {
            "path": "/tmp/blurry.jpg",
            "musiq_tech": 42.0,
            "musiq_ava": 4.2,
            "sharpness": 18.0,
            "width": 1280,
            "height": 720,
            "exposure_score": 60.0,
        },
        {
            "path": "/tmp/sharp_hero.jpg",
            "musiq_tech": 78.0,
            "musiq_ava": 6.8,
            "sharpness": 160.0,
            "width": 4000,
            "height": 3000,
            "exposure_score": 88.0,
        },
        {
            "path": "/tmp/medium.jpg",
            "musiq_tech": 65.0,
            "musiq_ava": 5.5,
            "sharpness": 90.0,
            "width": 2000,
            "height": 1500,
            "exposure_score": 75.0,
        },
    ]

    ranked = rank_duplicate_group(items)
    assert [it["path"] for it in ranked] == [
        "/tmp/sharp_hero.jpg",
        "/tmp/medium.jpg",
        "/tmp/blurry.jpg",
    ]
    assert ranked[0]["recommended_keep"] is True
    assert ranked[1]["recommended_keep"] is False
    assert ranked[2]["recommended_keep"] is False
    assert ranked[0]["composite_score"] > ranked[1]["composite_score"] > ranked[2]["composite_score"]
    assert ranked[0]["pick_reason"]


class _StubEmbedder:
    def embed_paths(self, paths, batch_size=64, progress_cb=None):
        # All 3 photos have identical unit vectors so they cluster together.
        vecs = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (len(paths), 1))
        return list(paths), vecs


class _StubScorer:
    def score_paths(self, paths, progress_cb=None):
        return {
            p: {
                "musiq_tech": 70.0,
                "musiq_ava": 6.0,
                "sharpness": 100.0,
                "mean_luma": 120.0,
                "std_luma": 40.0,
                "exposure_score": 80.0,
                "width": 64,
                "height": 64,
            }
            for p in paths
        }


class _StubDupManager:
    def unload_all(self, except_key=None):
        pass

    def get_dedup_embedder(self):
        return _StubEmbedder()

    def get_quality_scorer(self):
        return _StubScorer()


def test_recluster_cached_drops_deleted_files(tmp_path: Path) -> None:
    root = tmp_path / "photos"
    root.mkdir()
    p1 = root / "a.png"
    p2 = root / "b.png"
    p3 = root / "c.png"
    for p in (p1, p2, p3):
        Image.new("RGB", (64, 64), (50, 100, 150)).save(p, format="PNG")

    mgr = _StubDupManager()
    res = scan_duplicates(root, threshold=0.88, manager=mgr)
    assert res["cluster_count"] == 1
    assert res["clusters"][0]["count"] == 3

    # Simulate quarantining/deleting p3 on disk, then re-clustering.
    p3.unlink()
    re = recluster_cached(root, threshold=0.85, manager=mgr)
    assert re["total_images"] == 2
    assert re["cluster_count"] == 1
    remaining = {it["name"] for it in re["clusters"][0]["items"]}
    assert remaining == {"a.png", "b.png"}

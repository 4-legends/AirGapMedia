import numpy as np

from app.models.dedup_model import cluster_embeddings
from app.models.quality_model import rank_duplicate_group


def test_anchor_clustering_prevents_transitive_chaining() -> None:
    # Construct 3 unit vectors where sim(A, B) >= 0.88 and sim(B, C) >= 0.88,
    # while sim(A, C) < 0.88 so C does NOT chain into A's cluster.
    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.90, np.sqrt(1.0 - 0.90**2), 0.0], dtype=np.float32)
    # Place C with cos(A, C) = 0.72 and high alignment with B (> 0.88).
    # Rotate B further in XY plane: cos(theta_A)=0, cos(theta_B)=0.451 rad, cos(theta_C)=0.76 rad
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

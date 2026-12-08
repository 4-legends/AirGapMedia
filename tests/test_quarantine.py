from pathlib import Path

from app.quarantine import (
    list_quarantine,
    move_to_quarantine,
    purge_quarantine,
    restore_from_quarantine,
)


def test_quarantine_move_restore_and_collision(tmp_path: Path) -> None:
    root = tmp_path / "backup"
    sub = root / "DCIM" / "Camera"
    sub.mkdir(parents=True)
    f1 = sub / "photo.jpg"
    f1.write_bytes(b"original-photo-bytes")
    outside = tmp_path / "outside.txt"
    outside.write_text("do-not-touch", encoding="utf-8")

    res = move_to_quarantine(
        root,
        [f1, outside],
        reasons={str(f1): "Duplicate", str(outside): "Bad"},
        categories={str(f1): "exact_duplicate"},
    )
    assert res["moved_count"] == 1
    assert len(res["errors"]) == 1
    assert not f1.exists()
    assert outside.exists()

    listed = list_quarantine(root)
    assert listed["count"] == 1
    entry = listed["items"][0]
    assert entry["rel_path"] == "DCIM/Camera/photo.jpg"
    assert Path(entry["quarantine_path"]).is_file()

    # Moving a file already inside _quarantine must be rejected.
    re_move = move_to_quarantine(root, [entry["quarantine_path"]])
    assert re_move["moved_count"] == 0
    assert len(re_move["errors"]) == 1

    # Simulate a newer file appearing at original_path before restore.
    f1.write_bytes(b"newer-replacement")
    restored = restore_from_quarantine(root, [entry["id"]])
    assert restored["restored_count"] == 1
    restored_path = Path(restored["restored"][0]["restored_path"])
    assert restored_path != f1
    assert restored_path.name.startswith("photo_restored")
    assert restored_path.read_bytes() == b"original-photo-bytes"
    assert f1.read_bytes() == b"newer-replacement"
    assert list_quarantine(root)["count"] == 0


def test_quarantine_restore_creates_missing_parent_and_purge(tmp_path: Path) -> None:
    root = tmp_path / "backup"
    sub = root / "Nested"
    sub.mkdir(parents=True)
    a = sub / "a.tmp"
    b = sub / "b.tmp"
    a.write_bytes(b"aaa")
    b.write_bytes(b"bbbb")

    res = move_to_quarantine(root, [a, b], reasons=["junk", "junk"], categories=["temp_cache", "temp_cache"])
    assert res["moved_count"] == 2
    sub.rmdir()

    id_a = res["moved"][0]["id"]
    id_b = res["moved"][1]["id"]
    qpath_b = Path(res["moved"][1]["quarantine_path"])

    # Restore a into deleted directory.
    restored = restore_from_quarantine(root, [id_a])
    assert restored["restored_count"] == 1
    assert a.is_file()
    assert a.read_bytes() == b"aaa"

    # Purge b permanently.
    purged = purge_quarantine(root, [id_b])
    assert purged["purged_count"] == 1
    assert purged["purged_bytes"] == 4
    assert not qpath_b.exists()
    assert list_quarantine(root)["count"] == 0

from pathlib import Path

import pytest

from app.media import iter_files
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


def test_quarantine_rejects_symlinks_and_iter_files_skips_them(tmp_path: Path) -> None:
    root = tmp_path / "backup"
    root.mkdir()
    real = root / "real.txt"
    real.write_text("keep-me", encoding="utf-8")
    link = root / "alias.txt"
    link.symlink_to(real)

    assert iter_files(root) == [real]

    res = move_to_quarantine(root, [link])
    assert res["moved_count"] == 0
    assert len(res["errors"]) == 1
    assert "symlink" in res["errors"][0]["error"].lower()
    assert real.is_file() and link.is_symlink()


def test_corrupt_manifest_raises_instead_of_wiping_history(tmp_path: Path) -> None:
    root = tmp_path / "backup"
    qdir = root / "_quarantine"
    qdir.mkdir(parents=True)
    (qdir / "manifest.json").write_text("{corrupt json", encoding="utf-8")
    f = root / "a.tmp"
    f.write_bytes(b"data")

    with pytest.raises(RuntimeError, match="Corrupt"):
        list_quarantine(root)
    with pytest.raises(RuntimeError, match="Corrupt"):
        move_to_quarantine(root, [f])
    assert f.is_file()


def test_quarantine_category_filter_pagination_and_purge_all_guard(tmp_path: Path) -> None:
    root = tmp_path / "backup"
    root.mkdir()
    files = []
    cats = {}
    for i in range(4):
        f = root / f"f{i}.tmp"
        f.write_bytes(b"x" * (i + 1))
        files.append(f)
        cats[str(f)] = "system_junk" if i < 2 else "temp_cache"

    move_to_quarantine(root, files, categories=cats)

    page1 = list_quarantine(root, page=1, page_size=2)
    assert page1["total_count"] == 4
    assert len(page1["items"]) == 2
    assert page1["counts_by_category"] == {"system_junk": 2, "temp_cache": 2}

    # Calling purge_quarantine with no filters and purge_all=False must delete nothing.
    noop = purge_quarantine(root)
    assert noop["purged_count"] == 0
    assert list_quarantine(root)["total_count"] == 4

    # Restore only system_junk by category.
    restored = restore_from_quarantine(root, category="system_junk")
    assert restored["restored_count"] == 2
    assert list_quarantine(root)["total_count"] == 2

    # Explicit purge_all=True purges remaining temp_cache entries.
    purged = purge_quarantine(root, purge_all=True)
    assert purged["purged_count"] == 2
    assert list_quarantine(root)["total_count"] == 0

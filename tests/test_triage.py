from pathlib import Path
from PIL import Image

from app.services.triage import scan_backup


def _save_solid_png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")


class _StubClassifier:
    def classify_paths(self, paths, batch_size=16, progress_cb=None):
        out = {}
        for p in paths:
            if "receipt" in p.name:
                cat = "document_receipt"
                diag = {"sharpness": 120.0, "mean_luma": 200.0, "std_luma": 45.0, "is_blank": False, "is_dark": False, "is_severe_blur": False}
            elif "dark" in p.name:
                cat = "personal_photo"
                diag = {"sharpness": 20.0, "mean_luma": 3.0, "std_luma": 2.0, "is_blank": True, "is_dark": True, "is_severe_blur": False}
            else:
                cat = "personal_photo"
                diag = {"sharpness": 90.0, "mean_luma": 120.0, "std_luma": 40.0, "is_blank": False, "is_dark": False, "is_severe_blur": False}
            out[p] = {
                "category": cat,
                "confidence": 0.91,
                "sigmoid_probs": {cat: 0.91},
                "diagnostics": diag,
            }
        return out


class _StubManager:
    def unload_all(self, except_key=None):
        pass

    def get_triage_classifier(self):
        return _StubClassifier()


def test_triage_deterministic_rules_exact_dup_and_skip_dirs(tmp_path: Path) -> None:
    root = tmp_path / "phone"
    root.mkdir()

    # Files that must be skipped completely.
    _save_solid_png(root / "_quarantine" / "ignored.png", (10, 20, 30))
    _save_solid_png(root / "_upscaled_4k" / "ignored_4k.png", (10, 20, 30))

    # Deterministic junk / installers / corrupt.
    (root / "empty.jpg").write_bytes(b"")
    (root / "cache.tmp").write_bytes(b"temporary")
    (root / ".DS_Store").write_bytes(b"finder")
    (root / ".thumbnails").mkdir()
    (root / ".thumbnails" / "thumb.jpg").write_bytes(b"thumb")
    (root / "installer.apk").write_bytes(b"PK\x03\x04apk")
    (root / "broken.jpg").write_bytes(b"not-a-valid-jpeg")

    # Exact duplicate pair: clean name should be kept over "(1)" copy.
    clean = root / "DCIM" / "vacation.png"
    dup_copy = root / "DCIM" / "vacation (1).png"
    _save_solid_png(clean, (40, 120, 200))
    dup_copy.write_bytes(clean.read_bytes())

    res = scan_backup(root, run_ai_vision=False)
    by_rel = {it["rel_path"]: it for it in res["items"]}

    assert "_quarantine/ignored.png" not in by_rel
    assert "_upscaled_4k/ignored_4k.png" not in by_rel

    assert by_rel["empty.jpg"]["category"] == "empty_zero_byte"
    assert by_rel["empty.jpg"]["action"] == "discard"
    assert by_rel["cache.tmp"]["category"] == "temp_cache"
    assert by_rel[".DS_Store"]["category"] == "system_junk"
    assert by_rel[".thumbnails/thumb.jpg"]["category"] == "system_junk"
    assert by_rel["installer.apk"]["category"] == "app_installer"
    assert by_rel["installer.apk"]["action"] == "review"
    assert by_rel["broken.jpg"]["category"] == "corrupt_media"
    assert by_rel["broken.jpg"]["action"] == "discard"

    assert by_rel["DCIM/vacation.png"]["action"] == "keep"
    assert by_rel["DCIM/vacation (1).png"]["category"] == "exact_duplicate"
    assert by_rel["DCIM/vacation (1).png"]["action"] == "discard"
    assert "DCIM/vacation.png" in by_rel["DCIM/vacation (1).png"]["reason"]


def test_triage_ai_vision_protects_receipts_and_flags_dark_shots(tmp_path: Path) -> None:
    root = tmp_path / "photos"
    _save_solid_png(root / "receipt.png", (240, 240, 240))
    _save_solid_png(root / "dark_pocket.png", (1, 1, 1))
    _save_solid_png(root / "family.png", (90, 140, 80))

    res = scan_backup(root, run_ai_vision=True, manager=_StubManager())
    by_rel = {it["rel_path"]: it for it in res["items"]}

    assert by_rel["receipt.png"]["category"] == "document_receipt"
    assert by_rel["receipt.png"]["action"] == "keep"
    assert by_rel["dark_pocket.png"]["category"] == "accidental_blank"
    assert by_rel["dark_pocket.png"]["action"] == "discard"
    assert by_rel["family.png"]["category"] == "personal_photo"
    assert by_rel["family.png"]["action"] == "keep"

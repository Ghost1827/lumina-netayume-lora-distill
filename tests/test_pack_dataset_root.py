"""Offline regression tests for scripts/pack_dataset_root.py (synthetic data, no GPU)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "pack_dataset_root.py"


def _make_pairs(directory: Path, count: int, *, img_ext: str = ".png", txt_ext: str = ".txt") -> None:
    for i in range(1, count + 1):
        stem = f"{i:04d}"
        (directory / f"{stem}{img_ext}").write_bytes(b"\x89PNG\r\n\x1a\n" + f"img-{i}".encode("ascii"))
        (directory / f"{stem}{txt_ext}").write_text(f"sample caption {i}\n", encoding="utf-8")


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


class TestPackDatasetRoot(unittest.TestCase):
    def test_colab_mode_passes_16_lowercase_png_txt_pairs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            out_zip = root / "dataset.zip"
            _make_pairs(src, 16)

            check_res = _run_cli("--colab", "--check-only", str(src))
            self.assertEqual(check_res.returncode, 0, check_res.stdout + check_res.stderr)
            self.assertFalse(out_zip.exists())

            pack_res = _run_cli("--colab", str(src), str(out_zip))
            self.assertEqual(pack_res.returncode, 0, pack_res.stdout + pack_res.stderr)
            self.assertTrue(out_zip.is_file())

            with zipfile.ZipFile(out_zip, "r") as zf:
                names = zf.namelist()
                self.assertEqual(len(names), 32)
                self.assertEqual(len(names), len(set(names)))
                self.assertFalse(any("/" in n or "\\" in n for n in names))
                png_stems = {Path(n).stem for n in names if Path(n).suffix == ".png"}
                txt_stems = {Path(n).stem for n in names if Path(n).suffix == ".txt"}
                self.assertEqual(png_stems, txt_stems)
                self.assertEqual(len(png_stems), 16)

            verify_res = _run_cli("--verify-zip", str(out_zip), "--colab")
            self.assertEqual(verify_res.returncode, 0, verify_res.stdout + verify_res.stderr)

    def test_colab_mode_rejects_non_png_and_uppercase_suffixes(self) -> None:
        for bad_ext, kind in [
            (".jpg", "img"),
            (".jpeg", "img"),
            (".webp", "img"),
            (".PNG", "img"),
            (".TXT", "txt"),
        ]:
            with self.subTest(bad_ext=bad_ext, kind=kind):
                with tempfile.TemporaryDirectory() as tmp:
                    src = Path(tmp) / "src"
                    src.mkdir()
                    _make_pairs(src, 16)
                    if kind == "img":
                        (src / f"0017{bad_ext}").write_bytes(b"fake-img")
                        (src / "0017.txt").write_text("caption 17\n", encoding="utf-8")
                        expected_name = f"0017{bad_ext}"
                    else:
                        (src / "0017.png").write_bytes(b"fake-png")
                        (src / f"0017{bad_ext}").write_text("caption 17\n", encoding="utf-8")
                        expected_name = f"0017{bad_ext}"

                    res = _run_cli("--colab", "--check-only", str(src))
                    self.assertNotEqual(res.returncode, 0)
                    self.assertIn(expected_name, res.stderr + res.stdout)

    def test_rejects_same_stem_collision_in_both_modes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "src"
            src.mkdir()
            _make_pairs(src, 16)
            (src / "0001.jpg").write_bytes(b"dup-stem-jpg")

            for extra_args in [
                ("--colab", "--check-only", str(src)),
                ("--check-only", str(src)),
                (str(src), str(root / "out.zip")),
            ]:
                res = _run_cli(*extra_args)
                self.assertNotEqual(res.returncode, 0)
                combined = res.stderr + res.stdout
                self.assertIn("0001.jpg", combined)
                self.assertIn("0001.png", combined)

    def test_colab_mode_rejects_missing_empty_orphan_and_under_16(self) -> None:
        # 1) Missing caption
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "missing"
            src.mkdir()
            _make_pairs(src, 16)
            (src / "0016.txt").unlink()
            res = _run_cli("--colab", "--check-only", str(src))
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("0016.png", res.stderr + res.stdout)

        # 2) Empty caption
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "empty"
            src.mkdir()
            _make_pairs(src, 16)
            (src / "0005.txt").write_text("   \n\t ", encoding="utf-8")
            res = _run_cli("--colab", "--check-only", str(src))
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("0005.txt", res.stderr + res.stdout)

        # 3) Orphan caption
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "orphan"
            src.mkdir()
            _make_pairs(src, 16)
            (src / "orphan_only.txt").write_text("dangling caption", encoding="utf-8")
            res = _run_cli("--colab", "--check-only", str(src))
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("orphan_only.txt", res.stderr + res.stdout)

        # 4) Fewer than 16 pairs
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "short"
            src.mkdir()
            _make_pairs(src, 15)
            res = _run_cli("--colab", "--check-only", str(src))
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("16", res.stderr + res.stdout)

    def test_verify_zip_rejects_duplicate_zip_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_zip = Path(tmp) / "dup.zip"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(bad_zip, "w", compression=zipfile.ZIP_STORED) as zf:
                    for i in range(1, 17):
                        zf.writestr(f"{i:04d}.png", f"png-{i}")
                        zf.writestr(f"{i:04d}.txt", f"caption-{i}")
                    # Intentionally inject a duplicate root entry.
                    zf.writestr("0001.txt", "duplicate caption")

            for extra in [("--verify-zip", str(bad_zip), "--colab"), ("--verify-zip", str(bad_zip))]:
                res = _run_cli(*extra)
                self.assertNotEqual(res.returncode, 0)
                self.assertIn("0001.txt", res.stderr + res.stdout)

    def test_colab_template_validation_logic_enforces_1_to_1_stems(self) -> None:
        template = (REPO_ROOT / "references" / "colab_lumina_l4_template.md").read_text(encoding="utf-8")
        self.assertIn("--colab", template)
        self.assertIn("missing_txt", template)
        self.assertIn("orphan_txt", template)
        self.assertIn("len(zip_names) == len(set(zip_names))", template)

    def test_general_mode_keeps_jpg_and_webp_compatibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "gen"
            src.mkdir()
            out_zip = root / "general.zip"
            (src / "a.jpg").write_bytes(b"jpg-bytes")
            (src / "a.txt").write_text("caption a", encoding="utf-8")
            (src / "b.webp").write_bytes(b"webp-bytes")
            (src / "b.txt").write_text("caption b", encoding="utf-8")
            (src / "c.png").write_bytes(b"png-bytes")
            (src / "c.txt").write_text("caption c", encoding="utf-8")

            res = _run_cli(str(src), str(out_zip))
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            with zipfile.ZipFile(out_zip, "r") as zf:
                self.assertEqual(
                    sorted(zf.namelist()),
                    ["a.jpg", "a.txt", "b.txt", "b.webp", "c.png", "c.txt"],
                )


if __name__ == "__main__":
    unittest.main()

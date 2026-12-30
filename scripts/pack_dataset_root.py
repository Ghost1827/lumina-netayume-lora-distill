#!/usr/bin/env python3
"""Validate 1:1 image+caption pairs, pack directly at ZIP root (no nested folder),
verify archive integrity via testzip(), and print SHA-256.

Usage:
    python pack_dataset_root.py <src_dir> <out_zip>
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


def pack_dataset(src_dir: Path, out_zip: Path) -> None:
    if not src_dir.is_dir():
        raise SystemExit(f"[ERROR] Source directory not found: {src_dir}")

    imgs = sorted([p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
    if not imgs:
        raise SystemExit(f"[ERROR] No image files found in {src_dir}")

    missing_txt: list[str] = []
    empty_txt: list[str] = []
    pairs: list[tuple[Path, Path]] = []

    for img in imgs:
        txt = img.with_suffix(".txt")
        if not txt.is_file():
            missing_txt.append(img.name)
            continue
        content = txt.read_text(encoding="utf-8-sig").strip()
        if not content:
            empty_txt.append(txt.name)
            continue
        pairs.append((img, txt))

    if missing_txt:
        raise SystemExit(f"[ERROR] Missing caption .txt for {len(missing_txt)} image(s): {missing_txt[:10]}")
    if empty_txt:
        raise SystemExit(f"[ERROR] Empty caption .txt for {len(empty_txt)} file(s): {empty_txt[:10]}")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for img, txt in pairs:
            # Pack directly at ZIP root so DS_DIR.glob('*.png') finds every file cleanly.
            zf.write(img, arcname=img.name)
            zf.write(txt, arcname=txt.name)

    with zipfile.ZipFile(out_zip, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise SystemExit(f"[ERROR] ZIP integrity check failed on entry: {bad}")
        names = zf.namelist()
        nested = [n for n in names if "/" in n or "\\" in n]
        if nested:
            raise SystemExit(f"[ERROR] Unexpected nested paths inside ZIP: {nested[:5]}")

    h = hashlib.sha256()
    with out_zip.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"[OK] Packed {len(pairs)} image+caption pairs ({len(pairs) * 2} root entries)")
    print(f"[OK] Output : {out_zip} ({size_mb:.2f} MB)")
    print(f"[OK] SHA-256: {h.hexdigest()}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack image+caption pairs directly at ZIP root.")
    parser.add_argument("src_dir", type=Path, help="Directory containing paired images and .txt captions")
    parser.add_argument("out_zip", type=Path, help="Destination .zip path")
    args = parser.parse_args()
    pack_dataset(args.src_dir, args.out_zip)
    return 0


if __name__ == "__main__":
    sys.exit(main())

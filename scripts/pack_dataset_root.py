#!/usr/bin/env python3
"""Validate 1:1 image+caption pairs, pack directly at ZIP root (no nested folder),
verify archive integrity via testzip() + duplicate-entry check, and print SHA-256.

Modes:
  General (default):
    Supports .png/.jpg/.jpeg/.webp (case-insensitive) without implicit format conversion.
    Still rejects duplicate image stems (e.g. 0001.png + 0001.jpg), missing/empty captions,
    and duplicate/nested ZIP entries.

  Colab strict preflight (--colab):
    Enforces the exact Linux Colab template contract before upload/GPU allocation:
    - Lowercase .png images and lowercase .txt captions only
    - At least 16 valid pairs (configurable via --min-pairs)
    - Strict 1:1 stem pairing (no missing/empty captions, no orphan .txt, no stem ambiguity)
    - Unique root-level ZIP entries only

Usage:
    python pack_dataset_root.py <src_dir> <out_zip>
    python pack_dataset_root.py --colab <src_dir> <out_zip>
    python pack_dataset_root.py --colab --check-only <src_dir>
    python pack_dataset_root.py --verify-zip <dataset.zip> [--colab]
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import sys
import zipfile
from pathlib import Path

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
COLAB_MIN_PAIRS = 16


def _format_sample(items: list[str], limit: int = 10) -> str:
    head = items[:limit]
    if len(items) > limit:
        return f"{head} (+{len(items) - limit} more)"
    return str(head)


def validate_dataset(
    src_dir: Path,
    *,
    colab: bool = False,
    min_pairs: int | None = None,
) -> list[tuple[Path, Path]]:
    """Validate source dataset directory and return sorted (image, caption) pairs."""
    if not src_dir.is_dir():
        raise ValueError(f"Source directory not found: {src_dir}")

    effective_min = min_pairs if min_pairs is not None else (COLAB_MIN_PAIRS if colab else 1)
    if effective_min < 1:
        raise ValueError(f"--min-pairs must be >= 1, got {effective_min}")

    entries = sorted((p for p in src_dir.iterdir() if p.is_file()), key=lambda p: p.name)
    all_imgs = [p for p in entries if p.suffix.lower() in IMG_EXTS]
    all_txts = [p for p in entries if p.suffix.lower() == ".txt"]

    errors: list[str] = []

    if not all_imgs:
        raise ValueError(f"No image files found in {src_dir}")

    # Detect duplicate stems among images (e.g. 0001.png + 0001.jpg or case variants).
    imgs_by_stem: dict[str, list[Path]] = defaultdict(list)
    imgs_by_lower_stem: dict[str, list[Path]] = defaultdict(list)
    for img in all_imgs:
        imgs_by_stem[img.stem].append(img)
        imgs_by_lower_stem[img.stem.lower()].append(img)

    dup_img_groups = [
        sorted(p.name for p in group)
        for group in imgs_by_lower_stem.values()
        if len(group) > 1
    ]
    if dup_img_groups:
        errors.append(
            f"Ambiguous duplicate image stem(s) ({len(dup_img_groups)} group(s)): "
            f"{_format_sample([ '/'.join(g) for g in sorted(dup_img_groups) ])}"
        )

    txts_by_lower_stem: dict[str, list[Path]] = defaultdict(list)
    for txt in all_txts:
        txts_by_lower_stem[txt.stem.lower()].append(txt)

    dup_txt_groups = [
        sorted(p.name for p in group)
        for group in txts_by_lower_stem.values()
        if len(group) > 1
    ]
    if dup_txt_groups:
        errors.append(
            f"Ambiguous duplicate caption stem(s) ({len(dup_txt_groups)} group(s)): "
            f"{_format_sample([ '/'.join(g) for g in sorted(dup_txt_groups) ])}"
        )

    if colab:
        bad_imgs = [p.name for p in all_imgs if p.suffix != ".png"]
        if bad_imgs:
            errors.append(
                f"Colab mode requires lowercase .png images only; found {len(bad_imgs)} invalid file(s): "
                f"{_format_sample(bad_imgs)}"
            )

        bad_txts = [p.name for p in all_txts if p.suffix != ".txt"]
        if bad_txts:
            errors.append(
                f"Colab mode requires lowercase .txt captions only; found {len(bad_txts)} invalid file(s): "
                f"{_format_sample(bad_txts)}"
            )

        valid_imgs = [p for p in all_imgs if p.suffix == ".png"]
        txt_map = {p.stem: p for p in all_txts if p.suffix == ".txt"}
    else:
        valid_imgs = all_imgs
        # Prefer exact stem match; fall back to case-insensitive stem for general mode.
        txt_exact = {p.stem: p for p in all_txts}
        txt_lower = {p.stem.lower(): p for p in all_txts}

    missing_txt: list[str] = []
    empty_txt: list[str] = []
    pairs: list[tuple[Path, Path]] = []
    matched_txts: set[str] = set()

    for img in valid_imgs:
        if colab:
            txt = txt_map.get(img.stem)
        else:
            txt = txt_exact.get(img.stem) or txt_lower.get(img.stem.lower())

        if txt is None:
            missing_txt.append(img.name)
            continue

        matched_txts.add(txt.name)
        content = txt.read_text(encoding="utf-8-sig").strip()
        if not content:
            empty_txt.append(txt.name)
            continue
        pairs.append((img, txt))

    if missing_txt:
        errors.append(
            f"Missing caption .txt for {len(missing_txt)} image(s): {_format_sample(missing_txt)}"
        )
    if empty_txt:
        errors.append(
            f"Empty caption .txt for {len(empty_txt)} file(s): {_format_sample(empty_txt)}"
        )

    if colab:
        # Any lowercase .txt that does not match a valid lowercase .png stem is an orphan.
        valid_img_stems = {p.stem for p in valid_imgs}
        orphan_txts = sorted(
            p.name for p in all_txts if p.suffix == ".txt" and p.stem not in valid_img_stems
        )
        if orphan_txts:
            errors.append(
                f"Orphan caption .txt without matching .png ({len(orphan_txts)} file(s)): "
                f"{_format_sample(orphan_txts)}"
            )

    if len(pairs) < effective_min:
        errors.append(
            f"Insufficient valid image+caption pairs: found {len(pairs)}, require at least {effective_min}"
        )

    if errors:
        raise ValueError("\n".join(f"  - {e}" for e in errors))

    # Final defensive uniqueness check on archive root filenames.
    arcnames = [name for img, txt in pairs for name in (img.name, txt.name)]
    dup_arcnames = sorted(name for name, cnt in Counter(arcnames).items() if cnt > 1)
    if dup_arcnames:
        raise ValueError(f"Duplicate ZIP root entries planned: {_format_sample(dup_arcnames)}")

    return pairs


def verify_zip_archive(
    zip_path: Path,
    *,
    colab: bool = False,
    min_pairs: int | None = None,
) -> tuple[int, int]:
    """Verify ZIP archive integrity, root-only layout, unique entries, and 1:1 pairing.

    Returns (pair_count, entry_count).
    """
    if not zip_path.is_file():
        raise ValueError(f"ZIP file not found: {zip_path}")

    effective_min = min_pairs if min_pairs is not None else (COLAB_MIN_PAIRS if colab else 1)

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f"ZIP integrity check failed on entry: {bad}")

        names = zf.namelist()
        if not names:
            raise ValueError(f"ZIP archive is empty: {zip_path}")

        nested = [n for n in names if "/" in n or "\\" in n]
        if nested:
            raise ValueError(f"Unexpected nested paths inside ZIP: {_format_sample(nested)}")

        dup_entries = sorted(name for name, cnt in Counter(names).items() if cnt > 1)
        if dup_entries:
            raise ValueError(
                f"Duplicate ZIP root entry name(s) detected: {_format_sample(dup_entries)}"
            )

        errors: list[str] = []
        img_entries = [n for n in names if Path(n).suffix.lower() in IMG_EXTS]
        txt_entries = [n for n in names if Path(n).suffix.lower() == ".txt"]

        imgs_by_lower_stem: dict[str, list[str]] = defaultdict(list)
        for n in img_entries:
            imgs_by_lower_stem[Path(n).stem.lower()].append(n)
        dup_stems = [
            sorted(g) for g in imgs_by_lower_stem.values() if len(g) > 1
        ]
        if dup_stems:
            errors.append(
                f"Ambiguous duplicate image stem(s) inside ZIP: "
                f"{_format_sample([ '/'.join(g) for g in sorted(dup_stems) ])}"
            )

        if colab:
            bad_imgs = [n for n in img_entries if Path(n).suffix != ".png"]
            if bad_imgs:
                errors.append(
                    f"Colab mode requires lowercase .png inside ZIP; found: {_format_sample(bad_imgs)}"
                )
            bad_txts = [n for n in txt_entries if Path(n).suffix != ".txt"]
            if bad_txts:
                errors.append(
                    f"Colab mode requires lowercase .txt inside ZIP; found: {_format_sample(bad_txts)}"
                )
            other_files = [
                n for n in names if n not in set(img_entries) and n not in set(txt_entries)
            ]
            if other_files:
                errors.append(
                    f"Unexpected non-dataset file(s) inside ZIP: {_format_sample(other_files)}"
                )

            png_stems = {Path(n).stem for n in img_entries if Path(n).suffix == ".png"}
            txt_stems = {Path(n).stem for n in txt_entries if Path(n).suffix == ".txt"}
            missing_txt = sorted(f"{s}.png" for s in (png_stems - txt_stems))
            orphan_txt = sorted(f"{s}.txt" for s in (txt_stems - png_stems))
            if missing_txt:
                errors.append(f"Missing caption .txt in ZIP for: {_format_sample(missing_txt)}")
            if orphan_txt:
                errors.append(f"Orphan caption .txt in ZIP: {_format_sample(orphan_txt)}")

            empty_txt = []
            for n in txt_entries:
                if Path(n).suffix == ".txt":
                    text = zf.read(n).decode("utf-8-sig").strip()
                    if not text:
                        empty_txt.append(n)
            if empty_txt:
                errors.append(f"Empty caption .txt inside ZIP: {_format_sample(empty_txt)}")

            pair_count = len(png_stems & txt_stems)
        else:
            txt_stems_lower = {Path(n).stem.lower() for n in txt_entries}
            img_stems_lower = {Path(n).stem.lower() for n in img_entries}
            missing_txt = sorted(
                n for n in img_entries if Path(n).stem.lower() not in txt_stems_lower
            )
            if missing_txt:
                errors.append(f"Missing caption .txt in ZIP for: {_format_sample(missing_txt)}")
            pair_count = len(img_stems_lower & txt_stems_lower)

        if pair_count < effective_min:
            errors.append(
                f"Insufficient valid pairs in ZIP: found {pair_count}, require at least {effective_min}"
            )

        if errors:
            raise ValueError("\n".join(f"  - {e}" for e in errors))

    return pair_count, len(names)


def pack_dataset(
    src_dir: Path,
    out_zip: Path,
    *,
    colab: bool = False,
    min_pairs: int | None = None,
) -> tuple[int, str]:
    try:
        pairs = validate_dataset(src_dir, colab=colab, min_pairs=min_pairs)
    except ValueError as exc:
        raise SystemExit(f"[ERROR] Dataset validation failed:\n{exc}") from None

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_STORED) as zf:
        for img, txt in pairs:
            # Pack directly at ZIP root so Colab extraction finds every file cleanly.
            zf.write(img, arcname=img.name)
            zf.write(txt, arcname=txt.name)

    try:
        pair_count, entry_count = verify_zip_archive(out_zip, colab=colab, min_pairs=min_pairs)
    except ValueError as exc:
        raise SystemExit(f"[ERROR] Post-pack ZIP verification failed:\n{exc}") from None

    h = hashlib.sha256()
    with out_zip.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    mode_tag = "Colab strict PNG/TXT" if colab else "general"
    print(f"[OK] Packed {pair_count} image+caption pairs ({entry_count} unique root entries, mode={mode_tag})")
    print(f"[OK] Output : {out_zip} ({size_mb:.2f} MB)")
    print(f"[OK] SHA-256: {digest}")
    return pair_count, digest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate 1:1 image+caption pairs and pack directly at ZIP root."
    )
    parser.add_argument(
        "src_dir",
        nargs="?",
        type=Path,
        help="Directory containing paired images and .txt captions",
    )
    parser.add_argument(
        "out_zip",
        nargs="?",
        type=Path,
        help="Destination .zip path (omit when using --check-only or --verify-zip)",
    )
    parser.add_argument(
        "--colab",
        action="store_true",
        help=(
            "Enforce strict Colab preflight rules: lowercase .png + .txt only, "
            "at least 16 pairs, strict 1:1 stems, no orphan/empty captions, no duplicates."
        ),
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run preflight validation on src_dir without creating a ZIP archive.",
    )
    parser.add_argument(
        "--verify-zip",
        type=Path,
        default=None,
        help="Verify an existing dataset .zip archive instead of packing src_dir.",
    )
    parser.add_argument(
        "--min-pairs",
        type=int,
        default=None,
        help=f"Minimum required pairs (defaults to {COLAB_MIN_PAIRS} with --colab, 1 in general mode).",
    )
    args = parser.parse_args(argv)

    if args.verify_zip is not None:
        try:
            pair_count, entry_count = verify_zip_archive(
                args.verify_zip, colab=args.colab, min_pairs=args.min_pairs
            )
        except ValueError as exc:
            raise SystemExit(f"[ERROR] ZIP verification failed:\n{exc}") from None
        mode_tag = "Colab strict PNG/TXT" if args.colab else "general"
        print(
            f"[OK] ZIP verified ({mode_tag}): {pair_count} valid pairs "
            f"({entry_count} unique root entries) in {args.verify_zip}"
        )
        return 0

    if args.src_dir is None:
        parser.error("src_dir is required unless --verify-zip is specified")

    if args.check_only:
        try:
            pairs = validate_dataset(args.src_dir, colab=args.colab, min_pairs=args.min_pairs)
        except ValueError as exc:
            raise SystemExit(f"[ERROR] Preflight check failed:\n{exc}") from None
        mode_tag = "Colab strict PNG/TXT" if args.colab else "general"
        print(f"[OK] Preflight passed ({mode_tag}): {len(pairs)} valid image+caption pairs in {args.src_dir}")
        return 0

    if args.out_zip is None:
        parser.error("out_zip is required unless --check-only or --verify-zip is specified")

    pack_dataset(args.src_dir, args.out_zip, colab=args.colab, min_pairs=args.min_pairs)
    return 0


if __name__ == "__main__":
    sys.exit(main())

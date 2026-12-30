#!/usr/bin/env python3
"""Verify safetensors file integrity by checking exact byte offsets (detects silent truncation)
and print key Kohya LoRA metadata (dim, alpha, steps, epoch).

Usage:
    python verify_safetensors.py <file1.safetensors> [file2.safetensors ...]
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path


def inspect_file(path: Path) -> bool:
    if not path.is_file():
        print(f"[MISSING] {path}")
        return False

    size = path.stat().st_size
    if size < 16:
        print(f"[CORRUPT] {path.name}: file too small ({size} B)")
        return False

    try:
        with path.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            if 8 + hdr_len > size:
                print(f"[TRUNCATED] {path.name}: header_len={hdr_len:,} exceeds file size={size:,}")
                return False
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    except Exception as exc:
        print(f"[CORRUPT] {path.name}: failed to parse safetensors header ({exc})")
        return False

    meta = hdr.get("__metadata__", {})
    tensors = [v for k, v in hdr.items() if k != "__metadata__"]
    if not tensors:
        print(f"[CORRUPT] {path.name}: zero tensors found")
        return False

    max_end = max(t["data_offsets"][1] for t in tensors)
    need = 8 + hdr_len + max_end
    ok = size >= need
    status = "OK" if ok else "TRUNCATED"

    summary = (
        f"[{status}] {path.name} | size={size:,} B | need={need:,} B | tensors={len(tensors)}"
        f" | dim={meta.get('ss_network_dim', '?')}/{meta.get('ss_network_alpha', '?')}"
        f" | steps={meta.get('ss_steps', '?')} | epoch={meta.get('ss_epoch', '?')}"
    )
    print(summary)
    return ok


def main(argv: list[str]) -> int:
    if not argv:
        print("Usage: python verify_safetensors.py <file1.safetensors> [...]", file=sys.stderr)
        return 2
    all_ok = True
    for raw in argv:
        all_ok = inspect_file(Path(raw)) and all_ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

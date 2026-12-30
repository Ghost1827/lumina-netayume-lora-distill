#!/usr/bin/env python3
"""Losslessly calibrate a LoRA's sweet-spot inference weight (e.g. 0.75) to native 1.00
by scaling every `*.alpha` scalar tensor by `scale`.

Mathematically: (alpha * scale) / rank * 1.0 == (alpha / rank) * scale.
Requires: `safetensors` and `torch` (or `numpy` via safetensors.numpy).

Usage:
    python calibrate_lora_1_0.py --in model.safetensors --out model_1.0cal.safetensors --scale 0.75
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path


def verify_offsets(path: Path) -> tuple[bool, int, int]:
    size = path.stat().st_size
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    tensors = [v for k, v in hdr.items() if k != "__metadata__"]
    need = 8 + hdr_len + max(t["data_offsets"][1] for t in tensors)
    return size >= need, size, need


def calibrate(src: Path, dst: Path, scale: float) -> None:
    if not src.is_file():
        raise SystemExit(f"[ERROR] Input file not found: {src}")
    if scale <= 0.0:
        raise SystemExit(f"[ERROR] Scale must be positive, got {scale}")

    ok_in, sz_in, need_in = verify_offsets(src)
    if not ok_in:
        raise SystemExit(f"[ERROR] Input safetensors is truncated: size={sz_in:,} < need={need_in:,}")

    try:
        from safetensors import safe_open
        from safetensors.torch import save_file
    except ImportError as exc:
        raise SystemExit(
            f"[ERROR] Requires `safetensors` and `torch` in the active Python environment ({exc})"
        )

    tensors = {}
    alpha_count = 0
    with safe_open(str(src), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        for key in f.keys():
            t = f.get_tensor(key)
            if key.endswith(".alpha"):
                tensors[key] = (t.float() * scale).to(t.dtype)
                alpha_count += 1
            else:
                tensors[key] = t

    if alpha_count == 0:
        raise SystemExit("[ERROR] No `*.alpha` tensors found; cannot perform lossless alpha calibration.")

    meta["calibrated_native_1_0_scale"] = f"{scale:.6g}"
    if "ss_network_alpha" in meta:
        try:
            orig_a = float(meta["ss_network_alpha"])
            meta["ss_network_alpha_orig"] = meta["ss_network_alpha"]
            meta["ss_network_alpha"] = f"{orig_a * scale:.6g}"
        except ValueError:
            pass

    dst.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(dst), metadata=meta)

    ok_out, sz_out, need_out = verify_offsets(dst)
    if not ok_out:
        raise SystemExit(f"[ERROR] Output verification failed: size={sz_out:,} < need={need_out:,}")

    print(f"[OK] Scaled {alpha_count} `.alpha` tensors by x{scale}")
    print(f"[OK] Saved verified LoRA -> {dst} ({sz_out:,} B)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Losslessly calibrate LoRA sweet-spot weight to native 1.00.")
    parser.add_argument("--in", dest="src", required=True, type=Path, help="Input .safetensors path")
    parser.add_argument("--out", dest="dst", required=True, type=Path, help="Output calibrated .safetensors path")
    parser.add_argument("--scale", required=True, type=float, help="Target sweet-spot multiplier (e.g. 0.75)")
    args = parser.parse_args()
    calibrate(args.src, args.dst, args.scale)
    return 0


if __name__ == "__main__":
    sys.exit(main())

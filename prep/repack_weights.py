"""
OpenSky Weight Repacker (Agent 4: model-prep)
=============================================
Canonical W4A16 split-half packing (SIMD friendly):
  For every 32-weight sub-block within a quantization group:
    byte i = (q[i] & 0xF) | ((q[i+16] & 0xF) << 4),  i = 0..15
  This lets NEON/AVX2 unpack with just AND + SHR (zero shuffles).
Supports group_size 32 and 128 (any multiple of 32), and FP16 scales/zeros.

CLI:
  uv run python prep/repack_weights.py --in w.bin --out w_split.bin --rows 64 --cols 512 --group-size 32 --from interleaved --to split_half
"""

from __future__ import annotations

import argparse
import numpy as np


def pack_q4_split_half(q: np.ndarray) -> np.ndarray:
    """q: uint8 [rows, cols] values 0..15, cols % 32 == 0 -> packed [rows, cols/2]."""
    rows, cols = q.shape
    assert cols % 32 == 0, "cols must be a multiple of 32"
    blocks = q.reshape(rows, cols // 32, 2, 16)  # [rows, blocks, half, 16]
    lo = blocks[:, :, 0, :] & 0x0F
    hi = blocks[:, :, 1, :] & 0x0F
    packed = (lo | (hi << 4)).astype(np.uint8)
    return packed.reshape(rows, cols // 2)


def unpack_q4_split_half(packed: np.ndarray, cols: int) -> np.ndarray:
    rows = packed.shape[0]
    assert cols % 32 == 0
    b = packed.reshape(rows, cols // 32, 16)
    lo = b & 0x0F
    hi = (b >> 4) & 0x0F
    out = np.empty((rows, cols // 32, 2, 16), dtype=np.uint8)
    out[:, :, 0, :] = lo
    out[:, :, 1, :] = hi
    return out.reshape(rows, cols)


def pack_q4_interleaved(q: np.ndarray) -> np.ndarray:
    rows, cols = q.shape
    assert cols % 2 == 0
    return (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)


def unpack_q4_interleaved(packed: np.ndarray, cols: int) -> np.ndarray:
    rows = packed.shape[0]
    out = np.empty((rows, cols), dtype=np.uint8)
    out[:, 0::2] = packed & 0x0F
    out[:, 1::2] = (packed >> 4) & 0x0F
    return out


def repack_interleaved_to_split_half(packed: np.ndarray, cols: int) -> np.ndarray:
    return pack_q4_split_half(unpack_q4_interleaved(packed, cols))


def repack_split_half_to_interleaved(packed: np.ndarray, cols: int) -> np.ndarray:
    return pack_q4_interleaved(unpack_q4_split_half(packed, cols))


def quantize_w4a16_split_half(w: np.ndarray, group_size: int = 32, fp16_stats: bool = True):
    """Asymmetric affine W4A16: w ~= scale * q + zero, q in [0,15], split-half packed."""
    out_d, in_d = w.shape
    assert in_d % group_size == 0, "in_dim must be divisible by group_size"
    assert group_size % 32 == 0, "group_size must be a multiple of 32"
    w_g = w.astype(np.float32).reshape(out_d, in_d // group_size, group_size)
    mn = w_g.min(axis=-1)
    mx = w_g.max(axis=-1)
    span = mx - mn
    scales = np.where(span > 1e-8, span / 15.0, 1.0).astype(np.float32)
    zeros = mn.astype(np.float32)
    q = np.clip(np.rint((w_g - zeros[..., None]) / scales[..., None]), 0, 15).astype(np.uint8)
    q = q.reshape(out_d, in_d)
    packed = pack_q4_split_half(q)
    if fp16_stats:
        scales_out = scales.astype(np.float16)
        zeros_out = zeros.astype(np.float16)
    else:
        scales_out = scales
        zeros_out = zeros
    return packed.tobytes(), scales_out.tobytes(), zeros_out.tobytes()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--cols", type=int, required=True)
    ap.add_argument("--from", dest="src", choices=["interleaved", "split_half"], default="interleaved")
    ap.add_argument("--to", dest="dst", choices=["interleaved", "split_half"], default="split_half")
    args = ap.parse_args()
    raw = np.fromfile(args.inp, dtype=np.uint8).reshape(args.rows, args.cols // 2)
    if args.src == args.dst:
        out = raw
    elif args.src == "interleaved" and args.dst == "split_half":
        out = repack_interleaved_to_split_half(raw, args.cols)
    else:
        out = repack_split_half_to_interleaved(raw, args.cols)
    out.tofile(args.out)
    print(f"[OK] repacked {args.rows}x{args.cols} {args.src} -> {args.dst} ({out.size} bytes) -> {args.out}")


if __name__ == "__main__":
    main()

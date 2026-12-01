#!/usr/bin/env python3
"""LOSSLESS re-encoding of the SOURCE expert codes, measured at zstd-22.

The source checkpoint's experts are already NVFP4: 4-bit E2M1 codes plus an
E4M3 block scale per 16 values, an F32 amax per expert and one outer-scale
denominator. Storing those bytes verbatim is LOSSLESS (cos exactly 1.0) and
costs 4.5 bits/value raw (4 bits of code + 8 bits per 16 values of scale).

This measures what zstd-22 makes of that raw material, which is the true
LOSSLESS floor for the expert bank -- the number any lossy codec should be
compared against.

Usage:
    python lossless_source.py
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SRC = Path("/tmp/srcexp")
LEVEL = 22
N_LAYERS = 24
N_EXPERTS = 128


def log(msg: str) -> None:
    print(f"[ll] {msg}", flush=True)


def zstd_size(data: bytes, level: int = LEVEL) -> int:
    import zstandard as zstd
    return len(zstd.ZstdCompressor(level=level).compress(data))


def entropy_bits_per_byte(data: bytes) -> float:
    cnt = Counter(data)
    n = len(data)
    h = 0.0
    for v in cnt.values():
        p = v / n
        h -= p * math.log2(p)
    return h


def main() -> None:
    import zstandard as zstd
    results = {}
    for which in ("w13", "w2"):
        code_p = SRC / f"model.llm.layers.0.mlp.experts.{which}_weight.bin"
        scale_p = SRC / f"model.llm.layers.0.mlp.experts.{which}_weight_scale.bin"
        codes = code_p.read_bytes()
        scales = scale_p.read_bytes()
        # One layer's worth of all 128 experts.
        cz = zstd_size(codes)
        sz = zstd_size(scales)
        ch = entropy_bits_per_byte(codes)
        sh = entropy_bits_per_byte(scales)
        rows, cols = (2304, 2304) if which == "w13" else (2304, 1152)
        nw = N_EXPERTS * rows * cols
        raw_bits = len(codes) * 8 + len(scales) * 8
        zst_bits = (cz + sz) * 8
        results[which] = {
            "raw_bytes": len(codes) + len(scales),
            "zstd_bytes": cz + sz,
            "code_entropy_bpb": ch,
            "scale_entropy_bpb": sh,
            "raw_bpv": raw_bits / nw,
            "zstd_bpv": zst_bits / nw,
            "zstd_bytes_layer": cz + sz,
        }
        log(f"{which}: raw {len(codes)/1e6:.1f}+{len(scales)/1e6:.1f} MB "
            f"({raw_bits/nw:.3f} bpv) -> zstd-22 {cz/1e6:.1f}+{sz/1e6:.1f} MB "
            f"({zst_bits/nw:.3f} bpv) | code H={ch:.3f} bpb, scale H={sh:.3f} bpb")
        # also: what if codes are stored one-per-byte (for the Huffman stage)?
        # unpack the 4-bit codes and store each as a byte
        arr = np.frombuffer(codes, dtype=np.uint8)
        lo = arr & 0x0F
        hi = arr >> 4
        byte_codes = np.empty(arr.size * 2, dtype=np.uint8)
        byte_codes[0::2] = lo
        byte_codes[1::2] = hi
        bz = zstd_size(byte_codes.tobytes())
        log(f"   as byte-per-value: {bz/1e6:.1f} MB "
            f"({bz*8/nw:.3f} bpv) vs packed {cz/1e6:.1f} MB ({cz*8/nw:.3f} bpv)")

    # project the whole expert bank
    total = 0.0
    for which, r in results.items():
        total += r["zstd_bytes_layer"] * N_LAYERS
    log(f"LOSSLESS expert bank (24 layers) = {total/1e9:.2f} GB")
    log(f"  + fixed cost 1.23 GB -> artifact {total/1e9 + 1.23:.2f} GB (LOSSLESS)")
    print()
    print("LOSSLESS_SOURCE " + json.dumps(
        {"results": results, "bank_gb": total / 1e9,
         "artifact_gb": total / 1e9 + 1.23}, indent=1))


if __name__ == "__main__":
    main()

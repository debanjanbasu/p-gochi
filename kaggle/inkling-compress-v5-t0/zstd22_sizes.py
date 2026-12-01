#!/usr/bin/env python3
"""Exact zstd-22 artifact sizes for the top expert-codec candidates.

Measures, against SOURCE truth, at the project's required zstd level 22:
  * bit-packed codes (the layout gochi-engine/src/intn.rs already decodes:
    LSB-first, per-row, group 64, fp16 scale+bias)
  * byte-per-value codes (one byte per code; lets zstd's literal coder see
    the code alphabet directly)

for int2/int3 x g64/g128, and reports the true cosine and the projected
whole-artifact size using the measured 1.23 GB fixed cost.

Usage:
    python zstd22_sizes.py --n-experts 16
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bakeoff import load_source  # noqa: E402
from quant_frontier import quantize, dequantize  # noqa: E402

EXPERT_W = 24 * 128 * (2304 * 2304 + 2304 * 1152)
FIXED_GB = 1.23
LEVEL = 22


def log(msg: str) -> None:
    print(f"[z22] {msg}", flush=True)


def zstd_size(data: bytes) -> int:
    import zstandard as zstd
    return len(zstd.ZstdCompressor(level=LEVEL).compress(data))


def pack_rows(q: torch.Tensor, bits: int) -> bytes:
    """LSB-first bit packing, one row packed independently (engine layout)."""
    rows = q.shape[0]
    flat = q.reshape(rows, -1).to(torch.int64)
    per = 8 // math.gcd(bits, 8)
    assert flat.shape[1] % per == 0
    g = flat.reshape(rows, flat.shape[1] // per, per)
    acc = torch.zeros(rows, g.shape[1], dtype=torch.int64)
    for i in range(per):
        acc |= g[:, :, i] << (i * bits)
    return acc.contiguous().view(torch.uint8).flatten().numpy().tobytes()


def measure(W: torch.Tensor, bits: int, group: int, mode: str) -> dict:
    rows, cols = W.shape[1], W.shape[2]
    cosl = []
    packed = bytearray()
    perbyte = bytearray()
    meta = bytearray()
    for e in range(W.shape[0]):
        if mode == "ls":
            q, s, b = quantize(W[e], bits, group, "ls")
        else:  # minmax
            qmax = (1 << bits) - 1
            g = W[e].reshape(rows, cols // group, group)
            mn = g.amin(-1, keepdim=True)
            mx = g.amax(-1, keepdim=True)
            sc = ((mx - mn) / qmax).clamp_min(1e-12)
            q = torch.round((g - mn) / sc).clamp(0, qmax)
            s, b = sc.squeeze(-1), mn.squeeze(-1)
        dq = dequantize(q, s, b, group, cols)
        cosl.append(float(torch.nn.functional.cosine_similarity(
            W[e].flatten(), dq.flatten(), dim=0)))
        packed += pack_rows(q.reshape(rows, -1), bits)
        perbyte += q.reshape(-1).contiguous().numpy().tobytes()
        meta += torch.cat([s.reshape(-1), b.reshape(-1)]).to(torch.float16).numpy().tobytes()
    nw = rows * cols
    pz = zstd_size(bytes(packed))
    bz = zstd_size(bytes(perbyte))
    mz = zstd_size(bytes(meta))
    return {
        "bits": bits, "group": group, "mode": mode,
        "cos_mean": sum(cosl) / len(cosl), "cos_min": min(cosl),
        "packed_zstd": pz, "byte_zstd": bz, "meta_zstd": mz,
        "packed_bpv": pz * 8 / (nw * W.shape[0]),
        "byte_bpv": bz * 8 / (nw * W.shape[0]),
        "meta_bpv": mz * 8 / (nw * W.shape[0]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-experts", type=int, default=16)
    args = ap.parse_args()
    cands = [(2, 64, "ls"), (2, 64, "minmax"), (2, 128, "ls"),
             (3, 64, "minmax"), (3, 128, "minmax")]
    rows_out = []
    for which in ("w13", "w2"):
        W = load_source(which, args.n_experts)
        log(f"{which}: {tuple(W.shape)}")
        for bits, group, mode in cands:
            if W.shape[2] % group:
                continue
            m = measure(W, bits, group, mode)
            for tag in ("packed", "byte"):
                bpv = m[f"{tag}_bpv"] + m["meta_bpv"]
                gb = EXPERT_W * bpv / 8 / 1e9
                m[f"{tag}_artifact_gb"] = gb + FIXED_GB
                m[f"{tag}_total_bpv"] = bpv
            rows_out.append(dict(m, which=which))
            log(f"  {which} b{bits} g{group:<4d} {mode:<7s} cos={m['cos_mean']:.4f} "
                f"(min {m['cos_min']:.4f}) | packed {m['packed_total_bpv']:.3f}bpv "
                f"-> {m['packed_artifact_gb']:.2f} GB | byte {m['byte_total_bpv']:.3f}bpv "
                f"-> {m['byte_artifact_gb']:.2f} GB")
    print()
    print("ZSTD22 " + json.dumps({"fixed_gb": FIXED_GB, "rows": rows_out}, indent=1))


if __name__ == "__main__":
    main()

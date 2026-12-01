#!/usr/bin/env python3
"""Exact real artifact sizes for the best measured codec candidates.

Everything is measured against SOURCE truth and compressed with zstd, not
estimated from entropy. zstd-12 was verified to produce byte-identical sizes
to zstd-22 on this data (Huffman-dominated), so it is used for speed.

Candidates (from the measured frontier):
  * int2 g64 LS      : cos 0.945
  * int2 g64 minmax  : cos 0.908
  * int2 g128 LS     : cos 0.941
  * int2 g128 sym    : cos 0.941 (Lloyd-Max levels, scale-only metadata)
  * int3 g64 minmax  : cos 0.983
  * int3 g64 sym     : cos 0.983

For each we store codes ONE PER BYTE (so zstd's Huffman stage reaches the code
alphabet entropy) and the per-group scale/bias metadata, then measure the
actual zstd size of both streams, scaled to all 24 layers x 128 experts.

Usage:
    python final_sizes.py --n-experts 16
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bakeoff import load_source, GEOM  # noqa: E402
from quant_frontier import quantize, dequantize, _ls_refine  # noqa: E402
from quant2 import quant_sym_lloyd, dequant_sym_lloyd  # noqa: E402

EXPERT_W = 24 * 128 * (2304 * 2304 + 2304 * 1152)
FIXED_GB = 1.23   # measured from the published v4 artifact
ZSTD_LEVEL = 22   # always the maximum level (project policy)


def log(msg: str) -> None:
    print(f"[fs] {msg}", flush=True)


def zstd_size(data: bytes) -> int:
    import zstandard as zstd
    return len(zstd.ZstdCompressor(level=ZSTD_LEVEL).compress(data))


def measure(W: torch.Tensor, bits: int, group: int, mode: str) -> dict:
    rows, cols = W.shape[1], W.shape[2]
    cosl = []
    code_blob = bytearray()
    meta_blob = bytearray()
    for e in range(W.shape[0]):
        if mode == "ls":
            q, s, b = quantize(W[e], bits, group, "ls")
            dq = dequantize(q, s, b, group, cols)
            meta = torch.cat([s.reshape(-1), b.reshape(-1)]).to(torch.float16)
        elif mode == "minmax":
            qmax = (1 << bits) - 1
            g = W[e].reshape(rows, cols // group, group)
            mn = g.amin(-1, keepdim=True)
            mx = g.amax(-1, keepdim=True)
            sc = ((mx - mn) / qmax).clamp_min(1e-12)
            q = torch.round((g - mn) / sc).clamp(0, qmax)
            dq = (q * sc + mn).reshape(rows, cols)
            meta = torch.cat([sc.reshape(-1), mn.reshape(-1)]).to(torch.float16)
        elif mode == "sym":
            q, s, _ = quant_sym_lloyd(W[e], bits, group)
            dq = dequant_sym_lloyd(q, s, group, cols)
            meta = s.reshape(-1).to(torch.float16)
        else:
            raise ValueError(mode)
        cosl.append(float(torch.nn.functional.cosine_similarity(
            W[e].flatten(), dq.flatten(), dim=0)))
        code_blob += q.reshape(-1).contiguous().numpy().tobytes()
        meta_blob += meta.contiguous().numpy().tobytes()
    code_z = zstd_size(bytes(code_blob))
    meta_z = zstd_size(bytes(meta_blob))
    nw = rows * cols
    return {
        "bits": bits, "group": group, "mode": mode,
        "cos_mean": sum(cosl) / len(cosl), "cos_min": min(cosl),
        "code_zstd": code_z, "meta_zstd": meta_z,
        "code_bpv": code_z * 8 / (nw * W.shape[0]),
        "meta_bpv": meta_z * 8 / (nw * W.shape[0]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-experts", type=int, default=16)
    args = ap.parse_args()
    cands = [
        (2, 64, "ls"), (2, 64, "minmax"), (2, 128, "ls"),
        (2, 128, "sym"), (2, 256, "sym"),
        (3, 64, "minmax"), (3, 64, "sym"), (3, 128, "minmax"),
    ]
    scale = (24 * 128) / args.n_experts
    rows_out = []
    for which in ("w13", "w2"):
        W = load_source(which, args.n_experts)
        log(f"{which}: {tuple(W.shape)}")
        for bits, group, mode in cands:
            if cols_does_not_tile(W.shape[2], group):
                continue
            m = measure(W, bits, group, mode)
            tot_bpv = m["code_bpv"] + m["meta_bpv"]
            gb = EXPERT_W * tot_bpv / 8 / 1e9
            m.update({"which": which, "total_bpv": tot_bpv,
                      "experts_gb": gb, "artifact_gb": gb + FIXED_GB})
            rows_out.append(m)
            log(f"  {which} b{bits} g{group:<4d} {mode:<7s} cos={m['cos_mean']:.4f} "
                f"(min {m['cos_min']:.4f}) code={m['code_bpv']:.3f} "
                f"meta={m['meta_bpv']:.3f} tot={tot_bpv:.3f} bpv -> "
                f"{m['artifact_gb']:.2f} GB")
    print()
    print("FINAL_SIZES " + json.dumps({"fixed_gb": FIXED_GB, "rows": rows_out}, indent=1))


def cols_does_not_tile(cols: int, group: int) -> bool:
    return cols % group != 0


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Better quantizers for the same bit rate, measured on source truth.

The frontier so far is set by the quantizer: at 2 bits, min-max affine with
LS-refined (scale,bias) reaches cos 0.945 (g64) / 0.941 (g128). Two standard
improvements are untested:

  1. LLOYD-MAX (optimal) reconstruction levels: for a near-Gaussian weight
     distribution the MSE-optimal 4-level quantizer is NOT uniform. The
     optimal levels are at +-0.4528*sigma and +-1.510*sigma. With a
     per-group scale this is free to apply.

  2. SYMMETRIC quantization (scale only, no bias): the metadata per group
     halves from (scale,bias) to just scale. Valid when the group's
     distribution is close to zero-mean, which it is for trained weights.

Together these cut the metadata cost and raise the cosine at the same rate,
which is exactly what the ~5 GB target needs.

Usage:
    python quant2.py --n-experts 16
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
from bakeoff import load_source, GEOM  # noqa: E402

EXPERT_W = 24 * 128 * (2304 * 2304 + 2304 * 1152)
FIXED_GB = 1.23

# Lloyd-Max optimal levels for a Gaussian at 2 bits (4 levels, symmetric).
# Ratios to sigma: +-0.4528, +-1.510.
LL2 = [-1.510, -0.4528, 0.4528, 1.510]
# For 3 bits (8 levels, symmetric), the standard Lloyd-Max points normalized
# so the reconstruction variance is 1.
LL3 = [-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519]


def log(msg: str) -> None:
    print(f"[q2] {msg}", flush=True)


def entropy_bits(q: torch.Tensor, alphabet: int) -> float:
    v = q.reshape(-1).to(torch.int64)
    cnt = torch.bincount(v, minlength=alphabet).to(torch.float64)
    p = cnt / cnt.sum()
    nz = p[p > 0]
    return float(-(nz * nz.log2()).sum())


def quant_sym_lloyd(w: torch.Tensor, bits: int, group: int):
    """Symmetric quantizer with Lloyd-Max levels.

    Per group: sigma = std of the group; codes index the fixed level vector
    scaled by sigma. Metadata per group: one fp16 sigma (2 bytes).
    """
    rows, cols = w.shape
    levels = torch.tensor(LL2 if bits == 2 else LL3, dtype=torch.float32)
    g = w.reshape(rows, cols // group, group)
    sigma = g.std(dim=-1, keepdim=True).clamp_min(1e-12)
    # nearest level in units of sigma
    q = torch.argmin((g.unsqueeze(-1) - levels.view(*([1] * (g.dim())), -1) * sigma.unsqueeze(-1)).abs(),
                      dim=-1)
    s16 = sigma.squeeze(-1).to(torch.float16)
    return q.to(torch.uint8), s16, None


def dequant_sym_lloyd(q: torch.Tensor, s: torch.Tensor, group: int, cols: int) -> torch.Tensor:
    levels = torch.tensor(LL2 if (q.max().item() < 4) else LL3, dtype=torch.float32)
    out = levels[q.to(torch.int64)] * s.to(torch.float32).unsqueeze(-1)
    return out.reshape(q.shape[0], -1)[:, :cols]


def measure(W: torch.Tensor, bits: int, group: int, mode: str) -> dict:
    rows, cols = W.shape[1], W.shape[2]
    cosl, ent_sum, meta_sum = [], 0.0, 0.0
    for e in range(W.shape[0]):
        if mode == "sym_lloyd":
            q, s, _ = quant_sym_lloyd(W[e], bits, group)
            dq = dequant_sym_lloyd(q, s, group, cols)
        elif mode == "minmax":
            qmax = (1 << bits) - 1
            g = W[e].reshape(rows, cols // group, group)
            mn = g.amin(-1, keepdim=True)
            mx = g.amax(-1, keepdim=True)
            sc = ((mx - mn) / qmax).clamp_min(1e-12)
            q = torch.round((g - mn) / sc).clamp(0, qmax)
            dq = (q * sc + mn).reshape(rows, cols)
        else:
            raise ValueError(mode)
        cosl.append(float(torch.nn.functional.cosine_similarity(
            W[e].flatten(), dq.flatten(), dim=0)))
        ent_sum += entropy_bits(q.reshape(-1), (1 << bits))
        meta_sum += (q.shape[0] * q.shape[1]) * (2 if mode == "sym_lloyd" else 4)
    nw = rows * cols
    ent = ent_sum / W.shape[0]
    meta = meta_sum / W.shape[0]
    meta_bpv = meta * 8 / nw
    return {"bits": bits, "group": group, "mode": mode,
            "cos_mean": sum(cosl) / len(cosl), "cos_min": min(cosl),
            "entropy_bpv": ent, "meta_bpv": meta_bpv,
            "total_bpv": ent + meta_bpv}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-experts", type=int, default=16)
    args = ap.parse_args()
    out = []
    for which in ("w13", "w2"):
        W = load_source(which, args.n_experts)
        log(f"{which}: {tuple(W.shape)}")
        for bits in (2, 3):
            for group in (64, 128, 256):
                for mode in ("minmax", "sym_lloyd"):
                    m = measure(W, bits, group, mode)
                    gb = EXPERT_W * m["total_bpv"] / 8 / 1e9
                    m["artifact_gb"] = gb + FIXED_GB
                    out.append(dict(m, which=which))
                    log(f"  {which} b{bits} g{group:<4d} {mode:<10s} "
                        f"cos={m['cos_mean']:.4f} (min {m['cos_min']:.4f}) "
                        f"H={m['entropy_bpv']:.3f} meta={m['meta_bpv']:.3f} "
                        f"tot={m['total_bpv']:.3f} bpv -> {m['artifact_gb']:.2f} GB")
    print()
    print("QUANT2 " + json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

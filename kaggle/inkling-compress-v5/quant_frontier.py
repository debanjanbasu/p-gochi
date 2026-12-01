#!/usr/bin/env python3
"""Rate-distortion frontier for Inkling-2-Mini expert weights, on source truth.

The size target (~5 GB total) needs experts <= ~4.2 GB, i.e. <= 1.37 bits/value
at cos >= 0.95. The source NVFP4 codes carry ~3.07 bits/value of information, so
this is only reachable with a quantizer that beats plain min/max affine.

We compare, per candidate:
  * quantizer: minmax affine vs least-squares-optimal affine vs
    LS-optimal + error diffusion across groups (trellis along the row)
  * group size: 32 / 64 / 128
  * bits: 2 / 3
  * metadata: fp16(scale,bias) vs int8(scale,bias) per group

Reported bits/value = entropy(codes) + metadata bits/value, where the entropy
is the exact empirical entropy of the code alphabet (the floor for any
entropy coder) and metadata is the real stored cost.

Usage:
    python quant_frontier.py --n-experts 4
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bakeoff import load_source, GEOM  # noqa: E402


def log(msg: str) -> None:
    print(f"[qf] {msg}", flush=True)


def _minmax(w: torch.Tensor, bits: int):
    qmax = (1 << bits) - 1
    mn = w.amin(dim=-1, keepdim=True)
    mx = w.amax(dim=-1, keepdim=True)
    s = ((mx - mn) / qmax).clamp_min(1e-12)
    return s, mn


def _ls_refine(w: torch.Tensor, s: torch.Tensor, b: torch.Tensor,
               bits: int, iters: int = 4):
    """Alternate: assign q from (s,b), then re-fit (s,b) by least squares."""
    qmax = (1 << bits) - 1
    for _ in range(iters):
        q = torch.round((w - b) / s).clamp(0, qmax)
        n = w.shape[-1]
        Sqq = (q * q).sum(-1, keepdim=True)
        Sq = q.sum(-1, keepdim=True)
        Sw = w.sum(-1, keepdim=True)
        Sqw = (q * w).sum(-1, keepdim=True)
        det = Sqq * n - Sq * Sq
        s = ((Sqw * n - Sq * Sw) / det.clamp_min(1e-12)).clamp_min(1e-12)
        b = ((Sqq * Sw - Sqw * Sq) / det.clamp_min(1e-12))
        # keep the grid inside the group's range
        b = torch.maximum(b, w.amin(-1, keepdim=True))
        b = torch.minimum(b, w.amax(-1, keepdim=True))
    return s, b


def quantize(w: torch.Tensor, bits: int, group: int, mode: str):
    """Return (codes uint8 [rows, groups, group], scale, bias)."""
    qmax = (1 << bits) - 1
    rows, cols = w.shape
    g = w.reshape(rows, cols // group, group)
    if mode == "minmax":
        s, b = _minmax(g, bits)
        q = torch.round((g - b) / s).clamp(0, qmax)
    elif mode == "ls":
        s, b = _minmax(g, bits)
        s, b = _ls_refine(g, s, b, bits)
        q = torch.round((g - b) / s).clamp(0, qmax)
    elif mode == "ls_erfdiff":
        s, b = _minmax(g, bits)
        s, b = _ls_refine(g, s, b, bits)
        q = torch.round((g - b) / s).clamp(0, qmax)
        # push each group's residual into the next group (row-wise trellis)
        # err[:, i] is the reconstruction error of group i; carry it forward.
        err = g - (q * s + b)
        carry = torch.zeros(rows, group, dtype=g.dtype)
        for i in range(g.shape[1]):
            gi = g[:, i] + carry
            si, bi = s[:, i], b[:, i]
            qi = torch.round((gi - bi) / si).clamp(0, qmax)
            q[:, i] = qi
            carry = err[:, i] - (qi * si + bi - g[:, i])
        # re-fit s,b per group against the (diffused) assignments
        s, b = _ls_refine(g, s, b, bits, iters=2)
        q = torch.round((g - b) / s).clamp(0, qmax)
    else:
        raise ValueError(mode)
    return q.to(torch.uint8), s.squeeze(-1), b.squeeze(-1)


def dequantize(q: torch.Tensor, s: torch.Tensor, b: torch.Tensor,
               group: int, cols: int) -> torch.Tensor:
    out = q.to(torch.float32) * s.unsqueeze(-1) + b.unsqueeze(-1)
    return out.reshape(q.shape[0], -1)[:, :cols]


def entropy_bits(q: torch.Tensor, alphabet: int) -> float:
    """Empirical entropy of the code alphabet, in bits per value."""
    v = q.reshape(-1).to(torch.int64)
    cnt = torch.bincount(v, minlength=alphabet).to(torch.float64)
    p = cnt / cnt.sum()
    nz = p[p > 0]
    return float(-(nz * nz.log2()).sum())


def measure(W: torch.Tensor, bits: int, group: int, mode: str) -> dict:
    qmax = (1 << bits) - 1
    rows, cols = W.shape[1], W.shape[2]
    cos = []
    allq = []
    s_all = []
    b_all = []
    for e in range(W.shape[0]):
        q, s, b = quantize(W[e], bits, group, mode)
        dq = dequantize(q, s, b, group, cols)
        c = float(torch.nn.functional.cosine_similarity(
            W[e].flatten(), dq.flatten(), dim=0))
        cos.append(c)
        allq.append(q.reshape(-1))
        s_all.append(s)
        b_all.append(b)
    qcat = torch.cat(allq)
    ent = entropy_bits(qcat, qmax + 1)
    # metadata: fp16 scale+bias, or int8 scale+bias (per-column int8 needs a
    # per-column max, stored as one extra fp16 per column)
    meta_fp16 = 2 * 2 * rows * cols / group / (rows * cols) * 8
    meta_int8 = 2 * 1 * rows * cols / group / (rows * cols) * 8
    return {
        "bits": bits, "group": group, "mode": mode,
        "cos_mean": sum(cos) / len(cos), "cos_min": min(cos),
        "code_entropy_bpv": ent,
        "meta_bpv_fp16": meta_fp16,
        "meta_bpv_int8": meta_int8,
        "total_bpv_fp16": ent + meta_fp16,
        "total_bpv_int8": ent + meta_int8,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-experts", type=int, default=4)
    ap.add_argument("--which", nargs="+", default=["w13", "w2"])
    args = ap.parse_args()
    EXPERT_W = 24 * 128 * (2304 * 2304 + 2304 * 1152)
    FIXED_GB = 0.83
    out = {}
    for which in args.which:
        W = load_source(which, args.n_experts)
        log(f"{which}: {tuple(W.shape)}")
        rows = []
        for bits in (2, 3):
            for group in (32, 64, 128):
                for mode in ("minmax", "ls", "ls_erfdiff"):
                    m = measure(W, bits, group, mode)
                    for tag in ("fp16", "int8"):
                        bpv = m[f"total_bpv_{tag}"]
                        gb = EXPERT_W * bpv / 8 / 1e9
                        m[f"total_gb_{tag}"] = gb
                        m[f"artifact_gb_{tag}"] = gb + FIXED_GB
                    rows.append(m)
                    log(f"  b{bits} g{group:<4d} {mode:<10s} cos={m['cos_mean']:.4f} "
                        f"(min {m['cos_min']:.4f}) H={m['code_entropy_bpv']:.3f} "
                        f"tot={m['total_bpv_fp16']:.3f}bpw "
                        f"-> {m['artifact_gb_fp16']:.2f} GB (fp16) / "
                        f"{m['artifact_gb_int8']:.2f} GB (int8 meta)")
        out[which] = rows
    print()
    print("QUANT_FRONTIER " + json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

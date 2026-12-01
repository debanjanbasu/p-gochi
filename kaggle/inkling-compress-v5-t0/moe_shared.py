#!/usr/bin/env python3
"""MoE-specific compression: do the 128 experts of a layer share structure?

Two MoE-specific ideas that generic codecs miss:

  A) SHARED BASE + per-expert residual:
       W_e = B + D_e
     where B is one matrix shared by all experts of the layer and D_e is a
     low-rank or quantised per-expert correction. If experts are trained from
     a shared initialisation, D_e may be small.

  B) SHARED SCALE/BIAS SPATIAL MAP: the per-group scale and bias fields of
     different experts may be correlated, so the metadata can be stored once
     per layer plus a small per-expert delta.

Both are measured against the SOURCE truth, with real zstd-22 sizes.

Usage:
    python moe_shared.py --n-experts 32 [--bits 2]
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

EXPERT_W = 24 * 128 * (2304 * 2304 + 2304 * 1152)
FIXED_GB = 1.23


def log(msg: str) -> None:
    print(f"[moe] {msg}", flush=True)


def zstd_size(data: bytes, level: int = 19) -> int:
    import zstandard as zstd
    return len(zstd.ZstdCompressor(level=level).compress(data))


def cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def exp_shared_base(W: torch.Tensor, bits: int, group: int, ranks=(8, 16, 32)) -> list[dict]:
    """W_e = B + low-rank(D_e): B shared, D_e low-rank per expert."""
    n_exp, rows, cols = W.shape
    # B = mean expert (the shared component)
    B = W.mean(dim=0)
    log(f"  B = mean expert: |B|={float(B.abs().mean()):.6f} "
        f"vs |W|={float(W.abs().mean()):.6f}")
    # residual per expert
    D = W - B
    out = []
    for rank in ranks:
        cosl, bytes_res = [], 0.0
        for e in range(n_exp):
            de = D[e]
            u, s, v = torch.svd_lowrank(de, q=min(rank + 8, min(de.shape)), niter=4)
            ur, sr, vr = u[:, :rank], s[:rank], v[:, :rank]
            approx = B + (ur * sr.unsqueeze(0)) @ vr.t()
            cosl.append(cos(W[e], approx))
            bytes_res += (ur.numel() + vr.numel()) * 2 + rank * 2  # bf16 factors
        bytes_res /= n_exp
        nw = rows * cols
        base_bpw = 0.0   # B is stored once per layer: amortized over 128 experts
        base_bytes_layer = rows * cols * 2
        base_bpw = (base_bytes_layer * 8 / nw) / n_exp
        res_bpw = bytes_res * 8 / nw
        bpw = base_bpw + res_bpw
        gb = EXPERT_W * bpw / 8 / 1e9
        r = {"lever": "shared_base_lowrank", "rank": rank,
             "cos_mean": sum(cosl) / len(cosl), "cos_min": min(cosl),
             "bpw": bpw, "gb": gb, "artifact_gb": gb + FIXED_GB}
        out.append(r)
        log(f"  shared base + rank {rank}: cos={r['cos_mean']:.4f} "
            f"(min {r['cos_min']:.4f}) bpw={bpw:.3f} -> {r['artifact_gb']:.2f} GB")
    return out


def exp_shared_base_intn(W: torch.Tensor, bits: int, group: int) -> dict:
    """W_e = B + intN(D_e): B shared (bf16), D_e quantised with intN."""
    n_exp, rows, cols = W.shape
    B = W.mean(dim=0)
    D = W - B
    qmax = (1 << bits) - 1
    cosl = []
    code_blob = bytearray()
    meta_blob = bytearray()
    for e in range(n_exp):
        d = D[e]
        g = d.reshape(rows, cols // group, group)
        mn = g.amin(-1, keepdim=True)
        mx = g.amax(-1, keepdim=True)
        s = ((mx - mn) / qmax).clamp_min(1e-12)
        b = mn
        q = torch.round((g - b) / s).clamp(0, qmax)
        dq = (q * s + b).reshape(rows, cols)
        approx = B + dq
        cosl.append(cos(W[e], approx))
        code_blob += q.reshape(-1).contiguous().numpy().tobytes()
        meta_blob += torch.cat([s.reshape(-1), b.reshape(-1)]).to(torch.float16).numpy().tobytes()
    code_z = zstd_size(bytes(code_blob))
    meta_z = zstd_size(bytes(meta_blob))
    nw = rows * cols
    scale = (24 * 128) / n_exp
    total = (code_z + meta_z) * scale + (rows * cols * 2) * 24  # B once per layer
    gb = total / 1e9
    r = {"lever": "shared_base_intn", "bits": bits, "group": group,
         "cos_mean": sum(cosl) / len(cosl), "cos_min": min(cosl),
         "code_gb": code_z * scale / 1e9, "meta_gb": meta_z * scale / 1e9,
         "base_gb": rows * cols * 2 * 24 / 1e9,
         "artifact_gb": gb + FIXED_GB}
    log(f"  shared base + int{bits}_g{group}(D): cos={r['cos_mean']:.4f} "
        f"(min {r['cos_min']:.4f}) codes={r['code_gb']:.2f} GB "
        f"meta={r['meta_gb']:.2f} GB base={r['base_gb']:.2f} GB "
        f"-> {r['artifact_gb']:.2f} GB")
    return r


def exp_pairwise_similarity(W: torch.Tensor) -> dict:
    """How similar are the experts of a layer to each other?"""
    n = W.shape[0]
    flat = W.reshape(n, -1)
    flat = flat / flat.norm(dim=1, keepdim=True).clamp_min(1e-12)
    sim = flat @ flat.t()
    off = sim[~torch.eye(n, dtype=torch.bool)]
    return {"mean_offdiag_cos": float(off.mean()), "max_offdiag_cos": float(off.max()),
            "min_offdiag_cos": float(off.min())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-experts", type=int, default=32)
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--group", type=int, default=64)
    args = ap.parse_args()
    W = load_source("w13", args.n_experts)
    log(f"w13: {tuple(W.shape)}")
    sim = exp_pairwise_similarity(W)
    log(f"  expert-expert cosine: mean {sim['mean_offdiag_cos']:.4f} "
        f"max {sim['max_offdiag_cos']:.4f} min {sim['min_offdiag_cos']:.4f}")
    out = {"similarity": sim}
    out["shared_base_lowrank"] = exp_shared_base(W, args.bits, args.group)
    out["shared_base_intn"] = exp_shared_base_intn(W, args.bits, args.group)
    print()
    print("MOE_SHARED " + json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

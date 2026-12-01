#!/usr/bin/env python3
"""Final codec experiments for Inkling-2-Mini expert weights, on source truth.

Four levers not yet measured:
  1. larger groups (g256) for int2 -- fewer scale/bias bytes
  2. mixed 2/3-bit allocation per group, chosen by group range (the groups
     whose dynamic range is small get 2 bits, the rest 3)
  3. rank-r residual on top of int2 (is the int2 error low-rank?)
  4. a basis SHARED across the 128 experts of a layer (store the basis once,
     per-expert coefficients only) -- the MoE-specific compression trick

Usage:
    python final_frontier.py --n-experts 8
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
from quant_frontier import quantize, dequantize, entropy_bits, _ls_refine  # noqa: E402

EXPERT_W = 24 * 128 * (2304 * 2304 + 2304 * 1152)
FIXED_GB = 0.83


def log(msg: str) -> None:
    print(f"[ff] {msg}", flush=True)


def project(bpv: float) -> tuple[float, float]:
    gb = EXPERT_W * bpv / 8 / 1e9
    return gb, gb + FIXED_GB


def exp1_larger_groups(W: torch.Tensor) -> list[dict]:
    rows = []
    cols = W.shape[2]
    for group in (128, 256):  # 512 does not divide 2304; groups must tile the row
        for bits in (2, 3):
            cos, ent, meta = [], 0.0, 0.0
            for e in range(W.shape[0]):
                q, s, b = quantize(W[e], bits, group, "ls")
                dq = dequantize(q, s, b, group, cols)
                cos.append(float(torch.nn.functional.cosine_similarity(
                    W[e].flatten(), dq.flatten(), dim=0)))
                ent += entropy_bits(q.reshape(-1), (1 << bits))
                meta += q.shape[0] * q.shape[1] * 4  # fp16 scale+bias per group
            ent /= W.shape[0]
            meta /= W.shape[0]
            nw = W.shape[1] * W.shape[2]
            bpw_fp16 = ent + meta * 8 / nw
            bpw_int8 = ent + meta * 4 / nw
            gb, tot = project(bpw_fp16)
            gbi, toti = project(bpw_int8)
            r = {"lever": "group", "bits": bits, "group": group,
                 "cos": sum(cos) / len(cos), "cos_min": min(cos),
                 "bpw_fp16": bpw_fp16, "bpw_int8": bpw_int8,
                 "gb_fp16": gb, "gb_int8": gbi}
            rows.append(r)
            log(f"  g{group:<4d} b{bits}: cos={r['cos']:.4f} "
                f"bpw(fp16)={bpw_fp16:.3f} -> {tot:.2f} GB | "
                f"bpw(int8)={bpw_int8:.3f} -> {toti:.2f} GB")
    return rows


def exp2_mixed_bits(W: torch.Tensor) -> list[dict]:
    """Per-group 2 or 3 bits, chosen by the group's range (normalized)."""
    rows = []
    cols = W.shape[2]
    group = 64
    cos, bits_used, ent_total = [], 0.0, 0.0
    for e in range(W.shape[0]):
        w = W[e]
        rowsn, cols2 = w.shape
        g = w.reshape(rowsn, cols2 // group, group)
        rng = (g.amax(-1) - g.amin(-1))
        # 3 bits for the top 25% of ranges, 2 bits for the rest
        thr = torch.quantile(rng.float(), 0.75)
        use3 = (rng > thr).float()
        # encode with 3 bits for selected groups, 2 for others
        q = torch.zeros_like(g)
        s = torch.zeros_like(rng)
        b = torch.zeros_like(rng)
        for bits in (2, 3):
            sel = (use3 == bits)
            if not bool(sel.any()):
                continue
            gs = g[sel]
            ss, bb = _minmax_local(gs, bits)
            ss, bb = _ls_refine(gs, ss, bb, bits)
            qq = torch.round((gs - bb) / ss).clamp(0, (1 << bits) - 1)
            q[sel] = qq
            s[sel] = ss
            b[sel] = bb
        dq = (q * s.unsqueeze(-1) + b.unsqueeze(-1)).reshape(rowsn, cols2)
        cos.append(float(torch.nn.functional.cosine_similarity(
            w.flatten(), dq.flatten(), dim=0)))
        bits_used += float(use3.sum()) * 1.0  # extra bit per 3-bit group
        # entropy: treat the 2-bit and 3-bit alphabets separately
        n2 = float((use3 == 2).sum()) * group
        n3 = float((use3 == 3).sum()) * group
        tot_groups = n2 + n3
        if tot_groups == 0:
            continue
        e2 = entropy_bits(q[use3 == 2].reshape(-1), 4) if n2 else 0.0
        e3 = entropy_bits(q[use3 == 3].reshape(-1), 8) if n3 else 0.0
        ent_total += (e2 * n2 + e3 * n3) / tot_groups
    ent_total /= W.shape[0]
    nw = W.shape[1] * W.shape[2]
    groups = W.shape[1] * W.shape[2] / group
    meta_fp16 = groups * 4 * 8 / nw
    meta_int8 = groups * 2 * 8 / nw
    bpw_fp16 = ent_total + meta_fp16
    bpw_int8 = ent_total + meta_int8
    gb, tot = project(bpw_fp16)
    gbi, toti = project(bpw_int8)
    r = {"lever": "mixed23", "cos": sum(cos) / len(cos), "cos_min": min(cos),
         "frac_3bit": bits_used / (W.shape[0] * groups),
         "bpw_fp16": bpw_fp16, "bpw_int8": bpw_int8,
         "gb_fp16": gb, "gb_int8": gbi}
    rows.append(r)
    log(f"  mixed 2/3 (75% thr): cos={r['cos']:.4f} "
        f"frac3={r['frac_3bit']:.2f} bpw(fp16)={bpw_fp16:.3f} -> {tot:.2f} GB | "
        f"bpw(int8)={bpw_int8:.3f} -> {toti:.2f} GB")
    return rows


def _minmax_local(w: torch.Tensor, bits: int):
    qmax = (1 << bits) - 1
    mn = w.amin(dim=-1, keepdim=True)
    mx = w.amax(dim=-1, keepdim=True)
    s = ((mx - mn) / qmax).clamp_min(1e-12)
    return s, mn


def exp3_residual_on_int2(W: torch.Tensor, ranks=(8, 16, 32)) -> list[dict]:
    """Is the int2 error low-rank enough to correct cheaply?"""
    from residual import encode_residual, apply_residual
    rows = []
    cols = W.shape[2]
    group = 128
    for rank in ranks:
        cos2, bytes_lb, bytes_res = [], 0.0, 0.0
        for e in range(W.shape[0]):
            w = W[e]
            q, s, b = quantize(w, 2, group, "ls")
            dq = dequantize(q, s, b, group, cols)
            rp = encode_residual(w - dq, rank)
            dq2 = dq + apply_residual(rp)
            cos2.append(float(torch.nn.functional.cosine_similarity(
                w.flatten(), dq2.flatten(), dim=0)))
            bytes_res += sum(t.numel() * t.element_size() for t in rp.values()
                             if t.dtype != torch.int64)
        bytes_res /= W.shape[0]
        nw = W.shape[1] * W.shape[2]
        # base cost: int2 g128 LS (entropy 1.87 + fp16 meta 0.25)
        base = 1.87 + (nw / group * 4 * 8 / nw)
        res_bpw = bytes_res * 8 / nw
        bpw = base + res_bpw
        gb, tot = project(bpw)
        r = {"lever": "int2_residual", "rank": rank,
             "cos": sum(cos2) / len(cos2), "cos_min": min(cos2),
             "base_bpw": base, "res_bpw": res_bpw, "bpw": bpw, "gb": gb}
        rows.append(r)
        log(f"  int2+g128 + residual r={rank}: cos={r['cos']:.4f} "
            f"res_bpw={res_bpw:.3f} total={bpw:.3f} -> {tot:.2f} GB")
    return rows


def exp4_shared_basis(W: torch.Tensor, ranks=(256, 512, 1024)) -> list[dict]:
    """A basis shared across the layer's experts: store it once, per-expert
    coefficients only."""
    rows = []
    n_exp, rowsn, cols = W.shape
    # shared basis from the stacked experts: SVD of (rows, n_exp*cols)
    stacked = W.reshape(n_exp, rowsn, cols).permute(1, 0, 2).reshape(rowsn, -1)
    q = max(ranks)
    u, s, v = torch.svd_lowrank(stacked, q=q + 16, niter=6)
    for rank in ranks:
        B = u[:, :rank]                      # rows x rank, shared
        cos = []
        bytes_coef = 0.0
        for e in range(n_exp):
            w = W[e]
            c = w.t() @ B                    # cols x rank coefficients
            approx = (B @ c).t()              # rows x cols
            cos.append(float(torch.nn.functional.cosine_similarity(
                w.flatten(), approx.flatten(), dim=0)))
            bytes_coef += c.numel() * 2      # fp16 coefficients
        bytes_coef /= n_exp
        nw = rowsn * cols
        # shared basis cost amortized over 128 experts
        basis_bpw = (rank * rowsn * 2 * 8 / nw) / n_exp
        coef_bpw = bytes_coef * 8 / nw
        bpw = basis_bpw + coef_bpw
        gb, tot = project(bpw)
        r = {"lever": "shared_basis", "rank": rank,
             "cos": sum(cos) / len(cos), "cos_min": min(cos),
             "bpw": bpw, "gb": gb}
        rows.append(r)
        log(f"  shared basis rank {rank}: cos={r['cos']:.4f} "
            f"bpw={bpw:.3f} -> {tot:.2f} GB")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-experts", type=int, default=8)
    ap.add_argument("--which", default="w13")
    args = ap.parse_args()
    W = load_source(args.which, args.n_experts)
    log(f"{args.which}: {tuple(W.shape)}")
    out = {}
    out["exp1_groups"] = exp1_larger_groups(W)
    out["exp2_mixed"] = exp2_mixed_bits(W)
    out["exp3_residual"] = exp3_residual_on_int2(W)
    out["exp4_shared"] = exp4_shared_basis(W)
    print()
    print("FINAL_FRONTIER " + json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

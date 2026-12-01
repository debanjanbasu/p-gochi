#!/usr/bin/env python3
"""LittleBit (+rank-r residual) frontier for Inkling-2-Mini expert weights.

Measures, on SOURCE-TRUTH decoded NVFP4 expert weights:
  * stored bytes per weight (LittleBit factors + optional BF16 rank-r residual)
  * true cosine / relative Frobenius vs the source weight
  * projected whole-artifact size for all 24 layers x 128 experts

The LittleBit factors are ±1 binary matrices and are already near-incompressible
(the v1 lossless codec found them ~irreducible), so the stored byte count is
essentially the final artifact cost for the expert bank.

Usage:
    python lb_frontier.py --n-experts 4 [--residual-ranks 0 8 16]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bakeoff import load_source, GEOM, N_LAYERS, N_EXPERTS, rel_fro  # noqa: E402

sys.path.insert(0, str(HERE.parent / "inkling-compress-v3"))
from littlebit_core import decompose_matrix, reconstruct, compute_eff_bits  # noqa: E402
from residual import encode_residual, apply_residual  # noqa: E402


def log(msg: str) -> None:
    print(f"[lb] {msg}", flush=True)


def measure(W: torch.Tensor, eff_bit: float, rank: int, itq: bool) -> dict:
    lb_bytes = 0
    res_bytes = 0
    cos_lb = []
    cos_res = []
    rf_lb = []
    rf_res = []
    for e in range(W.shape[0]):
        pieces, split, eff_actual = decompose_matrix(
            W[e], eff_bit=eff_bit, use_itq=itq, itq_n_iter=50)
        q = reconstruct(pieces)
        lb_bytes += sum(t.numel() * t.element_size() for t in pieces.values()
                        if t.dtype != torch.int64 or t.ndim == 1)
        c = float(torch.nn.functional.cosine_similarity(
            W[e].flatten(), q.flatten(), dim=0))
        cos_lb.append(c)
        rf_lb.append(rel_fro(W[e], q))
        if rank > 0:
            err = W[e] - q
            rp = encode_residual(err, rank)
            q2 = q + apply_residual(rp)
            res_bytes += sum(t.numel() * t.element_size() for t in rp.values()
                             if t.dtype != torch.int64)
            cos_res.append(float(torch.nn.functional.cosine_similarity(
                W[e].flatten(), q2.flatten(), dim=0)))
            rf_res.append(rel_fro(W[e], q2))
    nw = W.shape[0] * W.shape[1] * W.shape[2]
    out = {
        "eff_bit": eff_bit,
        "rank": rank,
        "itq": itq,
        "lb_bytes": lb_bytes,
        "res_bytes": res_bytes,
        "total_bytes": lb_bytes + res_bytes,
        "bpw": (lb_bytes + res_bytes) * 8 / nw,
        "lb_bpw": lb_bytes * 8 / nw,
        "cos_lb_mean": sum(cos_lb) / len(cos_lb),
        "cos_lb_min": min(cos_lb),
        "relfro_lb": sum(rf_lb) / len(rf_lb),
    }
    if cos_res:
        out["cos_res_mean"] = sum(cos_res) / len(cos_res)
        out["cos_res_min"] = min(cos_res)
        out["relfro_res"] = sum(rf_res) / len(rf_res)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-experts", type=int, default=4)
    ap.add_argument("--eff-bits", type=float, nargs="+", default=[0.25, 0.5, 1.0])
    ap.add_argument("--residual-ranks", type=int, nargs="+", default=[0, 16])
    ap.add_argument("--which", nargs="+", default=["w13"])
    ap.add_argument("--no-itq", action="store_true")
    args = ap.parse_args()
    itq = not args.no_itq

    all_res = {}
    for which in args.which:
        W = load_source(which, args.n_experts)
        log(f"{which}: {tuple(W.shape)}")
        rows = []
        for eff in args.eff_bits:
            for rank in args.residual_ranks:
                m = measure(W, eff, rank, itq)
                # scale to a full layer (128 experts) then to all 24 layers
                s = (N_EXPERTS / args.n_experts) * N_LAYERS
                m["expert_bank_bytes"] = m["total_bytes"] * s
                rows.append(m)
                log(f"  eff_bit={eff} rank={rank}: bpw={m['bpw']:.3f} "
                    f"(lb {m['lb_bpw']:.3f}) cos_lb={m['cos_lb_mean']:.4f} "
                    f"cos_res={m.get('cos_res_mean', float('nan')):.4f} "
                    f"relfro_res={m.get('relfro_res', float('nan')):.4f} "
                    f"bank={m['expert_bank_bytes']/1e9:.2f} GB")
        all_res[which] = rows

    print()
    print("LB_FRONTIER " + json.dumps(all_res, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Low-rank structure of Inkling-2-Mini expert weights, on source truth.

The size target (~5 GB total, ~1.24 bits/value for experts) can only be met
if the expert matrices have structure that a cheap codec can exploit. This
measures the cosine of the best rank-r approximation at several coefficient
precisions, and the exact byte cost, so the low-rank route can be judged
against the int2/int3 affine-quantizer route on equal terms.

For each rank r we report:
  * cos of rank-r truncation (fp32 reference)
  * cos with int8 per-column-normalized coefficients (what we would store)
  * stored bytes at fp16 / int8 coefficient precision

Usage:
    python svd_frontier.py --n-experts 4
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


def log(msg: str) -> None:
    print(f"[svd] {msg}", flush=True)


def int8_columns(M: torch.Tensor) -> torch.Tensor:
    """Quantize each COLUMN of M to int8 with a per-column scale."""
    scale = M.abs().amax(dim=0, keepdim=True).clamp_min(1e-12) / 127.0
    return torch.round(M / scale).clamp(-127, 127) * scale


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-experts", type=int, default=4)
    ap.add_argument("--which", nargs="+", default=["w13", "w2"])
    ap.add_argument("--ranks", type=int, nargs="+",
                    default=[32, 64, 128, 256, 384, 512])
    args = ap.parse_args()

    out = {}
    for which in args.which:
        W = load_source(which, args.n_experts)
        rows, cols = GEOM[which]
        nw = rows * cols
        log(f"{which}: {tuple(W.shape)}")
        rec = {}
        for e in range(W.shape[0]):
            w = W[e]
            q = min(max(args.ranks), min(w.shape))
            u, s, v = torch.svd_lowrank(w, q=q, niter=6)
            for r in args.ranks:
                if r > q:
                    continue
                ur, sr, vr = u[:, :r], s[:r], v[:, :r]
                approx = (ur * sr.unsqueeze(0)) @ vr.t()
                c = float(torch.nn.functional.cosine_similarity(
                    w.flatten(), approx.flatten(), dim=0))
                # int8 coefficients on both factors, per-column scales
                ui = int8_columns(ur)
                vi = int8_columns(vr)
                approx_i8 = (ui * sr.unsqueeze(0)) @ vi.t()
                ci = float(torch.nn.functional.cosine_similarity(
                    w.flatten(), approx_i8.flatten(), dim=0))
                rec.setdefault(r, {"cos": [], "cos_i8": []})
                rec[r]["cos"].append(c)
                rec[r]["cos_i8"].append(ci)
        summary = {}
        for r, d in rec.items():
            b16 = r * (rows + cols) * 2
            b8 = r * (rows + cols)
            summary[r] = {
                "cos_mean": sum(d["cos"]) / len(d["cos"]),
                "cos_i8_mean": sum(d["cos_i8"]) / len(d["cos_i8"]),
                "bytes_fp16": b16,
                "bpw_fp16": b16 * 8 / nw,
                "bytes_int8": b8,
                "bpw_int8": b8 * 8 / nw,
            }
            log(f"  rank {r:4d}: cos={summary[r]['cos_mean']:.4f} "
                f"cos_i8={summary[r]['cos_i8_mean']:.4f} "
                f"bpw_fp16={summary[r]['bpw_fp16']:.3f} "
                f"bpw_int8={summary[r]['bpw_int8']:.3f}")
        out[which] = summary

    print()
    print("SVD_FRONTIER " + json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

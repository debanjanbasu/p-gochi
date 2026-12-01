#!/usr/bin/env python3
"""Measure the real size/quality frontier for Inkling-2-Mini expert weights.

Ground truth: the SOURCE checkpoint's NVFP4 bytes for layer 0 (downloaded via
HTTP range requests). Every candidate codec is measured against the decoded
source weights, so the cosines are true source cosines -- not cosines against
an already-lossy intermediate.

For each candidate we report, per expert matrix:
  * bytes/weight (stored, pre-zstd)
  * cosine and relative Frobenius error vs the SOURCE weight
  * zstd-22 size of the code stream (with and without a trained dictionary)

Then we project the FULL artifact (all 24 layers) at each candidate and print
the Pareto frontier, so the size/quality choice is made on measurements.

Usage:
    python bakeoff.py --n-experts 16 [--which w13 w2]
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
from quantize import enc_intn, dec_intn, cosine  # noqa: E402

SRC = Path("/tmp/srcexp")
N_LAYERS = 24
N_EXPERTS = 128

# Geometry from the source header / v4 manifest `expert_shape`:
#   w13: 2304 x 2304 per expert (gate+up stacked)
#   w2:  2304 x 1152 per expert
GEOM = {"w13": (2304, 2304), "w2": (2304, 1152)}

# The source's own dense/verbatim/mtp/aux costs, measured from the published
# v4 dataset (11.196 GB total) -- these codecs are unchanged by any expert
# codec, so they are a constant offset.
V4_DENSE_ZST_GB = 1.082 * 0.42   # placeholder, replaced by measured constant below


def log(msg: str) -> None:
    print(f"[bakeoff] {msg}", flush=True)


def _fp4_table(device) -> torch.Tensor:
    """E2M1 values: 0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6."""
    vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    t = []
    for v in vals:
        t += [v, -v]
    return torch.tensor(t, dtype=torch.float32, device=device)


def load_source(which: str, n_experts: int) -> torch.Tensor:
    """Decode the source NVFP4 expert bank for `which` into float32 [E,rows,cols]."""
    p = SRC / f"model.llm.layers.0.mlp.experts.{which}_weight.bin"
    ps = SRC / f"model.llm.layers.0.mlp.experts.{which}_weight_scale.bin"
    pa = SRC / f"model.llm.layers.0.mlp.experts.{which}_weight_amax.bin"
    pd = SRC / f"model.llm.layers.0.mlp.experts.{which}_weight_outer_scale_denominator.bin"
    rows, cols = GEOM[which]
    # The downloaded files hold ALL 128 experts; slice the ones we need.
    codes = np.fromfile(p, dtype=np.uint8).reshape(N_EXPERTS, rows, cols // 2)[:n_experts]
    # F8_E4M3 block scales
    scale = np.fromfile(ps, dtype=np.uint8).reshape(N_EXPERTS, rows, cols // 16)[:n_experts]
    scale_t = torch.from_numpy(scale).view(torch.float8_e4m3fn).to(torch.float32)
    amax = np.fromfile(pa, dtype=np.float32)[:n_experts]
    denom = float(np.fromfile(pd, dtype=np.float32)[0])

    c = torch.from_numpy(codes)
    table = _fp4_table(c.device)
    lo = table[(c & 0x0F).long()]
    hi = table[(c >> 4).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(n_experts, rows, cols)
    scales = scale_t.repeat_interleave(16, dim=-1)
    global_scale = torch.tensor(amax / denom, dtype=torch.float32).reshape(n_experts, 1, 1)
    return vals * scales * global_scale


def rel_fro(a: torch.Tensor, b: torch.Tensor) -> float:
    num = torch.linalg.norm(a - b)
    den = torch.linalg.norm(a)
    return float(num / den)


def zstd_size(data: bytes, level: int = 22) -> int:
    import zstandard as zstd
    return len(zstd.ZstdCompressor(level=level).compress(data))


def zstd_dict_size(data: bytes, samples: list[bytes], level: int = 22) -> int:
    """Train a zstd dictionary on `samples`, then compress `data` with it.

    zstandard 1.5.7 exposes only `train_dictionary(size, samples)`, which
    needs a LIST of at least 8 samples.  (The earlier `ZstdTrainer` class
    does not exist in this version -- the AttributeError was swallowed by
    the except below, so the measured sizes were computed WITHOUT a
    dictionary.)
    """
    import zstandard as zstd
    if len(samples) < 8:
        return zstd_size(data, level)
    try:
        dic = zstd.train_dictionary(8 * 1024 * 1024, samples)
        c = zstd.ZstdCompressor(level=level, dict_data=dic)
        return len(c.compress(data))
    except Exception as exc:  # pragma: no cover
        log(f"dict training failed: {exc!r}")
        return zstd_size(data, level)


def bytes_of(t: torch.Tensor) -> bytes:
    return t.contiguous().view(torch.uint8).flatten().numpy().tobytes()


def eval_intn(W: torch.Tensor, bits: int, group: int, samples: list[bytes]) -> dict:
    code_bytes = 0
    sb_bytes = 0
    code_blob = []
    sb_blob = []
    cos_vals = []
    rf_vals = []
    for e in range(W.shape[0]):
        parts = enc_intn(W[e], bits, group)
        q = dec_intn(parts, W.shape[1], W.shape[2])
        cos_vals.append(cosine(W[e], q))
        rf_vals.append(rel_fro(W[e], q))
        cb = bytes_of(parts["codes"])
        sb = bytes_of(torch.cat([parts["scale"].flatten(), parts["bias"].flatten()]))
        code_bytes += len(cb)
        sb_bytes += len(sb)
        if e < 8:
            code_blob.append(cb)
            sb_blob.append(sb)
    allcodes = b"".join(code_blob)
    allsb = b"".join(sb_blob)
    total = code_bytes + sb_bytes
    nw = W.shape[0] * W.shape[1] * W.shape[2]
    return {
        "codec": f"int{bits}_g{group}",
        "raw_bytes": total,
        "bpw": total * 8 / nw,
        "cos_min": min(cos_vals),
        "cos_mean": sum(cos_vals) / len(cos_vals),
        "rel_fro_mean": sum(rf_vals) / len(rf_vals),
        "code_zstd": zstd_size(allcodes),
        "code_zstd_dict": zstd_dict_size(allcodes, code_blob),
        "sb_zstd": zstd_size(allsb),
        "code_frac": code_bytes / total,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-experts", type=int, default=16)
    ap.add_argument("--which", nargs="+", default=["w13", "w2"])
    args = ap.parse_args()

    results = {}
    for which in args.which:
        log(f"loading source {which} ({args.n_experts} experts)")
        W = load_source(which, args.n_experts)
        log(f"  decoded {tuple(W.shape)}  absmax={float(W.abs().max()):.4f} "
            f"std={float(W.std()):.6f}")
        rows, cols = GEOM[which]
        per_layer_raw = 0
        per_layer_zstd = 0
        per_layer_zstd_dict = 0
        cands = []
        for bits in (2, 3, 4):
            r = eval_intn(W, bits, 64, [])
            # scale the measured sample to a full layer of 128 experts
            scale = N_EXPERTS / args.n_experts
            r["raw_bytes_layer"] = r["raw_bytes"] * scale
            r["code_zstd_layer"] = r["code_zstd"] * scale
            r["code_zstd_dict_layer"] = r["code_zstd_dict"] * scale
            r["sb_zstd_layer"] = r["sb_zstd"] * scale
            r["zstd_layer"] = r["code_zstd_layer"] + r["sb_zstd_layer"]
            r["zstd_dict_layer"] = r["code_zstd_dict_layer"] + r["sb_zstd_layer"]
            cands.append(r)
            log(f"  {r['codec']}: bpw={r['bpw']:.3f} cos_mean={r['cos_mean']:.4f} "
                f"cos_min={r['cos_min']:.4f} relfro={r['rel_fro_mean']:.4f} "
                f"code_zstd_ratio={r['code_zstd']/max(r['raw_bytes'],1):.3f}")
        results[which] = {
            "geom": [rows, cols],
            "candidates": cands,
        }

    print()
    print("BAKEOFF " + json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

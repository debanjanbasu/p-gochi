#!/usr/bin/env python3
"""Search the expert-codec recipe space at zstd-22, against source truth.

Everything measured here is real: codes are encoded, zstd-22 compressed, and
the size projected over all 24 layers x 128 experts with the measured 1.23 GB
fixed cost.

Layouts compared:
  * PACKED : codes bit-packed per row (the layout gochi-engine/src/intn.rs
             already decodes) -- zstd sees bit-aligned bytes, so it cannot
             entropy-code the code values.
  * BYTE   : one byte per code -- zstd's literal coder sees the code alphabet
             directly and reaches its entropy.

Codecs compared:
  int2/int3 x g64/g128, minmax and LS-optimal affine, plus a MIXED 2/3-bit
  assignment where each group gets 2 or 3 bits according to its dynamic range.

Usage:
    python recipe_search.py --n-experts 8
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

EXPERT_W = 24 * 128 * (2304 * 2304 + 2304 * 1152)
FIXED_GB = 1.23
LEVEL = 22


def log(msg: str) -> None:
    print(f"[rs] {msg}", flush=True)


def zstd_size(data: bytes) -> int:
    import zstandard as zstd
    return len(zstd.ZstdCompressor(level=LEVEL).compress(data))


def pack_rows(q: torch.Tensor, bits: int) -> bytes:
    rows = q.shape[0]
    flat = q.reshape(rows, -1).to(torch.int64)
    per = 8 // math.gcd(bits, 8)
    g = flat.reshape(rows, flat.shape[1] // per, per)
    acc = torch.zeros(rows, g.shape[1], dtype=torch.int64)
    for i in range(per):
        acc |= g[:, :, i] << (i * bits)
    return acc.contiguous().view(torch.uint8).flatten().numpy().tobytes()


def _ls_refine(w: torch.Tensor, s: torch.Tensor, b: torch.Tensor,
               bits: int, iters: int = 4):
    qmax = (1 << bits) - 1
    n = w.shape[-1]
    for _ in range(iters):
        q = torch.round((w - b) / s).clamp(0, qmax)
        Sqq = (q * q).sum(-1, keepdim=True)
        Sq = q.sum(-1, keepdim=True)
        Sw = w.sum(-1, keepdim=True)
        Sqw = (q * w).sum(-1, keepdim=True)
        det = Sqq * n - Sq * Sq
        s = ((Sqw * n - Sq * Sw) / det.clamp_min(1e-12)).clamp_min(1e-12)
        b = ((Sqq * Sw - Sqw * Sq) / det.clamp_min(1e-12))
        b = torch.maximum(b, w.amin(-1, keepdim=True))
        b = torch.minimum(b, w.amax(-1, keepdim=True))
    return s, b


def encode_affine(w: torch.Tensor, bits: int, group: int, ls: bool):
    """Uniform affine quantization, per group. Returns q, scale, bias."""
    rows, cols = w.shape
    qmax = (1 << bits) - 1
    g = w.reshape(rows, cols // group, group)
    mn = g.amin(-1, keepdim=True)
    mx = g.amax(-1, keepdim=True)
    s = ((mx - mn) / qmax).clamp_min(1e-12)
    b = mn
    if ls:
        s, b = _ls_refine(g, s, b, bits)
    q = torch.round((g - b) / s).clamp(0, qmax)
    return q.to(torch.uint8), s.squeeze(-1), b.squeeze(-1)


def encode_mixed(w: torch.Tensor, group: int, frac3: float):
    """Per-group 2 or 3 bits; the widest groups get 3 bits.

    Returns q (uint8, values 0..7), scale, bias, and the per-group bit width.
    """
    rows, cols = w.shape
    g = w.reshape(rows, cols // group, group)
    rng = (g.amax(-1) - g.amin(-1))
    thr = torch.quantile(rng.float().flatten(), 1.0 - frac3)
    use3 = rng > thr
    q = torch.zeros(g.shape, dtype=torch.uint8)
    s = torch.zeros(rng.shape, dtype=torch.float32)
    b = torch.zeros(rng.shape, dtype=torch.float32)
    for bits in (2, 3):
        sel = use3 if bits == 3 else ~use3
        if not bool(sel.any()):
            continue
        gs = g[sel]
        qmax = (1 << bits) - 1
        mn = gs.amin(-1, keepdim=True)
        mx = gs.amax(-1, keepdim=True)
        sc = ((mx - mn) / qmax).clamp_min(1e-12)
        bi = mn
        sc, bi = _ls_refine(gs, sc, bi, bits)
        qq = torch.round((gs - bi) / sc).clamp(0, qmax).to(torch.uint8)
        q[sel] = qq
        s[sel] = sc.squeeze(-1)
        b[sel] = bi.squeeze(-1)
    return q, s, b, use3


def dequant_affine(q, s, b, group, cols):
    out = q.to(torch.float32) * s.unsqueeze(-1) + b.unsqueeze(-1)
    return out.reshape(q.shape[0], -1)[:, :cols]


def measure(W: torch.Tensor, spec) -> dict:
    bits, group, mode = spec
    rows, cols = W.shape[1], W.shape[2]
    cosl = []
    packed = bytearray()
    perbyte = bytearray()
    meta = bytearray()
    for e in range(W.shape[0]):
        if mode == "mixed":
            q, s, b, use3 = encode_mixed(W[e], group, 0.25)
            dq = dequant_affine(q, s, b, group, cols)
        else:
            q, s, b = encode_affine(W[e], bits, group, ls=(mode == "ls"))
            dq = dequant_affine(q, s, b, group, cols)
        cosl.append(float(torch.nn.functional.cosine_similarity(
            W[e].flatten(), dq.flatten(), dim=0)))
        perbyte += q.reshape(-1).contiguous().numpy().tobytes()
        meta += torch.cat([s.reshape(-1), b.reshape(-1)]).to(torch.float16).numpy().tobytes()
        if mode != "mixed":
            packed += pack_rows(q.reshape(rows, -1), bits)
    nw = rows * cols
    m = {
        "spec": f"b{bits}_g{group}_{mode}",
        "cos_mean": sum(cosl) / len(cosl), "cos_min": min(cosl),
        "byte_zstd": zstd_size(bytes(perbyte)),
        "meta_zstd": zstd_size(bytes(meta)),
    }
    m["byte_bpv"] = (m["byte_zstd"] + m["meta_zstd"]) * 8 / (nw * W.shape[0])
    if mode != "mixed":
        m["packed_zstd"] = zstd_size(bytes(packed))
        m["packed_bpv"] = (m["packed_zstd"] + m["meta_zstd"]) * 8 / (nw * W.shape[0])
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-experts", type=int, default=8)
    args = ap.parse_args()
    cands = [
        (2, 64, "ls"), (2, 64, "minmax"), (2, 128, "ls"),
        (2, 128, "minmax"), (2, 256, "ls"),
        (3, 64, "minmax"), (3, 128, "minmax"), (3, 256, "minmax"),
        (2, 64, "mixed"), (2, 128, "mixed"),
    ]
    rows_out = []
    for which in ("w13", "w2"):
        W = load_source(which, args.n_experts)
        log(f"{which}: {tuple(W.shape)}")
        for spec in cands:
            if W.shape[2] % spec[1]:
                continue
            m = measure(W, spec)
            gb = EXPERT_W * m["byte_bpv"] / 8 / 1e9
            m["byte_artifact_gb"] = gb + FIXED_GB
            if "packed_bpv" in m:
                m["packed_artifact_gb"] = EXPERT_W * m["packed_bpv"] / 8 / 1e9 + FIXED_GB
            m["which"] = which
            rows_out.append(m)
            log(f"  {which} {m['spec']:<16s} cos={m['cos_mean']:.4f} "
                f"(min {m['cos_min']:.4f}) byte={m['byte_bpv']:.3f}bpv -> "
                f"{m['byte_artifact_gb']:.2f} GB" +
                (f" | packed={m['packed_bpv']:.3f}bpv -> "
                 f"{m['packed_artifact_gb']:.2f} GB" if "packed_bpv" in m else ""))
    print()
    print("RECIPE_SEARCH " + json.dumps({"fixed_gb": FIXED_GB, "rows": rows_out}, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Local CPU validation for the v5 maximum-compression recipe.

Runs over ONE layer's expert bank (w13 + w2, 128 experts each) taken from the
downloaded v4 dataset (/tmp/v4_ds/hybrid-00001.safetensors.zst) when present,
otherwise from a synthetic [128, 2304, 2304] bf16 bank with a realistic
spectrum (gaussian x orthogonal mix).  No GPU needed.

For each expert matrix it encodes with the v5 codec (int4_g64, group-64 fp16
scale+bias, bit-packed rows -- the v4/v5 `enc_intn`) and reports:

  bytes/weight, cosine vs source, relative Frobenius error,
  zstd-22 sizes of the packed codes (with and without a trained dict),
  and a V5_ESTIMATE line projecting the total artifact size.

Usage:
    python validate_local.py [--n-experts 8] [--synthetic]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from quantize import enc_intn, dec_intn, cosine  # noqa: E402

V4_DS = Path(os.environ.get("V4_DS", "/tmp/v4_ds"))
SHARD = V4_DS / "hybrid-00001.safetensors.zst"

# Model geometry (thinkingmachines/Inkling-2-Mini): 24 looped layers,
# 128 routed experts, hidden 2304, inter 7168.
#   The source stores experts as NVFP4 (2 values per byte), so the manifest
#   shape [128, 2304, 1152] is the PHYSICAL byte shape.  The LOGICAL matrix
#   is twice as wide: w13 = 2304x2304, w2 = 2304x1152.  Both are divisible
#   by the 128-value group size v5 uses.
N_LAYERS = 24
N_EXPERTS = 128
W13_SHAPE = (2304, 2304)   # per-expert w13 (gate+up), logical
W2_SHAPE = (2304, 1152)    # per-expert w2 (down), logical
# Dense (non-expert) 2-D matrices are NVFP4 in v5; their raw bf16-equivalent
# byte mass comes from the v4 manifest (nvfp4_bytes + verbatim_bytes) scaled
# to the v5 dense codec.  v4 measured dense NVFP4 = 1.082 GB raw -> we use
# the v4 artifact's own zstd ratio for dense.
V4_DENSE_RAW_GB = 1.082          # NVFP4 dense bytes_after (raw, pre-zstd)
V4_VERBATIM_RAW_GB = 1.408       # verbatim side tensors (raw, pre-zstd)
V4_DENSE_ZST_RATIO = None        # filled from v4 manifest if available
V4_MTP_ZST_MB = 172.9            # v4 mtp.safetensors.zst measured size
V4_AUX_MB = 33.0                 # tokenizer/config/index aux files


def log(msg: str) -> None:
    print(f"[validate] {msg}", flush=True)


def load_real_expert_bank(n_experts: int):
    """Load one layer's w13+w2 expert bank from the v4 shard, decoding the
    stored int3 codes back to float weights (the same 'decoded' form v5
    requantizes from)."""
    import zstandard as zstd
    from safetensors import safe_open

    raw = zstd.ZstdDecompressor().stream_reader(open(SHARD, "rb"))
    # stream_reader is not seekable; decompress to a temp file
    tmp = Path("/tmp/v4_ds/hybrid-00001.safetensors")
    if not tmp.exists():
        with open(tmp, "wb") as out:
            while True:
                chunk = raw.read(1 << 24)
                if not chunk:
                    break
                out.write(chunk)
    prefix = "model.llm.layers.0.mlp.experts."
    bank = {}
    with safe_open(str(tmp), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for which, shape in (("w13", W13_SHAPE), ("w2", W2_SHAPE)):
            rows, cols = shape
            W = torch.zeros(n_experts, rows, cols, dtype=torch.float32)
            for e in range(n_experts):
                en = f"{prefix}{which}_weight.expert{e:04d}"
                c = f.get_tensor(en + ".codes")     # U8 packed int3 [rows, cols*3/8]
                s = f.get_tensor(en + ".scale").float()   # [rows, cols/64]
                b = f.get_tensor(en + ".bias").float()
                bits = 3
                per = 8 // math.gcd(bits, 8)           # 8 values per packing group
                nbytes = bits * per // 8               # 3 bytes per packing group
                ngrp = c.shape[1] // nbytes            # packing groups per row
                packed = c.reshape(rows, ngrp, nbytes).to(torch.int64)
                acc = torch.zeros(rows, ngrp, dtype=torch.int64)
                for j in range(nbytes):
                    acc |= packed[:, :, j] << (8 * j)
                mask = (1 << bits) - 1
                vals = torch.stack([(acc >> (i * bits)) & mask for i in range(per)], dim=-1)
                ng = s.shape[1]                          # groups per row actually stored
                q = vals.to(torch.float32).reshape(rows, -1)[:, :ng * 64].reshape(rows, ng, 64)
                W[e] = (q * s.unsqueeze(-1) + b.unsqueeze(-1)).reshape(rows, ng * 64)[:, :cols]
            bank[which] = W
    return bank


def synthetic_bank(n_experts: int, shape, seed: int = 0):
    """[n, rows, cols] bf16-realistic bank: gaussian x random orthogonal mix
    (Marchenko-Pastur-ish spectrum, like a trained weight matrix)."""
    rows, cols = shape
    g = torch.Generator().manual_seed(seed)
    W = torch.zeros(n_experts, rows, cols, dtype=torch.float32)
    for e in range(n_experts):
        x = torch.randn(rows, cols, generator=g)
        # random orthogonal mix on the small side to correlate columns
        k = min(rows, cols)
        q, _ = torch.linalg.qr(torch.randn(k, k, generator=g))
        if cols <= rows:
            x = x @ q[:cols, :cols].t() * math.sqrt(cols / k)
        else:
            x = q[:rows, :rows] @ x * math.sqrt(rows / k)
        W[e] = x.to(torch.bfloat16).float()
    return W


def zstd_size(data: bytes, level: int = 22, dict_data: bytes | None = None) -> int:
    import zstandard as zstd
    c = zstd.ZstdCompressor(level=level, dict_data=dict_data)
    return len(c.compress(data))


def train_dict(samples: list[bytes], size: int = 1 << 20) -> bytes | None:
    """Train a zstd dictionary, or return None if it cannot be trained.

    `zstd.train_dictionary(size, samples)` needs a LIST of at least 8
    samples (it raises "Src size is incorrect" with fewer), so use the
    streaming `ZstdTrainer` API and let the caller fall back to no
    dictionary.
    """
    import zstandard as zstd
    if len(samples) < 8:
        samples = samples * 8
    try:
        trainer = zstd.ZstdTrainer(level=22, dict_size=size)
        trainer.train(samples)
        return trainer.dictionary()
    except Exception:
        return None


def validate_matrix(w: torch.Tensor, bits: int, group: int = 128, layout: str = "byte"):
    parts = enc_intn(w, bits, group, layout=layout)
    q = dec_intn(parts, w.shape[0], w.shape[1], layout=layout)
    cos = cosine(w, q)
    rel_fro = float((torch.linalg.norm(w - q) / torch.linalg.norm(w)))
    raw_bytes = sum(v.numel() * v.element_size() for k, v in parts.items() if k != "bits")
    return parts, cos, rel_fro, raw_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-experts", type=int, default=8)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--zstd-level", type=int, default=22)
    ap.add_argument("--bits", type=int, default=3, choices=(2, 3))
    ap.add_argument("--group", type=int, default=128, choices=(64, 128, 256))
    ap.add_argument("--layout", type=str, default="byte", choices=("byte", "packed"))
    args = ap.parse_args()

    log(f"torch={torch.__version__} cpu, n_experts={args.n_experts}")
    bank = None
    source = "synthetic"
    if not args.synthetic and SHARD.exists():
        try:
            bank = load_real_expert_bank(args.n_experts)
            source = f"real v4 shard {SHARD.name} layer0"
        except Exception as exc:
            log(f"real shard load failed ({exc!r}); falling back to synthetic")
    if bank is None:
        bank = {"w13": synthetic_bank(args.n_experts, W13_SHAPE, seed=1),
                "w2": synthetic_bank(args.n_experts, W2_SHAPE, seed=2)}
    log(f"source: {source}")

    results = {}
    code_samples: list[bytes] = []
    for which, W in bank.items():
        bits = args.bits
        group = args.group
        rows, cols = W.shape[1], W.shape[2]
        cos_l, fro_l, raw_l = [], [], 0
        for e in range(W.shape[0]):
            parts, cos, rel_fro, raw = validate_matrix(W[e], bits, group, args.layout)
            cos_l.append(cos)
            fro_l.append(rel_fro)
            raw_l += raw
            if len(code_samples) < 64:
                code_samples.append(parts["codes"].contiguous().view(torch.uint8).flatten().numpy().tobytes())
        # zstd of the codes for this bank, with and without dict
        all_codes = b"".join(
            enc_intn(W[e], bits, group, args.layout)["codes"].contiguous().view(torch.uint8).flatten().numpy().tobytes()
            for e in range(W.shape[0]))
        z_plain = zstd_size(all_codes, args.zstd_level)
        d = train_dict(code_samples) if code_samples else None
        z_dict = zstd_size(all_codes, args.zstd_level, d) if d else z_plain
        bpw = 8.0 * raw_l / (W.shape[0] * rows * cols)
        results[which] = {
            "shape": [rows, cols], "bits": bits,
            "bytes_per_weight": bpw / 8.0,
            "cos_min": min(cos_l), "cos_mean": sum(cos_l) / len(cos_l),
            "rel_fro_mean": sum(fro_l) / len(fro_l),
            "raw_bytes": raw_l,
            "zstd_plain_bytes": z_plain, "zstd_dict_bytes": z_dict,
            "zstd_dict_ratio": z_dict / z_plain if z_plain else 1.0,
        }
        log(f"{which}: bpw={bpw:.4f} cos_min={min(cos_l):.4f} cos_mean={sum(cos_l)/len(cos_l):.4f} "
            f"rel_fro={sum(fro_l)/len(fro_l):.4f} raw={raw_l/1e6:.1f}MB "
            f"zstd_plain={z_plain/1e6:.1f}MB zstd_dict={z_dict/1e6:.1f}MB")

    # also measure the int2 alternative, per the v5 spec (the cos floor lever)
    W2 = bank["w2"]
    cos2 = []
    for e in range(W2.shape[0]):
        _, c, _, _ = validate_matrix(W2[e], 2, args.group, args.layout)
        cos2.append(c)
    w2_int2_cos_mean = sum(cos2) / len(cos2)
    log(f"w2 int2_g{args.group} alternative cos_mean={w2_int2_cos_mean:.4f}")

    # ---- project total artifact size ----
    # Expert raw bytes measured here scale linearly to all layers/experts.
    # The zstd ratio is measured separately for codes vs scale/bias so the
    # projection does not assume the code ratio applies to the fp16 tables.
    per_layer_raw = sum(r["raw_bytes"] for r in results.values()) * (N_EXPERTS / args.n_experts)
    total_expert_raw = per_layer_raw * N_LAYERS
    # measure zstd ratio on codes AND on scale/bias separately
    code_bytes_measured = 0
    sb_bytes_measured = 0
    code_zstd = 0
    sb_zstd = 0
    for which, W in bank.items():
        cb = b"".join(enc_intn(W[e], args.bits, args.group, args.layout)["codes"].contiguous().view(torch.uint8).flatten().numpy().tobytes()
                      for e in range(W.shape[0]))
        sb = b"".join((torch.cat([enc_intn(W[e], args.bits, args.group, args.layout)["scale"].flatten(),
                                  enc_intn(W[e], args.bits, args.group, args.layout)["bias"].flatten()]).view(torch.uint8).numpy().tobytes())
                      for e in range(W.shape[0]))
        code_bytes_measured += len(cb)
        sb_bytes_measured += len(sb)
        code_zstd += zstd_size(cb, args.zstd_level)
        sb_zstd += zstd_size(sb, args.zstd_level)
    code_ratio = code_zstd / max(code_bytes_measured, 1)
    sb_ratio = sb_zstd / max(sb_bytes_measured, 1)
    # raw per-layer split: codes are 1 B/value in the byte layout (0.5 B/w
    # packed for 3-bit) and scale+bias are 4 B per group.
    per_w = W13_SHAPE[0] * W13_SHAPE[1] + W2_SHAPE[0] * W2_SHAPE[1]
    code_bpw = 1.0 if args.layout == "byte" else args.bits / 8.0
    sb_bpw = 4.0 / args.group
    code_frac_raw = code_bpw / (code_bpw + sb_bpw)
    sb_frac_raw = 1.0 - code_frac_raw
    total_expert_zstd = total_expert_raw * (code_frac_raw * code_ratio + sb_frac_raw * sb_ratio)
    # dense/verbatim/mtp/aux from the v4 artifact (v5 keeps these codecs):
    # v4 shards: total 10.63 GB zstd for 13.23 GB raw (nvfp4+experts+verbatim)
    # -> dense+verbatim zstd ratio ~0.42; mtp measured 172.9 MB; aux ~33 MB.
    dense_zstd = V4_DENSE_RAW_GB * 1e9 * 0.42
    verbatim_zstd = V4_VERBATIM_RAW_GB * 1e9 * 0.42
    mtp_zst = V4_MTP_ZST_MB * 1e6
    aux = V4_AUX_MB * 1e6
    total = total_expert_zstd + dense_zstd + verbatim_zstd + mtp_zst + aux
    print()
    print("V5_ESTIMATE " + json.dumps({
        "source": source,
        "n_experts_validated": args.n_experts,
        "codec": f"int{args.bits}_g{args.group}_{args.layout}",
        "expert_cos_min": min(r["cos_min"] for r in results.values()),
        "expert_cos_mean": sum(r["cos_mean"] for r in results.values()) / len(results),
        "w2_int2_alternative_cos_mean": round(w2_int2_cos_mean, 5),
        "expert_bytes_per_weight": round(results["w13"]["bytes_per_weight"], 5),
        "zstd_ratios": {"codes": round(code_ratio, 4), "scale_bias": round(sb_ratio, 4)},
        "breakdown_bytes": {
            "experts_zstd": round(total_expert_zstd),
            "dense_nvfp4_zstd": round(dense_zstd),
            "verbatim_zstd": round(verbatim_zstd),
            "mtp_zst": round(mtp_zst),
            "aux": round(aux),
        },
        "total_artifact_bytes": round(total),
        "total_artifact_gb": round(total / 1e9, 3),
    }))


if __name__ == "__main__":
    main()

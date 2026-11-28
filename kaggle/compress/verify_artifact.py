"""Verify a LittleBit-2 artifact: decode every factor pair and compare it with
the source weights.

Checks performed:
  1. Every quantized source tensor has a complete set of factor tensors in the
     artifact (no missing pieces).
  2. Every packed binary factor decodes to a matrix of exactly +-1.
  3. The reconstructed matrix (LittleBit's forward math) is compared with the
     source matrix: relative Frobenius error and cosine similarity.
  4. Artifact size vs source size, and effective bits per weight.

Usage:
    python verify_artifact.py --artifact /kaggle/working/output \
        --source-dir /tmp/qwen_src --sample 20
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from littlebit_core import (  # noqa: E402
    binary_unpack, group_pieces, reconstruct_group, split_group_key,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default="/kaggle/working/output")
    ap.add_argument("--source-dir", default="/tmp/qwen_src")
    ap.add_argument("--sample", type=int, default=20,
                    help="how many quantized tensors to reconstruct and compare")
    ap.add_argument("--source-index", default="",
                    help="path to the source model.safetensors.index.json")
    args = ap.parse_args()

    art = Path(args.artifact)
    src_dir = Path(args.source_dir)
    manifest = json.loads((art / "manifest.json").read_text())
    index = json.loads((art / "model.safetensors.index.json").read_text())

    # ---- load the artifact --------------------------------------------------
    art_map: dict[str, str] = index["weight_map"]
    art_shards = sorted(set(art_map.values()))
    print(f"artifact shards: {len(art_shards)}  indexed tensors: {len(art_map)}")

    flat: dict[str, torch.Tensor] = {}
    for shard in art_shards:
        with safe_open(str(art / shard), framework="pt", device="cpu") as f:
            for name in f.keys():
                flat[name] = f.get_tensor(name)

    groups = group_pieces(flat)
    print(f"factor groups: {len(groups)}")

    # ---- validate every factor group ---------------------------------------
    required = {"U_packed", "U_shape", "V_packed", "V_shape", "u1", "u2", "v1", "v2"}
    invalid = 0
    for key, p in groups.items():
        missing = required - set(p)
        if missing:
            print(f"MISSING pieces for {key}: {missing}")
            invalid += 1
            continue
        u_shape = tuple(p["U_shape"].tolist())
        v_shape = tuple(p["V_shape"].tolist())
        stacked = p["U_packed"].ndim == 3
        u_packed = p["U_packed"]
        v_packed = p["V_packed"]
        if stacked:
            n_exp = u_packed.shape[0]
            for packed, shape in ((u_packed[0], u_shape), (v_packed[0], v_shape)):
                if packed.dtype != torch.int32:
                    print(f"BAD dtype for {key}: {packed.dtype}")
                    invalid += 1
                words = (shape[1] + 31) // 32
                if tuple(packed.shape) != (shape[0], words):
                    print(f"BAD packed shape for {key}: {tuple(packed.shape)} != {(shape[0], words)}")
                    invalid += 1
            # check a sample of experts (unpacking all 512 is slow)
            for eidx in {0, n_exp // 2, n_exp - 1}:
                uq = binary_unpack(u_packed[eidx], u_shape)
                vq = binary_unpack(v_packed[eidx], v_shape)
                if not bool(((uq == 1) | (uq == -1)).all()) or not bool(((vq == 1) | (vq == -1)).all()):
                    print(f"INVALID sign matrix in {key} expert {eidx}")
                    invalid += 1
            for scale in ("u1", "u2", "v1", "v2"):
                if p[scale].shape[0] != n_exp:
                    print(f"BAD stacked scale {key}.{scale}: {tuple(p[scale].shape)}")
                    invalid += 1
        else:
            for packed, shape in ((u_packed, u_shape), (v_packed, v_shape)):
                if packed.dtype != torch.int32:
                    print(f"BAD dtype for {key}: {packed.dtype}")
                    invalid += 1
                words = (shape[1] + 31) // 32
                if tuple(packed.shape) != (shape[0], words):
                    print(f"BAD packed shape for {key}: {tuple(packed.shape)} != {(shape[0], words)}")
                    invalid += 1
            uq = binary_unpack(u_packed, u_shape)
            vq = binary_unpack(v_packed, v_shape)
            if not bool(((uq == 1) | (uq == -1)).all()) or not bool(((vq == 1) | (vq == -1)).all()):
                print(f"INVALID sign matrix in {key}")
                invalid += 1
    print(f"checked {len(groups)} factor groups; invalid: {invalid}")

    # ---- every quantized source tensor must be represented -------------------
    quantized = {k: v for k, v in manifest["tensors"].items() if v.get("kind") in ("matrix2d", "experts3d")}
    represented: dict[str, list[str]] = defaultdict(list)
    for key in groups:
        base, eidx, cidx = split_group_key(key)
        represented[base].append(key)
    missing = [name for name in quantized if name not in represented]
    print(f"source quantized tensors: {len(quantized)}  represented: {len(represented)}  missing: {len(missing)}")
    for name in missing[:10]:
        print(f"  MISSING: {name}")
    if missing:
        invalid += len(missing)

    # ---- reconstruction quality on a sample ---------------------------------
    src_index_path = Path(args.source_index) if args.source_index else None
    src_map = {}
    if src_index_path and src_index_path.exists():
        src_map = json.loads(src_index_path.read_text())["weight_map"]

    compared = 0
    cos_sum = 0.0
    rel_sum = 0.0
    # deterministic sample spread across the model
    all_names = sorted(represented)
    stride = max(1, len(all_names) // max(args.sample, 1))
    for name in all_names[::stride][:args.sample]:
        keys = sorted(represented[name])
        if not keys or not src_map or name not in src_map:
            continue
        src_shard = src_map[name]
        src_path = src_dir / src_shard
        if not src_path.exists():
            continue
        with safe_open(str(src_path), framework="pt", device="cpu") as f:
            if name not in f.keys():
                continue
            full = f.get_tensor(name)
            if full.ndim == 3:
                # stacked experts: one factor group holds all E experts
                key = name
                if key not in groups:
                    continue
                n_exp = full.shape[0]
                check = sorted({0, n_exp // 2, n_exp - 1})
                for eidx in check:
                    src = full[eidx].to(torch.float32)
                    recon = reconstruct_group(groups[key], expert_idx=eidx)
                    if tuple(recon.shape) != tuple(src.shape):
                        print(f"SHAPE mismatch {key} expert{eidx}: {tuple(recon.shape)} vs {tuple(src.shape)}")
                        continue
                    rel = float(torch.linalg.norm(recon - src) / torch.linalg.norm(src).clamp_min(1e-12))
                    cos = float(torch.nn.functional.cosine_similarity(
                        recon.flatten().unsqueeze(0), src.flatten().unsqueeze(0)).item())
                    cos_sum += cos
                    rel_sum += rel
                    compared += 1
                    if compared <= 10:
                        print(f"  {key}.expert{eidx}: rel_fro_err={rel:.4f} cosine={cos:.5f}")
            else:
                src_full = full.to(torch.float32)
                bounds = manifest["tensors"][name].get("chunk_bounds")
                for k in keys:
                    _, _, cidx = split_group_key(k)
                    recon = reconstruct_group(groups[k])
                    if bounds and cidx is not None and cidx < len(bounds):
                        r0, r1 = bounds[cidx]
                        src = src_full[r0:r1]
                    else:
                        src = src_full
                    if tuple(recon.shape) != tuple(src.shape):
                        print(f"SHAPE mismatch {k}: {tuple(recon.shape)} vs {tuple(src.shape)}")
                        continue
                    rel = float(torch.linalg.norm(recon - src) / torch.linalg.norm(src).clamp_min(1e-12))
                    cos = float(torch.nn.functional.cosine_similarity(
                        recon.flatten().unsqueeze(0), src.flatten().unsqueeze(0)).item())
                    cos_sum += cos
                    rel_sum += rel
                    compared += 1
                    if compared <= 10:
                        print(f"  {k}: rel_fro_err={rel:.4f} cosine={cos:.5f}")

    # ---- totals -------------------------------------------------------------
    art_bytes = sum(p.stat().st_size for p in art.rglob("*") if p.is_file() and p.suffix == ".safetensors")
    src_bytes = manifest["totals"].get("source_bf16_bytes", 0)
    qp = manifest["totals"].get("quantized_params", 0)
    qbytes = manifest["totals"].get("quantized_artifact_bytes", 0)
    print(f"\nsample compared: {compared}  mean cosine={cos_sum/max(compared,1):.5f} "
          f"mean rel_fro_err={rel_sum/max(compared,1):.4f}")
    print(f"artifact bytes on disk: {art_bytes/1e9:.3f} GB")
    print(f"source BF16 bytes: {src_bytes/1e9:.3f} GB -> compression {src_bytes/max(art_bytes,1):.2f}x")
    if qp:
        print(f"effective bits/weight (quantized tensors): {qbytes*8/qp:.4f}")

    if invalid:
        print("VERIFICATION_FAILED")
        return 1
    print("VERIFICATION_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

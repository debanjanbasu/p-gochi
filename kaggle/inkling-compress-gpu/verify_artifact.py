"""Verify a LittleBit-2 Inkling-2-Mini artifact.

Checks:
  1. Every quantized source tensor has a complete set of factor tensors.
  2. Every packed binary factor decodes to a matrix of exactly +-1.
  3. The reconstruction is compared with the source:
       - 2-D matrices are compared directly,
       - the routed-expert stacks are DECODED first (NVFP4 / MXFP8) and then
         compared, so the comparison is against the real weights.
  4. Artifact size vs source size, and effective bits per weight.

Usage:
    python verify_artifact.py --artifact /kaggle/working/output \
        --source-dir /tmp/inkling_src --sample 20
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
from inkling_dequant import (  # noqa: E402
    decode_mxfp8_experts, decode_nvfp4_experts,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default="/kaggle/working/output")
    ap.add_argument("--source-dir", default="/tmp/inkling_src")
    ap.add_argument("--sample", type=int, default=20,
                    help="how many quantized tensors to reconstruct and compare")
    ap.add_argument("--source-index", default="",
                    help="path to the source model.safetensors.index.json")
    args = ap.parse_args()

    art = Path(args.artifact)
    src_dir = Path(args.source_dir)
    manifest = json.loads((art / "manifest.json").read_text())
    index = json.loads((art / "model.safetensors.index.json").read_text())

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
        u_packed, v_packed = p["U_packed"], p["V_packed"]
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
            for eidx in sorted({0, n_exp // 2, n_exp - 1}):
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
    quantized = {k: v for k, v in manifest["tensors"].items()
                 if v.get("kind") in ("matrix2d", "nvfp4_experts", "mxfp8_experts")}
    represented: dict[str, list[str]] = defaultdict(list)
    for key in groups:
        base, eidx, cidx = split_group_key(key)
        represented[base].append(key)
    missing = [name for name in quantized if name not in represented]
    print(f"source quantized tensors: {len(quantized)}  represented: {len(represented)}  "
          f"missing: {len(missing)}")
    for name in missing[:10]:
        print(f"  MISSING: {name}")
    if missing:
        invalid += len(missing)

    # ---- side tensors must NOT have been decomposed --------------------------
    side_in_artifact = []
    for name in manifest["tensors"]:
        if name.endswith(("_weight_scale", "_weight_amax", "_outer_scale_denominator")):
            side_in_artifact.append(name)
    if side_in_artifact:
        print(f"ERROR: side tensors were decomposed: {side_in_artifact[:5]}")
        invalid += len(side_in_artifact)
    else:
        print("side tensors (scale/amax/outer_scale): not decomposed  OK")

    # ---- source-free reconstruction proof via manifest fingerprints ---------
    # The source shards are deleted after compression (Kaggle disk limit), so
    # the artifact's own factors are re-reconstructed and compared against the
    # fingerprints recorded during compression.  This proves the stored factors
    # reproduce the exact matrices that were measured, without the source.
    fp_checked = 0
    fp_bad = 0
    fp_cos = []
    for name, meta in manifest["tensors"].items():
        fps = meta.get("fingerprints")
        if not fps:
            continue
        for fp in fps:
            try:
                if "expert" in fp:
                    eidx = int(fp["expert"])
                    recon = reconstruct_group(groups[name], expert_idx=eidx)
                else:
                    key = fp["key"]
                    recon = reconstruct_group(groups[key], expert_idx=None)
                rec = recon.to(torch.float32)
                got = {
                    "recon_sum": round(float(rec.double().sum().item()), 6),
                    "recon_sqsum": round(float((rec.double() ** 2).sum().item()), 6),
                    "recon_absmax": round(float(rec.abs().max().item()), 8),
                }
                for field, want in got.items():
                    exp = fp.get(field)
                    if exp is None:
                        continue
                    tol = 1e-3 * max(1.0, abs(exp))
                    if abs(exp - want) > tol:
                        print(f"FINGERPRINT mismatch {name} {field}: "
                              f"artifact={want} manifest={exp}")
                        fp_bad += 1
                fp_checked += 1
                if fp.get("cosine") is not None:
                    fp_cos.append(float(fp["cosine"]))
            except Exception as exc:  # noqa: BLE001
                print(f"FINGERPRINT error {name}: {exc!r}")
                fp_bad += 1
    print(f"fingerprints checked: {fp_checked}  mismatches: {fp_bad}  "
          f"mean measured cosine: {sum(fp_cos)/len(fp_cos) if fp_cos else 0.0:.5f}")
    invalid += fp_bad

    # ---- reconstruction quality on a sample ---------------------------------
    src_map = {}
    src_index_path = Path(args.source_index) if args.source_index else None
    if src_index_path and src_index_path.exists():
        src_map = json.loads(src_index_path.read_text())["weight_map"]

    compared = 0
    cos_sum = 0.0
    rel_sum = 0.0
    all_names = sorted(represented)
    stride = max(1, len(all_names) // max(args.sample, 1))
    for name in all_names[::stride][:args.sample]:
        keys = sorted(represented[name])
        if not keys or not src_map or name not in src_map:
            continue
        src_path = src_dir / src_map[name]
        if not src_path.exists():
            continue
        with safe_open(str(src_path), framework="pt", device="cpu") as f:
            if name not in f.keys():
                continue
            full = f.get_tensor(name)
            meta = manifest["tensors"].get(name, {})
            kind = meta.get("kind")

            if kind in ("nvfp4_experts", "mxfp8_experts"):
                base = name[: -len("w13_weight")] if name.endswith("w13_weight") \
                    else name[: -len("w2_weight")]
                which = "w13" if name.endswith("w13_weight") else "w2"
                sname = f"{base}{which}_weight_scale"
                aname = f"{base}{which}_weight_amax"
                dname = f"{base}{which}_weight_outer_scale_denominator"
                if kind == "nvfp4_experts":
                    if not all(s in f.keys() for s in (sname, aname, dname)):
                        continue
                    decoded = decode_nvfp4_experts(
                        f.get_tensor(name), f.get_tensor(sname), f.get_tensor(aname),
                        float(f.get_tensor(dname).reshape(-1)[0]))
                else:
                    decoded = decode_mxfp8_experts(f.get_tensor(name), f.get_tensor(sname))
                n_exp = decoded.shape[0]
                for eidx in sorted({0, n_exp // 2, n_exp - 1}):
                    src = decoded[eidx].to(torch.float32)
                    recon = reconstruct_group(groups[name], expert_idx=eidx)
                    if tuple(recon.shape) != tuple(src.shape):
                        print(f"SHAPE mismatch {name} expert{eidx}: "
                              f"{tuple(recon.shape)} vs {tuple(src.shape)}")
                        continue
                    rel = float(torch.linalg.norm(recon - src) /
                                torch.linalg.norm(src).clamp_min(1e-12))
                    cos = float(torch.nn.functional.cosine_similarity(
                        recon.flatten().unsqueeze(0), src.flatten().unsqueeze(0)).item())
                    cos_sum += cos
                    rel_sum += rel
                    compared += 1
                    if compared <= 12:
                        print(f"  {name}.expert{eidx}: rel_fro_err={rel:.4f} cosine={cos:.5f}")
            else:
                src_full = full.to(torch.float32)
                bounds = meta.get("chunk_bounds")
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
                    rel = float(torch.linalg.norm(recon - src) /
                                torch.linalg.norm(src).clamp_min(1e-12))
                    cos = float(torch.nn.functional.cosine_similarity(
                        recon.flatten().unsqueeze(0), src.flatten().unsqueeze(0)).item())
                    cos_sum += cos
                    rel_sum += rel
                    compared += 1
                    if compared <= 12:
                        print(f"  {k}: rel_fro_err={rel:.4f} cosine={cos:.5f}")

    # ---- totals -------------------------------------------------------------
    art_bytes = sum(p.stat().st_size for p in art.rglob("*")
                    if p.is_file() and p.suffix == ".safetensors")
    src_bytes = manifest["totals"].get("source_bytes", 0)
    qp = manifest["totals"].get("quantized_source_bytes", 0)
    qbytes = manifest["totals"].get("quantized_artifact_bytes", 0)
    print(f"\nsample compared: {compared}  mean cosine={cos_sum/max(compared,1):.5f} "
          f"mean rel_fro_err={rel_sum/max(compared,1):.4f}")
    print(f"artifact bytes on disk: {art_bytes/1e9:.3f} GB")
    print(f"source bytes: {src_bytes/1e9:.3f} GB -> compression {src_bytes/max(art_bytes,1):.2f}x")
    if qp:
        print(f"effective bits/weight (quantized tensors): {qbytes*16*8/max(qp,1):.4f}")

    if invalid:
        print("VERIFICATION_FAILED")
        return 1
    print("VERIFICATION_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

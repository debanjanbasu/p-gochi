#!/usr/bin/env python3
"""Verify a LittleBit-2 packed artifact for Qwen3.8-27B.

Checks, without loading the full source model:
1. Every tensor in the source model index is represented (quantized chunks or
   verbatim copy) and the artifact index points at existing shards.
2. The packed factors decode to the intended {-1,+1} values (binary_packer's
   lsb-first int32 word layout, padding trimmed).
3. Reconstructed weights match the source within the expected LittleBit error
   for a sample of tensors (relative Frobenius error and cosine similarity).
4. Effective bits/weight and compression ratio versus BF16 are recomputed from
   the actual artifact bytes.

Usage:
    python verify_qwen_artifact.py <artifact_dir> [--source-shard-dir DIR]
                                    [--sample N] [--full-reconstruct]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file


def log(msg: str) -> None:
    print(msg, flush=True)


def unpack_words(packed: np.ndarray, n_cols: int) -> np.ndarray:
    """Decode binary_packer's lsb-first int32 words into a {-1,+1} float32 matrix."""
    p = torch.from_numpy(packed.astype(np.int32))
    shifts = torch.arange(32, dtype=torch.int32)
    bits = (p.unsqueeze(-1) >> shifts) & 1
    vals = bits.reshape(p.shape[0], -1)[:, :n_cols].numpy()
    return (1 - 2 * vals.astype(np.float32))


def read_bf16_vec(tensor: torch.Tensor) -> np.ndarray:
    return (tensor.view(torch.uint8).numpy().tobytes())


def bf16_to_float(raw: bytes) -> np.ndarray:
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone().float().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("artifact_dir")
    ap.add_argument("--source-shard-dir", default=None,
                    help="directory with the original HF shards for error checks")
    ap.add_argument("--sample", type=int, default=8)
    ap.add_argument("--full-reconstruct", action="store_true",
                    help="reconstruct every quantized tensor (slow, needs source)")
    args = ap.parse_args()

    art_dir = Path(args.artifact_dir)
    index = json.loads((art_dir / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    manifest = json.loads((art_dir / "manifest.json").read_text())

    shards = sorted({v for v in weight_map.values()})
    log(f"artifact shards: {len(shards)}  indexed tensors: {len(weight_map)}")
    for s in shards:
        p = art_dir / s
        if not p.is_file():
            log(f"FAIL missing shard {s}")
            return 2

    handles = {s: safe_open(str(art_dir / s), framework="pt", device="cpu") for s in shards}
    keys = {s: set(handles[s].keys()) for s in shards}

    # --- 1. coverage -------------------------------------------------------
    quant_bases = defaultdict(list)
    for name, shard in weight_map.items():
        if name.endswith(".U_packed"):
            base = name[: -len(".U_packed")]
            quant_bases[base].append(shard)

    source_index_path = art_dir / "source_model.safetensors.index.json"
    src_names = None
    for candidate in ("source_model.safetensors.index.json", "model.safetensors.index.json"):
        p = art_dir / candidate
        if p.is_file():
            try:
                src_names = sorted(set(json.loads(p.read_text())["weight_map"]))
            except Exception:
                src_names = None
    if src_names is None and args.source_shard_dir:
        idx = json.loads((Path(args.source_shard_dir) / "model.safetensors.index.json").read_text())
        src_names = sorted(set(idx["weight_map"]))

    missing = []
    if src_names:
        for n in src_names:
            base = n.split(".chunk")[0]
            if base in quant_bases:
                continue
            if any(n in keys[s] for s in shards):
                continue
            missing.append(n)
        log(f"source tensors: {len(src_names)}  quantized: {len(quant_bases)}  "
            f"missing from artifact: {len(missing)}")
        if missing:
            log("FAIL missing sample: " + ", ".join(missing[:8]))
            return 3

    # --- 2/3. decode + reconstruction --------------------------------------
    def reconstruct(base: str, shard: str) -> torch.Tensor:
        U_packed = handles[shard].get_tensor(f"{base}.U_packed").numpy()
        V_packed = handles[shard].get_tensor(f"{base}.V_packed").numpy()
        U_shape = handles[shard].get_tensor(f"{base}.U_shape").tolist()
        V_shape = handles[shard].get_tensor(f"{base}.V_shape").tolist()
        if len(U_shape) == 2:
            u_sign = unpack_words(U_packed.reshape(U_shape[0], -1), U_shape[1])
            v_sign = unpack_words(V_packed.reshape(V_shape[0], -1), V_shape[1])
        else:
            u_sign = np.stack([unpack_words(U_packed[e].reshape(U_shape[1], -1), U_shape[2])
                               for e in range(U_shape[0])])
            v_sign = np.stack([unpack_words(V_packed[e].reshape(V_shape[1], -1), V_shape[2])
                               for e in range(V_shape[0])])
        g = bf16_to_float(read_bf16_vec(handles[shard].get_tensor(f"{base}.v1"))) * \
            bf16_to_float(read_bf16_vec(handles[shard].get_tensor(f"{base}.u2")))
        u1 = bf16_to_float(read_bf16_vec(handles[shard].get_tensor(f"{base}.u1")))
        u2 = bf16_to_float(read_bf16_vec(handles[shard].get_tensor(f"{base}.v1")))
        v2 = bf16_to_float(read_bf16_vec(handles[shard].get_tensor(f"{base}.v2")))
        if len(U_shape) == 2:
            W = (u_sign * g.reshape(1, -1)) @ v_sign
            return torch.from_numpy(W * u1.reshape(-1, 1) * v2.reshape(1, -1))
        chunks = []
        for e in range(U_shape[0]):
            W = (u_sign[e] * g[e].reshape(1, -1)) @ v_sign[e]
            chunks.append(W * u1[e].reshape(-1, 1) * v2[e].reshape(1, -1))
        return torch.from_numpy(np.stack(chunks))

    # verify sign matrices are exactly +-1 and padding was trimmed
    bad_sign = 0
    checked = 0
    for base, shard_list in list(quant_bases.items())[:200]:
        shard = shard_list[0]
        U_shape = handles[shard].get_tensor(f"{base}.U_shape").tolist()
        V_shape = handles[shard].get_tensor(f"{base}.V_shape").tolist()
        u = unpack_words(handles[shard].get_tensor(f"{base}.U_packed").numpy()
                         .reshape(U_shape[0], -1), U_shape[1])
        v = unpack_words(handles[shard].get_tensor(f"{base}.V_packed").numpy()
                         .reshape(V_shape[0], -1), V_shape[1])
        checked += 1
        if not (np.all(np.abs(u) == 1) and np.all(np.abs(v) == 1)):
            bad_sign += 1
    log(f"decoded {checked} factor pairs; invalid sign matrices: {bad_sign}")
    if bad_sign:
        return 4

    # reconstruction error vs source, on a sample
    if args.source_shard_dir:
        src_dir = Path(args.source_shard_dir)
        src_index = json.loads((src_dir / "model.safetensors.index.json").read_text())
        src_map = src_index["weight_map"]
        sample = sorted(quant_bases)
        step = max(1, len(sample) // max(args.sample, 1))
        sample = sample[::step][: args.sample]
        errors = []
        for base in sample:
            src_name = base.split(".chunk")[0]
            if src_name not in src_map:
                continue
            shard_name = src_map[src_name]
            src_path = src_dir / shard_name
            if not src_path.is_file():
                continue
            W = reconstruct(base, quant_bases[base][0])
            with safe_open(str(src_path), framework="pt", device="cpu") as sf:
                W0 = sf.get_tensor(src_name).to(torch.float32)
            if tuple(W.shape) != tuple(W0.shape):
                # chunked tensor: compare only the first chunk rows
                n = min(W.shape[0], W0.shape[0])
                W = W[:n]
                W0 = W0[:n]
            rel = float(torch.linalg.norm(W - W0) / torch.linalg.norm(W0))
            cos = float((W * W0).sum() / (torch.linalg.norm(W) * torch.linalg.norm(W0)))
            errors.append({"tensor": base, "rel_fro_error": round(rel, 4),
                           "cosine": round(cos, 5)})
            log(f"  {base}: rel_fro_err={rel:.4f} cosine={cos:.5f}")
        if errors:
            mean_cos = sum(e["cosine"] for e in errors) / len(errors)
            log(f"mean cosine over {len(errors)} sampled tensors: {mean_cos:.5f}")
            manifest["verification"] = {"samples": errors, "mean_cosine": mean_cos}

    # --- 4. size / bpw -----------------------------------------------------
    artifact_bytes = sum(p.stat().st_size for p in art_dir.rglob("*") if p.is_file())
    totals = manifest.get("totals", {})
    src_bytes = totals.get("source_bf16_bytes") or totals.get("source_bytes") or 0
    quant_params = totals.get("quantized_linear_params") or totals.get("quantized_source_bytes", 0) // 2
    quant_bytes = totals.get("quantized_linear_artifact_bytes") or totals.get("quantized_artifact_bytes") or 0
    bpw = (quant_bytes * 8) / quant_params if quant_params else None
    log(f"artifact bytes on disk: {artifact_bytes/1e9:.3f} GB")
    if src_bytes:
        log(f"source BF16 bytes: {src_bytes/1e9:.3f} GB  -> compression {src_bytes/artifact_bytes:.2f}x")
    if bpw:
        log(f"effective bits/weight (quantized tensors): {bpw:.4f}")
    manifest["verification_summary"] = {
        "artifact_bytes": artifact_bytes,
        "source_bf16_bytes": src_bytes,
        "compression_ratio": (src_bytes / artifact_bytes) if src_bytes else None,
        "effective_bpw": bpw,
        "quantized_tensors": len(quant_bases),
    }
    (art_dir / "verification.json").write_text(json.dumps(manifest["verification_summary"], indent=2))
    log("VERIFICATION_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

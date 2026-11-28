#!/usr/bin/env python3
"""Local end-to-end test of the Qwen compression kernel's math and file format.

Builds a small synthetic checkpoint that mimics Qwen3.8-27B's naming and
shapes (including one oversized matrix that must be chunked), runs the same
`decompose_on_device` / `is_quantizable` / `chunk_rows` code paths the Kaggle
kernel uses, then runs the verifier against the produced artifact.

Run with:  /tmp/lbv/bin/python kaggle/test_compress_local.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
COMPRESS = HERE / "compress" / "compress.py"
ROOT = HERE.parent
LITTLEBIT = ROOT / "LittleBit"


def load_compress_module():
    spec = importlib.util.spec_from_file_location("qwen_compress", COMPRESS)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["qwen_compress"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    sys.path.insert(0, str(LITTLEBIT))
    mod = load_compress_module()

    work = Path("/tmp/lb_local_test")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    src_dir = work / "src"
    src_dir.mkdir()
    out_dir = work / "output"
    out_dir.mkdir()

    torch.manual_seed(0)
    hidden, inter, vocab = 512, 1024, 4096
    tensors = {
        "model.language_model.embed_tokens.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.down_proj.weight": torch.randn(inter, hidden, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.gate_proj.weight": torch.randn(inter, hidden, dtype=torch.bfloat16),
        "model.language_model.layers.0.mlp.up_proj.weight": torch.randn(inter, hidden, dtype=torch.bfloat16),
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": torch.randn(2048, hidden, dtype=torch.bfloat16),
        "model.language_model.layers.0.input_layernorm.weight": torch.randn(hidden, dtype=torch.bfloat16),
        "mtp.layers.0.mlp.down_proj.weight": torch.randn(inter, hidden, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(vocab, hidden, dtype=torch.bfloat16),
        "model.visual.blocks.0.mlp.linear_fc1.weight": torch.randn(1024, hidden, dtype=torch.bfloat16),
    }
    save_file(tensors, str(src_dir / "model-00001-of-00001.safetensors"))
    (src_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
        "weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors},
    }))
    src_bytes = sum(t.numel() * t.element_size() for t in tensors.values())

    device = torch.device("cpu")
    eff_bit, itq_iters = 0.1, 5
    max_chunk_elems = 300_000  # forces the embedding/lm_head to chunk

    shard_state: dict[str, torch.Tensor] = {}
    index = {"metadata": {"total_size": 0}, "weight_map": {}}
    manifest_tensors = {}
    total_params = total_after = 0
    quantized_names = []
    verbatim_names = []

    with safe_open(str(src_dir / "model-00001-of-00001.safetensors"), framework="pt", device="cpu") as f:
        for name in sorted(tensors):
            shape = list(f.get_slice(name).get_shape())
            dtype = str(f.get_slice(name).get_dtype()).upper()
            quantizable = mod.is_quantizable(name, {"shape": shape, "dtype": dtype})
            if not quantizable:
                t = f.get_tensor(name).to(torch.bfloat16).contiguous()
                shard_state[name] = t
                verbatim_names.append(name)
                continue
            quantized_names.append(name)
            a, b = shape[1], shape[0]
            total_params += a * b
            bounds = mod.chunk_bounds(shape[0], shape[1], max_chunk_elems)
            pieces = {}
            for ci, (start, end) in enumerate(bounds):
                W = f.get_tensor(name)[start:end].to(torch.float32)
                (Uq, Vq, u1, u2, v1, v2), split, eff, dev = mod.decompose_on_device(
                    W.to(device), eff_bit, 1.0, True, itq_iters, device)
                key = f"{name}.chunk{ci:04d}"
                pieces.update({
                    f"{key}.U_packed": mod.pack_bits(Uq),
                    f"{key}.U_shape": torch.tensor(Uq.shape, dtype=torch.long),
                    f"{key}.V_packed": mod.pack_bits(Vq),
                    f"{key}.V_shape": torch.tensor(Vq.shape, dtype=torch.long),
                    f"{key}.u1": u1.to(torch.bfloat16),
                    f"{key}.u2": u2.to(torch.bfloat16),
                    f"{key}.v1": v1.to(torch.bfloat16),
                    f"{key}.v2": v2.to(torch.bfloat16),
                })
            for k, val in pieces.items():
                shard_state[k] = val.contiguous()
                index["metadata"]["total_size"] += val.numel() * val.element_size()
                total_after += val.numel() * val.element_size()
            manifest_tensors[name] = {
                "shape": shape, "in": a, "out": b, "split_dim": split,
                "eff_bit_actual": eff, "chunk_bounds": bounds,
                "bytes_after": sum(v.numel() * v.element_size() for v in pieces.values()),
            }
            index["weight_map"].update({k: "littlebit-00001.safetensors" for k in pieces})

    for name, t in shard_state.items():
        index["weight_map"].setdefault(name, "littlebit-00001.safetensors")
        index["metadata"]["total_size"] += t.numel() * t.element_size()
    save_file(shard_state, str(out_dir / "littlebit-00001.safetensors"))
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    (out_dir / "source_model.safetensors.index.json").write_text(
        (src_dir / "model.safetensors.index.json").read_text())
    artifact_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    manifest = {
        "source_model": "synthetic-test",
        "quant": {"eff_bit": eff_bit, "use_itq": True, "itq_n_iter": itq_iters},
        "tensors": manifest_tensors,
        "totals": {
            "source_bf16_bytes": src_bytes,
            "artifact_bytes": artifact_bytes,
            "quantized_linear_params": total_params,
            "quantized_linear_artifact_bytes": total_after,
            "effective_bpw_linear": (total_after * 8) / max(total_params, 1),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print("quantized:", quantized_names)
    print("verbatim :", verbatim_names)
    print("manifest totals:", json.dumps(manifest["totals"], indent=1))

    # --- run the verifier against the artifact --------------------------------
    verifier = HERE / "verify_qwen_artifact.py"
    import subprocess
    cmd = [sys.executable, str(verifier), str(out_dir), "--source-shard-dir", str(src_dir), "--sample", "5"]
    print("\n--- verifier ---")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(proc.stdout[-4000:])
    if proc.returncode != 0:
        print("verifier stderr:", proc.stderr[-2000:])
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())

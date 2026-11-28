#!/usr/bin/env python3
"""Local end-to-end test of the Flash-Next LittleBit-2 pipeline.

Builds a synthetic checkpoint with the same tensor kinds as Qwen3.8-Flash-Next
(2-D attention/shared-expert matrices, 3-D stacked MoE expert parameters,
1-D norms/biases), runs the real compressor code path, then verifies the
artifact and installs the factors into a small model.

Run: /tmp/lbv/bin/python kaggle/compress/test_pipeline_local.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_synthetic(root: Path) -> dict[str, torch.Tensor]:
    """Tensors mirroring the Flash-Next structure (small sizes)."""
    torch.manual_seed(0)
    hidden, inter, vocab = 64, 128, 256
    n_experts = 4
    t: dict[str, torch.Tensor] = {}
    t["model.language_model.embed_tokens.weight"] = torch.randn(vocab, hidden, dtype=torch.bfloat16)
    t["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"] = torch.randn(256, hidden, dtype=torch.bfloat16)
    t["model.language_model.layers.0.linear_attn.out_proj.weight"] = torch.randn(hidden, 128, dtype=torch.bfloat16)
    t["model.language_model.layers.0.mlp.experts.gate_up_proj"] = torch.randn(
        n_experts, 2 * inter, hidden, dtype=torch.bfloat16)
    t["model.language_model.layers.0.mlp.experts.down_proj"] = torch.randn(
        n_experts, hidden, inter, dtype=torch.bfloat16)
    t["model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"] = torch.randn(inter, hidden, dtype=torch.bfloat16)
    t["model.language_model.layers.0.mlp.shared_expert.up_proj.weight"] = torch.randn(inter, hidden, dtype=torch.bfloat16)
    t["model.language_model.layers.0.mlp.shared_expert.down_proj.weight"] = torch.randn(hidden, inter, dtype=torch.bfloat16)
    t["model.language_model.layers.0.mlp.shared_expert_gate.weight"] = torch.randn(1, hidden, dtype=torch.bfloat16)
    t["model.language_model.layers.0.input_layernorm.weight"] = torch.randn(hidden, dtype=torch.bfloat16)
    t["model.language_model.layers.0.linear_attn.A_log"] = torch.randn(4, dtype=torch.bfloat16)
    t["model.language_model.layers.0.linear_attn.conv1d.weight"] = torch.randn(hidden, 1, 4, dtype=torch.bfloat16)
    t["model.visual.blocks.0.mlp.linear_fc1.weight"] = torch.randn(256, 64, dtype=torch.bfloat16)
    t["model.visual.blocks.0.mlp.linear_fc1.bias"] = torch.randn(256, dtype=torch.bfloat16)
    t["lm_head.weight"] = torch.randn(vocab, hidden, dtype=torch.bfloat16)
    return t


def main() -> int:
    work = Path("/tmp/fn_pipeline_test")
    if work.exists():
        shutil.rmtree(work)
    src_dir = work / "src"
    src_dir.mkdir(parents=True)
    out_dir = work / "output"
    out_dir.mkdir(parents=True)

    tensors = build_synthetic(work)
    save_file(tensors, str(src_dir / "model-00001-of-00001.safetensors"))
    (src_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
        "weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors},
    }))
    src_bytes = sum(t.numel() * t.element_size() for t in tensors.values())
    print(f"synthetic source: {len(tensors)} tensors, {src_bytes/1e6:.2f} MB")

    comp = load_mod("comp", HERE / "compress.py")
    core = load_mod("littlebit_core", HERE / "littlebit_core.py")

    # --- run the compressor's real code path --------------------------------
    from safetensors import safe_open as sf_open
    from safetensors.torch import save_file as sf_save

    eff_bit, use_itq, itq_n_iter = 0.1, True, 5
    min_split = 8
    max_chunk = 48_000_000
    devices = [torch.device("cpu")]
    device_counter = 0

    def next_device():
        nonlocal device_counter
        d = devices[device_counter % len(devices)]
        device_counter += 1
        return d

    shard_state: dict[str, torch.Tensor] = {}
    manifest = {"tensors": {}, "totals": {
        "source_bf16_bytes": 0, "artifact_bytes": 0, "quantized_params": 0,
        "quantized_artifact_bytes": 0, "verbatim_bytes": 0,
        "n_quantized_tensors": 0, "n_verbatim_tensors": 0, "n_expert_slices": 0}}
    index = {"metadata": {"total_size": 0}, "weight_map": {}}

    with sf_open(str(src_dir / "model-00001-of-00001.safetensors"), framework="pt", device="cpu") as f:
        for name in sorted(tensors):
            slice_meta = f.get_slice(name)
            shape = list(slice_meta.get_shape())
            dtype = str(slice_meta.get_dtype()).upper()
            kind = comp.classify(name, shape, dtype)
            nel = math.prod(shape)
            manifest["totals"]["source_bf16_bytes"] += nel * 2
            if kind == "verbatim":
                tt = f.get_tensor(name).to(torch.bfloat16).contiguous()
                shard_state[name] = tt
                manifest["totals"]["verbatim_bytes"] += tt.numel() * tt.element_size()
                manifest["totals"]["n_verbatim_tensors"] += 1
                continue
            matrices = ([(0, shape[0], shape[1])] if kind == "matrix2d"
                        else [(e, shape[1], shape[2]) for e in range(shape[0])])
            pieces: dict[str, torch.Tensor] = {}
            meta = {"shape": shape, "kind": kind, "split_dim": None,
                    "eff_bit_actual": None, "chunks": 0, "bytes_after": 0,
                    "seconds": 0.0, "expert_slices": len(matrices)}
            if kind == "matrix2d":
                out_f, in_f = shape[0], shape[1]
                split = core.split_for(in_f, out_f, eff_bit, min_split)
                meta["split_dim"] = split
                meta["eff_bit_actual"] = core.compute_eff_bits(in_f, out_f, split, False)
                bounds = comp.matrix_chunks(out_f, in_f, max_chunk)
                meta["chunk_bounds"] = [list(b) for b in bounds]
                src = f.get_tensor(name)
                for ci, (r0, r1) in enumerate(bounds):
                    w = src[r0:r1].to(torch.float32)
                    key = f"{name}.chunk{ci:04d}" if len(bounds) > 1 else name
                    p, _, _ = core.decompose_matrix(w, eff_bit=eff_bit, use_itq=use_itq,
                                                   itq_n_iter=itq_n_iter, min_split_dim=min_split,
                                                   device=next_device())
                    for k, v in p.items():
                        pieces[f"{key}.{k}"] = v
                    meta["chunks"] += 1
                    meta["bytes_after"] += sum(v.numel() * v.element_size() for v in p.values())
            else:
                out_f, in_f = shape[1], shape[2]
                split = core.split_for(in_f, out_f, eff_bit, min_split)
                meta["split_dim"] = split
                meta["eff_bit_actual"] = core.compute_eff_bits(in_f, out_f, split, False)
                n_exp = shape[0]
                ul, vl, u1l, u2l, v1l, v2l = [], [], [], [], [], []
                src = f.get_tensor(name)
                for eidx in range(n_exp):
                    w = src[eidx].to(torch.float32)
                    p, _, _ = core.decompose_matrix(w, eff_bit=eff_bit, use_itq=use_itq,
                                                   itq_n_iter=itq_n_iter, min_split_dim=min_split,
                                                   device=next_device())
                    ul.append(p["U_packed"]); vl.append(p["V_packed"])
                    u1l.append(p["u1"]); u2l.append(p["u2"])
                    v1l.append(p["v1"]); v2l.append(p["v2"])
                    meta["chunks"] += 1
                    meta["bytes_after"] += sum(v.numel() * v.element_size() for v in p.values())
                pieces[f"{name}.U_packed"] = torch.stack(ul, 0)
                pieces[f"{name}.V_packed"] = torch.stack(vl, 0)
                pieces[f"{name}.U_shape"] = torch.tensor([out_f, split], dtype=torch.long)
                pieces[f"{name}.V_shape"] = torch.tensor([split, in_f], dtype=torch.long)
                pieces[f"{name}.u1"] = torch.stack(u1l, 0).squeeze(1)
                pieces[f"{name}.u2"] = torch.stack(u2l, 0).squeeze(1)
                pieces[f"{name}.v1"] = torch.stack(v1l, 0).squeeze(1)
                pieces[f"{name}.v2"] = torch.stack(v2l, 0).squeeze(1)
            for k, v in pieces.items():
                shard_state[k] = v.contiguous()
            manifest["totals"]["quantized_artifact_bytes"] += meta["bytes_after"]
            manifest["totals"]["quantized_params"] += nel
            manifest["totals"]["n_quantized_tensors"] += 1
            manifest["totals"]["n_expert_slices"] += len(matrices) if kind == "experts3d" else 0
            manifest["tensors"][name] = meta

    sf_save(shard_state, str(out_dir / "littlebit-00001.safetensors"))
    for k, v in shard_state.items():
        index["weight_map"][k] = "littlebit-00001.safetensors"
        index["metadata"]["total_size"] += v.numel() * v.element_size()
    manifest["totals"]["artifact_bytes"] = sum(
        p.stat().st_size for p in out_dir.glob("*.safetensors"))
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print("quantized:", [n for n, m in manifest["tensors"].items()])
    print("totals:", json.dumps(manifest["totals"], indent=1))

    # --- run the verifier ---------------------------------------------------
    print("\n--- verifier ---")
    proc = subprocess.run(
        [sys.executable, str(HERE / "verify_artifact.py"),
         "--artifact", str(out_dir), "--source-dir", str(src_dir),
         "--source-index", str(src_dir / "model.safetensors.index.json"),
         "--sample", "5"],
        capture_output=True, text=True)
    print(proc.stdout[-3000:])
    if proc.returncode != 0:
        print("verifier stderr:", proc.stderr[-2000:])
        return proc.returncode

    # --- install the factors into a model and compare the forward ----------
    print("\n--- loader ---")
    loader = load_mod("load_littlebit", HERE / "load_littlebit.py")
    groups = loader.group_pieces(loader.load_artifact_tensors(out_dir))
    print(f"groups in artifact: {len(groups)}")

    # reconstruct one expert and compare with the source
    with sf_open(str(src_dir / "model-00001-of-00001.safetensors"), framework="pt", device="cpu") as f:
        src_experts = f.get_tensor("model.language_model.layers.0.mlp.experts.gate_up_proj")
    key = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    recon = loader.reconstruct_group(groups[key], expert_idx=0)
    src0 = src_experts[0].to(torch.float32)
    cos = float(torch.nn.functional.cosine_similarity(
        recon.flatten().unsqueeze(0), src0.flatten().unsqueeze(0)).item())
    print(f"expert0 recon shape {tuple(recon.shape)} vs source {tuple(src0.shape)}, cosine={cos:.5f}")

    # littlebit_forward must equal the reconstruct() math
    uq, vq, scales = loader.decode_group(groups[key], expert_idx=0)
    x = torch.randn(4, recon.shape[1])
    y1 = loader.littlebit_forward(x, uq, vq, scales)
    u_scaled = uq * (scales["u1"].unsqueeze(1) @ scales["u2"].unsqueeze(0))   # (out, split)
    v_scaled = vq * (scales["v1"].unsqueeze(1) @ scales["v2"].unsqueeze(0))   # (split, in)
    w_hat = u_scaled @ v_scaled                                               # (out, in)
    y2 = x @ w_hat.t()
    print("littlebit_forward == x @ W_hat.T:", bool(torch.allclose(y1, y2, atol=1e-4)))

    print("\nPIPELINE_TEST_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

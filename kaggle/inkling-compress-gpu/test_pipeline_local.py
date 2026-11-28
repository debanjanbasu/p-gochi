#!/usr/bin/env python3
"""Local end-to-end test of the corrected Inkling-2-Mini pipeline.

Builds a synthetic checkpoint with the same tensor kinds as the real model:
  * 2-D float matrices (attention, shared projections, embeddings)
  * NVFP4-packed experts (U8 codes + F8 block scale + F32 amax + denominator)
  * MXFP8 experts (F8_E4M3 values + U8 ue8m0 exponents)
  * side tensors (scale / amax / outer_scale_denominator) which must be
    copied verbatim and never decomposed

Then runs the compressor's real code path, verifies the artifact (including
the side-tensor check) and validates the loader's forward math.

Run: /tmp/lbv/bin/python kaggle/inkling-compress-gpu/test_pipeline_local.py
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


FP4_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def snap_to_fp4(x: torch.Tensor) -> torch.Tensor:
    """Snap magnitudes to the FP4 E2M1 grid, keeping the sign."""
    mag = x.abs()
    best = torch.zeros_like(mag)
    best_dist = torch.full_like(mag, float("inf"))
    for v in FP4_VALUES:
        d = (mag - v).abs()
        better = d < best_dist
        best = torch.where(better, torch.full_like(best, v), best)
        best_dist = torch.where(better, d, best_dist)
    return torch.sign(x) * best


def fp4_codes(x: torch.Tensor) -> torch.Tensor:
    """Quantize to FP4 and return the 4-bit codes (code>>3 = sign)."""
    snapped = snap_to_fp4(x)
    idx = torch.zeros_like(snapped, dtype=torch.long)
    for i, v in enumerate(FP4_VALUES):
        idx = torch.where(snapped.abs() == v, torch.full_like(idx, i), idx)
    sign = (snapped < 0).to(torch.long) * 8
    return sign + idx


def build_synthetic(root: Path) -> dict[str, torch.Tensor]:
    """Tensors mirroring Inkling-2-Mini's structure (small sizes)."""
    torch.manual_seed(0)
    hidden, inter, vocab = 64, 128, 256
    n_exp = 4
    t: dict[str, torch.Tensor] = {}

    # --- NVFP4 experts (layers 0-19 style) ---
    # w13 packed: [E, 2*inter, hidden/2] bytes (two FP4 codes per byte)
    # w13 scale : [E, 2*inter, hidden/16] E4M3
    # w13 amax  : [E] F32, w13 denominator: [1] F32
    true_w13 = torch.randn(n_exp, 2 * inter, hidden) * 0.1
    packed, scales, amax = [], [], []
    denom = 2688.0
    full_table = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32)
    for e in range(n_exp):
        w = true_w13[e]
        blocks = w.reshape(2 * inter, hidden // 16, 16)
        blk_amax = blocks.abs().amax(dim=-1)
        true_scale = (blk_amax / 6.0).clamp_min(1e-12)
        codes = fp4_codes(blocks / true_scale.unsqueeze(-1))
        expert_amax = float(blk_amax.max())
        # The stored E4M3 scale follows the real checkpoint's convention:
        # stored = true_scale * denominator / amax, so that the decoder's
        # global factor (amax / denominator) restores the true weights and
        # max|fp4 * stored| == denominator.
        stored = (true_scale * denom / max(expert_amax, 1e-12)).to(torch.float8_e4m3fn)
        code_pairs = codes.reshape(2 * inter, hidden // 2, 2).to(torch.uint8)
        byte = (code_pairs[..., 0] | (code_pairs[..., 1] << 4)).contiguous()
        packed.append(byte)
        scales.append(stored)
        amax.append(expert_amax)
    t["model.llm.layers.0.mlp.experts.w13_weight"] = torch.stack(packed, 0)
    t["model.llm.layers.0.mlp.experts.w13_weight_scale"] = torch.stack(scales, 0)
    t["model.llm.layers.0.mlp.experts.w13_weight_amax"] = torch.tensor(amax, dtype=torch.float32)
    t["model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator"] = \
        torch.tensor([denom], dtype=torch.float32)

    # --- MXFP8 experts (layers 20-23 style) ---
    # w2 weights: [E, hidden, inter] F8_E4M3; scale: [E, hidden, inter/32] U8
    true_w2 = torch.randn(n_exp, hidden, inter) * 0.1
    vals8, scales8 = [], []
    for e in range(n_exp):
        w = true_w2[e]
        blocks = w.reshape(hidden, inter // 32, 32)
        blk_amax = blocks.abs().amax(dim=-1)
        exp = torch.clamp(torch.round(torch.log2(blk_amax.clamp_min(1e-12))) + 127, 0, 254)
        scaled = blocks / torch.pow(2.0, exp - 127).unsqueeze(-1)
        vals8.append(scaled.clamp(-448, 448).to(torch.float8_e4m3fn).reshape(hidden, inter))
        scales8.append(exp.to(torch.uint8))
    t["model.llm.layers.20.mlp.experts.w2_weight"] = torch.stack(vals8, 0)
    t["model.llm.layers.20.mlp.experts.w2_weight_scale"] = torch.stack(scales8, 0)

    # --- 2-D float matrices ---
    t["model.llm.embed.weight"] = torch.randn(vocab, hidden, dtype=torch.bfloat16)
    t["model.llm.unembed.weight"] = torch.randn(vocab, hidden, dtype=torch.bfloat16)
    t["model.llm.layers.0.self_attn.q_proj.weight"] = torch.randn(hidden, hidden, dtype=torch.bfloat16)
    t["model.llm.layers.0.self_attn.o_proj.weight"] = torch.randn(hidden, hidden, dtype=torch.bfloat16)
    t["model.llm.layers.0.mlp.gate_proj.weight"] = torch.randn(inter, hidden, dtype=torch.bfloat16)
    t["model.llm.layers.0.mlp.down_proj.weight"] = torch.randn(hidden, inter, dtype=torch.bfloat16)
    t["model.llm.layers.0.input_layernorm.weight"] = torch.randn(hidden, dtype=torch.bfloat16)
    t["model.llm.layers.0.attn.q_l2_clip.scale"] = torch.randn(4, dtype=torch.bfloat16)
    return t


def main() -> int:
    work = Path("/tmp/inkling_pipeline_test")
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
    print(f"synthetic source: {len(tensors)} tensors")

    comp = load_mod("ink_comp", HERE / "compress.py")
    core = load_mod("ink_core", HERE / "littlebit_core.py")
    deq = load_mod("ink_deq", HERE / "inkling_dequant.py")

    # --- sanity: the synthetic NVFP4 data decodes to ~the original weights ---
    with safe_open(str(src_dir / "model-00001-of-00001.safetensors"), framework="pt", device="cpu") as f:
        dec = deq.decode_nvfp4_experts(
            f.get_tensor("model.llm.layers.0.mlp.experts.w13_weight"),
            f.get_tensor("model.llm.layers.0.mlp.experts.w13_weight_scale"),
            f.get_tensor("model.llm.layers.0.mlp.experts.w13_weight_amax"),
            float(f.get_tensor("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator")[0]))
        amax = f.get_tensor("model.llm.layers.0.mlp.experts.w13_weight_amax")
        mx = dec.abs().amax(dim=(1, 2))
        print("NVFP4 synthetic: max|decoded| per expert:", [round(float(x), 5) for x in mx])
        print("                stored amax          :", [round(float(x), 5) for x in amax])
        assert torch.allclose(mx, amax, rtol=1e-4), "synthetic NVFP4 amax mismatch"

    # --- run the compressor's real code path --------------------------------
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
        "source_bytes": 0, "artifact_bytes": 0, "quantized_source_bytes": 0,
        "quantized_artifact_bytes": 0, "verbatim_bytes": 0,
        "n_quantized_tensors": 0, "n_verbatim_tensors": 0, "n_expert_slices": 0,
        "n_expert_tensors": 0, "rel_fro_err_sum": 0.0, "cosine_sum": 0.0,
        "n_quality_checks": 0}}
    index = {"metadata": {"total_size": 0}, "weight_map": {}}

    with safe_open(str(src_dir / "model-00001-of-00001.safetensors"), framework="pt", device="cpu") as f:
        for name in sorted(tensors):
            slice_meta = f.get_slice(name)
            shape = list(slice_meta.get_shape())
            dtype = str(slice_meta.get_dtype()).upper()
            kind = comp.classify(name, shape, dtype)
            nel = math.prod(shape)
            nbytes = {"U8": 1, "F8_E4M3": 1, "BF16": 2, "F32": 4}.get(dtype, 2)
            manifest["totals"]["source_bytes"] += nel * nbytes
            if kind == "verbatim":
                tt = f.get_tensor(name).contiguous()
                shard_state[name] = tt
                manifest["totals"]["verbatim_bytes"] += tt.numel() * tt.element_size()
                manifest["totals"]["n_verbatim_tensors"] += 1
                continue
            manifest["totals"]["quantized_source_bytes"] += nel * nbytes
            pieces: dict[str, torch.Tensor] = {}
            meta = {"shape": shape, "kind": kind, "split_dim": None,
                    "eff_bit_actual": None, "chunks": 0, "bytes_after": 0,
                    "seconds": 0.0, "expert_slices": 0, "chunk_bounds": None,
                    "decoded": None}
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
                                                   device=next_device(), split=split)
                    for k, v in p.items():
                        pieces[f"{key}.{k}"] = v
                    meta["chunks"] += 1
                    meta["bytes_after"] += sum(v.numel() * v.element_size() for v in p.values())
            else:
                n_exp = shape[0]
                base = name[: -len("w13_weight")] if name.endswith("w13_weight") \
                    else name[: -len("w2_weight")]
                which = "w13" if name.endswith("w13_weight") else "w2"
                sname = f"{base}{which}_weight_scale"
                aname = f"{base}{which}_weight_amax"
                dname = f"{base}{which}_weight_outer_scale_denominator"
                if kind == "nvfp4_experts":
                    decoded = deq.decode_nvfp4_experts(
                        f.get_tensor(name), f.get_tensor(sname), f.get_tensor(aname),
                        float(f.get_tensor(dname).reshape(-1)[0]))
                else:
                    decoded = deq.decode_mxfp8_experts(f.get_tensor(name), f.get_tensor(sname))
                out_f, in_f = decoded.shape[1], decoded.shape[2]
                split = core.split_for(in_f, out_f, eff_bit, min_split)
                meta["split_dim"] = split
                meta["eff_bit_actual"] = core.compute_eff_bits(in_f, out_f, split, False)
                meta["expert_slices"] = n_exp
                ul, vl, u1l, u2l, v1l, v2l = [], [], [], [], [], []
                for eidx in range(n_exp):
                    w = decoded[eidx].contiguous()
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
                manifest["totals"]["n_expert_slices"] += n_exp
                manifest["totals"]["n_expert_tensors"] += 1
            for k, v in pieces.items():
                shard_state[k] = v.contiguous()
            manifest["totals"]["quantized_artifact_bytes"] += meta["bytes_after"]
            manifest["totals"]["n_quantized_tensors"] += 1
            manifest["tensors"][name] = meta

    sf_save(shard_state, str(out_dir / "littlebit-00001.safetensors"))
    for k, v in shard_state.items():
        index["weight_map"][k] = "littlebit-00001.safetensors"
        index["metadata"]["total_size"] += v.numel() * v.element_size()
    manifest["totals"]["artifact_bytes"] = sum(
        p.stat().st_size for p in out_dir.glob("*.safetensors"))
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print("quantized:", list(manifest["tensors"]))
    print("totals:", json.dumps(manifest["totals"], indent=1))

    # --- run the verifier ---------------------------------------------------
    print("\n--- verifier ---")
    proc = subprocess.run(
        [sys.executable, str(HERE / "verify_artifact.py"),
         "--artifact", str(out_dir), "--source-dir", str(src_dir),
         "--source-index", str(src_dir / "model.safetensors.index.json"),
         "--sample", "5"], capture_output=True, text=True)
    print(proc.stdout[-3500:])
    if proc.returncode != 0:
        print("verifier stderr:", proc.stderr[-2000:])
        return proc.returncode

    # --- loader forward math ------------------------------------------------
    print("\n--- loader ---")
    loader = load_mod("ink_loader", HERE / "load_littlebit.py")
    groups = loader.group_pieces(loader.load_artifact_tensors(out_dir))
    key = "model.llm.layers.0.mlp.experts.w13_weight"
    uq, vq, scales = loader.decode_group(groups[key], expert_idx=0)
    # V is [split, in]; the LittleBit forward consumes x of shape [.., in]
    x = torch.randn(4, vq.shape[1])
    y1 = loader.littlebit_forward(x, uq, vq, scales)
    u_scaled = uq * (scales["u1"].unsqueeze(1) @ scales["u2"].unsqueeze(0))
    v_scaled = vq * (scales["v1"].unsqueeze(1) @ scales["v2"].unsqueeze(0))
    y2 = x @ (u_scaled @ v_scaled).t()
    print("littlebit_forward == x @ W_hat.T:", bool(torch.allclose(y1, y2, atol=1e-4)))

    print("\nPIPELINE_TEST_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

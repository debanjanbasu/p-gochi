#!/usr/bin/env python3
"""Prove the loader's expert conversion matches transformers exactly.

The artifact stores the SOURCE checkpoint's expert tensors
    model.llm.layers.N.mlp.experts.w13_weight  (NVFP4 packed)
    model.llm.layers.N.mlp.experts.w2_weight

transformers converts those to
    model.llm.layers.N.mlp.experts.gate_up_proj  (w13 + Interleave(dim=1))
    model.llm.layers.N.mlp.experts.down_proj     (w2)

This test reimplements transformers' own
Inkling2LoopDequantizeExperts + Interleave conversion (copied verbatim from
transformers 5.24.0) on a synthetic checkpoint, then checks that:

  1. our decoder produces the same values as transformers' decoder,
  2. our loader's expert stack (including the interleave) matches
     transformers' converted tensor exactly.

Run: /tmp/lbv/bin/python kaggle/inkling-compress-gpu/test_loader_vs_transformers.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Verbatim from transformers 5.24.0 core_model_loading.py
# ---------------------------------------------------------------------------
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
               -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
EXPERTS_PER_CHUNK = 8


def tf_dequantize_nvfp4(weight, scale, amax, denominator, dtype=torch.float32):
    """transformers Inkling2LoopDequantizeExperts, NVFP4 branch."""
    num_experts, rows = weight.shape[:2]
    columns = weight.shape[2] * 2
    output = torch.empty(num_experts, rows, columns, dtype=dtype, device=weight.device)
    e2m1_values = torch.tensor(E2M1_VALUES, device=weight.device)
    byte = torch.arange(256, device=weight.device)
    byte_to_values = torch.stack((e2m1_values[byte & 0xF], e2m1_values[byte >> 4]), dim=-1)
    expert_factor = amax.float() / denominator.float()
    for start in range(0, num_experts, EXPERTS_PER_CHUNK):
        experts = slice(start, start + EXPERTS_PER_CHUNK)
        block_scale = scale[experts].float()
        codes = weight[experts].to(torch.uint8).long()
        values = byte_to_values[codes].view(*block_scale.shape, 16) * block_scale[..., None]
        values = values * expert_factor[experts, None, None, None]
        output[experts] = values.reshape(-1, rows, columns).to(dtype)
    return output


def tf_interleave(tensor: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """transformers Interleave.convert, forward mode."""
    shape = list(tensor.shape)
    shape[dim:dim + 1] = [shape[dim] // 2, 2]
    tensor = tensor.reshape(shape).transpose(dim, dim + 1).reshape(tensor.shape).contiguous()
    return tensor


def main() -> int:
    tpl = load_mod("ink_tpl", HERE / "test_pipeline_local.py")
    deq = load_mod("ink_deq", HERE / "inkling_dequant.py")
    loader = load_mod("ink_loader", HERE / "load_littlebit.py")

    # Build the synthetic NVFP4 tensors from the shared fixture builder.
    root = Path("/tmp/inkling_loader_test")
    tensors = tpl.build_synthetic(root)

    name = "model.llm.layers.0.mlp.experts.w13_weight"
    weight = tensors[name]
    scale = tensors["model.llm.layers.0.mlp.experts.w13_weight_scale"]
    amax = tensors["model.llm.layers.0.mlp.experts.w13_weight_amax"]
    denom = tensors["model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator"]

    print("--- 1) our decoder vs transformers' decoder ---")
    ours = deq.decode_nvfp4_experts(weight, scale, amax, float(denom.reshape(-1)[0]))
    theirs = tf_dequantize_nvfp4(weight, scale, amax, denom)
    print("ours  :", tuple(ours.shape), ours.dtype)
    print("theirs:", tuple(theirs.shape), theirs.dtype)
    max_diff = float((ours.float() - theirs.float()).abs().max())
    print("max abs diff:", max_diff)
    assert torch.allclose(ours.float(), theirs.float(), atol=1e-6), \
        f"decoder mismatch: {max_diff}"
    print("DECODER_MATCHES_TRANSFORMERS: True")

    print("\n--- 2) our interleave vs transformers' interleave ---")
    ours_i = loader.interleave_dim1(ours)
    theirs_i = tf_interleave(theirs)
    max_diff_i = float((ours_i.float() - theirs_i.float()).abs().max())
    print("max abs diff:", max_diff_i)
    assert torch.allclose(ours_i.float(), theirs_i.float(), atol=1e-6), \
        f"interleave mismatch: {max_diff_i}"
    print("INTERLEAVE_MATCHES_TRANSFORMERS: True")

    print("\n--- 3) shape sanity for the real model ---")
    # real: w13 true shape [E, 2*1152, 2304]; gate_up_proj expects the same
    # real: w2  true shape [E, 2304, 1152]; down_proj expects the same
    print("w13 decoded shape (synthetic):", tuple(ours.shape))
    print("interleaved shape            :", tuple(ours_i.shape))
    assert ours_i.shape == ours.shape, "interleave must preserve the shape"

    print("\nLOADER_VS_TRANSFORMERS_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Local end-to-end test of the v2 hybrid compressor on synthetic tensors.

Builds a tiny fake checkpoint with a dense 2-D matrix, an NVFP4-packed expert
stack, and verbatim norm tensors, then runs each encoder and checks:

  * NVFP4 round-trip quality on the dense matrix (cosine > 0.99)
  * LittleBit + residual on the experts: residual must cut the error a lot
  * the full shard zstd-compresses and decompresses losslessly

Run: /tmp/lbv2/bin/python kaggle/inkling-compress-v2/test_v2_local.py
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


def main() -> int:
    torch.manual_seed(0)
    core = load_mod("littlebit_core", HERE / "littlebit_core.py")
    deq = load_mod("inkling_dequant", HERE / "inkling_dequant.py")
    nv = load_mod("nvfp4", HERE / "nvfp4.py")
    res = load_mod("residual", HERE / "residual.py")

    print("--- 1) NVFP4 on a dense 2-D matrix ---")
    W = torch.randn(512, 1024) * 0.05
    enc = nv.encode_nvfp4(W)
    dec = nv.decode_nvfp4(enc["weight"], enc["weight_scale"], enc["weight_amax"], 2688.0)
    cos = float(torch.nn.functional.cosine_similarity(
        dec.flatten().unsqueeze(0), W.flatten().unsqueeze(0)).item())
    rel = float(torch.linalg.norm(dec - W) / torch.linalg.norm(W))
    bytes_per_elem = (enc["weight"].numel() + enc["weight_scale"].numel()) / W.numel()
    print(f"  cosine={cos:.5f} rel_fro={rel:.4f} bytes/elem={bytes_per_elem:.3f}")
    assert cos > 0.99 and bytes_per_elem < 0.6
    print("  NVFP4_DENSE_OK")

    print("\n--- 2) LittleBit + residual on an expert matrix ---")
    E = torch.randn(2304, 2304) * 0.05
    p, split, eff = core.decompose_matrix(E, eff_bit=0.5, use_itq=True, itq_n_iter=20,
                                           min_split_dim=8, device=torch.device("cpu"))
    rec0 = core.reconstruct(p)
    err0 = float(torch.linalg.norm(rec0 - E) / torch.linalg.norm(E))
    rp = res.encode_residual(E - rec0, rank=16)
    rec1 = rec0 + res.apply_residual(rp)
    err1 = float(torch.linalg.norm(rec1 - E) / torch.linalg.norm(E))
    cos1 = float(torch.nn.functional.cosine_similarity(
        rec1.flatten().unsqueeze(0), E.flatten().unsqueeze(0)).item())
    print(f"  split={split} eff={eff:.3f} err_without_residual={err0:.4f} "
          f"err_with_residual={err1:.4f} cosine={cos1:.5f}")
    assert err1 < err0 * 0.5, "residual should at least halve the error"
    print("  RESIDUAL_OK")

    print("\n--- 3) zstd round-trip on a packed shard ---")
    import zstandard as zstd
    from safetensors.torch import save_file
    tmp = Path("/tmp/v2_zstd_test.safetensors")
    save_file({"a": enc["weight"], "b": enc["weight_scale"], "c": W.to(torch.bfloat16)},
              str(tmp))
    raw = tmp.read_bytes()
    comp = zstd.ZstdCompressor(level=19).compress(raw)
    back = zstd.ZstdDecompressor().decompress(comp, max_output_size=len(raw))
    print(f"  raw={len(raw)/1e6:.2f} MB -> zstd={len(comp)/1e6:.2f} MB "
          f"({100*len(comp)/len(raw):.0f}%) identical={back == raw}")
    assert back == raw
    print("  ZSTD_LOSSLESS_OK")

    print("\nV2_PIPELINE_TEST_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

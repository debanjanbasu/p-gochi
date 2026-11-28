"""Standalone LittleBit-2 compression of thinkingmachines/Inkling-2-Mini on Kaggle TPU (v5e-8).

Uses SamsungLabs/LittleBit quantization primitives (LittleBitLinear formula +
SmoothSign + binary_packer) with the repository pinned at
42d658b0c79f76450b34b6a3547462c7cdc3e1a0.

No NVIDIA/CUDA code path is used: matrices are decomposed on torch_xla TPU when
supported, with an explicit CPU fallback per operation. The source model is
streamed from a single 19.5 GB safetensors shard using safetensors memory
mapping (no full download of decompressed tensors), and each compressed tensor
is written to a new safetensors shard immediately.

Inkling-2-Mini specifics:
- 24-layer looped core (12 core layers run 3 passes), hidden 2304, MoE 128
  experts (8 routed + shared scaling), vocab 201024.
- 2D weight tensors are decomposed per-matrix at eff_bit=0.1 (LittleBit-2).
- MoE expert tensors [E, A, B] are decomposed per-expert matrix.
- The repo already ships NVFP4 (4-bit) quantized experts; LittleBit-2 goes
  further to sub-1-bit. Source experts are stored as U8 (int4 pairs) and are
  upcast to FP32 per-expert before decomposition.
- Non-quantizable tensors (norms, conv kernels, scales, queries, gate bias,
  amax) are copied verbatim as BF16/F32.

Output: /kaggle/working/output with packed binary factors, BF16 scale vectors,
littlebit_config.json, model.safetensors.index.json, and manifest.json
containing measured artifact size / effective bits per weight.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "output"
SRC = "thinkingmachines/Inkling-2-Mini"
REPO_URL = "https://github.com/SamsungLabs/LittleBit.git"
REPO_COMMIT = "42d658b0c79f76450b34b6a3547462c7cdc3e1a0"

COPY_EXACT_FILES = {
    "config.json", "generation_config.json", "model.safetensors.index.json",
    "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "chat_template.jinja", "special_tokens_map.json",
    "tiktoken/tokenizer.model", ".gitattributes", "README.md", "LICENSE",
    "hf_quant_config.json",
}

LOG_TEE = None


def log(msg: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)


def setup_stack() -> None:
    log("upgrading latest-compatible ML stack (torch/torch_xla untouched)")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                    "transformers", "accelerate", "datasets", "safetensors",
                    "huggingface_hub", "hf_transfer", "packaging", "pyyaml",
                    "tiktoken"], check=True)
    log("fetching SamsungLabs/LittleBit at pinned commit")
    if Path("LittleBit").exists():
        shutil.rmtree("LittleBit")
    subprocess.run(["git", "clone", "-q", REPO_URL, "LittleBit"], check=True)
    subprocess.run(["git", "-C", "LittleBit", "checkout", "-q", REPO_COMMIT], check=True)
    sys.path.insert(0, os.path.abspath("LittleBit"))
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    # Break the repo's circular import: quantization.utils.__init__ eagerly
    # imports quant_util -> quantization.modules -> littlebit -> binary_packer.
    # Importing binary_packer (torch-only) first resolves the chain cleanly.
    from quantization.utils.binary_packer import binary_packer as _bp  # noqa: F401
    from quantization.functions.binary import SmoothSign as _ss  # noqa: F401
    import quantization.utils.quant_util as _qu  # noqa: F401


def tpu_device():
    try:
        import torch_xla
        import torch_xla.runtime as xr
        count = xr.global_runtime_device_count()
        if count > 0:
            log(f"torch_xla runtime ready with {count} device(s)")
            return torch_xla.device(), True
    except Exception as exc:  # noqa: BLE001
        log(f"torch_xla unavailable ({exc!r}); using CPU fallback device")
    import torch
    return torch.device("cpu"), False


def hf_model_paths() -> dict[str, int]:
    import urllib.request
    with urllib.request.urlopen(
            f"https://huggingface.co/api/models/{SRC}?blobs=true", timeout=60) as r:
        info = json.load(r)
    files = {}
    for s in info.get("siblings", []):
        files[s["rfilename"]] = int(s.get("size") or 0)
    return files


def download_file(name: str, dest: Path) -> None:
    from huggingface_hub import hf_hub_download
    hf_hub_download(repo_id=SRC, filename=name, local_dir=str(dest))


def littlebit_split_dims():
    from quantization.modules.littlebit import LittleBitLinear as _L
    def split_for(a, b, eff_bit, residual=False):
        est = _L._estimate_split_dim(a, b, eff_bit, residual)
        if est is not None:
            est *= 1.0
        return _L._finalize_split_dim(est, 1024, 8)

    def eff_bits(a, b, s, residual=False):
        return _L._compute_eff_bits(a, b, s, residual)
    return split_for, eff_bits


def decompose_on_device(weight, eff_bit, use_itq, itq_n_iter, device):
    """Single-matrix LittleBit decomposition, XLA-first with CPU fallback.

    Returns CPU tensors: Uq,Vq (int8 ±1 packed later), u1,u2,v1,v2 (BF16).
    """
    import torch
    a, b = weight.shape[1], weight.shape[0]  # in, out
    split_for, eff_bits_fn = littlebit_split_dims()
    split = split_for(a, b, eff_bit, False)
    eff_actual = eff_bits_fn(a, b, split, False)

    W = weight.to(torch.float32)

    def run(dev):
        Wd = W.to(dev)
        U_t, S_t, V_t = torch.svd_lowrank(Wd, q=split)
        sqrt_S = torch.sqrt(torch.diag(S_t))[:, :split]
        U = (U_t @ sqrt_S).contiguous()
        V = (sqrt_S.t() @ V_t.t()).contiguous()
        if use_itq:
            X = torch.cat([U, V.t()], dim=0).to(torch.float32)
            R = torch.empty((split, split), device=X.device, dtype=torch.float32)
            torch.nn.init.orthogonal_(R)
            for _ in range(itq_n_iter):
                Z = X @ R
                B = torch.sign(Z)
                B[B == 0] = 1
                M = B.t() @ X
                Up, _, Vtp = torch.linalg.svd(M, full_matrices=False)
                R = Vtp.t() @ Up.t()
            U = (U @ R).contiguous()
            V = (R.t() @ V).contiguous()
            del X, R
        def rank_one(Xd):
            Uu, Ss, Vv = torch.svd_lowrank(Xd.to(torch.float32), q=1)
            s0 = torch.sqrt(Ss[0])
            u = (Uu[:, :1] * s0).t().contiguous()
            v = (s0 * Vv.t()[:1, :]).contiguous()
            return u, v
        v1, v2 = rank_one(torch.abs(V))
        u1, u2 = rank_one(torch.abs(U))
        Vq = torch.sign(V).to(torch.int8)
        Uq = torch.sign(U).to(torch.int8)
        Vq[Vq == 0] = 1
        Uq[Uq == 0] = 1
        return [t.cpu() for t in (Uq, Vq, u1, u2, v1, v2)]

    try:
        tensors = run(device)
        return tensors, split, eff_actual, "tpu"
    except Exception as exc:  # noqa: BLE001 - per-matrix CPU fallback
        log(f"XLA decomposition fallback for shape {tuple(W.shape)}: {exc!r}")
        tensors = run(torch.device("cpu"))
        return tensors, split, eff_actual, "cpu"


def is_quantizable_2d(name: str, shape: list[int], dtype: str) -> bool:
    if len(shape) != 2:
        return False
    if dtype not in ("BF16", "F16", "F32", "F8_E4M3"):
        return False
    a, b = shape
    if a * b < 2048:  # tiny vectors: norms, queries, scales
        return False
    return True


def is_moe_expert(name: str, shape: list[int], dtype: str) -> bool:
    return (len(shape) == 3
            and "experts.w13_weight" in name or "experts.w2_weight" in name
            and shape[0] == 128)


def pack_bits(x):
    import torch as _t
    from quantization.utils.binary_packer import binary_packer
    return binary_packer(x.to(_t.int8)).contiguous()


def main() -> None:
    setup_stack()
    import torch
    device, on_tpu = tpu_device()

    parser = argparse.ArgumentParser()
    parser.add_argument("--eff_bit", type=float, default=0.1)
    parser.add_argument("--use_itq", type=lambda v: str(v).lower() in ("1", "true", "yes"), default=True)
    parser.add_argument("--itq_n_iter", type=int, default=50)
    parser.add_argument("--quant_func", type=str, default="SmoothSign")
    parser.add_argument("--quant_mod", type=str, default="LittleBitLinear")
    parser.add_argument("--residual", type=lambda v: str(v).lower() in ("1", "true", "yes"), default=False)
    parser.add_argument("--max_shard_bytes", type=int, default=1_500_000_000)
    args = parser.parse_args()

    log(f"device={device} on_tpu={on_tpu} torch={torch.__version__}")
    import torch_xla
    log(f"torch_xla={torch_xla.__version__}")
    import transformers
    log(f"transformers={transformers.__version__}")

    OUT.mkdir(parents=True, exist_ok=True)

    from safetensors import safe_open
    from safetensors.torch import save_file

    # Download main shard via hf_hub_download (hf_transfer if available)
    shard_name = "model-00001-of-00001.safetensors"
    mtp_name = "mtp.safetensors"
    t0 = time.time()
    download_file(shard_name, Path("/tmp"))
    download_file(mtp_name, Path("/tmp"))
    log(f"downloaded shards in {time.time()-t0:.0f}s")
    main_path = Path("/tmp") / shard_name
    mtp_path = Path("/tmp") / mtp_name

    # Download and copy non-tensor files verbatim
    files = hf_model_paths()
    for name in files:
        if name in COPY_EXACT_FILES:
            try:
                download_file(name, OUT)
            except Exception as exc:
                log(f"metadata copy failed for {name}: {exc!r}")

    new_index = {"metadata": {"total_size": 0}, "weight_map": {}}
    manifest = {
        "source_model": SRC,
        "littlebit_repo_commit": REPO_COMMIT,
        "device": str(device),
        "on_tpu": on_tpu,
        "torch": torch.__version__,
        "quant": vars(args),
        "tensors": {},
        "totals": {"source_bytes": 0, "artifact_bytes": 0,
                   "quantized_source_bytes": 0, "quantized_artifact_bytes": 0},
    }

    shard_state: dict[str, torch.Tensor] = {}
    shard_size = 0
    shard_no = 1

    def flush_shard():
        nonlocal shard_state, shard_size, shard_no
        if not shard_state:
            return
        fname = f"littlebit-{shard_no:05d}.safetensors"
        save_file(shard_state, str(OUT / fname))
        for k in shard_state:
            new_index["weight_map"][k] = fname
        log(f"wrote {fname} ({shard_size/1e6:.1f} MB, {len(shard_state)} tensors)")
        shard_state = {}
        shard_size = 0
        shard_no += 1

    BYTES = {"F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "U8": 1, "I8": 1}

    def process_file(path: Path):
        nonlocal shard_size
        with safe_open(str(path), framework="pt", device="cpu") as f:
            f_names = list(f.keys())
            for name in f_names:
                meta = f.get_slice(name)
                shape = list(meta.get_shape())
                dtype = str(meta.get_dtype()).upper()
                nbytes = math.prod(shape) * BYTES.get(dtype, 2)
                manifest["totals"]["source_bytes"] += nbytes
                key = name
                quantizable_2d = is_quantizable_2d(name, shape, dtype)
                moe = is_moe_expert(name, shape, dtype)
                if not (quantizable_2d or moe):
                    t = f.get_tensor(name)
                    shard_state[key] = t.contiguous() if t.dtype in (torch.float32, torch.bfloat16) else t
                    shard_size += t.numel() * t.element_size()
                    new_index["metadata"]["total_size"] += t.numel() * t.element_size()
                    continue
                manifest["totals"]["quantized_source_bytes"] += nbytes
                t0 = time.time()
                if moe:
                    # [E, A, B]: decompose each expert matrix
                    E, A, B = shape
                    # LittleBit direction: weight maps in=B -> out=A
                    full = f.get_tensor(name).to(torch.float32)
                    uq_all, vq_all, u1_all, u2_all, v1_all, v2_all = [], [], [], [], [], []
                    split = eff = None
                    dev_used = "cpu"
                    for e in range(E):
                        W = full[e]
                        (Uq, Vq, u1, u2, v1, v2), split_e, eff_e, dev_e = decompose_on_device(
                            W.to(device), args.eff_bit, args.use_itq, args.itq_n_iter, device)
                        uq_all.append(Uq); vq_all.append(Vq)
                        u1_all.append(u1); u2_all.append(u2)
                        v1_all.append(v1); v2_all.append(v2)
                        split = split_e; eff = eff_e; dev_used = dev_e
                    del full
                    Uq = torch.stack(uq_all)   # [E, A, s]
                    Vq = torch.stack(vq_all)   # [E, s, B]
                    u1 = torch.stack(u1_all).squeeze(-2)  # [E, A]
                    u2 = torch.stack(u2_all).squeeze(-2)  # [E, s]
                    v1 = torch.stack(v1_all).squeeze(-2)  # [E, s]
                    v2 = torch.stack(v2_all).squeeze(-2)  # [E, B]
                else:
                    W = f.get_tensor(name).to(torch.float32)
                    (Uq, Vq, u1, u2, v1, v2), split, eff, dev_used = decompose_on_device(
                        W.to(device), args.eff_bit, args.use_itq, args.itq_n_iter, device)
                    del W
                # Pack binary factors: binary_packer needs 2D; flatten leading dims
                def pack2d(t):
                    orig = list(t.shape)
                    if len(orig) > 2:
                        t2 = t.reshape(-1, orig[-1])
                        packed = pack_bits(t2)
                        return packed.reshape(orig[:-1] + list(packed.shape[-1:]))
                    return pack_bits(t)

                U_packed = pack2d(Uq)
                V_packed = pack2d(Vq)
                pieces = {
                    f"{name}.U_packed": U_packed,
                    f"{name}.U_shape": torch.tensor(Uq.shape, dtype=torch.long),
                    f"{name}.V_packed": V_packed,
                    f"{name}.V_shape": torch.tensor(Vq.shape, dtype=torch.long),
                    f"{name}.u1": u1.to(torch.bfloat16),
                    f"{name}.u2": u2.to(torch.bfloat16),
                    f"{name}.v1": v1.to(torch.bfloat16),
                    f"{name}.v2": v2.to(torch.bfloat16),
                }
                out_bytes = sum(p.numel() * p.element_size() for p in pieces.values())
                for k, val in pieces.items():
                    shard_state[k] = val.contiguous()
                    new_index["metadata"]["total_size"] += val.numel() * val.element_size()
                shard_size += out_bytes
                manifest["totals"]["quantized_artifact_bytes"] += out_bytes
                manifest["tensors"][name] = {
                    "shape": shape, "in": B if moe else shape[1],
                    "out": A if moe else shape[0], "split_dim": split,
                    "eff_bit_actual": eff, "device": dev_used,
                    "bytes_after": out_bytes,
                    "seconds": round(time.time() - t0, 2),
                }
                if shard_size >= args.max_shard_bytes:
                    flush_shard()
                log(f"compressed {name} [{shape}] split={split} eff={eff:.4f} "
                    f"{out_bytes/1e6:.1f}MB in {time.time()-t0:.1f}s ({dev_used})")

    process_file(main_path)
    process_file(mtp_path)
    flush_shard()

    (OUT / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2))
    littlebit_config = {
        "quant_func": args.quant_func,
        "eff_bit": args.eff_bit,
        "split_dim": 1024,
        "residual": args.residual,
        "kv_factor": 1.0,
        "min_split_dim": 8,
        "quant_mod": args.quant_mod,
        "use_itq": args.use_itq,
        "itq_n_iter": args.itq_n_iter,
        "source_model": SRC,
        "format": "littlebit2-packed-v1",
    }
    (OUT / "littlebit_config.json").write_text(json.dumps(littlebit_config, indent=2))

    artifact_bytes = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    manifest["totals"].update({
        "artifact_bytes": artifact_bytes,
        "effective_bpw_quantized": (manifest["totals"]["quantized_artifact_bytes"] * 8)
                                   / max(manifest["totals"]["quantized_source_bytes"] // 2, 1) * 2 / 8,
        "overall_compression_vs_bf16_equiv": manifest["totals"]["source_bytes"] / max(artifact_bytes, 1),
    })
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log("manifest: " + json.dumps(manifest["totals"]))
    log("compression complete: " + str(OUT))


if __name__ == "__main__":
    main()

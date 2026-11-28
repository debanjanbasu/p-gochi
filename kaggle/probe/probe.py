"""TPU capability + timing probe for the Qwen3.8-27B LittleBit-2 compression.

Answers, on a real Kaggle TPU v5e-8 session:
1. Is torch_xla actually available and how many devices?
2. Which ops does XLA support: torch.svd_lowrank, torch.linalg.svd, torch.linalg.qr?
3. How long does the LittleBit-2 decomposition take per representative matrix
   shape (and for the 248320x5120 embedding, chunked by rows)?
4. What is the reconstruction error of the LittleBit-2 factorisation, and what
   effective bits/weight does each eff_bit setting cost?

Everything runs on TPU when XLA supports the op; unsupported ops fall back to
CPU and are labelled as such so the main kernel can make the same choice.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

SRC = "Qwen/Qwen3.8-27B"
REPO_URL = "https://github.com/SamsungLabs/LittleBit.git"
REPO_COMMIT = "0ceadcf"
EFF_BIT = float(os.environ.get("PROBE_EFF_BIT", "0.1"))
ITQ_ITERS = 50


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def runtime_identity() -> None:
    log("=== runtime identity ===")
    for key in ("python", "TPU_NAME", "TPU_ACCELERATOR_TYPE", "TPU_WORKER_ID",
                "TPU_CHIPS_PER_HOST_BOUNDS", "TPU_HOST_BOUNDS", "PJRT_DEVICE",
                "COLAB_TPU_ADDR", "CUDA_VISIBLE_DEVICES"):
        log(f"{key} = {os.environ.get(key)}")
    log(f"python {sys.version.split()[0]}  cores={subprocess.run(['nproc'], capture_output=True, text=True).stdout.strip()}")
    log(subprocess.run(["df", "-h", "/kaggle/working"], capture_output=True, text=True).stdout.strip())


def op_support(device) -> dict:
    log("=== XLA op support ===")
    import torch

    support = {}
    x = torch.randn(256, 128, device=device)
    for name, fn in (
        ("svd_lowrank", lambda: torch.svd_lowrank(x, q=16)),
        ("linalg.svd", lambda: torch.linalg.svd(x, full_matrices=False)),
        ("linalg.qr", lambda: torch.linalg.qr(x)),
        ("sign", lambda: torch.sign(x)),
        ("orthogonal_", lambda: torch.nn.init.orthogonal_(torch.empty(16, 16, device=device))),
    ):
        t0 = time.time()
        try:
            out = fn()
            if name == "orthogonal_":
                out = out
            torch_xla_sync(out)
            support[name] = {"ok": True, "seconds": round(time.time() - t0, 3)}
            log(f"{name}: OK ({time.time()-t0:.2f}s)")
        except Exception as exc:  # noqa: BLE001
            support[name] = {"ok": False, "error": repr(exc)[:200]}
            log(f"{name}: FAILED {exc!r}")
    return support


def torch_xla_sync(out):
    try:
        import torch_xla
        torch_xla.sync(wait=True)
    except Exception:
        pass


def littlebit_split_dims():
    from quantization.modules.littlebit import LittleBitLinear as _L

    def split_for(a, b, eff_bit, residual=False):
        est = _L._estimate_split_dim(a, b, eff_bit, residual)
        return _L._finalize_split_dim(est, 1024, 8)

    def eff_bits(a, b, s, residual=False):
        return _L._compute_eff_bits(a, b, s, residual)

    return split_for, eff_bits


def decompose(weight, eff_bit, use_itq, itq_n_iter, device):
    """LittleBit-2 decomposition; returns (Uq,Vq,u1,u2,v1,v2), split, eff, device label."""
    import torch

    a, b = weight.shape[1], weight.shape[0]  # in, out
    split_for, eff_bits_fn = littlebit_split_dims()
    split = split_for(a, b, eff_bit, False)
    eff_actual = eff_bits_fn(a, b, split, False)
    W = weight.to(torch.float32)

    def rank_one(Xd):
        Uu, Ss, Vv = torch.svd_lowrank(Xd.to(torch.float32), q=1)
        s0 = torch.sqrt(Ss[0])
        return (Uu[:, :1] * s0).t().contiguous(), (s0 * Vv.t()[:1, :]).contiguous()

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
        v1, v2 = rank_one(torch.abs(V))
        u1, u2 = rank_one(torch.abs(U))
        Vq = torch.sign(V).to(torch.int8)
        Uq = torch.sign(U).to(torch.int8)
        Vq[Vq == 0] = 1
        Uq[Uq == 0] = 1
        return [t.cpu() for t in (Uq, Vq, u1, u2, v1, v2)], split, eff_actual, str(dev)

    try:
        tensors, split, eff, label = run(device)
        torch_xla_sync(tensors[0])
        return tensors, split, eff, label
    except Exception as exc:  # noqa: BLE001
        log(f"device decomposition failed ({exc!r}); falling back to CPU")
        tensors, split, eff, label = run(torch.device("cpu"))
        return tensors, split, eff, "cpu"


def reconstruct(tensors, shape):
    import torch

    Uq, Vq, u1, u2, v1, v2 = tensors
    g = (v1.float() * u2.float()).reshape(-1)
    W = (Uq.float() * g.reshape(1, -1)) @ Vq.float()
    W = W * u1.float().reshape(-1, 1) * v2.float().reshape(1, -1)
    return W


def main() -> None:
    runtime_identity()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                    "numpy", "safetensors", "huggingface_hub", "hf_transfer"],
                   check=False)
    subprocess.run(["git", "clone", "-q", REPO_URL, "LittleBit"], check=True)
    subprocess.run(["git", "-C", "LittleBit", "checkout", "-q", REPO_COMMIT], check=True)
    sys.path.insert(0, os.path.abspath("LittleBit"))
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    import torch

    log("=== stack ===")
    log(f"torch {torch.__version__}")
    try:
        import torch_xla
        import torch_xla.runtime as xr
        xr.initialize_cache(path="/tmp/xla_cache", readonly=False)
        log(f"torch_xla {torch_xla.__version__} devices={xr.global_runtime_device_count()}")
        device = torch_xla.device()
        log(f"using device {device}")
    except Exception as exc:  # noqa: BLE001
        log(f"torch_xla unavailable ({exc!r}); CPU only")
        device = torch.device("cpu")

    support = op_support(device)
    log("support summary: " + json.dumps({k: v["ok"] for k, v in support.items()}))

    # Pull one real shard and time the decomposition on the shapes that matter.
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    log("=== downloading shard 1 for real shapes ===")
    t0 = time.time()
    shard = hf_hub_download(SRC, "model-00001-of-00018.safetensors", local_dir="/tmp")
    log(f"shard ready in {time.time()-t0:.0f}s")

    candidates = [
        "model.language_model.layers.0.mlp.down_proj.weight",     # [17408, 5120]
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",  # [10240, 5120]
        "model.language_model.layers.0.self_attn.q_proj.weight" if False else
        "model.language_model.layers.0.linear_attn.out_proj.weight",   # [5120, 6144]
    ]
    results = {}
    with safe_open(shard, framework="pt", device="cpu") as f:
        available = set(f.keys())
        for name in candidates:
            if name not in available:
                log(f"skip {name} (not in shard 1)")
                continue
            W = f.get_tensor(name).to(torch.float32)
            log(f"=== decomposing {name} {tuple(W.shape)} eff_bit={EFF_BIT} ===")
            t0 = time.time()
            tensors, split, eff, label = decompose(W, EFF_BIT, True, ITQ_ITERS, device)
            secs = time.time() - t0
            Wr = reconstruct(tensors, tuple(W.shape))
            rel = float(torch.linalg.norm(Wr - W) / torch.linalg.norm(W))
            packed_bytes = (tensors[0].numel() + tensors[1].numel()) // 8 + sum(
                t.numel() * t.element_size() for t in tensors[2:])
            src_bytes = W.numel() * 2
            results[name] = {
                "shape": list(W.shape), "split_dim": split, "eff_bit_actual": eff,
                "seconds": round(secs, 1), "device": label,
                "rel_fro_error": round(rel, 4),
                "artifact_bytes": int(packed_bytes), "source_bf16_bytes": int(src_bytes),
                "compression": round(src_bytes / max(packed_bytes, 1), 2),
            }
            log(f"{name}: {json.dumps(results[name])}")
            del W, Wr, tensors

    # Embedding is the single largest matrix (248320x5120): test a row chunk.
    log("=== embedding chunk test (248320x5120 -> 32768-row chunk) ===")
    from safetensors import safe_open as _safe_open
    embed_name = "model.language_model.embed_tokens.weight"
    try:
        with _safe_open(shard, framework="pt", device="cpu") as f:
            has_embed = embed_name in set(f.keys())
    except Exception:
        has_embed = False
    if has_embed:
        with _safe_open(shard, framework="pt", device="cpu") as f:
            W = f.get_tensor(embed_name).to(torch.float32)[:32768]
        t0 = time.time()
        tensors, split, eff, label = decompose(W, EFF_BIT, True, ITQ_ITERS, device)
        secs = time.time() - t0
        Wr = reconstruct(tensors, tuple(W.shape))
        rel = float(torch.linalg.norm(Wr - W) / torch.linalg.norm(W))
        log(f"embedding chunk: split={split} eff={eff:.4f} {secs:.1f}s dev={label} rel_err={rel:.4f}")
        results["embedding_chunk_32768"] = {
            "shape": list(W.shape), "split_dim": split, "eff_bit_actual": eff,
            "seconds": round(secs, 1), "device": label, "rel_fro_error": round(rel, 4),
        }
    else:
        log("embedding not in shard 1; checking other shards for it")
        results["embedding_chunk_32768"] = "not in shard1"

    # Effective bits at several targets for the biggest shapes.
    split_for, eff_bits_fn = littlebit_split_dims()
    log("=== effective bits table ===")
    table = {}
    for a, b in ((5120, 5120), (5120, 17408), (5120, 248320), (5120, 10240)):
        row = {}
        for eb in (0.05, 0.1, 0.25, 0.5, 1.0):
            s = split_for(a, b, eb, False)
            row[str(eb)] = {"split": s, "eff_bpw": round(eff_bits_fn(a, b, s, False), 4)}
        table[f"{a}x{b}"] = row
        log(f"{a}x{b}: {json.dumps(row)}")
    results["eff_bits_table"] = table
    results["op_support"] = {k: v["ok"] for k, v in support.items()}

    out = Path("/kaggle/working/probe_results.json")
    out.write_text(json.dumps(results, indent=2))
    log(f"wrote {out}")
    log("PROBE_COMPLETE")


if __name__ == "__main__":
    main()

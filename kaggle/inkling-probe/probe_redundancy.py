"""MoE expert redundancy probe (D2-MoE / MC-MoE style shared-base test).

int3_g64 on the experts costs ~3 bpw, which for 24.4B expert parameters is
~11 GB -- far above the 5 GB target.  The only way to go much smaller without
destroying quality is to exploit *redundancy across the 128 experts*: if the
experts share a strong common base, we can store

    W_e = B_shared (+ low-rank per-expert correction) + delta_e

and quantize only the small deltas.  This probe measures, on real decoded
experts:
  1. pairwise cosine similarity between experts (how interchangeable they are)
  2. the fraction of total weight energy carried by the shared mean expert
  3. PCA across the expert axis: how many components capture 90/95/99%
  4. whether the *deltas* quantize better than the raw experts at int2/int3
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

SRC = "thinkingmachines/Inkling-2-Mini"
DL = Path(os.environ.get("LB_DL", "/tmp/inkling_probe_src"))
WORK = Path(os.environ.get("LB_WORK", "/tmp/probe_out"))


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inkling-compress-v3"))
    from safetensors import safe_open
    from huggingface_hub import hf_hub_download
    from inkling_dequant import (decode_mxfp8_experts, decode_nvfp4_experts,
                                 expert_tensor_kind)

    layers = [int(x) for x in os.environ.get("PROBE_LAYERS", "6").split(",") if x]
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    index_path = hf_hub_download(repo_id=SRC, filename="model.safetensors.index.json",
                                 local_dir=str(DL))
    wmap = json.loads(Path(index_path).read_text())["weight_map"]
    targets = [f"model.llm.layers.{l}.mlp.experts.{w}" for l in layers
               for w in ("w13_weight", "w2_weight")]
    targets = [t for t in targets if t in wmap]
    for s in sorted({wmap[t] for t in targets}):
        hf_hub_download(repo_id=SRC, filename=s, local_dir=str(DL))

    report = {}
    for name in targets:
        with safe_open(str(DL / wmap[name]), framework="pt", device="cpu") as f:
            kind = expert_tensor_kind(name, str(f.get_slice(name).get_dtype()).upper())
            base = name[: -len("weight")]
            if kind == "nvfp4_weight":
                decoded = decode_nvfp4_experts(
                    f.get_tensor(name), f.get_tensor(base + "weight_scale"),
                    f.get_tensor(base + "weight_amax"),
                    float(f.get_tensor(base + "weight_outer_scale_denominator").reshape(-1)[0]))
            else:
                decoded = decode_mxfp8_experts(f.get_tensor(name), f.get_tensor(base + "weight_scale"))
        E = decoded.shape[0]
        log(f"{name}: {E} experts of {tuple(decoded.shape[1:])}")

        # Work in float32 on the accelerator, one big [E, N] matrix.
        X = decoded.to(dev).to(torch.float32).reshape(E, -1)
        N = X.shape[1]
        norms = X.norm(dim=1)
        Xn = X / norms.clamp_min(1e-12).unsqueeze(1)
        gram = (Xn @ Xn.t()).cpu()
        off = gram[~torch.eye(E, dtype=bool)]
        log(f"  pairwise cos: mean={off.mean():.4f} absmean={off.abs().mean():.4f} "
            f"p10={off.quantile(0.1):.4f} p90={off.quantile(0.9):.4f} max={off.max():.4f}")

        mean = X.mean(dim=0)
        total_energy = X.pow(2).sum()
        shared_energy = mean.pow(2).sum() * E
        delta = X - mean.unsqueeze(0)
        log(f"  shared-mean energy fraction: {(shared_energy/total_energy).item():.4f}; "
            f"delta/total norm: {(delta.norm()/X.norm()).item():.4f}")

        # PCA across experts (on the centered [E, N] cloud): singular values of delta.
        # Use the E x E Gram trick to avoid an N-sized SVD.
        gram_d = (delta @ delta.t()) / N
        evals = torch.linalg.eigvalsh(gram_d.cpu()).clamp_min(0).flip(0)
        cum = evals.cumsum(0) / evals.sum().clamp_min(1e-12)
        for q in (0.90, 0.95, 0.99):
            k = int((cum < q).sum().item()) + 1
            log(f"  PCA across experts: {q:.0%} of delta variance needs {k}/{E} components")

        # Does the delta quantize better than the raw expert?
        from probe_codecs import enc_intn_g64, dec_intn_g64
        for bits in (2, 3):
            cols = X.shape[1]
            rows = decoded.shape[1]
            cols2 = decoded.shape[2]
            qraw_c, qdel_c = [], []
            for e in range(min(E, 8)):
                w = X[e].reshape(rows, cols2).cpu()
                d = delta[e].reshape(rows, cols2).cpu()
                m = mean.reshape(rows, cols2).cpu()
                p = enc_intn_g64(w, bits)
                qr = dec_intn_g64(p, rows, cols2)
                pd = enc_intn_g64(d, bits)
                qd = dec_intn_g64(pd, rows, cols2) + m
                qraw_c.append(torch.nn.functional.cosine_similarity(w.flatten(), qr.flatten(), dim=0).item())
                qdel_c.append(torch.nn.functional.cosine_similarity(w.flatten(), qd.flatten(), dim=0).item())
            log(f"  int{bits}: raw-expert cos={sum(qraw_c)/len(qraw_c):.4f} "
                f"shared-mean+delta cos={sum(qdel_c)/len(qdel_c):.4f}")
        report[name] = {"pairwise_absmean": off.abs().mean().item(),
                        "shared_energy": (shared_energy/total_energy).item(),
                        "pca_cum": cum[:16].tolist()}
        del X, delta, decoded
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "redundancy.json").write_text(json.dumps(report, indent=1))
    log("REDUNDANCY_DONE")


if __name__ == "__main__":
    main()

"""Size/quality frontier probe for Inkling-2-Mini expert compression.

Downloads only the source shards that hold a couple of MoE expert tensors,
decodes them from NVFP4/MXFP8, then sweeps (LittleBit eff_bit, residual rank)
measuring cosine vs the true decoded weight and the exact stored byte count.

Prints a frontier table so the full compression run can pick the cheapest
operating point that still meets a target cosine.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

SRC = "thinkingmachines/Inkling-2-Mini"
DL = Path(os.environ.get("LB_DL", "/tmp/inkling_probe_src"))
WORK = Path(os.environ.get("LB_WORK", "/kaggle/working"))

# expert tensor bases to probe: (source weight name, kind tag)
PROBE_LAYERS = [int(x) for x in os.environ.get("PROBE_LAYERS", "6,12,18,23").split(",") if x]
PROBE_EXPERTS = tuple(int(x) for x in os.environ.get("PROBE_EXPERTS", "0,7").split(",") if x)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def setup() -> None:
    if os.environ.get("PROBE_SKIP_SETUP"):
        DL.mkdir(parents=True, exist_ok=True)
        return
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                    "safetensors", "huggingface_hub", "hf_xet", "packaging"],
                   check=True)
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    DL.mkdir(parents=True, exist_ok=True)


def hf_get(name: str) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=SRC, filename=name, local_dir=str(DL)))


def main() -> None:
    setup()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    from safetensors import safe_open
    from littlebit_core import decompose_matrix, reconstruct
    from inkling_dequant import (decode_mxfp8_experts, decode_nvfp4_experts,
                                 expert_tensor_kind)
    from residual import encode_residual, apply_residual

    index = json.loads(hf_get("model.safetensors.index.json").read_text())
    wmap = index["weight_map"]

    dev = torch.device("cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    log(f"device={dev}")

    targets: list[str] = []
    for layer in PROBE_LAYERS:
        for which in ("w13_weight", "w2_weight"):
            name = f"model.llm.layers.{layer}.mlp.experts.{which}"
            if name in wmap:
                targets.append(name)
    log(f"probing {len(targets)} expert tensors")

    shards = sorted({wmap[n] for n in targets})
    for s in shards:
        hf_get(s)
        log(f"fetched {s}")

    effs = [float(x) for x in os.environ.get("PROBE_EFFS", "0.25,0.35,0.5,0.75,1.0").split(",")]
    ranks = [int(x) for x in os.environ.get("PROBE_RANKS", "0,16,32,64").split(",")]
    rows = []
    for name in targets:
        shard = wmap[name]
        with safe_open(str(DL / shard), framework="pt", device="cpu") as f:
            kind = expert_tensor_kind(name, str(f.get_slice(name).get_dtype()).upper())
            base = name[: -len("weight")]
            if kind == "nvfp4_weight":
                decoded = decode_nvfp4_experts(
                    f.get_tensor(name), f.get_tensor(base + "weight_scale"),
                    f.get_tensor(base + "weight_amax"),
                    float(f.get_tensor(base + "weight_outer_scale_denominator").reshape(-1)[0]))
            elif kind == "mxfp8_weight":
                decoded = decode_mxfp8_experts(f.get_tensor(name),
                                               f.get_tensor(base + "weight_scale"))
            else:
                log(f"skip {name}: kind={kind}")
                continue
        log(f"{name}: kind={kind} decoded={tuple(decoded.shape)}")
        for eidx in PROBE_EXPERTS:
            w = decoded[eidx].contiguous().to(dev).to(torch.float32)
            wflat = w.flatten()
            wnorm = w.norm()
            for eff in effs:
                t0 = time.time()
                p, split, eff_actual = decompose_matrix(
                    w, eff_bit=eff, use_itq=True, itq_n_iter=50, device=dev)
                rec = reconstruct(p).to(dev)
                lb_bytes = sum(v.numel() * v.element_size() for v in p.values())
                err = (w - rec).to(torch.float32)
                for rank in ranks:
                    total = rec
                    rb = 0
                    if rank:
                        rp = encode_residual(err.cpu(), rank)
                        total = rec + apply_residual(rp).to(dev)
                        rb = sum(v.numel() * v.element_size()
                                 for k, v in rp.items() if k != "res_rank")
                    cos = torch.nn.functional.cosine_similarity(
                        wflat, total.flatten(), dim=0).item()
                    rel = ((w - total).norm() / wnorm).item()
                    by = lb_bytes + rb
                    bpw = by * 8 / w.numel()
                    rows.append({"tensor": name, "expert": eidx, "eff_bit": eff,
                                 "split": split, "rank": rank, "cos": cos,
                                 "rel_fro": rel, "bytes": by, "bpw": bpw})
                    log(f"  e{eidx} eff={eff} split={split} rank={rank}: "
                        f"cos={cos:.4f} rel={rel:.4f} {by/1e6:.3f}MB {bpw:.3f}bpw")
                del p, rec, err
                log(f"  eff={eff} done in {time.time()-t0:.0f}s")
        del decoded

    out = WORK / "frontier.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1))

    # best (cheapest) config per cosine target, averaged over probes
    import collections
    agg: dict[tuple[float, int], list[dict]] = collections.defaultdict(list)
    for r in rows:
        agg[(r["eff_bit"], r["rank"])].append(r)
    summary = []
    for (eff, rank), rs in sorted(agg.items()):
        summary.append({
            "eff_bit": eff, "rank": rank,
            "cos": sum(r["cos"] for r in rs) / len(rs),
            "rel_fro": sum(r["rel_fro"] for r in rs) / len(rs),
            "bytes": sum(r["bytes"] for r in rs) / len(rs),
            "bpw": sum(r["bpw"] for r in rs) / len(rs),
        })
    log("=== frontier (mean over probes) ===")
    for s in sorted(summary, key=lambda s: s["bytes"]):
        log(f"eff={s['eff_bit']:<5} rank={s['rank']:<3} "
            f"cos={s['cos']:.4f} rel={s['rel_fro']:.4f} "
            f"{s['bytes']/1e6:.3f}MB/expert {s['bpw']:.3f}bpw")
    for target in (0.90, 0.95, 0.97, 0.99):
        ok = [s for s in summary if s["cos"] >= target]
        if ok:
            best = min(ok, key=lambda s: s["bytes"])
            log(f"cheapest at cos>={target}: eff={best['eff_bit']} rank={best['rank']} "
                f"cos={best['cos']:.4f} {best['bytes']/1e6:.3f}MB/expert")
    (WORK / "frontier_summary.json").write_text(json.dumps(summary, indent=1))
    log("PROBE_DONE")


if __name__ == "__main__":
    main()

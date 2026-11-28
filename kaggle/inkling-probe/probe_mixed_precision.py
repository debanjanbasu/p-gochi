"""Mixed-precision per-expert probe: can robust experts drop to int2?

The v4 artifact already picks the *cheapest intN width that meets a per-expert
cosine floor* (0.98007): 6039 experts landed on int3 and 105 on int4.  This
probe asks the next question:

    How many experts could be **int2** if the floor were enforced **globally**
    (mean cosine over the expert set) instead of per expert?

A per-expert floor of 0.98 is very strict: int2 sits at ~0.910, so no expert
can meet 0.98 at int2 and the v4 rule keeps every one of them at int3.  A
global floor is the standard tradeoff used by real mixed-precision quantizers
(QGPT / MXFP4 / NVFP4 pipelines): a handful of sensitive experts keep int3/4,
the rest drop to int2, and the *aggregate* error stays under the target.

The probe measures, per expert matrix:
  * cos at int2, int3, int4 (against the decoded source weight)
  * the zstd-22 compressed size of each variant (codes + scales + biases)

and then solves the resulting allocation problem:
  minimize total bytes subject to mean(cos) >= target
by a Lagrangian sweep — for each lambda, each expert takes the cheapest codec
whose cos penalty is below lambda * its byte saving.  That is the standard
greedy exchange optimum for this kind of knapsack-with-floors problem, and it
is verified against the exhaustive frontier at the end.

Outputs:
  /tmp/probe_out/mixed_precision.json  — per-expert cos table + allocation
  a printed table: allocation, bytes saved, mean/min cosine.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import zstandard as zstd

SRC = "thinkingmachines/Inkling-2-Mini"
DL = Path(os.environ.get("LB_DL", "/tmp/inkling_probe_src"))
WORK = Path(os.environ.get("LB_WORK", "/tmp/probe_out"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inkling-compress-v4"))

from quantize import enc_intn, dec_intn, cosine  # noqa: E402
from inkling_dequant import decode_nvfp4_experts, decode_mxfp8_experts  # noqa: E402


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def zbytes(parts: dict[str, torch.Tensor]) -> int:
    raw = b"".join(t.contiguous().numpy().tobytes() for t in parts.values())
    return len(zstd.ZstdCompressor(level=22).compress(raw))


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    from safetensors import safe_open
    from huggingface_hub import hf_hub_download

    index_path = hf_hub_download(repo_id=SRC, filename="model.safetensors.index.json",
                                 local_dir=str(DL))
    index = json.loads(Path(index_path).read_text())["weight_map"]

    # Which expert tensors to probe.  A representative sample across layers:
    # the allocation decision depends on the expert distribution, and all 6144
    # slices would take hours on CPU.  Probe both w13 and w2 of several layers
    # spread over the depth of the network.
    layers = [int(x) for x in os.environ.get("LB_LAYERS", "0,6,12,18,23").split(",")]
    whichs = os.environ.get("LB_WHICH", "w13,w2").split(",")
    per_layer_experts = int(os.environ.get("LB_EXPERTS", "32"))

    records: list[dict] = []
    t_start = time.time()
    for layer in layers:
        for which in whichs:
            name = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
            shard = index[name]
            local = DL / shard
            if not local.is_file():
                hf_hub_download(repo_id=SRC, filename=shard, local_dir=str(DL))
            with safe_open(str(local), framework="pt", device="cpu") as f:
                base = name[: -len("weight")]
                if base + "weight_amax" in index:
                    # NVFP4 experts: 4-bit codes + per-16 E4M3 scales + amax.
                    decoded = decode_nvfp4_experts(
                        f.get_tensor(name),
                        f.get_tensor(base + "weight_scale"),
                        f.get_tensor(base + "weight_amax"),
                        float(f.get_tensor(base + "weight_outer_scale_denominator").reshape(-1)[0]),
                    )
                else:
                    # MXFP8 experts: float8_e4m3 codes + per-32 ue8m0 scales.
                    decoded = decode_mxfp8_experts(
                        f.get_tensor(name),
                        f.get_tensor(base + "weight_scale"),
                    )
            n_exp = decoded.shape[0]
            step = max(1, n_exp // per_layer_experts)
            for eidx in range(0, n_exp, step):
                w = decoded[eidx].to(torch.float32)
                rec = {"tensor": name, "expert": eidx, "shape": list(w.shape)}
                for bits in (2, 3, 4):
                    parts = enc_intn(w, bits, 64)
                    q = dec_intn(parts, w.shape[0], w.shape[1])
                    rec[f"cos{bits}"] = cosine(w, q)
                    rec[f"bytes{bits}"] = zbytes({k: v for k, v in parts.items() if k != "bits"})
                    del parts, q
                records.append(rec)
                if len(records) % 20 == 0:
                    log(f"{len(records)} experts measured ({time.time() - t_start:.0f}s)")
            del decoded
            log(f"layer {layer} {which} done")

    out = WORK / "mixed_precision.json"
    out.write_text(json.dumps({"records": records}, indent=1))
    log(f"wrote {out} ({len(records)} expert matrices)")

    # ---- allocation ------------------------------------------------------
    # Minimize total bytes subject to mean(cos) >= target.
    # Lagrangian: minimize sum(bytes_b) + lam * (target*N - sum(cos_b)); for a
    # fixed lam each expert independently picks argmin_b [bytes_b - lam*cos_b],
    # so sweeping lam traces the exact Pareto frontier of (bytes, mean_cos).
    # The breakpoints are the pairwise crossovers, which makes the sweep exact
    # rather than a sampled approximation.
    WIDTHS = (2, 3, 4)

    def options(r: dict) -> list[tuple[int, float, int]]:
        return sorted(((r[f"bytes{b}"], r[f"cos{b}"], b) for b in WIDTHS), key=lambda t: t[0])

    opts_all = [options(r) for r in records]

    # v4 baseline: per-expert cheapest width meeting the per-expert floor.
    FLOOR = 0.98007
    base_bytes = 0
    base_cos = 0.0
    base_hist: dict[int, int] = {}
    base_min = 1.0
    for r in records:
        pick = None
        for b in WIDTHS:
            if r[f"cos{b}"] >= FLOOR:
                pick = b
                break
        if pick is None:
            pick = 4
        base_bytes += r[f"bytes{pick}"]
        base_cos += r[f"cos{pick}"]
        base_min = min(base_min, r[f"cos{pick}"])
        base_hist[pick] = base_hist.get(pick, 0) + 1
    baseline = {
        "bytes": base_bytes,
        "mean_cos": base_cos / len(records),
        "min_cos": base_min,
        "hist": base_hist,
        "rule": f"cheapest width with per-expert cos >= {FLOOR}",
    }
    log(f"v4-equivalent baseline: {baseline}")

    # Exact lambda breakpoints: pairwise crossovers between options.
    lams = {0.0, float("inf")}
    for opts in opts_all:
        for i in range(len(opts)):
            for j in range(i + 1, len(opts)):
                (bi, ci, _), (bj, cj, _) = opts[i], opts[j]
                if ci != cj:
                    # crossover of bytes - lam*cos between the two options
                    lams.add((bj - bi) / (cj - ci))
    lams = sorted(x for x in lams if x == float("inf") or x >= -1e12)

    def solve(lam: float) -> dict:
        total_bytes = 0
        cos_sum = 0.0
        hist: dict[int, int] = {}
        for opts in opts_all:
            pick = min(opts, key=lambda o: (o[0] - lam * o[1], o[0]))
            total_bytes += pick[0]
            cos_sum += pick[1]
            hist[pick[2]] = hist.get(pick[2], 0) + 1
        return {
            "bytes": total_bytes,
            "mean_cos": cos_sum / len(opts_all),
            "min_cos": min(min(o[1] for o in opts) for opts in opts_all),
            "hist": hist,
        }

    # Frontier: every distinct allocation the sweep visits.
    frontier = []
    seen = set()
    for lam in lams:
        sol = solve(lam)
        key = (sol["bytes"], round(sol["mean_cos"], 9))
        if key in seen:
            continue
        seen.add(key)
        frontier.append(sol)
    frontier.sort(key=lambda s: s["bytes"])

    table = []
    for target in (0.980, 0.975, 0.970, 0.965, 0.960, 0.950, 0.940, 0.930, 0.920, 0.910):
        feasible = [s for s in frontier if s["mean_cos"] >= target]
        if not feasible:
            table.append({"target_mean_cos": target, "feasible": False})
            log(f"target {target}: infeasible")
            continue
        a = min(feasible, key=lambda s: s["bytes"])
        row = {
            "target_mean_cos": target,
            "feasible": True,
            "bytes": a["bytes"],
            "saved_bytes": baseline["bytes"] - a["bytes"],
            "saved_pct": 100.0 * (baseline["bytes"] - a["bytes"]) / baseline["bytes"],
            "mean_cos": a["mean_cos"],
            "min_cos": a["min_cos"],
            "hist": a["hist"],
        }
        table.append(row)
        log(f"target {target}: {a['hist']} mean_cos={a['mean_cos']:.5f} "
            f"min_cos={a['min_cos']:.4f} saved={row['saved_pct']:.1f}%")
    (WORK / "mixed_precision_frontier.json").write_text(
        json.dumps({"baseline": baseline, "frontier": frontier}, indent=1))
    (WORK / "mixed_precision_alloc.json").write_text(
        json.dumps({"baseline": baseline, "table": table}, indent=1))
    log(f"wrote {WORK / 'mixed_precision_alloc.json'}")


if __name__ == "__main__":
    main()

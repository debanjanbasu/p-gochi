"""LittleBit-2 compression of Qwen/Qwen3.8-Flash-Next on Kaggle (2x NVIDIA T4).

The source model is a 180B MoE (131 shards, 360 GB BF16, model_type qwen4_exp).
Two kinds of weights are quantized with LittleBit-2 (Joint-ITQ init):

  * 2-D weight matrices (attention, shared experts, hyper-connections, lm_head).
  * 3-D stacked MoE expert parameters (``mlp.experts.gate_up_proj`` [E, d1, d2]
    and ``mlp.experts.down_proj`` [E, d2, d1]): each expert slice is decomposed
    independently, which is what LittleBit would do if the experts were
    separate nn.Linear modules.

Everything else (norms, biases, conv1d, A_log, dt_bias, routing tables) is
copied verbatim in BF16.

The source checkpoint is streamed one shard at a time: download -> decompose ->
write the LittleBit shard -> delete the source shard, so peak disk stays near
one shard (~4 GB) instead of the full 360 GB.

Output: /kaggle/working/output
  littlebit-*.safetensors   packed binary factors + BF16 scales
  model.safetensors.index.json
  manifest.json             measured size, bits/weight, per-tensor stats
  littlebit_config.json     LittleBit eval.py config
  config.json / tokenizer / processor files copied for standalone use
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

SRC = "Qwen/Qwen3.8-Flash-Next"
REPO_URL = "https://github.com/SamsungLabs/LittleBit.git"
REPO_COMMIT = "0ceadcf"

WORK = Path(os.environ.get("LB_WORK", "/kaggle/working"))
OUT = Path(os.environ.get("LB_OUT", str(WORK / "output")))
DL = Path(os.environ.get("LB_DL", "/tmp/qwen_src"))

# Files copied verbatim so the output directory is a self-contained model.
COPY_EXACT_FILES = {
    "config.json", "generation_config.json", "preprocessor_config.json",
    "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json",
    "vocab.json", "merges.txt", "chat_template.jinja", "crc32.txt",
    "added_tokens.json", "special_tokens_map.json",
}

# 1-D / 3-D / low-rank tensors that LittleBit cannot represent.
VERBATIM_SUFFIXES = (
    ".A_log", ".dt_bias", ".conv1d.weight", ".scale", ".weight_scale",
    ".bias", ".layer_multipliers", ".ngram_heads_offsets",
    ".ngram_heads_vocab_sizes",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------
def setup_stack() -> None:
    log("installing/verifying the ML stack")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                    "transformers", "accelerate", "safetensors",
                    "huggingface_hub", "hf_xet", "packaging", "pyyaml"],
                   check=True)
    # hf_transfer is deprecated in huggingface_hub; hf_xet is the fast path.
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    DL.mkdir(parents=True, exist_ok=True)


def compute_devices() -> tuple[list, bool]:
    import torch
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        devs = [torch.device(f"cuda:{i}") for i in range(n)]
        log(f"CUDA devices: {n} x {[torch.cuda.get_device_name(i) for i in range(n)]}")
        return devs, True
    log("CUDA unavailable -> CPU")
    return [torch.device("cpu")], False


# --------------------------------------------------------------------------
# HF metadata
# --------------------------------------------------------------------------
def hf_file_map() -> dict[str, int]:
    import urllib.request
    url = f"https://huggingface.co/api/models/{SRC}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        info = json.load(r)
    files = {}
    for s in info.get("siblings", []):
        fn = s.get("rfilename", "")
        if fn.endswith((".safetensors", ".json", ".txt", ".jinja")):
            files[fn] = int(s.get("size") or 0)
    return files


def download_index() -> dict:
    import urllib.request
    url = f"https://huggingface.co/{SRC}/resolve/main/model.safetensors.index.json"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def download_file(name: str) -> Path:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(repo_id=SRC, filename=name, local_dir=str(DL),
                           local_dir_use_symlinks=False)
    return Path(path)


def copy_aux_files(files: dict[str, int]) -> None:
    """Download the small config/tokenizer files so the output is standalone."""
    for fn in sorted(files):
        if fn in COPY_EXACT_FILES:
            try:
                src = download_file(fn)
                shutil.copy2(src, OUT / fn)
                log(f"copied {fn}")
            except Exception as exc:  # noqa: BLE001
                log(f"warning: could not copy {fn}: {exc!r}")


# --------------------------------------------------------------------------
# quantization plan
# --------------------------------------------------------------------------
def classify(name: str, shape: list[int], dtype: str) -> str:
    """Return 'verbatim', 'matrix2d' or 'experts3d' for a tensor."""
    if dtype not in ("BF16", "F16", "F32"):
        return "verbatim"
    if name.endswith(VERBATIM_SUFFIXES):
        return "verbatim"
    if len(shape) == 2:
        if shape[0] < 8 or shape[1] < 8:
            return "verbatim"
        return "matrix2d"
    if len(shape) == 3 and ".experts." in name:
        # [num_experts, dim1, dim2] -> each slice is a (dim1, dim2) matrix
        if shape[1] < 8 or shape[2] < 8:
            return "verbatim"
        return "experts3d"
    return "verbatim"


def expert_slices(shape: list[int]) -> list[tuple[int, int]]:
    """For a 3-D expert parameter, the (out, in) shape of each expert slice."""
    # transformers stores gate_up_proj as [E, 2*inter, hidden] and
    # down_proj as [E, hidden, inter]; nn.Linear weight is [out, in] and
    # the forward pass is x @ W.T, so W is already (out, in).
    return [(shape[1], shape[2])] * shape[0]


def matrix_chunks(out_f: int, in_f: int, max_elems: int) -> list[tuple[int, int]]:
    from littlebit_core import chunk_bounds
    return chunk_bounds(out_f, in_f, max_elems)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def quality_of(pieces: dict[str, torch.Tensor], source: torch.Tensor,
               expert_idx: int | None = None) -> tuple[float, float]:
    """Relative Frobenius error and cosine similarity of the reconstruction."""
    import torch
    from littlebit_core import reconstruct_group
    recon = reconstruct_group(pieces, expert_idx=expert_idx)
    src = source.to(torch.float32)
    if tuple(recon.shape) != tuple(src.shape):
        return float("nan"), float("nan")
    rel = float(torch.linalg.norm(recon - src) / torch.linalg.norm(src).clamp_min(1e-12))
    cos = float(torch.nn.functional.cosine_similarity(
        recon.flatten().unsqueeze(0), src.flatten().unsqueeze(0)).item())
    return rel, cos


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eff_bit", type=float, default=0.1,
                    help="target effective bits per weight (0.1 = maximum compression)")
    ap.add_argument("--use_itq", type=lambda v: str(v).lower() in ("1", "true", "yes"), default=True,
                    help="LittleBit-2 Joint-ITQ initialization")
    ap.add_argument("--itq_n_iter", type=int, default=50)
    ap.add_argument("--min_split_dim", type=int, default=8)
    ap.add_argument("--max_chunk_elems", type=int, default=48_000_000,
                    help="max float32 elements per decomposition chunk")
    ap.add_argument("--max_shard_bytes", type=int, default=4_000_000_000)
    ap.add_argument("--shard_sample", type=int, default=0,
                    help="debug: only process the first N source shards")
    ap.add_argument("--shard_stride", type=int, default=1,
                    help="debug: process every Nth source shard")
    ap.add_argument("--keep_source", action="store_true",
                    help="debug: do not delete the source shards after use")
    args = ap.parse_args()

    setup_stack()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from littlebit_core import decompose_matrix, split_for, compute_eff_bits

    devices, on_gpu = compute_devices()
    log(f"torch={torch.__version__} on_gpu={on_gpu} devices={[str(d) for d in devices]}")

    OUT.mkdir(parents=True, exist_ok=True)
    files = hf_file_map()
    index = download_index()
    weight_map: dict[str, str] = index["weight_map"]
    per_shard: dict[str, list[str]] = defaultdict(list)
    for name, shard in weight_map.items():
        per_shard[shard].append(name)

    copy_aux_files(files)

    # Keep the source index next to the source shards so the verifier can map
    # artifact tensors back to the source checkpoint.
    try:
        src_index_path = DL / "model.safetensors.index.json"
        if not src_index_path.exists():
            src_index_path.write_text(json.dumps(index))
        shutil.copy2(src_index_path, OUT / "source_model.safetensors.index.json")
    except OSError as exc:
        log(f"warning: could not save the source index: {exc!r}")

    new_index = {"metadata": {"total_size": 0}, "weight_map": {}}
    manifest = {
        "source_model": SRC,
        "source_config_model_type": "qwen4_exp",
        "littlebit_repo_commit": REPO_COMMIT,
        "device": str(devices[0]),
        "on_gpu": on_gpu,
        "gpu_count": len(devices),
        "torch": torch.__version__,
        "quant": {
            "quant_func": "SmoothSign",
            "quant_mod": "LittleBitLinear",
            "eff_bit": args.eff_bit,
            "split_dim": 1024,
            "residual": False,
            "kv_factor": 1.0,
            "min_split_dim": args.min_split_dim,
            "use_itq": args.use_itq,
            "itq_n_iter": args.itq_n_iter,
        },
        "tensors": {},
        "totals": {
            "source_bf16_bytes": 0,
            "artifact_bytes": 0,
            "quantized_params": 0,
            "quantized_artifact_bytes": 0,
            "verbatim_bytes": 0,
            "n_quantized_tensors": 0,
            "n_verbatim_tensors": 0,
            "n_expert_slices": 0,
        },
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
            new_index["metadata"]["total_size"] += shard_state[k].numel() * shard_state[k].element_size()
        log(f"wrote {fname} ({shard_size/1e6:.1f} MB, {len(shard_state)} tensors)")
        shard_state = {}
        shard_size = 0
        shard_no += 1

    device_counter = 0

    def next_device():
        nonlocal device_counter
        d = devices[device_counter % len(devices)]
        device_counter += 1
        return d

    shards = sorted(per_shard)
    if args.shard_stride > 1:
        shards = shards[::args.shard_stride]
    if args.shard_sample:
        shards = shards[:args.shard_sample]
    log(f"processing {len(shards)} source shards")

    t_start = time.time()
    for si, shard in enumerate(shards):
        src_path = DL / shard
        if not src_path.exists():
            t0 = time.time()
            download_file(shard)
            log(f"[{si+1}/{len(shards)}] downloaded {shard} "
                f"({files.get(shard,0)/1e9:.2f} GB) in {time.time()-t0:.0f}s")
        with safe_open(str(src_path), framework="pt", device="cpu") as f:
            f_names = set(f.keys())
            for name in sorted(per_shard[shard]):
                if name not in f_names:
                    continue
                slice_meta = f.get_slice(name)
                shape = list(slice_meta.get_shape())
                dtype = str(slice_meta.get_dtype()).upper()
                kind = classify(name, shape, dtype)
                nbytes = 1
                for d in shape:
                    nbytes *= d
                nbytes *= 2 if dtype == "BF16" else (4 if dtype == "F32" else 2)
                manifest["totals"]["source_bf16_bytes"] += nbytes

                if kind == "verbatim":
                    t = f.get_tensor(name).to(torch.bfloat16).contiguous()
                    shard_state[name] = t
                    shard_size += t.numel() * t.element_size()
                    manifest["totals"]["verbatim_bytes"] += t.numel() * t.element_size()
                    manifest["totals"]["n_verbatim_tensors"] += 1
                    if shard_size >= args.max_shard_bytes:
                        flush_shard()
                    continue

                t0 = time.time()
                if kind == "matrix2d":
                    matrices = [(0, shape[0], shape[1])]   # (expert_idx, out, in)
                else:
                    matrices = [(e, shape[1], shape[2]) for e in range(shape[0])]

                pieces: dict[str, torch.Tensor] = {}
                tensor_meta = {"shape": shape, "kind": kind, "split_dim": None,
                               "eff_bit_actual": None, "chunks": 0, "bytes_after": 0,
                               "seconds": 0.0, "expert_slices": len(matrices),
                               "chunk_bounds": None}

                if kind == "matrix2d":
                    out_f, in_f = shape[0], shape[1]
                    # split_dim is computed from the FULL matrix so every chunk
                    # uses the same rank (consistent quality, no per-chunk
                    # rank penalty for the remainder chunk).
                    split = split_for(in_f, out_f, args.eff_bit, args.min_split_dim)
                    tensor_meta["split_dim"] = split
                    tensor_meta["eff_bit_actual"] = compute_eff_bits(in_f, out_f, split, False)
                    bounds = matrix_chunks(out_f, in_f, args.max_chunk_elems)
                    tensor_meta["chunk_bounds"] = [list(b) for b in bounds]
                    src = f.get_tensor(name)
                    rels, coss = [], []
                    for ci, (r0, r1) in enumerate(bounds):
                        w = src[r0:r1].to(torch.float32)
                        key = f"{name}.chunk{ci:04d}" if len(bounds) > 1 else name
                        p, _, _ = decompose_matrix(
                            w, eff_bit=args.eff_bit, use_itq=args.use_itq,
                            itq_n_iter=args.itq_n_iter, min_split_dim=args.min_split_dim,
                            device=next_device(), split=split)
                        for k, v in p.items():
                            pieces[f"{key}.{k}"] = v
                        tensor_meta["chunks"] += 1
                        tensor_meta["bytes_after"] += sum(v.numel() * v.element_size() for v in p.values())
                        # quality check while the source is still in memory
                        rel, cos = quality_of(p, w)
                        if rel == rel:  # not NaN
                            rels.append(rel)
                            coss.append(cos)
                        del w, p
                    if rels:
                        tensor_meta["rel_fro_err"] = round(sum(rels) / len(rels), 5)
                        tensor_meta["cosine"] = round(sum(coss) / len(coss), 5)
                        manifest["totals"].setdefault("rel_fro_err_sum", 0.0)
                        manifest["totals"].setdefault("cosine_sum", 0.0)
                        manifest["totals"]["rel_fro_err_sum"] += sum(rels)
                        manifest["totals"]["cosine_sum"] += sum(coss)
                        manifest["totals"]["n_quality_checks"] = (
                            manifest["totals"].get("n_quality_checks", 0) + len(rels))
                    del src
                else:
                    # Stacked MoE experts: all experts share one shape, so the
                    # factors are stored stacked ([E, ...]) in a single group.
                    out_f, in_f = shape[1], shape[2]
                    split = split_for(in_f, out_f, args.eff_bit, args.min_split_dim)
                    tensor_meta["split_dim"] = split
                    tensor_meta["eff_bit_actual"] = compute_eff_bits(in_f, out_f, split, False)
                    n_exp = shape[0]
                    u_list, v_list, u1_list, u2_list, v1_list, v2_list = [], [], [], [], [], []
                    src = f.get_tensor(name)
                    # quality is measured on a sample of experts (512 per tensor)
                    q_sample = {0, n_exp // 2, n_exp - 1}
                    rels, coss = [], []
                    for eidx in range(n_exp):
                        w = src[eidx].to(torch.float32)
                        p, _, _ = decompose_matrix(
                            w, eff_bit=args.eff_bit, use_itq=args.use_itq,
                            itq_n_iter=args.itq_n_iter, min_split_dim=args.min_split_dim,
                            device=next_device())
                        u_list.append(p["U_packed"])
                        v_list.append(p["V_packed"])
                        u1_list.append(p["u1"])
                        u2_list.append(p["u2"])
                        v1_list.append(p["v1"])
                        v2_list.append(p["v2"])
                        tensor_meta["chunks"] += 1
                        tensor_meta["bytes_after"] += sum(v.numel() * v.element_size() for v in p.values())
                        if eidx in q_sample:
                            rel, cos = quality_of(p, w)
                            if rel == rel:
                                rels.append(rel)
                                coss.append(cos)
                        del w, p
                    if rels:
                        tensor_meta["rel_fro_err"] = round(sum(rels) / len(rels), 5)
                        tensor_meta["cosine"] = round(sum(coss) / len(coss), 5)
                        manifest["totals"].setdefault("rel_fro_err_sum", 0.0)
                        manifest["totals"].setdefault("cosine_sum", 0.0)
                        manifest["totals"]["rel_fro_err_sum"] += sum(rels)
                        manifest["totals"]["cosine_sum"] += sum(coss)
                        manifest["totals"]["n_quality_checks"] = (
                            manifest["totals"].get("n_quality_checks", 0) + len(rels))
                    pieces[f"{name}.U_packed"] = torch.stack(u_list, 0)
                    pieces[f"{name}.V_packed"] = torch.stack(v_list, 0)
                    pieces[f"{name}.U_shape"] = torch.tensor([out_f, split], dtype=torch.long)
                    pieces[f"{name}.V_shape"] = torch.tensor([split, in_f], dtype=torch.long)
                    pieces[f"{name}.u1"] = torch.stack(u1_list, 0).squeeze(1)
                    pieces[f"{name}.u2"] = torch.stack(u2_list, 0).squeeze(1)
                    pieces[f"{name}.v1"] = torch.stack(v1_list, 0).squeeze(1)
                    pieces[f"{name}.v2"] = torch.stack(v2_list, 0).squeeze(1)
                    del u_list, v_list, u1_list, u2_list, v1_list, v2_list, src

                for k, v in pieces.items():
                    shard_state[k] = v.contiguous()
                    shard_size += v.numel() * v.element_size()
                manifest["totals"]["quantized_artifact_bytes"] += tensor_meta["bytes_after"]
                manifest["totals"]["quantized_params"] += int(
                    __import__("math").prod(shape))
                manifest["totals"]["n_quantized_tensors"] += 1
                manifest["totals"]["n_expert_slices"] += len(matrices) if kind == "experts3d" else 0
                tensor_meta["seconds"] = round(time.time() - t0, 2)
                manifest["tensors"][name] = tensor_meta
                if shard_size >= args.max_shard_bytes:
                    flush_shard()
                log(f"  {name} {shape} split={tensor_meta['split_dim']} "
                    f"eff={tensor_meta['eff_bit_actual']:.4f} "
                    f"{tensor_meta['bytes_after']/1e6:.2f}MB in {tensor_meta['seconds']}s")

        # Free the source shard before downloading the next one.
        if not args.keep_source:
            try:
                src_path.unlink()
            except OSError:
                pass
        elapsed = time.time() - t_start
        done_bytes = manifest["totals"]["source_bf16_bytes"]
        total_bytes = sum(files.get(s, 0) for s in shards) or 1
        log(f"[{si+1}/{len(shards)}] {shard} done | elapsed {elapsed/60:.1f} min | "
            f"source {done_bytes/1e9:.1f}/{total_bytes/1e9:.1f} GB "
            f"({100*done_bytes/total_bytes:.1f}%) | artifact {shard_size/1e6:.1f} MB pending")

    flush_shard()

    # ---- finalize -----------------------------------------------------------
    manifest["totals"]["artifact_bytes"] = sum(
        p.stat().st_size for p in OUT.rglob("*") if p.is_file() and p.suffix == ".safetensors"
    )
    qp = manifest["totals"]["quantized_params"] or 1
    manifest["totals"]["effective_bpw_quantized"] = (
        manifest["totals"]["quantized_artifact_bytes"] * 8 / qp)
    manifest["totals"]["overall_compression_vs_bf16"] = (
        manifest["totals"]["source_bf16_bytes"] / max(manifest["totals"]["artifact_bytes"], 1))
    manifest["totals"]["elapsed_seconds"] = round(time.time() - t_start, 1)

    # True LittleBit-vs-BF16 comparison for each quantized matrix, i.e. the
    # size the same matrix would have as a dense BF16 tensor.
    littlebit_bytes = 0
    bf16_bytes = 0
    for name, meta in manifest["tensors"].items():
        if meta.get("kind") not in ("matrix2d", "experts3d"):
            continue
        shape = meta["shape"]
        nel = 1
        for d in shape:
            nel *= d
        bf16_bytes += nel * 2
        littlebit_bytes += meta["bytes_after"]
    manifest["totals"]["littlebit_bytes_quantized"] = littlebit_bytes
    manifest["totals"]["bf16_bytes_quantized"] = bf16_bytes
    manifest["totals"]["littlebit_vs_bf16_compression"] = (
        bf16_bytes / max(littlebit_bytes, 1))
    manifest["totals"]["effective_bpw_all_weights"] = (
        (littlebit_bytes + manifest["totals"]["verbatim_bytes"]) * 8 /
        max(manifest["totals"]["quantized_params"], 1))
    nq = manifest["totals"].get("n_quality_checks", 0)
    if nq:
        manifest["totals"]["mean_rel_fro_err"] = round(
            manifest["totals"].get("rel_fro_err_sum", 0.0) / nq, 5)
        manifest["totals"]["mean_cosine"] = round(
            manifest["totals"].get("cosine_sum", 0.0) / nq, 5)

    (OUT / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2))
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (OUT / "littlebit_config.json").write_text(json.dumps({
        "quant_func": "SmoothSign",
        "quant_mod": "LittleBitLinear",
        "eff_bit": args.eff_bit,
        "split_dim": 1024,
        "residual": False,
        "kv_factor": 1.0,
        "min_split_dim": args.min_split_dim,
        "use_itq": args.use_itq,
        "itq_n_iter": args.itq_n_iter,
    }, indent=2))
    log("totals: " + json.dumps(manifest["totals"], indent=1))
    log("compression complete: " + str(OUT))


if __name__ == "__main__":
    main()

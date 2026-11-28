"""LittleBit-2 compression of thinkingmachines/Inkling-2-Mini on Kaggle (2x T4).

Source: 20.16 GB BF16 checkpoint (one 19.5 GB safetensors shard + mtp.safetensors),
a 24-layer looped MoE (hidden 2304, 128 routed experts, 8 per token) plus a
vision tower and an MTP head.

Two kinds of weights are quantized with LittleBit-2 (Joint-ITQ init):

  * 2-D float weight matrices (attention, shared projections, embeddings,
    unembed, the MTP head).
  * The routed-expert weights, which are stored QUANTIZED in the checkpoint and
    are therefore DECODED first:
      - layers 0-19: NVFP4 (2x FP4 E2M1 per byte, per-16 block E4M3 scale,
        per-expert amax and an outer scale denominator of 2688.0)
      - layers 20-23: MXFP8 (F8_E4M3 values, per-32 ue8m0 exponents)
    Each expert slice is then decomposed independently and the factors are
    stored stacked ([E, ...]) in a single group.

The side tensors (*_weight_scale, *_weight_amax, *_outer_scale_denominator)
are dequantization partners, not weights: they are copied verbatim and are
never decomposed.

The source checkpoint is streamed one shard at a time: download -> decode ->
decompose -> write the LittleBit shard -> delete the source shard, so the peak
disk stays near one shard.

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
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

SRC = "thinkingmachines/Inkling-2-Mini"
REPO_URL = "https://github.com/SamsungLabs/LittleBit.git"
REPO_COMMIT = "0ceadcf"

WORK = Path(os.environ.get("LB_WORK", "/kaggle/working"))
OUT = Path(os.environ.get("LB_OUT", str(WORK / "output")))
DL = Path(os.environ.get("LB_DL", "/tmp/inkling_src"))

# Files copied verbatim so the output directory is a self-contained model.
COPY_EXACT_FILES = {
    "config.json", "generation_config.json", "hf_quant_config.json",
    "model.safetensors.index.json", "preprocessor_config.json",
    "processor_config.json", "tokenizer.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "chat_template.jinja",
    "special_tokens_map.json", "tiktoken/tokenizer.model",
    "mtp.safetensors",
}

# Tensors that LittleBit cannot represent: 1-D/3-D floats that are not the
# routed-expert weights, plus every dequantization side tensor.
VERBATIM_SUFFIXES = (
    ".A_log", ".dt_bias", ".conv1d.weight", ".scale", ".weight_scale",
    ".bias", ".l2_clip.scale", ".layer_multipliers",
    ".ngram_heads_offsets", ".ngram_heads_vocab_sizes",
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
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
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
        if fn.endswith((".safetensors", ".json", ".txt", ".jinja", ".model")):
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
    for fn in sorted(files):
        if fn in COPY_EXACT_FILES:
            try:
                src = download_file(fn)
                dst = OUT / fn
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                log(f"copied {fn}")
            except Exception as exc:  # noqa: BLE001
                log(f"warning: could not copy {fn}: {exc!r}")


# --------------------------------------------------------------------------
# quantization plan
# --------------------------------------------------------------------------
def classify(name: str, shape: list[int], dtype: str) -> str:
    """Return one of: verbatim, matrix2d, nvfp4_experts, mxfp8_experts."""
    from inkling_dequant import expert_tensor_kind

    kind = expert_tensor_kind(name, dtype)
    if kind == "nvfp4_weight":
        return "nvfp4_experts"
    if kind == "mxfp8_weight":
        return "mxfp8_experts"
    if kind == "side":
        return "verbatim"
    if dtype not in ("BF16", "F16", "F32"):
        return "verbatim"
    if name.endswith(VERBATIM_SUFFIXES):
        return "verbatim"
    if len(shape) == 2:
        if shape[0] * shape[1] < 2048:
            return "verbatim"
        if min(shape) < 32:
            return "verbatim"
        return "matrix2d"
    return "verbatim"


def expert_source_shapes(shape: list[int]) -> tuple[int, int]:
    """The (out, in) shape of one expert matrix.

    For w13 the packed NVFP4 tensor is [E, 2*inter, hidden/2] and the true
    weight is [E, 2*inter, hidden]; for w2 it is [E, hidden, inter/2] ->
    [E, hidden, inter].  MXFP8 stores the true shapes directly.
    """
    return shape[1], shape[2]


def matrix_chunks(out_f: int, in_f: int, max_elems: int):
    from littlebit_core import chunk_bounds
    return chunk_bounds(out_f, in_f, max_elems)


# --------------------------------------------------------------------------
# quality measurement
# --------------------------------------------------------------------------
def quality_of(pieces: dict, source, expert_idx: int | None = None):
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


def fingerprint(tensor, recon) -> dict:
    """Source-free quality evidence for one reconstruction.

    The source shards are deleted after use (Kaggle's disk limit), so the
    verifier cannot re-read them.  These fingerprints let it confirm that
    the factors stored in the artifact reconstruct to exactly the same
    matrix that was measured during compression, without the source.

      src_sum   : sum of the source matrix
      src_sqsum : sum of squares of the source matrix
      src_absmax: max |source|
      recon_sum / recon_sqsum / recon_absmax: the same for the reconstruction
      cosine    : cosine similarity between source and reconstruction
      rel_fro   : relative Frobenius error
    """
    import torch
    src = tensor.to(torch.float32)
    rec = recon.to(torch.float32)
    if tuple(src.shape) != tuple(rec.shape):
        return {"error": f"shape {tuple(rec.shape)} != {tuple(src.shape)}"}
    cos = float(torch.nn.functional.cosine_similarity(
        rec.flatten().unsqueeze(0), src.flatten().unsqueeze(0)).item())
    rel = float(torch.linalg.norm(rec - src) / torch.linalg.norm(src).clamp_min(1e-12))
    return {
        "src_sum": round(float(src.double().sum().item()), 6),
        "src_sqsum": round(float((src.double() ** 2).sum().item()), 6),
        "src_absmax": round(float(src.abs().max().item()), 8),
        "recon_sum": round(float(rec.double().sum().item()), 6),
        "recon_sqsum": round(float((rec.double() ** 2).sum().item()), 6),
        "recon_absmax": round(float(rec.abs().max().item()), 8),
        "cosine": round(cos, 6),
        "rel_fro": round(rel, 6),
    }


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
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
    ap.add_argument("--keep_source", action="store_true",
                    help="debug: do not delete the source shards after use")
    args = ap.parse_args()

    setup_stack()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from littlebit_core import compute_eff_bits, decompose_matrix, split_for
    from inkling_dequant import (
        decode_mxfp8_experts, decode_nvfp4_experts, expert_tensor_kind,
    )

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

    new_index = {"metadata": {"total_size": 0}, "weight_map": {}}
    manifest = {
        "source_model": SRC,
        "source_config_model_type": "inkling2_loop",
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
            "source_bytes": 0,
            "artifact_bytes": 0,
            "quantized_source_bytes": 0,
            "quantized_artifact_bytes": 0,
            "verbatim_bytes": 0,
            "n_quantized_tensors": 0,
            "n_verbatim_tensors": 0,
            "n_expert_slices": 0,
            "n_expert_tensors": 0,
            "rel_fro_err_sum": 0.0,
            "cosine_sum": 0.0,
            "n_quality_checks": 0,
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
        for k, v in shard_state.items():
            new_index["weight_map"][k] = fname
            new_index["metadata"]["total_size"] += v.numel() * v.element_size()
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
    if args.shard_sample:
        shards = shards[:args.shard_sample]
    log(f"processing {len(shards)} source shards: {shards}")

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
                nel = math.prod(shape)
                nbytes = {"U8": 1, "F8_E4M3": 1, "BF16": 2, "F16": 2, "F32": 4,
                          "I64": 8, "I32": 4, "U16": 2, "BOOL": 1}.get(dtype, 2)
                manifest["totals"]["source_bytes"] += nel * nbytes

                # ---------------- verbatim ----------------
                if kind == "verbatim":
                    t = f.get_tensor(name)
                    if t.dtype in (torch.float32, torch.bfloat16, torch.float16):
                        t = t.to(torch.bfloat16) if t.dtype == torch.float16 else t.contiguous()
                    shard_state[name] = t.contiguous()
                    shard_size += t.numel() * t.element_size()
                    manifest["totals"]["verbatim_bytes"] += t.numel() * t.element_size()
                    manifest["totals"]["n_verbatim_tensors"] += 1
                    if shard_size >= args.max_shard_bytes:
                        flush_shard()
                    continue

                manifest["totals"]["quantized_source_bytes"] += nel * nbytes
                t0 = time.time()
                pieces: dict[str, torch.Tensor] = {}
                tensor_meta = {"shape": shape, "kind": kind, "split_dim": None,
                               "eff_bit_actual": None, "chunks": 0, "bytes_after": 0,
                               "seconds": 0.0, "expert_slices": 0,
                               "chunk_bounds": None, "decoded": None}

                # ---------------- 2-D float matrix ----------------
                if kind == "matrix2d":
                    out_f, in_f = shape[0], shape[1]
                    split = split_for(in_f, out_f, args.eff_bit, args.min_split_dim)
                    tensor_meta["split_dim"] = split
                    tensor_meta["eff_bit_actual"] = compute_eff_bits(in_f, out_f, split, False)
                    bounds = matrix_chunks(out_f, in_f, args.max_chunk_elems)
                    tensor_meta["chunk_bounds"] = [list(b) for b in bounds]
                    src = f.get_tensor(name)
                    rels, coss = [], []
                    chunk_fps = []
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
                        rel, cos = quality_of(p, w)
                        if rel == rel:
                            rels.append(rel)
                            coss.append(cos)
                        from littlebit_core import reconstruct
                        chunk_fps.append({
                            "key": key, "rows": [r0, r1],
                            **fingerprint(w, reconstruct(p)),
                        })
                        del w, p
                    if chunk_fps:
                        tensor_meta["fingerprints"] = chunk_fps
                    if rels:
                        tensor_meta["rel_fro_err"] = round(sum(rels) / len(rels), 5)
                        tensor_meta["cosine"] = round(sum(coss) / len(coss), 5)
                        manifest["totals"]["rel_fro_err_sum"] += sum(rels)
                        manifest["totals"]["cosine_sum"] += sum(coss)
                        manifest["totals"]["n_quality_checks"] += len(rels)
                    del src

                # ---------------- routed experts ----------------
                else:
                    n_exp = shape[0]
                    base = name[: -len("w13_weight")] if name.endswith("w13_weight") \
                        else name[: -len("w2_weight")]
                    which = "w13" if name.endswith("w13_weight") else "w2"
                    sname = f"{base}{which}_weight_scale"
                    aname = f"{base}{which}_weight_amax"
                    dname = f"{base}{which}_weight_outer_scale_denominator"

                    if kind == "nvfp4_experts":
                        codes = f.get_tensor(name)                 # U8 [E, R, C/2]
                        scales = f.get_tensor(sname)               # F8_E4M3 [E, R, C/16]
                        amax = f.get_tensor(aname)                 # F32 [E]
                        denom = float(f.get_tensor(dname).reshape(-1)[0])
                        decoded = decode_nvfp4_experts(codes, scales, amax, denom)
                        tensor_meta["decoded"] = {
                            "format": "nvfp4", "denominator": denom,
                            "amax_shape": list(amax.shape),
                        }
                        del codes, scales
                    else:
                        weights = f.get_tensor(name)                # F8_E4M3 [E, R, C]
                        scales = f.get_tensor(sname)               # U8 ue8m0 [E, R, C/32]
                        decoded = decode_mxfp8_experts(weights, scales)
                        tensor_meta["decoded"] = {"format": "mxfp8"}
                        del weights, scales

                    # decoded is [E, out, in] in float32
                    out_f, in_f = decoded.shape[1], decoded.shape[2]
                    split = split_for(in_f, out_f, args.eff_bit, args.min_split_dim)
                    tensor_meta["split_dim"] = split
                    tensor_meta["eff_bit_actual"] = compute_eff_bits(in_f, out_f, split, False)
                    tensor_meta["expert_slices"] = n_exp
                    u_list, v_list, u1_list, u2_list, v1_list, v2_list = [], [], [], [], [], []
                    q_sample = {0, n_exp // 2, n_exp - 1}
                    rels, coss = [], []
                    expert_fps = []
                    from littlebit_core import reconstruct
                    for eidx in range(n_exp):
                        w = decoded[eidx].contiguous()
                        p, _, _ = decompose_matrix(
                            w, eff_bit=args.eff_bit, use_itq=args.use_itq,
                            itq_n_iter=args.itq_n_iter, min_split_dim=args.min_split_dim,
                            device=next_device())
                        u_list.append(p["U_packed"]); v_list.append(p["V_packed"])
                        u1_list.append(p["u1"]); u2_list.append(p["u2"])
                        v1_list.append(p["v1"]); v2_list.append(p["v2"])
                        tensor_meta["chunks"] += 1
                        tensor_meta["bytes_after"] += sum(v.numel() * v.element_size() for v in p.values())
                        if eidx in q_sample:
                            rel, cos = quality_of(p, w)
                            if rel == rel:
                                rels.append(rel)
                                coss.append(cos)
                            expert_fps.append({
                                "expert": eidx, **fingerprint(w, reconstruct(p)),
                            })
                        del w, p
                    if expert_fps:
                        tensor_meta["fingerprints"] = expert_fps
                    pieces[f"{name}.U_packed"] = torch.stack(u_list, 0)
                    pieces[f"{name}.V_packed"] = torch.stack(v_list, 0)
                    pieces[f"{name}.U_shape"] = torch.tensor([out_f, split], dtype=torch.long)
                    pieces[f"{name}.V_shape"] = torch.tensor([split, in_f], dtype=torch.long)
                    pieces[f"{name}.u1"] = torch.stack(u1_list, 0).squeeze(1)
                    pieces[f"{name}.u2"] = torch.stack(u2_list, 0).squeeze(1)
                    pieces[f"{name}.v1"] = torch.stack(v1_list, 0).squeeze(1)
                    pieces[f"{name}.v2"] = torch.stack(v2_list, 0).squeeze(1)
                    if rels:
                        tensor_meta["rel_fro_err"] = round(sum(rels) / len(rels), 5)
                        tensor_meta["cosine"] = round(sum(coss) / len(coss), 5)
                        manifest["totals"]["rel_fro_err_sum"] += sum(rels)
                        manifest["totals"]["cosine_sum"] += sum(coss)
                        manifest["totals"]["n_quality_checks"] += len(rels)
                    del u_list, v_list, u1_list, u2_list, v1_list, v2_list, decoded
                    manifest["totals"]["n_expert_slices"] += n_exp
                    manifest["totals"]["n_expert_tensors"] += 1

                for k, v in pieces.items():
                    shard_state[k] = v.contiguous()
                    shard_size += v.numel() * v.element_size()
                manifest["totals"]["quantized_artifact_bytes"] += tensor_meta["bytes_after"]
                manifest["totals"]["n_quantized_tensors"] += 1
                tensor_meta["seconds"] = round(time.time() - t0, 2)
                manifest["tensors"][name] = tensor_meta
                if shard_size >= args.max_shard_bytes:
                    flush_shard()
                log(f"  {name} {shape} split={tensor_meta['split_dim']} "
                    f"eff={tensor_meta['eff_bit_actual']:.4f} "
                    f"{tensor_meta['bytes_after']/1e6:.2f}MB in {tensor_meta['seconds']}s "
                    f"cos={tensor_meta.get('cosine')}")

        if not args.keep_source:
            try:
                src_path.unlink()
            except OSError:
                pass
        elapsed = time.time() - t_start
        done = manifest["totals"]["source_bytes"]
        total = sum(files.get(s, 0) for s in shards) or 1
        log(f"[{si+1}/{len(shards)}] {shard} done | elapsed {elapsed/60:.1f} min | "
            f"source {done/1e9:.1f}/{total/1e9:.1f} GB ({100*done/total:.1f}%)")

    flush_shard()

    # ---- finalize -----------------------------------------------------------
    manifest["totals"]["artifact_bytes"] = sum(
        p.stat().st_size for p in OUT.rglob("*") if p.is_file() and p.suffix == ".safetensors"
    )
    qb = manifest["totals"]["quantized_artifact_bytes"]
    qsb = manifest["totals"]["quantized_source_bytes"]
    manifest["totals"]["effective_bpw_quantized"] = qb * 8 / max(qsb, 1) * 16
    manifest["totals"]["overall_compression_vs_bf16_equiv"] = qsb / max(qb, 1)
    manifest["totals"]["elapsed_seconds"] = round(time.time() - t_start, 1)
    nq = manifest["totals"]["n_quality_checks"]
    if nq:
        manifest["totals"]["mean_rel_fro_err"] = round(
            manifest["totals"]["rel_fro_err_sum"] / nq, 5)
        manifest["totals"]["mean_cosine"] = round(
            manifest["totals"]["cosine_sum"] / nq, 5)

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

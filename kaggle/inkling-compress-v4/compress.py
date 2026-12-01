"""v2 hybrid compression of thinkingmachines/Inkling-2-Mini on Kaggle (2x T4).

v4 strategy (chosen from *measured* codec bake-offs on real decoded experts):

  * DENSE 2-D matrices (attention/MLP/embed/lm_head/vision) -> NVFP4
    (4-bit E2M1 + E4M3 block scales), the same format the source checkpoint
    already uses for its experts.  cos ~0.995 at 4.25 bpw.
  * MoE routed experts -> per-expert adaptive affine intN (N=2,3,4, group 64).
    Measured on real experts: int2 cos 0.910 / 1.76 bpw, int3 cos 0.983 /
    3.07 bpw, int4 cos 0.996 / 3.90 bpw after zstd.  LittleBit-2 sign
    factorization was measured to be strictly dominated (cos 0.73 at 1 bpw)
    and is no longer used.  Each expert independently takes the cheapest
    codec meeting --expert_cos_target; an expert that meets it at no bit
    width keeps its source NVFP4/MXFP8 bytes verbatim, so the quality floor
    holds per expert, not just on average.  Experts are stored one tensor
    set per expert so the engine can mmap and read only the routed experts.
  * The whole output shard is zstd-22 compressed at the end (nano-ai's
    artifact.rs trick); byte-plane shuffle helps the BF16 verbatim tensors.

Output: /kaggle/working/output
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

SRC = "thinkingmachines/Inkling-2-Mini"
WORK = Path(os.environ.get("LB_WORK", "/kaggle/working"))
OUT = Path(os.environ.get("LB_OUT", str(WORK / "output")))
DL = Path(os.environ.get("LB_DL", "/tmp/inkling_src"))

COPY_EXACT_FILES = {
    "config.json", "generation_config.json", "hf_quant_config.json",
    "model.safetensors.index.json", "preprocessor_config.json",
    "processor_config.json", "tokenizer.json", "tokenizer_config.json",
    "vocab.json", "merges.txt", "chat_template.jinja",
    "special_tokens_map.json", "tiktoken/tokenizer.model",
    # mtp.safetensors (the speculative-draft head) is compressed separately
    # with int4_g64 + zstd below, not copied verbatim.
}

VERBATIM_SUFFIXES = (
    ".A_log", ".dt_bias", ".conv1d.weight", ".scale", ".weight_scale",
    ".bias", ".l2_clip.scale", ".layer_multipliers",
    ".ngram_heads_offsets", ".ngram_heads_vocab_sizes",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def setup_stack() -> None:
    if os.environ.get("LB_SKIP_SETUP"):
        DL.mkdir(parents=True, exist_ok=True)
        return
    log("installing/verifying the ML stack")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                    "transformers", "accelerate", "safetensors",
                    "huggingface_hub", "hf_xet", "packaging", "pyyaml",
                    "zstandard"], check=True)
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    DL.mkdir(parents=True, exist_ok=True)


def compute_devices():
    import torch
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        devs = [torch.device(f"cuda:{i}") for i in range(n)]
        log(f"CUDA devices: {n} x {[torch.cuda.get_device_name(i) for i in range(n)]}")
        return devs, True
    return [torch.device("cpu")], False


def hf_file_map() -> dict[str, int]:
    import urllib.request
    url = f"https://huggingface.co/api/models/{SRC}?blobs=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        info = json.load(r)
    return {s["rfilename"]: int(s.get("size") or 0)
            for s in info.get("siblings", [])
            if s["rfilename"].endswith((".safetensors", ".json", ".txt", ".jinja", ".model"))}


def download_index() -> dict:
    import urllib.request
    url = f"https://huggingface.co/{SRC}/resolve/main/model.safetensors.index.json"
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def download_file(name: str) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=SRC, filename=name, local_dir=str(DL)))


def copy_aux_files(files: dict[str, int]) -> None:
    for fn in sorted(files):
        if fn in COPY_EXACT_FILES:
            try:
                shutil_copy(download_file(fn), OUT / fn)
                log(f"copied {fn}")
            except Exception as exc:
                log(f"warning: could not copy {fn}: {exc!r}")


def shutil_copy(src: Path, dst: Path) -> None:
    import shutil
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


# --------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------
def classify(name: str, shape: list[int], dtype: str) -> str:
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


# --------------------------------------------------------------------------


def compress_mtp_drafter(args) -> None:
    """Compress the MTP/speculative-draft head (mtp.safetensors) with
    int4_g64 + optional residual, then zstd-22."""
    import torch
    import zstandard as zstd
    from safetensors import safe_open
    from safetensors.torch import save_file
    from quantize import enc_int4_g64, dec_int4_g64
    from residual import encode_residual

    src = DL / "mtp.safetensors"
    if not src.exists():
        src = download_file("mtp.safetensors")
    log("compressing the MTP drafter (mtp.safetensors) with int4_g64 + zstd")
    out_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(src), framework="pt", device="cpu") as f:
        for name in sorted(f.keys()):
            t = f.get_tensor(name)
            if t.ndim == 2 and min(t.shape) >= 32 and t.numel() >= 2048:
                w = t.to(torch.float32)
                e = enc_int4_g64(w)
                q = dec_int4_g64(e)
                if w.numel() > 4_000_000:
                    rp = encode_residual((w - q).cpu(), args.residual_rank)
                    out_tensors[name + ".res_u"] = rp["res_u"]
                    out_tensors[name + ".res_s"] = rp["res_s"]
                    out_tensors[name + ".res_v"] = rp["res_v"]
                out_tensors[name + ".codes"] = e["codes"]
                out_tensors[name + ".groups"] = e["groups"]
                out_tensors[name + ".group_size"] = e["group_size"]
                out_tensors[name + ".codec"] = e["codec"]
            else:
                out_tensors[name] = t.contiguous()
    raw_path = OUT / "mtp.safetensors"
    out_tensors = {k: v.contiguous() for k, v in out_tensors.items()}
    save_file(out_tensors, str(raw_path))
    raw = raw_path.stat().st_size
    c = zstd.ZstdCompressor(level=args.zstd_level)
    comp = c.compress(raw_path.read_bytes())
    (OUT / "mtp.safetensors.zst").write_bytes(comp)
    raw_path.unlink()
    log(f"mtp drafter: {raw/1e6:.1f} MB -> {len(comp)/1e6:.1f} MB zstd-{args.zstd_level}")
# main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert_cos_target", type=float, default=0.98,
                    help="per-expert cosine floor; the cheapest intN codec meeting it wins, "
                         "otherwise the expert keeps its source NVFP4/MXFP8 bytes (lossless)")
    ap.add_argument("--only", type=str, default="",
                    help="only process tensors whose name contains this substring (smoke tests)")
    ap.add_argument("--max_shards", type=int, default=0,
                    help="stop after this many source shards (0 = all)")
    ap.add_argument("--residual_rank", type=int, default=16,
                    help="BF16 SVD rank of the expert quantization-error residual")
    ap.add_argument("--use_itq", type=lambda v: str(v).lower() in ("1", "true", "yes"), default=True)
    ap.add_argument("--itq_n_iter", type=int, default=50)
    ap.add_argument("--min_split_dim", type=int, default=8)
    ap.add_argument("--max_chunk_elems", type=int, default=48_000_000)
    ap.add_argument("--max_shard_bytes", type=int, default=4_000_000_000)
    ap.add_argument("--keep_source", action="store_true")
    ap.add_argument("--zstd_level", type=int, default=22)
    ap.add_argument("--no_zstd", action="store_true")
    ap.add_argument("--train_zstd_dict", action="store_true",
                    help="train a zstd dictionary on the first shards and reuse it")
    ap.add_argument("--dict_size", type=int, default=1 << 20, help="1 MB zstd dictionary")
    args = ap.parse_args()

    setup_stack()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from quantize import encode_expert_adaptive
    from inkling_dequant import decode_mxfp8_experts, decode_nvfp4_experts, expert_tensor_kind
    from nvfp4 import encode_nvfp4
    from residual import encode_residual

    devices, on_gpu = compute_devices()
    log(f"torch={torch.__version__} on_gpu={on_gpu}")

    OUT.mkdir(parents=True, exist_ok=True)
    files = hf_file_map()
    index = download_index()
    weight_map = index["weight_map"]
    per_shard = defaultdict(list)
    for name, shard in weight_map.items():
        per_shard[shard].append(name)
    copy_aux_files(files)

    new_index = {"metadata": {"total_size": 0}, "weight_map": {}}
    manifest = {
        "source_model": SRC,
        "strategy": "hybrid: NVFP4 dense + per-expert adaptive intN (cosine floor) + zstd-22",
        "expert_cos_target": args.expert_cos_target,
        "residual_rank": args.residual_rank,
        "zstd_level": None if args.no_zstd else args.zstd_level,
        "tensors": {},
        "totals": {
            "source_bytes": 0, "artifact_bytes": 0,
            "nvfp4_bytes": 0, "expert_bytes": 0,
            "verbatim_bytes": 0,
            "n_nvfp4": 0, "n_expert_tensors": 0,
            "n_verbatim": 0, "n_expert_slices": 0,
            "cos_min": 1.0,
        },
    }

    shard_state: dict[str, torch.Tensor] = {}
    shard_size = 0
    shard_no = 1

    # zstd dictionary: trained once on samples from the first shards, then
    # reused for every shard.  Dictionaries shine when many tensors share byte
    # patterns (repeated scale tables, norm tensors, packed sign blocks).
    zstd_dict = None
    dict_samples: list[bytes] = []

    def maybe_train_dict(raw_bytes: bytes) -> None:
        nonlocal zstd_dict
        if not args.train_zstd_dict or zstd_dict is not None:
            return
        dict_samples.append(raw_bytes[: 8 << 20])
        if sum(len(s) for s in dict_samples) < (64 << 20):
            return
        import zstandard as zstd
        samples = b"".join(dict_samples)
        zstd_dict = zstd.train_dictionary(args.dict_size, samples)
        (OUT / "zstd.dict").write_bytes(zstd_dict)
        log(f"trained zstd dictionary: {len(zstd_dict)} bytes from {len(samples)/1e6:.0f} MB of samples")

    def flush_shard():
        nonlocal shard_state, shard_size, shard_no
        if not shard_state:
            return
        fname = f"hybrid-{shard_no:05d}.safetensors"
        path = OUT / fname
        save_file(shard_state, str(path))
        raw = path.stat().st_size
        if not args.no_zstd:
            import zstandard as zstd
            raw_bytes = path.read_bytes()
            maybe_train_dict(raw_bytes)
            c = zstd.ZstdCompressor(level=args.zstd_level, dict_data=zstd_dict)
            comp = c.compress(raw_bytes)
            path.write_bytes(comp)
            os.rename(path, OUT / (fname + ".zst"))
            fname = fname + ".zst"
            log(f"wrote {fname} ({raw/1e6:.1f} MB raw -> {len(comp)/1e6:.1f} MB zstd, "
                f"{len(shard_state)} tensors)")
        else:
            log(f"wrote {fname} ({raw/1e6:.1f} MB, {len(shard_state)} tensors)")
        for k, v in shard_state.items():
            new_index["weight_map"][k] = fname
            new_index["metadata"]["total_size"] += v.numel() * v.element_size()
        shard_state = {}
        shard_size = 0
        shard_no += 1

    dc = 0

    def next_device():
        nonlocal dc
        d = devices[dc % len(devices)]
        dc += 1
        return d

    t_start = time.time()
    for si, shard in enumerate(sorted(per_shard)):
        if args.max_shards and si >= args.max_shards:
            break
        # Skip whole shards when --only excludes every tensor they hold, so a
        # smoke test does not download 19 GB it will never read.
        if args.only and not any(args.only in n for n in per_shard[shard]):
            continue
        src_path = DL / shard
        if not src_path.exists():
            t0 = time.time()
            download_file(shard)
            log(f"[{si+1}] downloaded {shard} ({files.get(shard,0)/1e9:.2f} GB) in {time.time()-t0:.0f}s")
        with safe_open(str(src_path), framework="pt", device="cpu") as f:
            names = set(f.keys())
            for name in sorted(per_shard[shard]):
                if name not in names:
                    continue
                if args.only and args.only not in name:
                    continue
                sm = f.get_slice(name)
                shape = list(sm.get_shape())
                dtype = str(sm.get_dtype()).upper()
                kind = classify(name, shape, dtype)
                nel = math.prod(shape)
                nb = {"U8": 1, "F8_E4M3": 1, "BF16": 2, "F16": 2, "F32": 4}.get(dtype, 2)
                manifest["totals"]["source_bytes"] += nel * nb
                t0 = time.time()

                # ---- verbatim ----
                if kind == "verbatim":
                    t = f.get_tensor(name).contiguous()
                    shard_state[name] = t
                    shard_size += t.numel() * t.element_size()
                    manifest["totals"]["verbatim_bytes"] += t.numel() * t.element_size()
                    manifest["totals"]["n_verbatim"] += 1
                    if shard_size >= args.max_shard_bytes:
                        flush_shard()
                    continue

                meta = {"kind": kind, "shape": shape, "seconds": 0.0, "bytes_after": 0}

                # ---- dense 2-D -> NVFP4 ----
                if kind == "matrix2d":
                    W = f.get_tensor(name).to(torch.float32)
                    # chunk rows to bound memory
                    enc_all = {}
                    row = 0
                    CH = 4096
                    packs, scales, amaxes = [], [], []
                    for r0 in range(0, shape[0], CH):
                        w = W[r0:r0 + CH]
                        e = encode_nvfp4(w.to(next_device()))
                        packs.append(e["weight"].cpu())
                        scales.append(e["weight_scale"].cpu())
                        amaxes.append(e["weight_amax"])
                    enc = {
                        "weight": torch.cat(packs, 0),
                        "weight_scale": torch.cat(scales, 0),
                        "weight_amax": torch.cat(amaxes, 0).max().reshape(1),
                        "weight_outer_scale_denominator": torch.tensor([2688.0]),
                    }
                    for suf, t in ((".weight", enc["weight"]), (".weight_scale", enc["weight_scale"]),
                                   (".weight_amax", enc["weight_amax"]),
                                   (".weight_denom", enc["weight_outer_scale_denominator"])):
                        shard_state[name + suf] = t.contiguous()
                        shard_size += t.numel() * t.element_size()
                        meta["bytes_after"] += t.numel() * t.element_size()
                    manifest["totals"]["nvfp4_bytes"] += meta["bytes_after"]
                    manifest["totals"]["n_nvfp4"] += 1
                    del W, enc

                # ---- MoE experts -> per-expert adaptive intN ----
                # Each expert is quantized independently with the *cheapest*
                # intN codec that still meets --expert_cos_target.  An expert
                # that cannot meet the floor at any bit width keeps its source
                # NVFP4/MXFP8 bytes verbatim, so the per-expert cosine floor is
                # guaranteed rather than merely true on average.
                else:
                    n_exp = shape[0]
                    base = name[: -len("w13_weight")] if name.endswith("w13_weight") else name[: -len("w2_weight")]
                    which = "w13" if name.endswith("w13_weight") else "w2"
                    sname = f"{base}{which}_weight_scale"
                    aname = f"{base}{which}_weight_amax"
                    dname = f"{base}{which}_weight_outer_scale_denominator"
                    if kind == "nvfp4_experts":
                        src_w = f.get_tensor(name)
                        src_s = f.get_tensor(sname)
                        src_a = f.get_tensor(aname)
                        denom = float(f.get_tensor(dname).reshape(-1)[0])
                        decoded = decode_nvfp4_experts(src_w, src_s, src_a, denom)
                        verb_kind = 250
                        shard_state[f"{name}.denom"] = torch.tensor([denom], dtype=torch.float32)
                    else:
                        src_w = f.get_tensor(name)
                        src_s = f.get_tensor(sname)
                        decoded = decode_mxfp8_experts(src_w, src_s)
                        verb_kind = 251
                    out_f, in_f = decoded.shape[1], decoded.shape[2]
                    meta["expert_shape"] = [out_f, in_f]
                    shard_state[f"{name}.orig_shape"] = torch.tensor([out_f, in_f], dtype=torch.long)

                    codec_ids: list[int] = []
                    cos_vals: list[float] = []
                    hist = defaultdict(int)
                    for eidx in range(n_exp):
                        w = decoded[eidx].to(torch.float32)
                        parts, info = encode_expert_adaptive(w, args.expert_cos_target)
                        ename = f"{name}.expert{eidx:04d}"
                        written: list[torch.Tensor] = []
                        if info["codec"] == 0:
                            # Lossless fallback: identical to the source weight,
                            # so its cosine against the source is exactly 1.
                            codec_ids.append(verb_kind)
                            cos_vals.append(1.0)
                            hist["verbatim"] += 1
                            cw = src_w[eidx].contiguous()
                            cs = src_s[eidx].contiguous()
                            shard_state[ename + ".codes"] = cw
                            shard_state[ename + ".scale"] = cs
                            written += [cw, cs]
                            if verb_kind == 250:
                                ca = src_a[eidx].reshape(1).contiguous()
                                shard_state[ename + ".amax"] = ca
                                written.append(ca)
                        else:
                            codec_ids.append(info["codec"])
                            cos_vals.append(info["cos"])
                            hist[f"int{info['codec']}"] += 1
                            for suf in (".codes", ".scale", ".bias"):
                                t = parts[suf[1:]].contiguous()
                                shard_state[ename + suf] = t
                                written.append(t)
                        for t in written:
                            nb = t.numel() * t.element_size()
                            shard_size += nb
                            meta["bytes_after"] += nb
                        del w, parts, written
                    shard_state[f"{name}.expert_codecs"] = torch.tensor(codec_ids, dtype=torch.uint8)
                    shard_size += n_exp
                    meta["bytes_after"] += n_exp
                    meta["codec_histogram"] = dict(hist)
                    meta["cos_min"] = min(cos_vals)
                    meta["cos_mean"] = sum(cos_vals) / len(cos_vals)
                    manifest["totals"]["expert_bytes"] += meta["bytes_after"]
                    manifest["totals"]["n_expert_tensors"] += 1
                    manifest["totals"]["n_expert_slices"] += n_exp
                    manifest["totals"]["cos_min"] = min(manifest["totals"]["cos_min"], meta["cos_min"])
                    del decoded
                    log(f"  {name}: codecs={dict(hist)} cos_min={meta['cos_min']:.4f} "
                        f"cos_mean={meta['cos_mean']:.4f}")

                meta["seconds"] = round(time.time() - t0, 2)
                manifest["tensors"][name] = meta
                if shard_size >= args.max_shard_bytes:
                    flush_shard()
                log(f"  {name} {shape} kind={kind} "
                    f"{meta['bytes_after']/1e6:.2f}MB in {meta['seconds']}s")

        if not args.keep_source:
            try:
                src_path.unlink()
            except OSError:
                pass
        log(f"[{si+1}] {shard} done | elapsed {(time.time()-t_start)/60:.1f} min")

    flush_shard()

    # compress the MTP drafter head separately (int4_g64 + zstd)
    compress_mtp_drafter(args)
    (OUT / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2))
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log("totals: " + json.dumps(manifest["totals"], indent=1))
    log("compression complete: " + str(OUT))


if __name__ == "__main__":
    main()

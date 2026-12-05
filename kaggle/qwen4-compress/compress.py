#!/usr/bin/env python3
"""Qwen4-35B-A3B maximum-compression pipeline (Kaggle 2x T4).

Design (mirrors the proven Inkling v5 pipeline, adapted to Qwen4):

- **Dense 2-D** (attn/linear_attn/hyper-conn/router/shared expert/embed/
  lm_head/vision): NVFP4 with the whole-matrix global amax (the chunked-amax
  lesson from Inkling: every row chunk encodes against the SAME amax).
- **Routed experts** (240 BF16 banks [256, 1024, 2048] / [256, 2048, 512]):
  affine int3 group-128, ONE CODE PER BYTE (zstd reaches the code entropy;
  bit-packing measures 0.97 ratio), stored per expert so the engine mmaps
  only the routed ones.  Qwen4's banks are 2x bigger per expert than
  Inkling's, so experts stream through one expert at a time.
- **PLE n-gram embedding** (128 shards [1250028, 128] BF16 = 40.96 GB):
  row-wise affine int4 group-128, byte layout.  A lookup reads whole rows,
  so row-wise quantization keeps each lookup deterministic; zstd-22 then
  entropy-codes the stream.
- **embed_tokens / lm_head** [248320, 2048]: NVFP4.
- Everything small (norms, conv1d, biases, multipliers): verbatim.
- Output shards zstd-22 with a dictionary trained on expert codes (the
  dominant byte mass), like Inkling v5.
- ``--layers`` splits the run across Kaggle sessions; each run is
  self-contained (shared tensors are de-duplicated at merge time).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

SRC = "Qwen/Qwen4-35B-A3B"
WORK = Path(os.environ.get("LB_WORK", "/kaggle/working"))
OUT = Path(os.environ.get("LB_OUT", str(WORK / "output")))
DL = Path(os.environ.get("LB_DL", "/tmp/qwen4_src"))

COPY_EXACT_FILES = {
    "config.json", "generation_config.json", "preprocessor_config.json",
    "processor_config.json", "video_preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer-compat/tokenizer.json", "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/chat_template.jinja",
}

# Tiny tensors that must not be decomposed: norms, conv weights, biases,
# routing scalars, lookup metadata.
VERBATIM_SUFFIXES = (
    ".norm.weight", ".norm.bias", ".q_norm.weight", ".k_norm.weight",
    ".q_layernorm.weight", ".k_layernorm.weight", ".hc_norm.weight",
    ".conv1d.weight", ".layer_multipliers", ".ngram_heads_offsets",
    ".ngram_heads_vocab_sizes", ".indexer.k_layernorm.weight",
    ".indexer.q_layernorm.weight", ".gate.weight", ".shared_expert_gate.weight",
    ".norm_conv.weight", ".norm_key.weight", ".norm_query.weight",
    ".pre_fc_norm_hidden.weight", ".pre_fc_norm_embedding.weight",
    ".attn.proj.bias", ".attn.qkv.bias", ".linear_fc1.bias", ".linear_fc2.bias",
    ".mlp_hyper_connection.block_inject_weight.weight",
    ".attn_hyper_connection.block_inject_weight.weight",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def setup_stack() -> None:
    if os.environ.get("LB_SKIP_SETUP"):
        DL.mkdir(parents=True, exist_ok=True)
        return
    log("installing/verifying the ML stack")
    # NEVER re-install torch here: the Kaggle image ships a CUDA torch, and
    # `pip install torch --index-url .../whl/cpu` would download a ~900 MB
    # CPU wheel AND replace the CUDA build, silently disabling the GPUs.
    # Only the small pure-Python deps are (re)installed.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                    "safetensors", "huggingface_hub", "hf_xet", "packaging",
                    "pyyaml", "zstandard"], check=True)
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
            if s["rfilename"].endswith((".safetensors", ".json", ".jinja"))}


def download_index() -> dict:
    import urllib.request
    url = f"https://huggingface.co/{SRC}/resolve/main/model.safetensors.index.json"
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


def download_file(name: str) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=SRC, filename=name, local_dir=str(DL)))


def copy_aux_files(files: dict[str, int]) -> None:
    for fn in sorted(files):
        if fn in COPY_EXACT_FILES:
            try:
                shutil.copy2(download_file(fn), OUT / fn.replace("/", "_"))
                log(f"copied {fn}")
            except Exception as exc:
                log(f"warning: could not copy {fn}: {exc!r}")


# --------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------
def classify(name: str, shape: list[int], dtype: str) -> str:
    from qwen4_dequant import expert_tensor_kind
    kind = expert_tensor_kind(name, dtype)
    if kind == "expert":
        return "experts"
    if kind == "ple":
        return "ple"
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


def compress_mtp(args, files, devices) -> None:
    """Qwen4's MTP head lives INSIDE the main checkpoint (31 tensors,
    mtp.* prefix) and is compressed with the same codecs as the main stack,
    so there is no separate mtp.safetensors to handle."""
    return


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert_bits", type=int, default=3, choices=(2, 3),
                    help="expert bit width. Measured on Inkling (same codec): "
                         "int3 cos 0.979-0.983, int2 cos 0.891-0.945")
    ap.add_argument("--expert_group", type=int, default=128, choices=(64, 128, 256))
    ap.add_argument("--ple_bits", type=int, default=4, choices=(2, 3, 4),
                    help="PLE n-gram embedding bit width (row-wise lookup)")
    ap.add_argument("--code_layout", type=str, default="byte", choices=("byte", "packed"))
    ap.add_argument("--only", type=str, default="",
                    help="substring filter on tensor names (debug)")
    ap.add_argument("--layers", type=str, default="",
                    help="layer filter, e.g. 0-9 or 0,5,7; empty = all")
    ap.add_argument("--families", type=str, default="",
                    help="comma list of families to include: text,ple,mtp,vision; "
                         "empty = all. Non-text families are keyed on name prefixes")
    ap.add_argument("--max_shards", type=int, default=0)
    ap.add_argument("--residual_rank", type=int, default=16)
    ap.add_argument("--zstd_level", type=int, default=22)
    ap.add_argument("--zstd_threads", type=int, default=1)
    ap.add_argument("--no_zstd", action="store_true")
    ap.add_argument("--train_zstd_dict", action="store_true")
    ap.add_argument("--dict_size", type=int, default=1 << 20)
    ap.add_argument("--max_shard_bytes", type=int, default=4_000_000_000)
    ap.add_argument("--keep_source", action="store_true",
                    help="keep the downloaded source shards (debug)")
    args = ap.parse_args()

    setup_stack()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from quantize import enc_intn, dec_intn, cosine
    from qwen4_dequant import decode_expert_bank
    from nvfp4 import encode_nvfp4

    devices, on_gpu = compute_devices()
    log(f"torch={torch.__version__} on_gpu={on_gpu}")

    OUT.mkdir(parents=True, exist_ok=True)
    files = hf_file_map()
    index = download_index()
    weight_map = index["weight_map"]

    wanted_layers: set[int] | None = None
    if args.layers:
        wanted_layers = set()
        for part in args.layers.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-", 1)
                wanted_layers.update(range(int(lo), int(hi) + 1))
            else:
                wanted_layers.add(int(part))
        if not wanted_layers:
            wanted_layers = None
        else:
            log(f"layer filter: {sorted(wanted_layers)}")

    family_of = {
        "mtp": lambda n: n.startswith("mtp."),
        "vision": lambda n: n.startswith("model.visual."),
        "ple": lambda n: ".ple" in n,
    }

    def keep(name: str) -> bool:
        if args.only and args.only not in name:
            return False
        if wanted_layers is not None:
            m = re.search(r"layers\.(\d+)\.", name)
            if m is not None and int(m.group(1)) not in wanted_layers:
                return False
        if args.families:
            fams = {f.strip() for f in args.families.split(",") if f.strip()}
            for fam in fams:
                fn = family_of.get(fam)
                if fn and fn(name):
                    return True
            # "text" = everything not claimed by the other families
            if "text" in fams and not any(fn(name) for fn in family_of.values()):
                return True
            return False
        return True

    per_shard = defaultdict(list)
    for name, shard in weight_map.items():
        per_shard[shard].append(name)
    copy_aux_files(files)

    new_index = {"metadata": {"total_size": 0}, "weight_map": {}}
    manifest = {
        "source_model": SRC,
        "strategy": ("qwen4-v1: NVFP4 dense + int3_g128 experts (one code per "
                     "byte) + int4 PLE + zstd-22 + trained dict"),
        "expert_bits": args.expert_bits,
        "expert_group": args.expert_group,
        "ple_bits": args.ple_bits,
        "code_layout": args.code_layout,
        "residual_rank": args.residual_rank,
        "zstd_level": None if args.no_zstd else args.zstd_level,
        "tensors": {},
        "totals": {
            "source_bytes": 0, "artifact_bytes": 0,
            "nvfp4_bytes": 0, "expert_bytes": 0, "ple_bytes": 0,
            "verbatim_bytes": 0,
            "n_nvfp4": 0, "n_expert_tensors": 0, "n_ple": 0, "n_verbatim": 0,
            "n_expert_slices": 0, "cos_min": 1.0,
        },
    }

    shard_state: dict[str, torch.Tensor] = {}
    shard_size = 0
    shard_no = 1

    zstd_dict = None
    zstd_dict_bytes: bytes | None = None
    dict_samples: list[bytes] = []

    def train_zstd_dictionary(samples: list[bytes], what: str) -> None:
        nonlocal zstd_dict, zstd_dict_bytes
        import zstandard as zstd
        total = sum(len(s) for s in samples)
        if len(samples) < 8:
            log(f"zstd dict on {what} skipped: {len(samples)} samples (need 8)")
            zstd_dict = None
            zstd_dict_bytes = None
            return
        try:
            zstd_dict = zstd.train_dictionary(args.dict_size, samples)
        except Exception as exc:
            log(f"zstd dict training on {what} failed ({exc!r}); continuing without")
            zstd_dict = None
            zstd_dict_bytes = None
            return
        zstd_dict_bytes = (zstd_dict.as_bytes() if hasattr(zstd_dict, "as_bytes")
                           else bytes(zstd_dict))
        (OUT / "zstd.dict").write_bytes(zstd_dict_bytes)
        log(f"trained zstd dict on {what}: {len(zstd_dict_bytes)} bytes from "
            f"{total/1e6:.0f} MB samples")

    def maybe_train_dict(raw_bytes: bytes) -> None:
        nonlocal zstd_dict
        if not args.train_zstd_dict or zstd_dict is not None:
            return
        dict_samples.append(raw_bytes[: 8 << 20])
        if sum(len(s) for s in dict_samples) < (64 << 20):
            return
        train_zstd_dictionary(dict_samples, "output shards")

    def train_expert_code_dict(code_shards: list[bytes]) -> None:
        if not args.train_zstd_dict or zstd_dict is not None:
            return
        samples = [s[: 8 << 20] for s in code_shards]
        if sum(len(s) for s in samples) < (8 << 20):
            return
        train_zstd_dictionary(samples, "expert codes")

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
            c = zstd.ZstdCompressor(level=args.zstd_level, dict_data=zstd_dict,
                                    threads=args.zstd_threads)
            comp = c.compress(raw_bytes)
            path.write_bytes(comp)
            os.rename(path, OUT / (fname + ".zst"))
            fname = fname + ".zst"
            log(f"wrote {fname} ({raw/1e6:.1f} MB raw -> {len(comp)/1e6:.1f} MB "
                f"zstd, {len(shard_state)} tensors)")
        else:
            log(f"wrote {fname} ({raw/1e6:.1f} MB, {len(shard_state)} tensors)")
        for k, v in shard_state.items():
            new_index["weight_map"][k] = fname
            new_index["metadata"]["total_size"] += v.numel() * v.element_size()
        manifest["totals"]["artifact_bytes"] += sum(
            v.numel() * v.element_size() for v in shard_state.values())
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
        if not any(keep(n) for n in per_shard[shard]):
            continue
        src_path = DL / shard
        if not src_path.exists():
            t0 = time.time()
            download_file(shard)
            log(f"[{si+1}] downloaded {shard} ({files.get(shard, 0)/1e9:.2f} GB) "
                f"in {time.time()-t0:.0f}s")
        with safe_open(str(src_path), framework="pt", device="cpu") as f:
            names = set(f.keys())
            for name in sorted(per_shard[shard]):
                if name not in names:
                    continue
                if not keep(name):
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
                    # stream row chunks on GPU; every chunk uses the SAME
                    # whole-matrix global amax (the Inkling unembed lesson).
                    W = f.get_tensor(name).to(torch.float32)
                    CH = 8192
                    g_amax = float(W.abs().max())
                    packs, scales = [], []
                    for r0 in range(0, shape[0], CH):
                        w = W[r0:r0 + CH]
                        e = encode_nvfp4(w.to(next_device()), denom=2688.0, amax=g_amax)
                        packs.append(e["weight"].cpu())
                        scales.append(e["weight_scale"].cpu())
                    enc = {
                        "weight": torch.cat(packs, 0),
                        "weight_scale": torch.cat(scales, 0),
                        "weight_amax": torch.tensor([g_amax], dtype=torch.float32),
                        "weight_outer_scale_denominator": torch.tensor([2688.0]),
                    }
                    for suf, t in ((".weight", enc["weight"]),
                                   (".weight_scale", enc["weight_scale"]),
                                   (".weight_amax", enc["weight_amax"]),
                                   (".weight_denom", enc["weight_outer_scale_denominator"])):
                        shard_state[name + suf] = t.contiguous()
                        shard_size += t.numel() * t.element_size()
                        meta["bytes_after"] += t.numel() * t.element_size()
                    manifest["totals"]["nvfp4_bytes"] += meta["bytes_after"]
                    manifest["totals"]["n_nvfp4"] += 1
                    del W, enc

                # ---- routed experts -> int3 g128 byte layout ----
                elif kind == "experts":
                    # [E, out, in] BF16; decode (cast) one expert at a time.
                    n_exp = shape[0]
                    out_f, in_f = shape[1], shape[2]
                    meta["expert_shape"] = [out_f, in_f]
                    meta["bits"] = args.expert_bits
                    meta["group"] = args.expert_group
                    meta["code_layout"] = args.code_layout
                    shard_state[f"{name}.orig_shape"] = torch.tensor(
                        [out_f, in_f], dtype=torch.long)
                    shard_state[f"{name}.expert_meta"] = torch.tensor(
                        [0 if args.code_layout == "packed" else 1, args.expert_group],
                        dtype=torch.int64)

                    sw = f.get_slice(name)
                    codec_ids: list[int] = []
                    cos_vals: list[float] = []
                    hist = defaultdict(int)
                    code_shard_bytes: list[bytes] = []
                    for eidx in range(n_exp):
                        w = decode_expert_bank(sw[eidx])
                        parts = enc_intn(w, args.expert_bits, args.expert_group,
                                         layout=args.code_layout)
                        q = dec_intn(parts, out_f, in_f, layout=args.code_layout)
                        cos = cosine(w, q)
                        codec_ids.append(args.expert_bits)
                        cos_vals.append(cos)
                        hist[f"int{args.expert_bits}"] += 1
                        ename = f"{name}.expert{eidx:04d}"
                        written = []
                        for suf in (".codes", ".scale", ".bias"):
                            t = parts[suf[1:]].contiguous()
                            shard_state[ename + suf] = t
                            written.append(t)
                        if (args.train_zstd_dict and zstd_dict is None
                                and len(code_shard_bytes) < 64):
                            code_shard_bytes.append(
                                written[0].contiguous().view(torch.uint8)
                                .flatten().numpy().tobytes())
                        for t in written:
                            nb2 = t.numel() * t.element_size()
                            shard_size += nb2
                            meta["bytes_after"] += nb2
                        del w, parts, q, written
                    train_expert_code_dict(code_shard_bytes)
                    shard_state[f"{name}.expert_codecs"] = torch.tensor(
                        codec_ids, dtype=torch.uint8)
                    shard_size += n_exp
                    meta["bytes_after"] += n_exp
                    shard_size += 16
                    meta["bytes_after"] += 16
                    meta["codec_histogram"] = dict(hist)
                    meta["cos_min"] = min(cos_vals)
                    meta["cos_mean"] = sum(cos_vals) / len(cos_vals)
                    manifest["totals"]["expert_bytes"] += meta["bytes_after"]
                    manifest["totals"]["n_expert_tensors"] += 1
                    manifest["totals"]["n_expert_slices"] += n_exp
                    manifest["totals"]["cos_min"] = min(
                        manifest["totals"]["cos_min"], meta["cos_min"])

                # ---- PLE n-gram embedding -> row-wise int4 ----
                elif kind == "ple":
                    rows, cols = shape
                    group = 128
                    assert cols % group == 0
                    # whole-shard chunked encode; rows stream on GPU
                    W = f.get_tensor(name).to(torch.float32)
                    CH = 1 << 18
                    packs, scales, biases = [], [], []
                    for r0 in range(0, rows, CH):
                        w = W[r0:r0 + CH].to(next_device())
                        parts = enc_intn(w, args.ple_bits, group, layout=args.code_layout)
                        packs.append(parts["codes"].cpu())
                        scales.append(parts["scale"].cpu())
                        biases.append(parts["bias"].cpu())
                        del w, parts
                    codes = torch.cat(packs, 0)
                    scale = torch.cat(scales, 0)
                    bias = torch.cat(biases, 0)
                    del W, packs, scales, biases
                    shard_state[f"{name}.codes"] = codes.contiguous()
                    shard_state[f"{name}.scale"] = scale.contiguous()
                    shard_state[f"{name}.bias"] = bias.contiguous()
                    shard_state[f"{name}.ple_meta"] = torch.tensor(
                        [0 if args.code_layout == "packed" else 1,
                         group, args.ple_bits], dtype=torch.int64)
                    nb2 = (codes.numel() * codes.element_size()
                           + scale.numel() * scale.element_size()
                           + bias.numel() * bias.element_size() + 24)
                    shard_size += nb2
                    meta["bytes_after"] += nb2
                    manifest["totals"]["ple_bytes"] += nb2
                    manifest["totals"]["n_ple"] += 1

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
    (OUT / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2))
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log("totals: " + json.dumps(manifest["totals"], indent=1))
    log("compression complete: " + str(OUT))


if __name__ == "__main__":
    main()

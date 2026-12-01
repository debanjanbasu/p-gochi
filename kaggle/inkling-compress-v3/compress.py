"""v2 hybrid compression of thinkingmachines/Inkling-2-Mini on Kaggle (2x T4).

Strategy (per the size/quality analysis):

  * DENSE 2-D matrices (attention/MLP/embed/lm_head/vision) -> NVFP4
    (4-bit E2M1 + E4M3 block scales), the same format the source checkpoint
    already uses for its experts.  Near-lossless (cosine ~0.995 on a test
    matrix) at 0.5 bytes/weight.
  * MoE routed experts -> LittleBit-2 factors (eff_bit configurable) PLUS a
    rank-r BF16 residual SVD of the quantization error (SERQ/EoRA style),
    which recovers most of the loss.  Experts are decoded from their stored
    NVFP4/MXFP8 form first (verified decoders in inkling_dequant.py).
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
    ap.add_argument("--expert_eff_bit", type=float, default=0.5,
                    help="LittleBit eff_bit for the MoE experts")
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

    from littlebit_core import compute_eff_bits, decompose_matrix, split_for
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
        "strategy": "hybrid: NVFP4 dense + LittleBit experts + BF16 residual + zstd",
        "expert_eff_bit": args.expert_eff_bit,
        "residual_rank": args.residual_rank,
        "zstd_level": None if args.no_zstd else args.zstd_level,
        "tensors": {},
        "totals": {
            "source_bytes": 0, "artifact_bytes": 0,
            "nvfp4_bytes": 0, "littlebit_bytes": 0, "residual_bytes": 0,
            "verbatim_bytes": 0,
            "n_nvfp4": 0, "n_littlebit": 0, "n_residual": 0,
            "n_verbatim": 0, "n_expert_slices": 0,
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

                # ---- MoE experts -> LittleBit + residual ----
                else:
                    n_exp = shape[0]
                    base = name[: -len("w13_weight")] if name.endswith("w13_weight") else name[: -len("w2_weight")]
                    which = "w13" if name.endswith("w13_weight") else "w2"
                    sname = f"{base}{which}_weight_scale"
                    aname = f"{base}{which}_weight_amax"
                    dname = f"{base}{which}_weight_outer_scale_denominator"
                    if kind == "nvfp4_experts":
                        decoded = decode_nvfp4_experts(
                            f.get_tensor(name), f.get_tensor(sname), f.get_tensor(aname),
                            float(f.get_tensor(dname).reshape(-1)[0]))
                    else:
                        decoded = decode_mxfp8_experts(f.get_tensor(name), f.get_tensor(sname))
                    out_f, in_f = decoded.shape[1], decoded.shape[2]
                    split = split_for(in_f, out_f, args.expert_eff_bit, args.min_split_dim)
                    meta["split_dim"] = split
                    meta["eff_bit_actual"] = compute_eff_bits(in_f, out_f, split, False)

                    u_l, v_l, u1_l, u2_l, v1_l, v2_l = [], [], [], [], [], []
                    ru_l, rs_l, rv_l = [], [], []
                    for eidx in range(n_exp):
                        w = decoded[eidx].contiguous().to(next_device())
                        p, _, _ = decompose_matrix(
                            w, eff_bit=args.expert_eff_bit, use_itq=args.use_itq,
                            itq_n_iter=args.itq_n_iter, min_split_dim=args.min_split_dim,
                            device=next_device())
                        # residual = w - reconstruct(p)
                        from littlebit_core import reconstruct
                        with torch.no_grad():
                            rec = reconstruct(p).to(w.device)
                            err = (w - rec).to(torch.float32)
                        rp = encode_residual(err.cpu(), args.residual_rank)
                        u_l.append(p["U_packed"]); v_l.append(p["V_packed"])
                        u1_l.append(p["u1"]); u2_l.append(p["u2"])
                        v1_l.append(p["v1"]); v2_l.append(p["v2"])
                        ru_l.append(rp["res_u"]); rs_l.append(rp["res_s"]); rv_l.append(rp["res_v"])
                        meta["bytes_after"] += sum(v.numel() * v.element_size() for v in p.values())
                        meta["bytes_after"] += sum(v.numel() * v.element_size() for v in rp.values())
                        del w, p, rec, err, rp
                    pieces = {
                        f"{name}.U_packed": torch.stack(u_l, 0),
                        f"{name}.V_packed": torch.stack(v_l, 0),
                        f"{name}.U_shape": torch.tensor([out_f, split], dtype=torch.long),
                        f"{name}.V_shape": torch.tensor([split, in_f], dtype=torch.long),
                        f"{name}.u1": torch.stack(u1_l, 0).squeeze(1) if u1_l[0].ndim > 1 else torch.stack(u1_l, 0),
                        f"{name}.u2": torch.stack(u2_l, 0).squeeze(1) if u2_l[0].ndim > 1 else torch.stack(u2_l, 0),
                        f"{name}.v1": torch.stack(v1_l, 0).squeeze(1) if v1_l[0].ndim > 1 else torch.stack(v1_l, 0),
                        f"{name}.v2": torch.stack(v2_l, 0).squeeze(1) if v2_l[0].ndim > 1 else torch.stack(v2_l, 0),
                        f"{name}.res_u": torch.stack(ru_l, 0),
                        f"{name}.res_s": torch.stack(rs_l, 0),
                        f"{name}.res_v": torch.stack(rv_l, 0),
                    }
                    for k, v in pieces.items():
                        shard_state[k] = v.contiguous()
                        shard_size += v.numel() * v.element_size()
                    manifest["totals"]["littlebit_bytes"] += meta["bytes_after"]
                    manifest["totals"]["n_littlebit"] += 1
                    manifest["totals"]["n_expert_slices"] += n_exp
                    del decoded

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

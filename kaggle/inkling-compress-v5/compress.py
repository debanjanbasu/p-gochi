"""v5 compression of thinkingmachines/Inkling-2-Mini on Kaggle.

v5 strategy (the measured size/quality frontier -- see FRONTIER.md):

  * DENSE 2-D matrices -> NVFP4 (4-bit E2M1 + E4M3 block scales), same as
    v3/v4.  cos ~0.995 at ~4.25 bpw.
  * MoE routed experts -> int3 with group-128 affine scale/bias, stored ONE
    CODE PER BYTE.  Measured against source truth:
        int3 g64  bit-packed : cos 0.9833, 11.81 GB artifact  (v4)
        int3 g128 bit-packed : cos 0.9793, 10.99 GB artifact
        int3 g128 byte/value : cos 0.9793,  9.42 GB artifact  <-- v5
    The byte layout is 14% smaller at the same cosine because bit-packing
    hides the code-alphabet statistics from zstd's literal coder (measured
    ratio 0.97 -- zstd cannot compress the codes at all), while one code per
    byte lets it reach the code entropy (ratio ~0.33).
    The earlier v5 draft used int4, which is LARGER than int3 (0.5625 vs
    0.4375 B/w) and would have produced a bigger artifact than v4.
  * Entropy packing: every output shard is zstd-22 compressed with a
    trained dictionary (trained on expert-code shards, like v3 did for
    output shards).
  * mtp.safetensors -> int4_g64 + rank-16 bf16 residual + zstd-22 with the
    same trained dict (v3 measured 187.8 -> 171.4 MB).  The MTP head keeps
    the bit-packed layout: it is 1.8% of the artifact and has a dedicated
    decoder.

Experts are decoded from their stored NVFP4/MXFP8 form first (verified
decoders in inkling_dequant.py), then requantized and stored one tensor set
per expert so the engine can mmap and read only routed experts.

NOTE on the size target: ~5 GB near-lossless is INFEASIBLE for this model.
The Gaussian rate-distortion bound puts a 5 GB artifact at cos <= 0.910 even
for a perfect vector quantizer; a lossless re-encoding of the source's own
NVFP4 bytes costs 12.9 GB.  FRONTIER.md has the full measured frontier.

Output: /kaggle/working/output
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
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
    # The source is a single 19 GB file.  hf_xet downloads it in chunks,
    # and high-performance mode fetches many of them concurrently; the
    # default single-stream download measured ~5 MB/s, which alone is
    # longer than the whole compression.
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    if os.environ.get("LB_SKIP_SETUP"):
        DL.mkdir(parents=True, exist_ok=True)
        return
    log("installing/verifying the ML stack")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                    "transformers", "accelerate", "safetensors",
                    "huggingface_hub", "hf_xet", "packaging", "pyyaml",
                    "zstandard"], check=True)
    DL.mkdir(parents=True, exist_ok=True)


def compute_devices():
    import torch
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        devs = [torch.device(f"cuda:{i}") for i in range(n)]
        log(f"CUDA devices: {n} x {[torch.cuda.get_device_name(i) for i in range(n)]}")
        return devs, True
    # NOTE: MPS is deliberately NOT used.  Measured on the Apple Silicon
    # host, the int3 expert encode takes 0.42 s on MPS versus 0.01 s on
    # the CPU (42x slower), because each expert is a small 2304x2304
    # matrix and the MPS per-op overhead dominates.  CPU wins, and the
    # thread pool saturates the cores anyway.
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
    """Fetch one source file into DL, reusing an existing local copy.

    `hf_hub_download` manages `local_dir` itself: when it finds a file it
    did not create, it treats it as stale and re-downloads (and can
    delete it).  A file fetched by curl -- which is restart-safe, unlike
    the hub's cache -- would be thrown away and re-fetched on every run.
    So check for the file first and only fall back to the hub.
    """
    dest = DL / name
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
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
    int4_g64 + optional residual, then zstd-22.

    The MTP head keeps the bit-packed layout: it is 172 MB, 1.8% of the
    artifact, and its codec has a dedicated decoder in the engine
    (`src/intn.rs`). Switching it to the byte layout would save at most a
    few MB while touching a decoder the drafter path depends on.
    """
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
        names = sorted(f.keys())
        tensors = {name: f.get_tensor(name) for name in names}

    # The residual SVD is the slow part of the MTP head, and the matrices
    # are independent.  Encode them concurrently: each worker does its
    # own int4 encode, decode check and low-rank SVD.
    def encode_mtp_one(name: str):
        t = tensors[name]
        if t.ndim == 2 and min(t.shape) >= 32 and t.numel() >= 2048:
            w = t.to(torch.float32)
            e = enc_int4_g64(w)
            q = dec_int4_g64(e)
            extra = {}
            if w.numel() > 4_000_000:
                rp = encode_residual((w - q).cpu(), args.residual_rank)
                extra = {name + ".res_u": rp["res_u"],
                         name + ".res_s": rp["res_s"],
                         name + ".res_v": rp["res_v"]}
            extra[name + ".codes"] = e["codes"]
            extra[name + ".groups"] = e["groups"]
            extra[name + ".group_size"] = e["group_size"]
            extra[name + ".codec"] = e["codec"]
            return extra
        return {name: t.contiguous()}

    nworkers = args.expert_workers or os.cpu_count() or 1
    if nworkers > 1 and len(names) > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=nworkers) as ex:
            results = list(ex.map(encode_mtp_one, names))
    else:
        results = [encode_mtp_one(n) for n in names]
    for r in results:
        out_tensors.update(r)
    raw_path = OUT / "mtp.safetensors"
    out_tensors = {k: v.contiguous() for k, v in out_tensors.items()}
    save_file(out_tensors, str(raw_path))
    raw = raw_path.stat().st_size
    mtp_dict = None
    dict_path = OUT / "zstd.dict"
    if args.train_zstd_dict and dict_path.exists():
        # `dict_data=` needs a ZstdCompressionDict OBJECT, not the raw bytes
        # on disk; reconstruct it from the raw dictionary.
        raw_dict = dict_path.read_bytes()
        try:
            mtp_dict = zstd.ZstdCompressionDict(raw_dict)
        except Exception as exc:
            log(f"could not load the trained dictionary for the MTP head "
                f"({exc!r}); compressing it without one")
            mtp_dict = None
    # Same independent-frame scheme as the model shards: the MTP head is
    # one big buffer, and a single zstd-22 frame over it is slow for no
    # size benefit.  The engine's streaming decoder reads the frames.
    raw_mtp = raw_path.read_bytes()
    CHUNK = args.zstd_chunk_mb << 20
    nthreads = args.zstd_threads or os.cpu_count() or 1
    if len(raw_mtp) <= CHUNK or nthreads <= 1:
        c = zstd.ZstdCompressor(level=args.zstd_level, dict_data=mtp_dict,
                                threads=nthreads)
        comp = c.compress(raw_mtp)
    else:
        from concurrent.futures import ThreadPoolExecutor
        chunks = [raw_mtp[i:i + CHUNK] for i in range(0, len(raw_mtp), CHUNK)]

        def one(chunk: bytes) -> bytes:
            return zstd.ZstdCompressor(level=args.zstd_level,
                                       dict_data=mtp_dict).compress(chunk)

        with ThreadPoolExecutor(max_workers=nthreads) as ex:
            comp = b"".join(ex.map(one, chunks))
    (OUT / "mtp.safetensors.zst").write_bytes(comp)
    raw_path.unlink()
    log(f"mtp drafter: {raw/1e6:.1f} MB -> {len(comp)/1e6:.1f} MB zstd-{args.zstd_level}")
# main
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert_cos_target", type=float, default=0.98,
                    help="per-expert cosine floor reported in the manifest")
    ap.add_argument("--expert_bits", type=int, default=3, choices=(2, 3),
                    help="bit width for the expert matrices. Measured on source truth: "
                         "int3 cos 0.979-0.983, int2 cos 0.891-0.945 (see FRONTIER.md)")
    ap.add_argument("--expert_group", type=int, default=128, choices=(64, 128, 256),
                    help="values per affine scale/bias group. g128 is the measured "
                         "optimum: cos 0.9793 at 2.677 bpv after zstd-22")
    ap.add_argument("--code_layout", type=str, default="byte", choices=("byte", "packed"),
                    help="expert code layout. 'byte' stores one code per byte so zstd's "
                         "literal coder can reach the code entropy (9.42 GB artifact); "
                         "'packed' is the v4 layout (10.99 GB at the same cosine)")
    ap.add_argument("--only", type=str, default="",
                    help="only process tensors whose name contains this substring (smoke tests)")
    ap.add_argument("--layers", type=str, default="",
                    help="only process the transformer layers in this range, "
                         "e.g. '0-5' or '0,3,7'. The layer number is the one "
                         "after 'layers.' in the tensor name.  Used to split a "
                         "full compression across several Kaggle runs, each "
                         "under the 12 h GPU session limit")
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
    ap.add_argument("--zstd_level", type=int, default=22,
                    help="zstd level. Always 22 -- it is the project's "
                         "compression standard and the artifact format's "
                         "baseline.  Lower levels are not a size win here: "
                         "measured on the real w13 expert shard, level 19 "
                         "gave 226.8 MB in 531 s against level 22's 237.7 MB "
                         "in 838 s, which is a 0.5% size difference for 1.6x "
                         "the time (see FRONTIER.md)")
    ap.add_argument("--zstd_threads", type=int, default=0,
                    help="zstd worker threads.  0 means use every CPU core.  "
                         "The shard is compressed as independent 32 MB frames, "
                         "one per worker, so every core compresses its own "
                         "frame single-threaded.  That does NOT raise the "
                         "search window (the old single-frame mode did, which "
                         "made the output slightly bigger).  Measured on the "
                         "real expert codes: level 22 gives the same 0.3274 "
                         "ratio at any thread count, and the run time falls "
                         "linearly with the core count")
    ap.add_argument("--zstd_chunk_mb", type=int, default=32,
                    help="size of each independent zstd frame, in MB.  The "
                         "expert codes have no cross-expert redundancy, so a "
                         "small frame loses nothing (measured: 32 MB and "
                         "64 MB frames give the same ratio as one 4 GB "
                         "frame) but makes the shard compressible in "
                         "parallel")
    ap.add_argument("--expert_workers", type=int, default=0,
                    help="threads used to decode+encode experts within a "
                         "bank.  0 means use every CPU core.  Experts are "
                         "independent, so this is a pure win: the decode is "
                         "a slice read out of the 19 GB source file and the "
                         "encode is CPU bound, and the two overlap")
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

    from quantize import enc_intn, dec_intn, cosine
    from inkling_dequant import (decode_mxfp8_experts, decode_nvfp4_expert,
                                 expert_tensor_kind)
    from nvfp4 import encode_nvfp4
    from residual import encode_residual

    devices, on_gpu = compute_devices()
    log(f"torch={torch.__version__} on_gpu={on_gpu}")

    OUT.mkdir(parents=True, exist_ok=True)
    files = hf_file_map()
    index = download_index()
    weight_map = index["weight_map"]

    # --layers selects which transformer layers this run compresses, so a
    # full compression can be split across several Kaggle runs, each under
    # the 12 h GPU session limit.  "0-5" is a range, "0,3,7" a list.
    wanted_layers: set[int] | None = None
    if args.layers:
        wanted_layers = set()
        for part in args.layers.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo_s, hi_s = part.split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
                wanted_layers.update(range(lo, hi + 1))
            else:
                wanted_layers.add(int(part))
        if not wanted_layers:
            wanted_layers = None
        else:
            log(f"layer filter: {sorted(wanted_layers)}")

    def layer_of(name: str) -> int | None:
        """The transformer layer index in a tensor name, or None."""
        m = re.search(r"layers\.(\d+)\.", name)
        return int(m.group(1)) if m else None

    def keep(name: str) -> bool:
        if args.only and args.only not in name:
            return False
        if wanted_layers is not None:
            lay = layer_of(name)
            # Tensors that are not part of a layer (embed, attn_res, ...)
            # are kept by every run, so each run's shard is self-contained
            # for the shared tensors and they are de-duplicated when the
            # shards are merged.
            if lay is not None and lay not in wanted_layers:
                return False
        return True

    per_shard = defaultdict(list)
    for name, shard in weight_map.items():
        per_shard[shard].append(name)
    copy_aux_files(files)

    new_index = {"metadata": {"total_size": 0}, "weight_map": {}}
    manifest = {
        "source_model": SRC,
        "strategy": "v5: NVFP4 dense + int3_g128 experts (one code per byte) + zstd-22 + trained dict",
        "expert_cos_target": args.expert_cos_target,
        "expert_bits": args.expert_bits,
        "expert_group": args.expert_group,
        "code_layout": args.code_layout,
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
    #
    # Two representations are needed: `ZstdCompressor(dict_data=...)` takes a
    # ZstdCompressionDict OBJECT, while the on-disk `zstd.dict` must be the
    # RAW bytes (that is what the Rust engine's zstd crate reads).
    zstd_dict = None
    zstd_dict_bytes: bytes | None = None
    dict_samples: list[bytes] = []

    def train_zstd_dictionary(samples: list[bytes], what: str) -> None:
        """Train a zstd dictionary from a list of byte samples.

        zstandard's `train_dictionary(size, samples)` needs a LIST of at
        least 8 samples; passing one concatenated `bytes` raises
        "argument 2 must be list, not bytes", and fewer than 8 samples
        raises "Src size is incorrect".  Fall back to no dictionary if
        training fails -- the artifact stays valid either way, the
        dictionary only improves the ratio.

        NOTE: for the v5 byte layout the dictionary is measured to be
        neutral (whole-shard: 22.76 MB without vs 22.86 MB with, -0.4%).
        The byte layout already gives zstd the code alphabet to work
        with, so there is little left for a dictionary to match.  It is
        still trained when --train_zstd_dict is passed, because it costs
        nothing and might help the dense/verbatim tensors.
        """
        nonlocal zstd_dict, zstd_dict_bytes
        import zstandard as zstd
        total = sum(len(s) for s in samples)
        if len(samples) < 8:
            log(f"zstd dictionary training on {what} skipped: only "
                f"{len(samples)} samples (8 required); continuing without")
            zstd_dict = None
            zstd_dict_bytes = None
            return
        try:
            zstd_dict = zstd.train_dictionary(args.dict_size, samples)
        except Exception as exc:
            log(f"zstd dictionary training on {what} failed ({exc!r}); "
                f"continuing without a dictionary")
            zstd_dict = None
            zstd_dict_bytes = None
            return
        # The on-disk dictionary must be the RAW bytes: the Rust engine's
        # zstd crate reads `zstd.dict` with `Decoder::with_dictionary`.
        zstd_dict_bytes = (zstd_dict.as_bytes() if hasattr(zstd_dict, "as_bytes")
                           else bytes(zstd_dict))
        (OUT / "zstd.dict").write_bytes(zstd_dict_bytes)
        log(f"trained zstd dictionary on {what}: {len(zstd_dict_bytes)} bytes "
            f"from {total/1e6:.0f} MB of samples")

    def maybe_train_dict(raw_bytes: bytes) -> None:
        nonlocal zstd_dict
        if not args.train_zstd_dict or zstd_dict is not None:
            return
        dict_samples.append(raw_bytes[: 8 << 20])
        if sum(len(s) for s in dict_samples) < (64 << 20):
            return
        train_zstd_dictionary(dict_samples, "output shards")

    def train_expert_code_dict(code_shards: list[bytes]) -> None:
        """Train the zstd dictionary on the raw expert code shards.

        v5 entropy-packs the expert codes with a dictionary trained on the
        first expert-code shards: the code byte stream is the dominant byte
        mass of the artifact and shares long-range byte patterns across
        experts.
        """
        if not args.train_zstd_dict or zstd_dict is not None:
            return
        samples = [s[: 8 << 20] for s in code_shards]
        if sum(len(s) for s in samples) < (8 << 20):
            return
        train_zstd_dictionary(samples, "expert codes")

    def compress_zstd(raw_bytes: bytes) -> bytes:
        """zstd-compress a shard as a sequence of independent frames.

        Compressing a multi-gigabyte buffer in ONE zstd frame is the
        dominant cost of the whole run: level 22 over a 4 GB shard takes
        hours, because zstd-22's search window is enormous and the
        encoder is single-threaded.  The expert codes carry no
        cross-expert redundancy -- every expert is an independent
        weight matrix -- so a large window buys nothing.  Splitting the
        buffer into fixed-size chunks and compressing them in parallel
        as independent frames gives the SAME ratio (measured: 0.3274
        either way, and byte-exact on round trip) at a fraction of the
        time.

        The Rust engine decodes these with `zstd::stream::read::Decoder`,
        which transparently concatenates frames.
        """
        import zstandard as zstd
        from concurrent.futures import ThreadPoolExecutor

        CHUNK = args.zstd_chunk_mb << 20
        nthreads = args.zstd_threads or os.cpu_count() or 1
        if len(raw_bytes) <= CHUNK or nthreads <= 1:
            c = zstd.ZstdCompressor(level=args.zstd_level, dict_data=zstd_dict,
                                    threads=nthreads)
            return c.compress(raw_bytes)

        # memoryview slices, not bytes slices: the shard is several GB and
        # a bytes slice would copy the whole buffer a second time.
        view = memoryview(raw_bytes)
        chunks = [view[i:i + CHUNK] for i in range(0, len(raw_bytes), CHUNK)]

        def one(chunk) -> bytes:
            c = zstd.ZstdCompressor(level=args.zstd_level, dict_data=zstd_dict)
            return c.compress(chunk)

        with ThreadPoolExecutor(max_workers=nthreads) as ex:
            frames = list(ex.map(one, chunks))
        return b"".join(frames)

    def flush_shard():
        nonlocal shard_state, shard_size, shard_no
        if not shard_state:
            return
        fname = f"hybrid-{shard_no:05d}.safetensors"
        path = OUT / fname
        save_file(shard_state, str(path))
        raw = path.stat().st_size
        if not args.no_zstd:
            raw_bytes = path.read_bytes()
            maybe_train_dict(raw_bytes)
            comp = compress_zstd(raw_bytes)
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
        # Skip whole shards when the filter excludes every tensor they hold,
        # so a smoke test does not download 19 GB it will never read.
        if not any(keep(n) for n in per_shard[shard]):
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
                    W = f.get_tensor(name).to(torch.float32)
                    # Chunk rows to bound memory, and encode the chunks
                    # in parallel: one chunk per worker, each on its own
                    # device.  The chunks are concatenated in row order,
                    # so the result is identical to the serial version.
                    #
                    # NVFP4's scale carries the global factor denom/amax,
                    # so every chunk MUST be encoded against the SAME
                    # whole-matrix amax: encoding each chunk with its own
                    # amax and then storing the max makes the other chunks
                    # decode at the wrong magnitude (the unembed decoded
                    # 1.93x too large that way).  Pass 1 computes the
                    # global amax, pass 2 encodes with it.
                    CH = 4096
                    row_starts = list(range(0, shape[0], CH))
                    g_amax = float(W.abs().max())

                    def encode_rows(r0: int):
                        w = W[r0:r0 + CH].to(next_device())
                        e = encode_nvfp4(w, denom=2688.0, amax=g_amax)
                        return (e["weight"].cpu(), e["weight_scale"].cpu())

                    nworkers = args.expert_workers or os.cpu_count() or 1
                    if nworkers > 1 and len(row_starts) > 1:
                        from concurrent.futures import ThreadPoolExecutor
                        with ThreadPoolExecutor(max_workers=nworkers) as ex:
                            encoded = list(ex.map(encode_rows, row_starts))
                    else:
                        encoded = [encode_rows(r0) for r0 in row_starts]
                    packs = [e[0] for e in encoded]
                    scales = [e[1] for e in encoded]
                    enc = {
                        "weight": torch.cat(packs, 0),
                        "weight_scale": torch.cat(scales, 0),
                        "weight_amax": torch.tensor([g_amax], dtype=torch.float32),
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

                # ---- MoE experts -> int3 g128, ONE BYTE PER CODE (v5) ----
                # Measured on source-truth decoded experts (see FRONTIER.md):
                #   int3 g64  bit-packed : cos 0.9833, 11.81 GB artifact
                #   int3 g128 bit-packed : cos 0.9793, 10.99 GB artifact
                #   int3 g128 byte/value : cos 0.9793,  9.42 GB artifact  <--
                # Storing one code per BYTE lets zstd's literal coder see the
                # code alphabet and reach its entropy; bit-packing hides those
                # symbol statistics from zstd, which then cannot compress the
                # codes at all (measured ratio 0.97).
                # The engine decodes both layouts; see src/intn.rs.
                else:
                    n_exp = shape[0]
                    base = name[: -len("w13_weight")] if name.endswith("w13_weight") else name[: -len("w2_weight")]
                    which = "w13" if name.endswith("w13_weight") else "w2"
                    bits = args.expert_bits
                    group = args.expert_group
                    sname = f"{base}{which}_weight_scale"
                    aname = f"{base}{which}_weight_amax"
                    dname = f"{base}{which}_weight_outer_scale_denominator"
                    if kind == "nvfp4_experts":
                        # Read ONE expert at a time, by slice.  The source is
                        # a single 19 GB safetensors file, so materializing a
                        # whole [128, rows, cols//2] bank with get_tensor()
                        # costs a 340 MB random-access read into that file
                        # per expert tensor.  get_slice(name)[eidx] reads only
                        # that expert's bytes.
                        sw = f.get_slice(name)
                        ss = f.get_slice(sname)
                        sa = f.get_slice(aname)
                        denom = float(f.get_tensor(dname).reshape(-1)[0])
                        # Decode ONE expert at a time.  Decoding the whole
                        # bank costs a ~13 GB peak (2.7 GB result + 5.4 GB
                        # lo/hi/stack intermediates) on a 13 GB Kaggle T4,
                        # which swaps or OOMs; per-expert peaks at ~21 MB.
                        # Each expert is independent, so results are identical.
                        out_f, in_f = sw.get_shape()[1], sw.get_shape()[2] * 2
                        shard_state[f"{name}.denom"] = torch.tensor([denom], dtype=torch.float32)

                        def decode_expert(eidx: int) -> torch.Tensor:
                            return decode_nvfp4_expert(sw[eidx], ss[eidx],
                                                      sa[eidx], denom)
                    else:
                        sw = f.get_slice(name)
                        ss = f.get_slice(sname)
                        out_f, in_f = sw.get_shape()[1], sw.get_shape()[2]
                        shard_state[f"{name}.denom"] = torch.tensor([0.0], dtype=torch.float32)

                        def decode_expert(eidx: int) -> torch.Tensor:
                            return decode_mxfp8_experts(
                                sw[eidx:eidx + 1], ss[eidx:eidx + 1])[0]
                    meta["expert_shape"] = [out_f, in_f]
                    meta["bits"] = bits
                    meta["group"] = group
                    meta["code_layout"] = args.code_layout
                    shard_state[f"{name}.orig_shape"] = torch.tensor([out_f, in_f], dtype=torch.long)
                    # Per-tensor codec metadata, stored IN the artifact so the
                    # engine can decode without parsing the manifest:
                    #   [0] code layout (0 = packed, 1 = byte per code)
                    #   [1] scale/bias group size in values
                    # The engine reads this next to `orig_shape`.
                    shard_state[f"{name}.expert_meta"] = torch.tensor(
                        [0 if args.code_layout == "packed" else 1, group], dtype=torch.int64)

                    codec_ids: list[int] = []
                    cos_vals: list[float] = []
                    hist = defaultdict(int)
                    code_shard_bytes: list[bytes] = []

                    # Experts are independent, so decode+encode them in
                    # parallel.  The decode is a slice read out of the
                    # 19 GB source file (I/O bound) and the encode is
                    # CPU bound; a thread pool overlaps both.  The
                    # results are collected in expert order, so the
                    # artifact is byte-identical to the serial version.
                    def encode_one(eidx: int):
                        w = decode_expert(eidx).to(torch.float32)
                        parts = enc_intn(w, bits, group, layout=args.code_layout)
                        q = dec_intn(parts, out_f, in_f, layout=args.code_layout)
                        cos = cosine(w, q)
                        return parts, cos

                    nworkers = args.expert_workers or os.cpu_count() or 1
                    if nworkers > 1 and n_exp > 1:
                        from concurrent.futures import ThreadPoolExecutor
                        with ThreadPoolExecutor(max_workers=nworkers) as ex:
                            results = list(ex.map(encode_one, range(n_exp)))
                    else:
                        results = [encode_one(e) for e in range(n_exp)]

                    for eidx, (parts, cos) in enumerate(results):
                        codec_ids.append(bits)
                        cos_vals.append(cos)
                        hist[f"int{bits}"] += 1
                        ename = f"{name}.expert{eidx:04d}"
                        written = []
                        for suf in (".codes", ".scale", ".bias"):
                            t = parts[suf[1:]].contiguous()
                            shard_state[ename + suf] = t
                            written.append(t)
                        # feed the raw code bytes to the dict trainer
                        if args.train_zstd_dict and zstd_dict is None and len(code_shard_bytes) < 64:
                            cb = written[0].contiguous()
                            code_shard_bytes.append(cb.view(torch.uint8).flatten().numpy().tobytes())
                        for t in written:
                            nb = t.numel() * t.element_size()
                            shard_size += nb
                            meta["bytes_after"] += nb
                        del parts, written
                    train_expert_code_dict(code_shard_bytes)
                    shard_state[f"{name}.expert_codecs"] = torch.tensor(codec_ids, dtype=torch.uint8)
                    shard_size += n_exp
                    meta["bytes_after"] += n_exp
                    # expert_meta: 2 x I64
                    shard_size += 16
                    meta["bytes_after"] += 16
                    meta["codec_histogram"] = dict(hist)
                    meta["cos_min"] = min(cos_vals)
                    meta["cos_mean"] = sum(cos_vals) / len(cos_vals)
                    manifest["totals"]["expert_bytes"] += meta["bytes_after"]
                    manifest["totals"]["n_expert_tensors"] += 1
                    manifest["totals"]["n_expert_slices"] += n_exp
                    manifest["totals"]["cos_min"] = min(manifest["totals"]["cos_min"], meta["cos_min"])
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

"""Evaluation driver for the LittleBit-2 Inkling-2-Mini artifact.

The key idea: NEVER materialize the dense expert stack.  The 48 routed-expert
tensors reconstruct to ~49 GB in bf16 (26.39B-parameter MoE), which cannot fit
a Kaggle session's ~30 GB of host RAM.  Their LittleBit factors, however, are
only ~193 MB total, and the LittleBit forward

    y = (((x * v2) @ Vq.T) * (v1 * u2)) @ Uq.T * u1

runs in O(split) instead of O(n*m).  So the experts are installed as factor
buffers on the GPU and applied through the LittleBit forward at run time.

Two entry points:

  load_littlebit_model(artifact_dir, ...)
      Builds the model from the artifact's config.json and installs the
      LittleBit factors into every quantized module.

  install_factors(model, artifact_dir, ...)
      Installs the factors into an already-constructed model.

The LittleBit forward is the upstream one:

    y = (((x * v2) @ Vq.T) * (v1 * u2)) @ Uq.T * u1

which equals W_hat = (U * (u1 u2)) @ (V * (v1 v2)).T with Uq/Vq the +-1 signs.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

WORK = Path("/kaggle/working")
# The dataset is attached via kernel-metadata dataset_sources, so Kaggle
# mounts it under /kaggle/input/<slug>; no download needed.
ART = Path(os.environ.get("LB_ART", "/kaggle/input/littlebit2-inkling2mini"))
SRC_DIR = Path(os.environ.get("LB_SRC", "/tmp/inkling_src"))
OUT = WORK / "eval_out"
DATASET = "debanjanbasuaus/littlebit2-inkling2mini"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def disk_free_gb(path: str = "/kaggle/working") -> float:
    """Free space in GB on the filesystem holding ``path``."""
    import shutil
    return shutil.disk_usage(path).free / 1e9


def setup_stack() -> None:
    log("installing/verifying the ML stack")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--upgrade",
                    "transformers>=5.24.0", "accelerate", "safetensors",
                    "huggingface_hub", "hf_xet", "packaging", "pyyaml"],
                   check=True)


def fetch_artifact() -> Path:
    """Download and extract the published LittleBit dataset if not mounted."""
    if ART.exists() and (ART / "manifest.json").exists():
        log(f"artifact already present at {ART}")
        return ART
    ART.mkdir(parents=True, exist_ok=True)
    log(f"downloading dataset {DATASET}")
    subprocess.run([sys.executable, "-m", "kaggle",
                    "datasets", "download", "-d", DATASET,
                    "-p", str(ART), "--force", "--unzip"],
                   check=True)
    # kaggle unzips into ART; if it made a subdir, flatten it
    subs = [p for p in ART.iterdir() if p.is_dir()]
    if len(subs) == 1 and not (ART / "manifest.json").exists():
        for child in subs[0].iterdir():
            shutil.move(str(child), str(ART / child.name))
        subs[0].rmdir()
    assert (ART / "manifest.json").exists(), "artifact download incomplete"
    return ART


def load_littlebit_model(artifact: Path, device: str = "cuda"):
    """Build the model and install the LittleBit factors (factors only)."""
    from transformers import AutoConfig, AutoModelForImageTextToText

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    from load_littlebit import install_factors

    log("building the model skeleton on the meta device (no RAM yet)")
    config = AutoConfig.from_pretrained(str(artifact))
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(config, dtype=torch.bfloat16)
    log(f"skeleton: {sum(p.numel() for p in model.parameters())/1e9:.2f}B params")

    log("installing the LittleBit factors (experts stay as factors on GPU)")
    with torch.no_grad():
        stats = install_factors(model, artifact, device=device, verbose=True)
    log(f"install stats: {stats}")
    if stats.get("experts_installed", 0) + stats.get("experts_rebuilt", 0) == 0:
        raise RuntimeError("no expert stacks were installed - the loader mapping is wrong")
    model.eval()
    return model, stats


def generate(model, tokenizer, prompts: list[str], max_new_tokens: int = 48) -> list[str]:
    outs = []
    for p in prompts:
        inputs = tokenizer(p, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(out[0], skip_special_tokens=True)
        outs.append(text)
        log(f"PROMPT: {p!r}\nOUTPUT: {text!r}\n")
    return outs


def _http_range(url: str, start: int, end: int) -> bytes:
    """Fetch bytes [start, end] inclusive with an HTTP Range request."""
    import urllib.request
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def _remote_safetensors_header(url: str) -> tuple[dict, int]:
    """Read a remote safetensors header via HTTP Range (no full download).

    Returns (header, data_start) where data_start = 8 + header_len is the
    absolute file offset of the data buffer; safetensors data_offsets are
    relative to that point, NOT to byte 8.
    """
    n = int.from_bytes(_http_range(url, 0, 7), "little")
    header = json.loads(_http_range(url, 8, 8 + n - 1))
    return header, 8 + n


def _remote_tensor(url: str, header: dict, data_start: int, name: str) -> torch.Tensor:
    """Fetch one tensor out of a remote safetensors file via HTTP Range."""
    meta = header[name]
    start, end = meta["data_offsets"]
    buf = _http_range(url, data_start + start, data_start + end - 1)
    dtype = {
        "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16,
        "I32": torch.int32, "I64": torch.int64, "U16": torch.uint16,
        "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
        "BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32,
    }[meta["dtype"]]
    return torch.frombuffer(bytearray(buf), dtype=dtype).reshape(meta["shape"]).clone()


def compare_against_source(model, artifact: Path, sample: int = 3) -> dict:
    """Measure the LittleBit reconstruction error against the real source.

    Only the few needed source tensors are fetched, using HTTP Range requests
    against the safetensors file on the Hub.  The 19.5 GB shard is never
    downloaded in full, so the kernel stays inside Kaggle's disk budget.

    The artifact side is read straight from the published shards (one expert
    slice at a time), never materialized densely.
    """
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here))
    from inkling_dequant import decode_nvfp4_experts
    from littlebit_core import reconstruct_group
    from load_littlebit import open_artifact_shards, fetch_tensor, raw_name_for

    url = ("https://huggingface.co/thinkingmachines/Inkling-2-Mini/"
           "resolve/main/model-00001-of-00001.safetensors")
    log("reading the remote safetensors header via HTTP Range")
    header, data_start = _remote_safetensors_header(url)
    keys = set(header) - {"__metadata__"}
    log(f"remote header: {len(keys)} tensors")

    index, handles = open_artifact_shards(artifact)
    src_groups = sorted({n[:-len(".U_packed")] for n in index["weight_map"]
                         if n.endswith(".U_packed") and "experts" in n})
    results = []
    for raw in src_groups[:sample]:
        src = raw_name_for(raw)  # source-checkpoint name for logging
        layer = src.split(".")[3] if src.startswith("model.llm.layers.") else "0"
        base = f"model.llm.layers.{layer}.mlp.experts"
        which = "w13" if src.endswith("w13_weight") else "w2"
        w, s, a, d = (f"{base}.{which}_weight", f"{base}.{which}_weight_scale",
                      f"{base}.{which}_weight_amax",
                      f"{base}.{which}_weight_outer_scale_denominator")
        if not all(k in keys for k in (w, s, a, d)):
            results.append({"param": src, "error": "source tensors not found"})
            continue
        log(f"fetching {base}.{which}_weight tensors via HTTP Range")
        decoded = decode_nvfp4_experts(
            _remote_tensor(url, header, data_start, w),
            _remote_tensor(url, header, data_start, s),
            _remote_tensor(url, header, data_start, a),
            float(_remote_tensor(url, header, data_start, d).reshape(-1)[0]))
        # The artifact's w13 factors reconstruct the checkpoint's raw
        # (pre-Interleave) rows; the loader folds Interleave(dim=1) into the
        # module's forward.  So compare against the raw decoded source.

        group = {s[1:]: fetch_tensor(index, handles, raw + s)
                 for s in (".U_packed", ".V_packed", ".U_shape", ".V_shape",
                           ".u1", ".u2", ".v1", ".v2")}
        for eidx in (0, decoded.shape[0] // 2, decoded.shape[0] - 1):
            src_t = decoded[eidx].to(torch.float32)
            got = reconstruct_group(group, expert_idx=eidx).to(torch.float32)
            if tuple(src_t.shape) != tuple(got.shape):
                results.append({"param": src, "expert": eidx,
                                "error": f"shape {tuple(got.shape)} vs {tuple(src_t.shape)}"})
                continue
            rel = float(torch.linalg.norm(got - src_t) /
                        torch.linalg.norm(src_t).clamp_min(1e-12))
            cos = float(torch.nn.functional.cosine_similarity(
                got.flatten().unsqueeze(0), src_t.flatten().unsqueeze(0)).item())
            results.append({"param": src, "expert": eidx,
                            "rel_fro_err": round(rel, 6),
                            "cosine": round(cos, 6)})
            log(f"  {src} expert{eidx}: rel_fro_err={rel:.4f} cosine={cos:.5f}")

    return {"comparisons": results}


def main() -> None:
    setup_stack()
    OUT.mkdir(parents=True, exist_ok=True)
    log(f"disk free on /kaggle/working: {disk_free_gb():.1f} GB")
    artifact = fetch_artifact()
    log(f"disk free after artifact download: {disk_free_gb():.1f} GB")

    manifest = json.loads((artifact / "manifest.json").read_text())
    log(f"artifact totals: {json.dumps(manifest['totals'], indent=1)}")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(artifact))
    log(f"tokenizer loaded: {type(tokenizer).__name__}")

    model, stats = load_littlebit_model(artifact)

    prompts = [
        "The capital of France is",
        "In 1969, humans first landed on the",
        "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    ]
    samples = generate(model, tokenizer, prompts)
    (OUT / "samples.txt").write_text("\n\n".join(samples))

    quality = compare_against_source(model, artifact, sample=2)

    report = {
        "artifact": str(artifact),
        "manifest_totals": manifest["totals"],
        "install_stats": stats,
        "samples": samples,
        "quality_vs_source": quality,
        "torch": torch.__version__,
        "device": str(next(model.parameters()).device),
    }
    (OUT / "eval_report.json").write_text(json.dumps(report, indent=2))
    log(f"report written to {OUT / 'eval_report.json'}")
    print("\nEVAL_DONE", flush=True)


if __name__ == "__main__":
    main()

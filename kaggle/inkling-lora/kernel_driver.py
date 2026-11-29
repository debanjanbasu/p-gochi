"""Kaggle kernel: train a system-1 LoRA adapter on the compressed
Inkling-2-Mini (v4) model and emit it in the gochi-lora-v1 format.

Runs on 2x T4 (32 GB VRAM).  The base model is loaded from the HuggingFace
source checkpoint with its native modelopt NVFP4/MXFP8 quantization, frozen.
PEFT adds rank-r LoRA to the dense attention projections of every layer;
only those train.  The MoE experts are never dequantized into a dense stack,
so the base stays in its quantized form throughout.

Outputs (written to /kaggle/working/output):
  adapter.json         gochi-lora-v1 manifest
  adapter.safetensors  F32 lora_a / lora_b factors
  train_log.json       loss curve + config

The trainer logic lives in train_lora.py (inlined into kernel.py by
build_kernel.py, same as the other kernels in this repo).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "output"
SRC = os.environ.get("LB_SRC", "/tmp/inkling_src")


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def ensure_source() -> Path:
    """Download the HF source checkpoint if not already present."""
    p = Path(SRC)
    if (p / "config.json").is_file():
        return p
    from huggingface_hub import snapshot_download
    log(f"downloading thinkingmachines/Inkling-2-Mini to {p}")
    snapshot_download("thinkingmachines/Inkling-2-Mini", local_dir=str(p))
    return p


def setup_stack() -> None:
    import subprocess
    log("installing the ML stack pinned to transformers 5.24.1 (has inkling2_loop)")
    # Kaggle images ship a transformers that is either older than inkling2_loop
    # or newer and moved it; pin exactly the version that has the module.
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.24.1", "accelerate", "peft", "datasets",
                    "safetensors", "huggingface_hub", "packaging"],
                   check=True)
    import transformers
    log(f"transformers {transformers.__version__}")
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (  # noqa: F401
        Inkling2LoopForConditionalGeneration,
    )
    log("inkling2_loop module present")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_stack()
    src = ensure_source()
    log(f"source at {src}")

    import train_lora  # inlined module
    sys.argv = [
        "train_lora.py",
        "--model", str(src),
        "--out", str(OUT),
        "--rank", os.environ.get("LB_RANK", "16"),
        "--alpha", os.environ.get("LB_ALPHA", "32"),
        "--max-steps", os.environ.get("LB_STEPS", "300"),
        "--seq-len", os.environ.get("LB_SEQ", "512"),
        "--lr", os.environ.get("LB_LR", "1e-4"),
        "--corpus", os.environ.get("LB_CORPUS", "wikitext"),
        "--max-samples", os.environ.get("LB_SAMPLES", "128"),
        "--layers", os.environ.get("LB_LAYERS", "all"),
    ]
    log(f"training with args: {' '.join(sys.argv[1:])}")
    train_lora.main()

    log("done")
    for f in sorted(OUT.iterdir()):
        log(f"  {f.name}: {f.stat().st_size} bytes")


if __name__ == "__main__":
    main()

"""Kaggle kernel (2x T4): train a system-1 LoRA adapter on the **compressed**
Inkling-2-Mini v4 artifact and emit it in the gochi-lora-v1 format.

The base model is built from the published v4 dataset
(/kaggle/input/littlebit2-inkling2mini-v4) via v4_artifact.py: HF meta skeleton
+ dequantized dense NVFP4 weights + on-demand intN expert decoders.  The HF
source checkpoint is never downloaded or loaded, so the modelopt-quantization
backprop problem does not apply.  LoRA (rank r, alpha) is attached to the
attention projection `linear` modules; only those train.

GPU: the text stack + lm_head move to cuda (device_map balance across 2 T4s);
the vision tower stays on meta (text-only).  Experts decode on the fly on GPU.

Outputs to /kaggle/working/output:
  adapter.json, adapter.safetensors, train_log.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "output"
# Kaggle mounts dataset_sources under /kaggle/input/<slug>
ARTIFACT = Path(os.environ.get(
    "LB_ARTIFACT",
    "/kaggle/input/littlebit2-inkling2mini-v4",
))


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def setup_stack() -> None:
    import subprocess
    log("installing the ML stack")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "transformers==5.24.1", "accelerate", "peft", "datasets",
                    "safetensors", "huggingface_hub", "packaging", "zstandard"],
                   check=True)
    import torch
    log(f"torch {torch.__version__} cuda={torch.cuda.is_available()} "
        f"devices={torch.cuda.device_count()}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_stack()
    if not (ARTIFACT / "config.json").is_file():
        raise SystemExit(f"v4 artifact not found at {ARTIFACT}")
    log(f"v4 artifact at {ARTIFACT}")

    import train_lora  # inlined module (same directory)
    sys.argv = [
        "train_lora.py",
        "--artifact", str(ARTIFACT),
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
    log(f"training: {' '.join(sys.argv[1:])}")
    train_lora.main()

    log("done")
    for f in sorted(OUT.iterdir()):
        log(f"  {f.name}: {f.stat().st_size} bytes")


if __name__ == "__main__":
    main()

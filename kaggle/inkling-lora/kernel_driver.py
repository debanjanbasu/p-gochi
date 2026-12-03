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
def find_artifact() -> Path:
    """Locate the v4 dataset anywhere under /kaggle/input (Kaggle nests dataset
    contents, e.g. /kaggle/input/<slug>/output/... or deeper)."""
    base = Path(os.environ.get("LB_ARTIFACT", ""))
    if base and (base / "config.json").is_file():
        return base
    inp = Path("/kaggle/input")
    if inp.is_dir():
        for d in sorted(inp.rglob("config.json")):
            parent = d.parent
            if (parent / "manifest.json").is_file() or (parent / "model.safetensors.index.json").is_file():
                return parent
        # looser: any dir with config.json + a hybrid shard
        for d in sorted(inp.rglob("config.json")):
            if any((d.parent).glob("hybrid-*.safetensors.zst")):
                return d.parent
    raise SystemExit("v4 artifact dataset not found under /kaggle/input; list /kaggle/input to debug")


ARTIFACT = find_artifact()


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def setup_stack() -> None:
    """Install the exact transformers that has `inkling2_loop`, and make the
    import robust: Kaggle's python3.13 image may refuse transformers 5.24.1
    (it predates 3.13 support), so if the pinned install fails or the module
    is still missing, vendor the single modeling file from the local checkout
    (it is self-contained) into a shim package."""
    import subprocess
    log("installing the ML stack (transformers==5.24.1 first)")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "transformers==5.24.1", "accelerate", "peft==0.22.0", "datasets",
                        "safetensors", "huggingface_hub", "packaging", "zstandard"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        log("pinned transformers install failed; falling back to unpinned:")
        log(r.stderr[-500:])
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "transformers", "accelerate", "peft==0.22.0", "datasets",
                        "safetensors", "huggingface_hub", "packaging", "zstandard"],
                       check=True)
    try:
        import transformers  # noqa: F401
        from transformers.models.inkling2_loop.modeling_inkling2_loop import (  # noqa: F401
            Inkling2LoopForConditionalGeneration,
        )
        log(f"inkling2_loop import OK (transformers {transformers.__version__})")
    except Exception as e:
        log(f"inkling2_loop still missing ({e}); vendoring the modeling file")
        _vendor_inkling2_loop()
    # PEFT 5.x dispatches to torchao if it is installed; Kaggle ships an
    # incompatible torchao 0.10.0 that makes is_torchao_available() raise.
    # torchao is not needed for plain nn.Linear LoRA targets — remove it.
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
                   capture_output=True)
    import torch
    log(f"torch {torch.__version__} cuda={torch.cuda.is_available()} "
        f"devices={torch.cuda.device_count()}")


def _vendor_inkling2_loop() -> None:
    """Copy the local modeling_inkling2_loop.py (+ its config) into the
    installed transformers package so `transformers.models.inkling2_loop`
    resolves.  The file is self-contained (imports only from transformers)."""
    import importlib.util
    import transformers
    import shutil
    here = Path(__file__).resolve().parent
    # the repo's venv has transformers 5.24.1 with the file; but on Kaggle we
    # don't have the repo.  Instead, fetch the file from the pinned GitHub tag.
    import urllib.request
    base = "https://raw.githubusercontent.com/huggingface/transformers/v5.24.1/src/transformers/models/inkling2_loop/"
    pkg = Path(transformers.__file__).resolve().parent / "models" / "inkling2_loop"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(
        "from .modeling_inkling2_loop import *\nfrom .configuration_inkling2_loop import *\n")
    for fn in ("modeling_inkling2_loop.py", "configuration_inkling2_loop.py"):
        urllib.request.urlretrieve(base + fn, pkg / fn)
    # register in models/__init__ lazily: transformers uses lazy module loading,
    # so dropping the package dir is enough for `from transformers.models.X import Y`.
    log(f"vendored inkling2_loop into {pkg}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_stack()
    if not (ARTIFACT / "config.json").is_file():
        raise SystemExit(f"v4 artifact not found at {ARTIFACT}")
    log(f"v4 artifact at {ARTIFACT}")

    sys.argv = [
        "train_lora.py",
        "--artifact", str(ARTIFACT),
        "--out", str(OUT),
        "--rank", os.environ.get("LB_RANK", "16"),
        "--alpha", os.environ.get("LB_ALPHA", "32"),
        "--max-steps", os.environ.get("LB_STEPS", "300"),
        "--seq-len", os.environ.get("LB_SEQ", "512"),
        "--lr", os.environ.get("LB_LR", "1e-4"),
        "--corpus", os.environ.get("LB_CORPUS", "jev"),
        "--max-samples", os.environ.get("LB_SAMPLES", "2048"),
        "--layers", os.environ.get("LB_LAYERS", "all"),
    ]
    log(f"training: {' '.join(sys.argv[1:])}")
    train_main()  # inlined from train_lora.py

    log("done")
    for f in sorted(OUT.iterdir()):
        log(f"  {f.name}: {f.stat().st_size} bytes")


if __name__ == "__main__":
    main()

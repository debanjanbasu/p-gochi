"""Kaggle kernel: train a system-1 LoRA adapter on the compressed
Inkling-2-Mini (v4) model.  See kaggle/inkling-lora/ in the repo.
"""

import sys as _sys
_sys.modules.setdefault("train_lora", _sys.modules[__name__])

# ---- inlined train_lora.py ----
"""Train a system-1 LoRA adapter for the compressed Inkling-2-Mini artifact.

The adapter targets the **dense attention projections** of the text model —
the modules the Rust engine's `LoraSlot` mapping understands.  MoE experts
stay frozen at their source quantization (they dominate the parameter count
and are not LoRA targets here).

Output format is the `gochi-lora-v1` contract consumed by
`gochi-engine/src/lora.rs`:

  <out>/adapter.json         manifest (format, base_model, alpha, r, targets[])
  <out>/adapter.safetensors  F32 tensors `lora.<module>.lora_a` [rank, in]
                             and `lora.<module>.lora_b` [out, rank]

Manifest `targets[].tensor` uses **source-model** names
(`model.llm.layers.<L>.attn.wq_du.weight`), which the engine maps to its
slots; safetensors keys use `lora.*` to avoid colliding with the base model.

HF module path -> source tensor name mapping (transformers 5.24 Inkling2Loop):
  layers.<L>.self_attn.q_proj.linear   -> model.llm.layers.<L>.attn.wq_du.weight
  layers.<L>.self_attn.k_proj.linear   -> model.llm.layers.<L>.attn.wk_dv.weight
  layers.<L>.self_attn.v_proj.linear   -> model.llm.layers.<L>.attn.wv_dv.weight
  layers.<L>.self_attn.o_proj.linear   -> model.llm.layers.<L>.attn.wo_ud.weight
  layers.<L>.self_attn.o_proj.gate_proj-> model.llm.layers.<L>.attn.gate_attn.weight
  layers.<L>.self_attn.relative_position_bias.linear -> ...attn.wr_du.weight
  layers.<L>.mlp.gate.linear           -> model.llm.layers.<L>.mlp.gate.weight

Usage:
    python train_lora.py --model /tmp/inkling_probe_src --out /tmp/lora_out \
        --rank 16 --alpha 32 --max-steps 200 --seq-len 256 --corpus wikitext
"""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

ADAPTER_FORMAT = "gochi-lora-v1"

# hf module suffix (relative to layers.<L>.) -> source tensor suffix
# Each entry: (hf_suffix, source_suffix)
TARGET_MAP = [
    ("self_attn.q_proj.linear", "attn.wq_du.weight"),
    ("self_attn.k_proj.linear", "attn.wk_dv.weight"),
    ("self_attn.v_proj.linear", "attn.wv_dv.weight"),
    ("self_attn.o_proj.linear", "attn.wo_ud.weight"),
    ("self_attn.o_proj.gate_proj", "attn.gate_attn.weight"),
    ("self_attn.relative_position_bias.linear", "attn.wr_du.weight"),
    ("mlp.gate.linear", "mlp.gate.weight"),
]


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def load_corpus(name: str, tokenizer, max_samples: int, seq_len: int) -> list[torch.Tensor]:
    if name == "wikitext":
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        texts = [t for t in ds["text"] if len(t.strip()) > 50][: max_samples * 4]
    else:
        texts = [l.strip() for l in Path(name).read_text().splitlines() if len(l.strip()) > 50]
    blob = "\n\n".join(texts)
    ids = tokenizer(blob, return_tensors="pt").input_ids[0]
    blocks = []
    for i in range(0, len(ids) - seq_len, seq_len):
        blocks.append(ids[i : i + seq_len])
        if len(blocks) >= max_samples:
            break
    return blocks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/tmp/inkling_probe_src")
    ap.add_argument("--out", default="/tmp/lora_out")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--corpus", default="wikitext")
    ap.add_argument("--max-samples", type=int, default=64)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForConditionalGeneration,
    )
    from peft import LoraConfig, get_peft_model, TaskType

    log(f"loading tokenizer from {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)

    log("loading model (native modelopt NVFP4/MXFP8 quantization, frozen base)")
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="auto" if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )
    n_layers = model.config.text_config.num_hidden_layers
    if args.layers == "all":
        layer_ids = list(range(n_layers))
    else:
        layer_ids = [int(x) for x in args.layers.split(",")]
    log(f"adapting layers: {layer_ids}")

    # PEFT target module *leaf* names.  PEFT matches by suffix, so use the
    # leaf `linear` / `gate_proj` of the projection wrappers.
    target_leaves = ["linear", "gate_proj"]  # leaf names of the projection wrappers
    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.0,
        target_modules=list(target_leaves),
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    blocks = load_corpus(args.corpus, tok, args.max_samples, args.seq_len)
    log(f"corpus: {len(blocks)} blocks of {args.seq_len} tokens")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    model.train()
    step = 0
    t0 = time.time()
    for blk in blocks:
        if step >= args.max_steps:
            break
        ids = blk.unsqueeze(0).to(model.device)
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        step += 1
        if step % 10 == 0:
            log(f"step {step}/{args.max_steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
    log(f"training done after {step} steps")

    # ---- export in gochi-lora-v1 format -----------------------------------
    state = model.get_peft_model_state_dict()
    # state keys look like: base_model.model.model.llm.layers.6.self_attn.q_proj.linear.lora_A.weight
    tensors: dict[str, torch.Tensor] = {}
    targets: list[dict] = []
    for key, t in state.items():
        m = key
        for pre in ("base_model.model.", "base_model."):
            if m.startswith(pre):
                m = m[len(pre):]
                break
        assert m.endswith(".lora_A.weight") or m.endswith(".lora_B.weight"), m
        kind = "lora_a" if m.endswith("lora_A.weight") else "lora_b"
        module = m[: -len(".lora_A.weight")]
        # module like: model.llm.layers.6.self_attn.q_proj.linear
        mm = re_match = module
        layer = None
        if "layers." in mm:
            layer = int(mm.split("layers.", 1)[1].split(".", 1)[0])
        if layer is not None and layer not in layer_ids:
            continue
        # map hf module -> source tensor
        rel = mm.split("layers.", 1)[1] if "layers." in mm else ""
        rel = rel.split(".", 1)[1] if "." in rel else rel  # drop layer id
        src_suffix = None
        for hf_suf, src_suf in TARGET_MAP:
            if rel == hf_suf or rel.endswith("." + hf_suf):
                src_suffix = src_suf
                break
        if src_suffix is None:
            continue
        src_tensor = f"model.llm.layers.{layer}.{src_suffix}"
        safe = "lora." + module.replace(".", "_") + f".{kind}"
        tensors[safe] = t.detach().to(torch.float32).contiguous()
        targets.append((src_tensor, kind, safe, t.shape))
    # pair a/b per source tensor
    by_src: dict[str, dict] = {}
    for src_tensor, kind, safe, shape in targets:
        e = by_src.setdefault(src_tensor, {"tensor": src_tensor, "alpha": args.alpha})
        if kind == "lora_a":
            e["rank"], e["in_features"] = int(shape[0]), int(shape[1])
            e["lora_a"] = safe
        else:
            e["out_features"], e["rank_b"] = int(shape[0]), int(shape[1])
            e["lora_b"] = safe
    manifest_targets = []
    for src_tensor, e in sorted(by_src.items()):
        rank = e.get("rank", e.get("rank_b"))
        manifest_targets.append({
            "tensor": src_tensor,
            "rank": int(rank),
            "alpha": float(args.alpha),
            "lora_a": e["lora_a"],
            "lora_b": e["lora_b"],
        })
    manifest = {
        "format": ADAPTER_FORMAT,
        "base_model": "thinkingmachines/Inkling-2-Mini (v4 compressed artifact)",
        "alpha": float(args.alpha),
        "r": int(args.rank),
        "targets": manifest_targets,
    }
    keep = {t["lora_a"] for t in manifest_targets} | {t["lora_b"] for t in manifest_targets}
    (out / "adapter.json").write_text(json.dumps(manifest, indent=1))
    save_file({k: v for k, v in tensors.items() if k in keep}, str(out / "adapter.safetensors"))
    nbytes = sum(v.numel() * 4 for k, v in tensors.items() if k in keep)
    log(f"wrote {out}/adapter.json ({len(manifest_targets)} targets) "
        f"and adapter.safetensors ({nbytes / 1e6:.1f} MB f32)")


if __name__ == "__main__":
    main()

# ---- inlined kernel_driver.py ----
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

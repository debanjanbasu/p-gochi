"""Evaluate the LittleBit-2 compressed Inkling-2-Mini against official benchmarks.

Pipeline:
1. Load the packed artifact (U/V int32 words + BF16 scale vectors) from
   `/kaggle/working/output` (uploaded as a Kaggle dataset) or re-derive it.
2. Reconstruct full weights: `W[o,i] = u1[o] * Σ_k U[o,k]·g[k]·V[k,i] · v2[i]`
   with `g = v1 ⊙ u2` (exact LittleBit forward as one matrix product).
3. Load into `Inkling2LoopForConditionalGeneration` (transformers git-main,
   the first version registering `inkling2_loop`).
4. Run lm-eval on the official Inkling-2-Mini suite subset that fits a T4
   session: mmlu (5-shot, cloze), arc_challenge, hellaswag, winogrande,
   piqa, boolq — the same tasks the oMLX/third-party index scores MMLU 82.6.
5. Write `eval_results.json` to /kaggle/working for comparison against:
   - published original: MMLU 82.6 (oMLX M5 Ultra)
   - DeepSWE v2: +6.0pp vs Qwen3.8-27B (per TM's card)

Peak memory: reconstruction is streamed per-tensor; the largest is the embed
(201024×2304 fp32 ≈ 1.85 GB) — well inside a T4's 16 GB.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "output"
ARTIFACT_DIR = Path("/kaggle/input/littlebit2-inkling2mini")  # attached dataset mount


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def setup() -> None:
    log("installing transformers git-main (inkling2_loop) + lm-eval + kagglehub")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "git+https://github.com/huggingface/transformers.git",
                    "lm-eval", "accelerate", "sentencepiece",
                    "safetensors", "huggingface_hub", "zstd", "kagglehub"],
                   check=True)


def reconstruct_weight(entry_name: str, artifact) -> "torch.Tensor":
    """Rebuild full weight(s) from packed factors + scales.

    2-D `[out, in]` for dense weights; 3-D `[E, out, in]` for MoE expert stacks.
    """
    import torch
    import numpy as np

    u_shape = artifact.shape_tensor(f"{entry_name}.U_shape")
    v_shape = artifact.shape_tensor(f"{entry_name}.V_shape")

    def words_u4(name: str):
        return np.frombuffer(artifact.packed_words(name), dtype="<i4")

    def unpack_words(packed_flat: "np.ndarray", n_cols: int) -> "np.ndarray":
        """Decode binary_packer's lsb-first int32 words into a {-1,+1} float32
        matrix of shape [rows, n_cols] (padding bits trimmed)."""
        import torch
        p = torch.from_numpy(packed_flat.astype(np.int32))
        shifts = torch.arange(32, dtype=torch.int32)
        bits = (p.unsqueeze(-1) >> shifts) & 1          # [rows, words, 32]
        u = bits.reshape(p.shape[0], -1)[:, :n_cols].numpy()
        return (1 - 2 * u.astype(np.float32))

    if len(u_shape) == 3:
        # MoE: [E, out, latent] / [E, latent, in]
        experts, out_f, latent = u_shape
        in_f = v_shape[2]
        u4 = words_u4(f"{entry_name}.U_packed").reshape(experts, out_f, -1)
        v4 = words_u4(f"{entry_name}.V_packed").reshape(experts, latent, -1)
        u_sign = np.stack([unpack_words(u4[e].reshape(-1), latent)
                           for e in range(experts)])
        v_sign = np.stack([unpack_words(v4[e].reshape(-1), in_f)
                           for e in range(experts)])
    else:
        out_f, latent = u_shape
        in_f = v_shape[1]
        u4 = words_u4(f"{entry_name}.U_packed").reshape(out_f, -1)
        v4 = words_u4(f"{entry_name}.V_packed").reshape(latent, -1)
        u_sign = unpack_words(u4.reshape(-1), latent)   # [out, latent]
        v_sign = unpack_words(v4.reshape(-1), in_f)     # [latent, in]

    def bf16vec(name: str):
        raw = artifact.bf16_bytes(name)
        return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone().float().numpy()

    u1 = bf16vec(f"{entry_name}.u1")
    u2 = bf16vec(f"{entry_name}.u2")
    v1 = bf16vec(f"{entry_name}.v1")
    v2 = bf16vec(f"{entry_name}.v2")
    g = v1 * u2

    if len(u_shape) == 3:
        w_list = []
        for e in range(u_shape[0]):
            ug = torch.from_numpy(u_sign[e] * g[e])        # [out, latent]
            we = ug @ torch.from_numpy(v_sign[e])           # [out, in]
            we = we * torch.from_numpy(u1[e]).unsqueeze(1) * torch.from_numpy(v2[e]).unsqueeze(0)
            w_list.append(we)
        return torch.stack(w_list, dim=0)

    ug = torch.from_numpy(u_sign * g)                      # [out, latent]
    w = ug @ torch.from_numpy(v_sign)                       # [out, in]
    return w * torch.from_numpy(u1).unsqueeze(1) * torch.from_numpy(v2).unsqueeze(0)


def main() -> None:
    setup()
    import torch
    from safetensors.torch import save_file

    log(f"torch={torch.__version__} cuda={torch.cuda.is_available()}")
    OUT.mkdir(parents=True, exist_ok=True)

    # Locate artifact: scan /kaggle/input recursively (dataset mount slugs vary).
    artifact_path = None
    input_root = Path("/kaggle/input")
    if input_root.is_dir():
        for p in input_root.rglob("littlebit-00001.safetensors"):
            artifact_path = p.parent
            log(f"artifact found at {artifact_path}")
            break
    if artifact_path is None:
        # Fall back: download the dataset directly via the hub.
        log("artifact not mounted; downloading from Kaggle dataset")
        import kagglehub
        ds = kagglehub.dataset_download("debanjanbasuaus/littlebit2-inkling2mini")
        artifact_path = Path(ds)
        log(f"downloaded dataset to {artifact_path}")

    # Self-contained artifact loader (no LittleBit repo needed for eval).
    from safetensors import safe_open

    class LocalArtifact:
        def __init__(self, path: Path):
            self._f = safe_open(str(path), framework="pt", device="cpu")

        def shape_tensor(self, name):
            return list(self._f.get_slice(name).get_shape())

        def packed_words(self, name):
            return self._f.get_tensor(name).numpy().tobytes()

        def bf16_bytes(self, name):
            return self._f.get_tensor(name).view(torch.uint8).numpy().tobytes()

    artifact = LocalArtifact(artifact_path / "littlebit-00001.safetensors")

    # Reconstruct per-tensor and write as a single HF-loadable safetensors file
    # using the Inkling-2-Mini source config's tensor names.
    log("reconstructing full weights from packed factors")
    recon: dict[str, "torch.Tensor"] = {}
    import urllib.request
    index = json.load(urllib.request.urlopen(
        "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/model.safetensors.index.json",
        timeout=60))
    src_names = sorted(set(index["weight_map"]))
    # The compressor stored the main shard's tensors under their source names
    # verbatim and the mtp shard's tensors under bare names (no prefix strip
    # was applied). Match source names directly against the artifact keys.
    quantized = {}  # source name -> artifact entry name
    for name in src_names:
        if (f"{name}.U_packed" in artifact._f.keys()
                and f"{name}.U_shape" in artifact._f.keys()):
            # Only 2-D or 3-D factorized tensors are quantized; skip odd shapes.
            if len(artifact.shape_tensor(f"{name}.U_shape")) in (2, 3):
                quantized[name] = name
    log(f"source tensors: {len(src_names)}, quantized: {len(quantized)}")
    if len(quantized) == 0:
        raise RuntimeError("no quantized tensors matched; artifact/source naming mismatch")

    # Download the original shard once (19.5 GB) to supply non-quantized tensors
    # verbatim and the config/tokenizer for the HF model class.
    from huggingface_hub import hf_hub_download
    t0 = time.time()
    for fname in ["model-00001-of-00001.safetensors", "mtp.safetensors",
                  "config.json", "generation_config.json", "tokenizer.json",
                  "tokenizer_config.json", "chat_template.jinja",
                  "special_tokens_map.json", "processor_config.json",
                  "model.safetensors.index.json", "tiktoken/tokenizer.model"]:
        try:
            hf_hub_download("thinkingmachines/Inkling-2-Mini", fname,
                            local_dir="/tmp/src")
        except Exception as exc:
            log(f"optional file missing ({fname}): {exc!r}")
    log(f"source download: {time.time()-t0:.0f}s")

    src_path = Path("/tmp/src/model-00001-of-00001.safetensors")
    src_f = safe_open(str(src_path), framework="pt", device="cpu")

    # Stream reconstruction into shard files with bounded memory: the full
    # model does not fit in RAM at once (19.5 GB bf16 on a ~13 GB box).
    shard_bytes_limit = 1_500_000_000
    recon: dict[str, "torch.Tensor"] = {}
    recon_bytes = 0
    shard_no = 1
    weight_map: dict[str, str] = {}
    total_size = 0

    def flush_recon() -> None:
        nonlocal recon, recon_bytes, shard_no
        if not recon:
            return
        fname = f"reconstructed-{shard_no:05d}.safetensors"
        save_file(recon, str(OUT / fname), metadata={"format": "pt"})
        log(f"wrote {fname} ({recon_bytes/1e9:.2f} GB, {len(recon)} tensors)")
        for k in recon:
            weight_map[k] = fname
            total_size += recon[k].numel() * recon[k].element_size()
        recon = {}
        recon_bytes = 0
        shard_no += 1

    for name in src_names:
        if name in quantized:
            t = reconstruct_weight(quantized[name], artifact).to(torch.bfloat16)
        else:
            t = src_f.get_tensor(name).to(torch.bfloat16)
        recon[name] = t
        recon_bytes += t.numel() * t.element_size()
        del t
        if recon_bytes >= shard_bytes_limit:
            flush_recon()
    flush_recon()
    log(f"reconstructed {len(weight_map)} tensors in {shard_no-1} shards")
    (OUT / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_size},
                    "weight_map": weight_map}, indent=2))

    # Copy the source config (transforms git-main loads inkling2_loop natively).
    for f in ["config.json", "generation_config.json", "tokenizer.json",
              "tokenizer_config.json", "chat_template.jinja",
              "special_tokens_map.json", "processor_config.json"]:
        src_f = Path("/tmp/src") / f
        if src_f.is_file():
            shutil.copy(src_f, OUT / f)
        else:
            log(f"skipping missing {f}")
    # Run lm-eval via model-object API (avoids CLI device_map ambiguity).
    log("loading model into accelerate + bitsandbytes 8-bit for eval")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lm_eval.api.model import HFLM
    from lm_eval import evaluator

    model = AutoModelForCausalLM.from_pretrained(
        OUT,
        load_in_8bit=True,
        device_map="auto",
        trust_remote_code=True,
    )
    tok = AutoTokenizer.from_pretrained(OUT, trust_remote_code=True)
    hflm = HFLM(pretrained=model, tokenizer=tok, batch_size=8)
    log(f"model loaded: {sum(p.numel() for p in model.parameters())/1e9:.1f}B params")

    tasks = ["mmlu", "arc_challenge", "hellaswag", "winogrande", "piqa", "boolq"]
    results = evaluator.simple_evaluate(
        model=hflm,
        tasks=tasks,
        num_fewshot=5,
        batch_size=8,
    )
    log(json.dumps(results.get("results", {}), indent=2)[:2000])
    (OUT / "eval_results.json").write_text(json.dumps(results, indent=2))
    log("evaluation complete")


if __name__ == "__main__":
    main()

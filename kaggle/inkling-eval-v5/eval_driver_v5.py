"""Kaggle kernel: evaluate the published **v5 hybrid** Inkling-2-Mini artifact
(debanjanbasuaus/littlebit2-inkling2mini-v5).

The v5 artifact stores one integer code per BYTE (group 128) instead of
bit-packing the row (group 64); the loader reads the layout from the
artifact's `<bank>.expert_meta` tensor.

Pipeline:
  1. build the HF skeleton from the compressed artifact via the shared
     loader (dense NVFP4 dequant + on-demand intN expert decoders, GPU-side),
  2. generate from a few prompts (quality smoke),
  3. compare decoded experts + dense matrices against the real
     thinkingmachines/Inkling-2-Mini source via HTTP Range (never downloads
     the 19.5 GB source; only the tensors needed),
  4. write eval_report.json.

Reuses kaggle/inkling-lora/v4_artifact.py (inlined by build_kernel.py).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

WORK = Path("/kaggle/working")
OUT = WORK / "output"


def find_artifact() -> Path:
    """Locate the v5 dataset anywhere under /kaggle/input (Kaggle nests
    dataset contents, e.g. /kaggle/input/<slug>/output/...)."""
    inp = Path("/kaggle/input")
    for d in sorted(inp.rglob("config.json")):
        parent = d.parent
        if (parent / "manifest.json").is_file() or (parent / "model.safetensors.index.json").is_file():
            return parent
    for d in sorted(inp.rglob("config.json")):
        if any((d.parent).glob("hybrid-*.safetensors.zst")):
            return d.parent
    raise SystemExit("v5 artifact dataset not found under /kaggle/input")


ARTIFACT = find_artifact()


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def setup_stack() -> None:
    """Same pinned-install + vendoring as the LoRA kernel."""
    import subprocess
    log("installing the ML stack (transformers==5.24.1 first)")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "transformers==5.24.1", "accelerate", "datasets",
                        "safetensors", "huggingface_hub", "packaging", "zstandard"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        log("pinned transformers install failed; falling back to unpinned:")
        log(r.stderr[-500:])
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        "transformers", "accelerate", "datasets",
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
    import torch
    log(f"torch {torch.__version__} cuda={torch.cuda.is_available()} "
        f"devices={torch.cuda.device_count()}")


def _vendor_inkling2_loop() -> None:
    import urllib.request
    import transformers
    base = ("https://raw.githubusercontent.com/huggingface/transformers/"
            "v5.24.1/src/transformers/models/inkling2_loop/")
    pkg = Path(transformers.__file__).resolve().parent / "models" / "inkling2_loop"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(
        "from .modeling_inkling2_loop import *\nfrom .configuration_inkling2_loop import *\n")
    for fn in ("modeling_inkling2_loop.py", "configuration_inkling2_loop.py"):
        urllib.request.urlretrieve(base + fn, pkg / fn)
    log(f"vendored inkling2_loop into {pkg}")


def _http_range(url: str, start: int, end: int) -> bytes:
    import urllib.request
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def _remote_safetensors_header(url: str) -> tuple[dict, int]:
    n = int.from_bytes(_http_range(url, 0, 7), "little")
    header = json.loads(_http_range(url, 8, 8 + n - 1))
    return header, 8 + n


def _remote_tensor(url: str, header: dict, data_start: int, name: str) -> "torch.Tensor":
    import torch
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


# ---- source-checkpoint expert decoders (from inkling_dequant.py) ----------
# The published thinkingmachines/Inkling-2-Mini stores routed experts as
# NVFP4 (layers 0-19) or MXFP8 (layers 20-23).

FP4_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
NVFP4_DENOMINATOR = 2688.0
UE8M0_BIAS = 127


def decode_nvfp4_experts(codes_u8, block_scale, amax,
                         denominator: float = NVFP4_DENOMINATOR):
    import torch
    device = codes_u8.device
    e, rows, half = codes_u8.shape
    table = torch.tensor(FP4_E2M1, device=device, dtype=torch.float32)
    lo = table[(codes_u8 & 0x0F).long()]
    hi = table[(codes_u8 >> 4).long()]
    vals = torch.stack((lo, hi), dim=-1).reshape(e, rows, half * 2)
    scales = block_scale.to(torch.float32)
    scales = scales.repeat_interleave(16, dim=-1)[..., : vals.shape[-1]]
    global_scale = (amax.to(torch.float32) / denominator).reshape(e, 1, 1)
    return vals * scales * global_scale


def decode_mxfp8_experts(weights_f8, scale_u8):
    import torch
    vals = weights_f8.to(torch.float32)
    exp = scale_u8.to(torch.int32)
    scales = torch.pow(torch.tensor(2.0, device=vals.device, dtype=torch.float32),
                       (exp - UE8M0_BIAS).to(torch.float32))
    scales = scales.repeat_interleave(32, dim=-1)[..., : vals.shape[-1]]
    return vals * scales


def load_model(artifact: Path):
    """Skeleton + dense NVFP4 install + expert decoders (GPU when available)."""
    import torch
    from transformers import AutoConfig, AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (
        Inkling2LoopForConditionalGeneration,
    )
    import v4_artifact

    tok = AutoTokenizer.from_pretrained(artifact)
    cfg = AutoConfig.from_pretrained(artifact)
    with torch.device("meta"):
        model = Inkling2LoopForConditionalGeneration._from_config(cfg, dtype=torch.bfloat16)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    st = v4_artifact.load_dense_weights(model, artifact, device=None)
    if n_gpu > 1:
        lm = model.model.language_model
        half = len(lm.layers) // 2
        for i, layer in enumerate(lm.layers):
            d = f"cuda:{0 if i < half else 1}"
            for p in layer.parameters(recurse=True):
                if not p.is_meta:
                    p.data = p.data.to(d)
            for b in layer.buffers(recurse=True):
                if not b.is_meta:
                    b.data = b.data.to(d)
    log(f"dense weights installed: {st}")
    se = v4_artifact.install_expert_decoders(model, artifact)
    log(f"expert decoders installed: {se}")
    v4_artifact.materialize_expert_placeholders(model)
    v4_artifact.finalize_dtypes(model)
    # everything non-meta to dev (text stack + head)
    for n, p in model.named_parameters():
        if not p.is_meta:
            p.data = p.data.to(device=dev)
    for n, b in model.named_buffers():
        if not b.is_meta:
            b.data = b.data.to(device=dev)
    model.eval()
    return model, tok


def generate(model, tok, prompts: list[str], max_new_tokens: int = 48) -> list[str]:
    outs = []
    for p in prompts:
        inputs = tok(p, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0], skip_special_tokens=True)
        outs.append(text)
        log(f"PROMPT: {p!r}\nOUTPUT: {text!r}\n")
    return outs


def compare_against_source(artifact: Path, sample_experts: int = 2,
                           sample_dense: int = 3) -> dict:
    """Decode artifact experts + dense matrices, compare with the real source."""
    import torch
    import v4_artifact as v4
    from v4_artifact import decode_nvfp4_dense

    url = ("https://huggingface.co/thinkingmachines/Inkling-2-Mini/"
           "resolve/main/model-00001-of-00001.safetensors")
    log("reading the remote safetensors header via HTTP Range")
    header, data_start = _remote_safetensors_header(url)
    keys = set(header) - {"__metadata__"}
    log(f"remote header: {len(keys)} tensors")

    shards = v4.open_artifact(artifact)
    index = json.loads((artifact / "model.safetensors.index.json").read_text())
    wm = index.get("weight_map", index)

    results = {"experts": [], "dense": []}

    # ---- experts: artifact intN decode vs source NVFP4 decode -------------
    banks = sorted({n[:-len(".expert_codecs")] for n in wm if n.endswith(".expert_codecs")})
    log(f"{len(banks)} expert banks in the artifact")
    for bank in banks[:sample_experts]:
        which = "w13" if bank.endswith("w13_weight") else "w2"
        layer = bank.split(".")[3]
        base = f"model.llm.layers.{layer}.mlp.experts"
        sw, ss, sa, sd = (f"{base}.{which}_weight", f"{base}.{which}_weight_scale",
                          f"{base}.{which}_weight_amax",
                          f"{base}.{which}_weight_outer_scale_denominator")
        if not all(k in keys for k in (sw, ss, sa, sd)):
            results["experts"].append({"param": bank, "error": "source tensors not found"})
            continue
        from v4_artifact import decode_intn_expert
        cc = v4.ExpertCodecs(shards[wm[bank + ".expert_codecs"]], bank, 128)
        log(f"fetching {base}.{which}_weight via HTTP Range")
        decoded_src = decode_nvfp4_experts(
            _remote_tensor(url, header, data_start, sw),
            _remote_tensor(url, header, data_start, ss),
            _remote_tensor(url, header, data_start, sa),
            float(_remote_tensor(url, header, data_start, sd).reshape(-1)[0]))
        rows, cols = decoded_src.shape[1], decoded_src.shape[2]
        for eidx in (0, 64, 127):
            src_t = decoded_src[eidx].to(torch.float32)
            # artifact decode: codes/scale/bias via ShardReader (CPU tensors)
            bits = int(cc.codecs[eidx])
            codes = cc.shard.tensor(f"{cc.bank}.expert{eidx:04d}.codes")
            scale = cc.shard.tensor(f"{cc.bank}.expert{eidx:04d}.scale")
            bias = cc.shard.tensor(f"{cc.bank}.expert{eidx:04d}.bias")
            got = decode_intn_expert(codes, scale, bias, bits, rows, cols,
                                      cc.layout, cc.group).to(torch.float32)
            rel = float(torch.linalg.norm(got - src_t) /
                        torch.linalg.norm(src_t).clamp_min(1e-12))
            cos = float(torch.nn.functional.cosine_similarity(
                got.flatten().unsqueeze(0), src_t.flatten().unsqueeze(0)).item())
            results["experts"].append({"param": bank, "expert": eidx,
                                       "rel_fro_err": round(rel, 6),
                                       "cosine": round(cos, 6)})
            log(f"  {bank} e{eidx}: rel={rel:.4f} cos={cos:.5f}")

    # ---- dense: artifact NVFP4 decode vs source bf16 ----------------------
    dense_names = sorted({k[: -len(".weight.weight")] for k in wm
                          if k.endswith(".weight.weight") and "experts" not in k})
    picked = [n for n in dense_names if n.startswith("model.llm.")][:sample_dense]
    for name in picked:
        src_name = None
        # source checkpoint stores the logical name; try the direct mapping
        cand = name.replace("model.llm.", "model.language_model.")
        for k in (name, cand):
            if k in keys:
                src_name = k
                break
        if src_name is None:
            results["dense"].append({"param": name, "error": "source tensor not found"})
            continue
        codes = shards[wm[name + ".weight.weight"]].tensor(name + ".weight.weight")
        scale = shards[wm[name + ".weight.weight"]].tensor(name + ".weight.weight_scale")
        amax_t = (shards[wm[name + ".weight.weight"]].tensor(name + ".weight.weight_amax")
                  if wm.get(name + ".weight.weight_amax") else None)
        denom_t = (shards[wm[name + ".weight.weight"]].tensor(
                       name + ".weight.weight_outer_scale_denominator")
                   if wm.get(name + ".weight.weight_outer_scale_denominator") else None)
        rows, cols = scale.shape[0], codes.shape[1] * 2
        src_t = _remote_tensor(url, header, data_start, src_name).to(torch.float32)
        # The encoder zero-pads columns to a multiple of 32; trim the
        # decode back to the source's real width.
        got = decode_nvfp4_dense(codes, scale, amax_t, denom_t, rows, cols,
                                 true_cols=src_t.shape[1] if src_t.dim() == 2 else None)
        if tuple(src_t.shape) != tuple(got.shape):
            results["dense"].append({"param": name, "error":
                                     f"shape {tuple(got.shape)} vs {tuple(src_t.shape)}"})
            continue
        rel = float(torch.linalg.norm(got - src_t) /
                    torch.linalg.norm(src_t).clamp_min(1e-12))
        cos = float(torch.nn.functional.cosine_similarity(
            got.flatten().unsqueeze(0), src_t.flatten().unsqueeze(0)).item())
        results["dense"].append({"param": name, "rel_fro_err": round(rel, 6),
                                 "cosine": round(cos, 6)})
        log(f"  dense {name}: rel={rel:.4f} cos={cos:.5f}")

    return results


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_stack()
    log(f"v4 artifact at {ARTIFACT}")

    model, tok = load_model(ARTIFACT)

    prompts = [
        "The capital of France is",
        "In 1969, humans first landed on the",
        "def fibonacci(n):\n    if n < 2:\n        return n\n    return",
    ]
    samples = generate(model, tok, prompts)
    (OUT / "samples.txt").write_text("\n\n".join(samples))

    quality = compare_against_source(ARTIFACT)

    report = {
        "artifact": str(ARTIFACT),
        "samples": samples,
        "quality_vs_source": quality,
        "torch": torch.__version__,
    }
    (OUT / "eval_report.json").write_text(json.dumps(report, indent=2))
    log("report written")
    print("\nEVAL_DONE", flush=True)


if __name__ == "__main__":
    main()

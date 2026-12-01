#!/usr/bin/env python3
"""Generate a tiny v5-format artifact directory for the engine's end-to-end test.

The fixture uses the REAL producer path (`quantize.py::enc_intn` with
`layout='byte'`) and writes the exact metadata the engine reads:
`<base>.expert_meta` = [layout id, group size], `<base>.orig_shape`,
`<base>.expert_codecs`, and the per-expert `.codes` / `.scale` / `.bias`.

The expected decoded values are written next to it as JSON so the Rust test
can compare against the Python encoder's output without depending on Python
at test time.

Usage:
    python make_engine_fixture.py <out_dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from quantize import enc_intn  # noqa: E402

BASE = "model.llm.layers.0.mlp.experts.w13_weight"
ROWS, COLS, BITS, GROUP = 4, 256, 3, 128
LAYOUT_ID = 1  # byte per code


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/v5_engine_fixture")
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(7)
    w = (torch.randn(ROWS, COLS) * 0.02).to(torch.float32)

    parts = enc_intn(w, BITS, GROUP, layout="byte")
    tensors = {
        f"{BASE}.expert0000.codes": parts["codes"].contiguous(),
        f"{BASE}.expert0000.scale": parts["scale"].contiguous(),
        f"{BASE}.expert0000.bias": parts["bias"].contiguous(),
        f"{BASE}.expert_codecs": torch.tensor([BITS], dtype=torch.uint8),
        f"{BASE}.orig_shape": torch.tensor([ROWS, COLS], dtype=torch.long),
        f"{BASE}.expert_meta": torch.tensor([LAYOUT_ID, GROUP], dtype=torch.long),
    }
    save_file(tensors, str(out / "hybrid-00001.safetensors"))

    index = {
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
        "weight_map": {k: "hybrid-00001.safetensors" for k in tensors},
    }
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    manifest = {
        "source_model": "thinkingmachines/Inkling-2-Mini",
        "strategy": "v5 fixture",
        "tensors": {
            BASE: {
                "kind": "intn_experts",
                "shape": [1, ROWS, COLS],
                "bytes_after": sum(t.numel() * t.element_size() for t in tensors.values()),
            }
        },
        "totals": {},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    decoded = (
        parts["codes"].float().reshape(ROWS, COLS // GROUP, GROUP)
        * parts["scale"].float().unsqueeze(-1)
        + parts["bias"].float().unsqueeze(-1)
    ).reshape(ROWS, COLS)
    expected = {
        "rows": ROWS,
        "cols": COLS,
        "bits": BITS,
        "group": GROUP,
        "layout_id": LAYOUT_ID,
        "values": [[round(float(v), 6) for v in row] for row in decoded],
    }
    (out / "expected.json").write_text(json.dumps(expected))
    print(f"wrote fixture to {out}")
    print(f"  codes {tuple(parts['codes'].shape)}  scale {tuple(parts['scale'].shape)}")
    print(f"  first 4 decoded: {expected['values'][0][:4]}")

    # A second artifact, compressed the way compress.py does it: one zstd-22
    # pass over the shard with a TRAINED dictionary, plus the raw dictionary
    # bytes next to it.  This exercises the engine's dict decompression path
    # (Decoder::with_dictionary) and the dictionary's raw-bytes on-disk form.
    import zstandard as zstd

    dict_dir = out / "with_dict"
    dict_dir.mkdir(parents=True, exist_ok=True)
    # train_dictionary needs at least 8 samples with enough total mass
    samples = [
        enc_intn(w, BITS, GROUP, layout="byte")["codes"]
        .contiguous()
        .view(torch.uint8)
        .flatten()
        .numpy()
        .tobytes()
        for _ in range(8)
    ]
    trained = zstd.train_dictionary(1 << 20, samples)
    (dict_dir / "zstd.dict").write_bytes(trained.as_bytes())

    raw_path = dict_dir / "hybrid-00001.safetensors"
    save_file(tensors, str(raw_path))
    raw = raw_path.read_bytes()
    comp = zstd.ZstdCompressor(level=22, dict_data=trained).compress(raw)
    (dict_dir / "hybrid-00001.safetensors.zst").write_bytes(comp)
    raw_path.unlink()
    (dict_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": len(raw)},
        "weight_map": {k: "hybrid-00001.safetensors.zst" for k in tensors},
    }, indent=2))
    (dict_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote dict-compressed fixture to {dict_dir}")
    print(f"  shard raw {len(raw)/1e6:.2f}MB -> zst {len(comp)/1e6:.2f}MB "
          f"(dict {len(trained.as_bytes())}B)")


if __name__ == "__main__":
    main()

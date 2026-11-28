#!/usr/bin/env python3
"""Exercise the REAL compress.main() entry path with no network access.

The synthetic fixture from test_pipeline_local is reused, but instead of
re-implementing the compressor loop this test drives compress.main() itself
with download_file() stubbed out.  That validates:

  * the argparse wiring and every CLI flag the Kaggle kernel passes,
  * the shard streaming loop (download -> decode -> decompose -> write ->
    delete),
  * the index/manifest generation,
  * the in-process entry point pattern used by build_kernel.py.

Run: /tmp/lbv/bin/python kaggle/inkling-compress-gpu/test_entry_path.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    work = Path("/tmp/inkling_entry_test")
    if work.exists():
        shutil.rmtree(work)
    src_dir = work / "src"
    src_dir.mkdir(parents=True)
    out_dir = work / "output"
    out_dir.mkdir(parents=True)

    # reuse the synthetic builder
    tpl = load_mod("ink_tpl", HERE / "test_pipeline_local.py")
    tensors = tpl.build_synthetic(work)
    save_file(tensors, str(src_dir / "model-00001-of-00001.safetensors"))
    (src_dir / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
        "weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors},
    }))
    print(f"synthetic source: {len(tensors)} tensors")

    comp = load_mod("ink_comp", HERE / "compress.py")

    # Point the compressor at the fixture and stub the network.
    comp.WORK = work
    comp.OUT = out_dir
    comp.DL = src_dir

    real_download = comp.download_file

    def fake_download(name: str) -> Path:
        p = src_dir / name
        if p.exists():
            return p
        # aux files are optional; create empty placeholders for the ones the
        # compressor copies so the path is exercised
        if name.endswith((".json", ".txt", ".jinja", ".model")):
            p.write_text("{}")
            return p
        raise FileNotFoundError(name)

    comp.download_file = fake_download
    comp.hf_file_map = lambda: {
        "model-00001-of-00001.safetensors": 1234,
        "config.json": 10,
    }
    comp.download_index = lambda: json.loads(
        (src_dir / "model.safetensors.index.json").read_text())
    comp.setup_stack = lambda: None  # skip the pip install

    # Drive the real main() exactly the way the kernel does.
    sys.argv = ["compress.py", "--eff_bit", "0.1", "--use_itq", "true",
                "--itq_n_iter", "5"]
    comp.main()

    # ---- check the outputs -------------------------------------------------
    man_path = out_dir / "manifest.json"
    idx_path = out_dir / "model.safetensors.index.json"
    assert man_path.exists(), "manifest.json missing"
    assert idx_path.exists(), "artifact index missing"
    man = json.loads(man_path.read_text())
    idx = json.loads(idx_path.read_text())

    print("\n--- entry-path results ---")
    print("artifact shards:", sorted(set(idx["weight_map"].values())))
    print("indexed tensors:", len(idx["weight_map"]))
    print("quantized tensors:", man["totals"]["n_quantized_tensors"])
    print("verbatim tensors:", man["totals"]["n_verbatim_tensors"])
    print("expert tensors:", man["totals"]["n_expert_tensors"])
    print("expert slices:", man["totals"]["n_expert_slices"])
    print("mean rel_fro_err:", man["totals"].get("mean_rel_fro_err"))
    print("mean cosine:", man["totals"].get("mean_cosine"))

    assert man["totals"]["n_quantized_tensors"] > 0, "nothing was quantized"
    assert man["totals"]["n_expert_slices"] > 0, "no expert slices processed"
    assert man["totals"]["n_verbatim_tensors"] > 0, "no verbatim tensors"

    # ---- now run the real verifier against the artifact --------------------
    ver = load_mod("ink_ver", HERE / "verify_artifact.py")
    sys.argv = ["verify_artifact.py",
                "--artifact", str(out_dir),
                "--source-dir", str(src_dir),
                "--source-index", str(src_dir / "model.safetensors.index.json"),
                "--sample", "5"]
    rc = ver.main()
    assert rc == 0, f"verifier returned {rc}"

    print("\nENTRY_PATH_TEST_OK")
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

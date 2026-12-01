#!/usr/bin/env python3
"""Merge the per-layer v5 compression chunks into one artifact.

A full v5 compression needs ~26 h, which is past Kaggle's 12 h GPU
session limit, so the work is split across four kernels by
`--layers`.  Each kernel writes its own shard(s), index and manifest;
this script combines them.

The chunks overlap on the tensors that belong to no transformer layer
(embed, attn_res, ... -- 62 of them).  Those are identical in every
chunk (the same source bytes, the same codec), so the merge keeps the
first chunk's copy and drops the rest.

Usage:
    python merge_chunks.py <out_dir> <chunk_dir> [<chunk_dir> ...]

The chunk directories are the `output/` directories of the four
compressor kernels.  They must already be decompressed to plain
safetensors (see `--zstd` handling below).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path


def load_chunk(d: Path) -> tuple[dict, dict, dict]:
    """Return (index, manifest, tensors) for one chunk directory."""
    index = json.loads((d / "model.safetensors.index.json").read_text())
    manifest = json.loads((d / "manifest.json").read_text())
    return index, manifest, index.get("weight_map", index)


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/v5_merged")
    chunks = [Path(p) for p in sys.argv[2:]]
    if not chunks:
        raise SystemExit("usage: merge_chunks.py <out_dir> <chunk_dir> [...]")
    out.mkdir(parents=True, exist_ok=True)

    merged_index: dict = {"metadata": {"total_size": 0}, "weight_map": {}}
    merged_manifest: dict = {
        "version": 5,
        "recipe": {
            "expert_bits": 3,
            "expert_group": 128,
            "code_layout": "byte",
            "zstd_level": 22,
        },
        "tensors": {},
        "totals": {},
    }
    # Tensors already written, so the shared ones are kept only once.
    written: set[str] = set()
    # The shard file each tensor ended up in.
    tensor_shard: dict[str, str] = {}
    shard_order: list[str] = []

    for ci, d in enumerate(chunks):
        index, manifest, wm = load_chunk(d)
        # Rename this chunk's shards so they do not collide.
        for fname in sorted(set(wm.values())):
            src = d / fname
            if not src.is_file():
                raise SystemExit(f"missing shard {src}")
            dst_name = fname.replace("hybrid-", f"hybrid-c{ci}-")
            shutil.copy2(src, out / dst_name)
            if dst_name not in shard_order:
                shard_order.append(dst_name)

        for name, fname in wm.items():
            dst_name = fname.replace("hybrid-", f"hybrid-c{ci}-")
            if name in written:
                # Shared tensor: keep the first chunk's copy.
                merged_index["weight_map"][name] = tensor_shard[name]
                continue
            written.add(name)
            tensor_shard[name] = dst_name
            merged_index["weight_map"][name] = dst_name
            meta = manifest.get("tensors", {}).get(name)
            if meta is not None:
                merged_manifest["tensors"][name] = meta

        for k, v in manifest.get("totals", {}).items():
            if k in ("cos_min",):
                # A min over chunks: take the smallest.
                merged_manifest["totals"][k] = min(
                    merged_manifest["totals"].get(k, v), v)
            elif k == "cos_mean":
                merged_manifest["totals"][k] = v
            else:
                merged_manifest["totals"][k] = (
                    merged_manifest["totals"].get(k, 0) + v)

    # The index's total_size is the sum of the tensor byte counts.
    total = 0
    for name in merged_index["weight_map"]:
        meta = merged_manifest["tensors"].get(name)
        if meta and "bytes_after" in meta:
            total += int(meta["bytes_after"])
    merged_index["metadata"]["total_size"] = total

    (out / "model.safetensors.index.json").write_text(
        json.dumps(merged_index, indent=2))
    (out / "manifest.json").write_text(json.dumps(merged_manifest, indent=2))
    print(f"merged {len(chunks)} chunks -> {out}")
    print(f"  tensors: {len(merged_index['weight_map'])}")
    print(f"  shards:  {len(shard_order)}")
    for s in shard_order:
        print(f"    {s}  {(out / s).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

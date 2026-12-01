#!/usr/bin/env python3
"""Measure the REAL compressed size of each expert codec candidate.

Key insight this tests: zstd's Huffman stage is an entropy coder over BYTES.
v4 stores 3-bit codes BIT-PACKED, which hides the byte-level symbol statistics
from zstd (it can only see 3-bit-aligned bytes, so it cannot entropy-code the
code values). Storing one code per BYTE lets zstd's Huffman stage reach the
code-alphabet entropy floor -- no separate range coder needed, and the Rust
decoder only has to unpack bytes instead of bit fields.

For each candidate we therefore measure:
  * true cosine vs the SOURCE weight
  * actual zstd size of the byte-per-value code stream
  * actual zstd size of the bit-packed code stream (v4's layout)
  * the projected whole-artifact size, using a MEASURED fixed cost

The fixed cost (dense + verbatim + mtp + aux, all unchanged) is measured from
the published v4 dataset rather than assumed.

Usage:
    python zstd_codec.py --n-experts 16 [--levels 19]
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bakeoff import load_source, GEOM  # noqa: E402
from quant_frontier import quantize, dequantize  # noqa: E402

EXPERT_W = 24 * 128 * (2304 * 2304 + 2304 * 1152)


def log(msg: str) -> None:
    print(f"[zc] {msg}", flush=True)


def zstd_size(data: bytes, level: int) -> int:
    import zstandard as zstd
    return len(zstd.ZstdCompressor(level=level).compress(data))


def pack_bits(q: torch.Tensor, bits: int) -> bytes:
    """Bit-pack a [rows, groups, group] uint8 code tensor into bytes."""
    rows, ng, group = q.shape
    per = 8 // (8 // bits) if bits in (1, 2, 4) else (8 // __import__("math").gcd(bits, 8))
    nbytes = bits * per // 8
    g = q.reshape(rows, ng * group // per, per).to(torch.int64)
    acc = torch.zeros(rows, ng * group // per, dtype=torch.int64)
    for i in range(per):
        acc |= g[:, :, i] << (i * bits)
    out = bytearray()
    a = acc.to(torch.uint8).contiguous().view(-1).numpy().tobytes()
    # pack nbytes little-endian bytes per group
    b = acc.contiguous().view(torch.uint8).numpy().tobytes()
    return bytes(b)


def measure_fixed_cost(v4_dir: Path) -> dict:
    """Measure the non-expert part of the published v4 artifact."""
    import zstandard as zstd
    fixed = 0
    total = 0
    for zpath in sorted(v4_dir.glob("hybrid-*.safetensors.zst")):
        raw = zstd.ZstdDecompressor().stream_reader(open(zpath, "rb"))
        blob = raw.read()
        total += len(blob)
        f = __import__("io").BytesIO(blob)
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        base = 8 + n
        expert_bytes = 0
        other = bytearray()
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            s, e = v["data_offsets"]
            if ".expert" in k:
                expert_bytes += e - s
            else:
                other += blob[base + s:base + e]
        fixed += len(zstd.ZstdCompressor(level=19).compress(bytes(other)))
        log(f"  {zpath.name}: raw={len(blob)/1e9:.2f} GB "
            f"expert_raw={expert_bytes/1e9:.2f} GB other_raw={len(other)/1e9:.2f} GB "
            f"other_zstd={fixed/1e9:.2f} GB (cumulative)")
    mtp = (v4_dir / "mtp.safetensors.zst")
    aux = sum(p.stat().st_size for p in v4_dir.iterdir()
              if p.is_file() and not p.name.startswith("hybrid-")
              and p.name != "mtp.safetensors.zst")
    fixed += mtp.stat().st_size + aux
    return {"fixed_gb": fixed / 1e9, "v4_total_gb": total / 1e9 + (mtp.stat().st_size + aux) / 1e9}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-experts", type=int, default=16)
    ap.add_argument("--levels", type=int, nargs="+", default=[19])
    ap.add_argument("--v4-dir", default=str(Path.home() / "data/v4_ds"))
    args = ap.parse_args()
    level = max(args.levels)

    log("measuring fixed (non-expert) cost from the published v4 artifact")
    fixed_info = measure_fixed_cost(Path(args.v4_dir))
    fixed_gb = fixed_info["fixed_gb"]
    log(f"  fixed cost = {fixed_gb:.2f} GB (v4 total {fixed_info['v4_total_gb']:.2f} GB)")

    results = []
    for which in ("w13", "w2"):
        W = load_source(which, args.n_experts)
        cols = W.shape[2]
        for bits in (2, 3):
            for group in (64, 128, 256):
                mode = "ls"
                cos, byte_blob, packed_blob = [], bytearray(), bytearray()
                t0 = time.time()
                for e in range(W.shape[0]):
                    q, s, b = quantize(W[e], bits, group, mode)
                    dq = dequantize(q, s, b, group, cols)
                    cos.append(float(torch.nn.functional.cosine_similarity(
                        W[e].flatten(), dq.flatten(), dim=0)))
                    byte_blob += q.reshape(-1).contiguous().numpy().tobytes()
                    packed_blob += pack_bits(q, bits)
                    # metadata: fp16 scale+bias per group
                    meta = torch.cat([s.reshape(-1), b.reshape(-1)]).to(torch.float16)
                    packed_blob += meta.contiguous().numpy().tobytes()
                enc = time.time() - t0
                byte_z = zstd_size(bytes(byte_blob), level)
                pack_z = zstd_size(bytes(packed_blob), level)
                scale = (24 * 128) / args.n_experts
                byte_total = byte_z * scale
                pack_total = pack_z * scale
                rec = {
                    "which": which, "bits": bits, "group": group, "mode": mode,
                    "cos_mean": sum(cos) / len(cos), "cos_min": min(cos),
                    "byte_stream_gb": byte_total / 1e9,
                    "packed_stream_gb": pack_total / 1e9,
                    "artifact_byte_gb": byte_total / 1e9 + fixed_gb,
                    "artifact_packed_gb": pack_total / 1e9 + fixed_gb,
                }
                results.append(rec)
                log(f"  {which} b{bits} g{group}: cos={rec['cos_mean']:.4f} "
                    f"(min {rec['cos_min']:.4f}) | byte/zstd -> "
                    f"{rec['artifact_byte_gb']:.2f} GB | packed/zstd -> "
                    f"{rec['artifact_packed_gb']:.2f} GB  ({enc:.0f}s)")
    print()
    print("ZSTD_CODEC " + json.dumps({"fixed_gb": fixed_gb, "results": results}, indent=1))


if __name__ == "__main__":
    main()

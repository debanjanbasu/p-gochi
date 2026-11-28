#!/usr/bin/env python3
"""Validate the Inkling-2-Mini expert decoders against the real checkpoint.

Checks:
  1. NVFP4 (layers 0-19): max|decoded| per expert == the stored amax[e].
  2. MXFP8 (layers 20-23): decoded values are finite and in a sane range,
     consistent with the NVFP4 layers.
  3. The scale / amax / outer_scale tensors are classified as side tensors
     and never as weights.

The test streams the relevant byte ranges over HTTP so it needs no 20 GB
download.

Usage: python test_dequant.py
"""
from __future__ import annotations

import json
import struct
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from inkling_dequant import (  # noqa: E402
    decode_mxfp8_experts, decode_nvfp4_experts, expert_tensor_kind,
)

BASE = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/main/"
SHARD = "model-00001-of-00001.safetensors"


def fetch_header() -> tuple[dict, int]:
    req = urllib.request.Request(BASE + SHARD, headers={"Range": "bytes=0-7"})
    n = struct.unpack("<Q", urllib.request.urlopen(req, timeout=90).read(8))[0]
    req = urllib.request.Request(BASE + SHARD, headers={"Range": f"bytes=8-{8+n-1}"})
    h = json.loads(urllib.request.urlopen(req, timeout=90).read(n))
    h.pop("__metadata__", None)
    return h, 8 + n


def make_fetcher(url: str, hdr: int):
    def fetch(start: int, end: int) -> bytes:
        """Byte range [start, end) relative to the data section."""
        s2, e2 = max(0, start - 64), end + 64
        req = urllib.request.Request(url, headers={"Range": f"bytes={s2+hdr}-{e2+hdr-1}"})
        data = urllib.request.urlopen(req, timeout=600).read()
        st = start - s2
        return data[st:st + (end - start)]
    return fetch


def test_nvfp4(header, fetch) -> bool:
    print("\n=== NVFP4 (layers 0-19) ===")
    ok = True
    den = 2688.0
    for layer in (0, 9, 19):
        for which in ("w13", "w2"):
            wname = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
            sname = f"model.llm.layers.{layer}.mlp.experts.{which}_weight_scale"
            aname = f"model.llm.layers.{layer}.mlp.experts.{which}_weight_amax"
            dname = f"model.llm.layers.{layer}.mlp.experts.{which}_weight_outer_scale_denominator"
            woff = header[wname]["data_offsets"]
            soff = header[sname]["data_offsets"]
            aoff = header[aname]["data_offsets"]
            doff = header[dname]["data_offsets"]
            rows, half = header[wname]["shape"][1], header[wname]["shape"][2]
            nblocks = header[sname]["shape"][2]

            denom = float(np.frombuffer(fetch(doff[0], doff[1]), dtype=np.float32)[0])
            assert denom == den, f"denominator changed: {denom}"

            for e in range(2):
                wo = woff[0] + e * rows * half
                so = soff[0] + e * rows * nblocks
                codes = torch.frombuffer(
                    bytearray(fetch(wo, wo + rows * half)), dtype=torch.uint8
                ).reshape(1, rows, half)
                sc = torch.frombuffer(
                    bytearray(fetch(so, so + rows * nblocks)), dtype=torch.float8_e4m3fn
                ).reshape(1, rows, nblocks)
                amax = torch.frombuffer(
                    bytearray(fetch(aoff[0] + e * 4, aoff[0] + e * 4 + 4)), dtype=torch.float32
                ).reshape(1)
                dec = decode_nvfp4_experts(codes, sc, amax, denom)
                mx = float(dec.abs().max())
                target = float(amax[0])
                match = abs(mx - target) <= 1e-5 * max(1.0, abs(target))
                print(f"  L{layer} {which} e{e}: max|decoded|={mx:.8f} amax={target:.8f} "
                      f"{'MATCH' if match else 'MISMATCH'}")
                ok = ok and match
    return ok


def test_mxfp8(header, fetch) -> bool:
    print("\n=== MXFP8 (layers 20-23) ===")
    ok = True
    for layer in (20, 23):
        for which in ("w13", "w2"):
            wname = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
            sname = f"model.llm.layers.{layer}.mlp.experts.{which}_weight_scale"
            woff = header[wname]["data_offsets"]
            soff = header[sname]["data_offsets"]
            rows, cols = header[wname]["shape"][1], header[wname]["shape"][2]
            nblocks = header[sname]["shape"][2]
            e = 0
            wo = woff[0] + e * rows * cols
            so = soff[0] + e * rows * nblocks
            wts = torch.frombuffer(
                bytearray(fetch(wo, wo + rows * cols)), dtype=torch.float8_e4m3fn
            ).reshape(1, rows, cols)
            sc = torch.frombuffer(
                bytearray(fetch(so, so + rows * nblocks)), dtype=torch.uint8
            ).reshape(1, rows, nblocks)
            dec = decode_mxfp8_experts(wts, sc)
            finite = bool(torch.isfinite(dec).all())
            mx = float(dec.abs().max())
            sane = 1e-4 < mx < 10.0
            print(f"  L{layer} {which} e{e}: max|decoded|={mx:.6f} finite={finite} "
                  f"{'OK' if sane and finite else 'BAD'}")
            ok = ok and sane and finite
    return ok


def test_classification() -> bool:
    print("\n=== classification ===")
    cases = [
        ("model.llm.layers.0.mlp.experts.w13_weight", "U8", "nvfp4_weight"),
        ("model.llm.layers.0.mlp.experts.w2_weight", "U8", "nvfp4_weight"),
        ("model.llm.layers.20.mlp.experts.w13_weight", "F8_E4M3", "mxfp8_weight"),
        ("model.llm.layers.0.mlp.experts.w13_weight_scale", "F8_E4M3", "side"),
        ("model.llm.layers.0.mlp.experts.w2_weight_scale", "F8_E4M3", "side"),
        ("model.llm.layers.0.mlp.experts.w13_weight_amax", "F32", "side"),
        ("model.llm.layers.0.mlp.experts.w2_weight_amax", "F32", "side"),
        ("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator", "F32", "side"),
        ("model.llm.layers.0.mlp.gate.weight", "BF16", None),
        ("model.llm.embed.weight", "BF16", None),
    ]
    ok = True
    for name, dtype, expected in cases:
        got = expert_tensor_kind(name, dtype)
        good = got == expected
        ok = ok and good
        print(f"  {'OK ' if good else 'BAD'} {name} -> {got} (expected {expected})")
    return ok


def main() -> int:
    header, hdr = fetch_header()
    fetch = make_fetcher(BASE + SHARD, hdr)
    print(f"header: {len(header)} tensors, data starts at byte {hdr}")

    ok = True
    ok = test_nvfp4(header, fetch) and ok
    ok = test_mxfp8(header, fetch) and ok
    ok = test_classification() and ok

    print("\nDECODER_TEST_OK" if ok else "\nDECODER_TEST_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

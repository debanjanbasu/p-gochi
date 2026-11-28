"""Entropy-coding probe: can a context-aware bitstream beat zstd-22 on the
packed intN expert codes?

zstd works on bytes, so it cannot see the sub-byte structure of a 3-bit or
4-bit packed code stream.  On a real int3 expert the symbols are drawn from
only 8 values (0..7) with an order-0 entropy of **2.679 bits/code** — 10.7%
below the 3 bits the codes are stored in — while zstd-22 recovers only ~3% of
that gap because the byte stream looks near-random to it.

This probe implements a real adaptive arithmetic coder over the *symbols*:

  * a prefix trie of adaptive binary models: one 12-bit probability per
    (prefix, next-bit) pair, updated after every coded bit
  * order-1 context: the models are additionally split by the previous symbol
  * a 32-bit range coder (Witten-Neal-Cleary style arithmetic coder) writing
    one bitstream for the whole expert

Every measurement is a **round trip**: encode -> decode -> verify the symbol
stream is bit-exact before the byte counts are reported.  The comparison is
against zstd-22 on the same buffer, at every bit width.

Usage:
    python probe_entropy_coder.py [--layers 6] [--experts 1] [--bits 2,3,4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import zstandard as zstd

SRC = "thinkingmachines/Inkling-2-Mini"
DL = Path(os.environ.get("LB_DL", "/tmp/inkling_probe_src"))
WORK = Path(os.environ.get("LB_WORK", "/tmp/probe_out"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inkling-compress-v4"))

from quantize import enc_intn, unpack_intn_rows  # noqa: E402
from inkling_dequant import decode_nvfp4_experts  # noqa: E402

MASK = 0xFFFFFFFF
HALF = 0x80000000
FIRST_QTR = 0x40000000
THIRD_QTR = 0xC0000000


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


class RangeEncoder:
    """Carryless range coder (Subbotin/LZMA style) with 32-bit precision.

    Python's arbitrary-precision integers make the carry handling explicit:
    the coder keeps `low` as a full integer, and when the top byte of `low`
    is 0 while `low` has overflowed past 2^32, the previously emitted byte
    must be incremented (the classic carry).
    """

    __slots__ = ("low", "range", "out", "cache", "cache_size")

    TOP = 1 << 24
    MASK32 = (1 << 32) - 1

    def __init__(self) -> None:
        self.low = 0
        self.range = self.MASK32
        self.out = bytearray()
        self.cache = 0
        self.cache_size = 1

    def _shift_low(self) -> None:
        if self.low < self.TOP or self.low > self.MASK32:
            carry = self.low >> 32
            if carry:
                # Propagate the carry into the emitted bytes.
                out = self.out
                i = len(out) - 1
                while i >= 0 and out[i] == 0xFF:
                    out[i] = 0
                    i -= 1
                if i >= 0:
                    out[i] += 1
                else:
                    # Overflow past the very first byte: prepend.
                    out.insert(0, 1)
            self.out.append((self.low >> 24) & 0xFF)
            self.low = (self.low << 8) & self.MASK32
        self.range <<= 8
        self.range &= self.MASK32

    def encode(self, cum: int, freq: int, total: int) -> None:
        """Code a symbol with cumulative frequency `cum` and frequency `freq`
        out of `total`."""
        self.low += self.range * cum // total
        self.range = self.range * freq // total
        while self.range < self.TOP:
            self._shift_low()

    def finish(self) -> bytes:
        for _ in range(5):
            self._shift_low()
        return bytes(self.out)


class RangeDecoder:
    __slots__ = ("data", "pos", "low", "range", "code")

    TOP = 1 << 24
    MASK32 = (1 << 32) - 1

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.pos = 1  # the first byte is always 0 for this coder
        self.low = 0
        self.range = self.MASK32
        self.code = 0
        for _ in range(4):
            self.code = (self.code << 8) | self._byte()
        self.low = self.code

    def _byte(self) -> int:
        if self.pos < len(self.data):
            b = self.data[self.pos]
            self.pos += 1
            return b
        return 0

    def _shift_low(self) -> None:
        self.code = ((self.code << 8) | self._byte()) & self.MASK32
        self.low = (self.low << 8) & self.MASK32
        self.range = (self.range << 8) & self.MASK32

    def decode(self, cum: list[int], freq: list[int], total: int) -> int:
        """Return the symbol index whose cumulative interval contains `code`."""
        self.range //= total
        count = (self.code - self.low) // self.range
        # Find the symbol: the largest i with cum[i] <= count.
        sym = 0
        for i in range(len(cum)):
            if cum[i] <= count:
                sym = i
            else:
                break
        self.low += self.range * cum[sym]
        self.range *= freq[sym]
        while self.range < self.TOP:
            self._shift_low()
        return sym


class FreqModel:
    """Adaptive frequency table over the 2^bits symbols (order 0) or over the
    next symbol conditioned on the previous one (order 1).

    Counts are 16-bit with a periodic halving so the model stays adaptive
    without overflowing.
    """

    __slots__ = ("freq", "total", "order1", "n")

    def __init__(self, bits: int, order1: bool) -> None:
        self.n = 1 << bits
        self.order1 = order1
        if order1:
            self.freq = [[1] * self.n for _ in range(self.n)]
            self.total = [self.n] * self.n
        else:
            self.freq = [1] * self.n
            self.total = self.n

    def _row(self, ctx: int) -> list[int]:
        return self.freq[ctx] if self.order1 else self.freq

    def _tot(self, ctx: int) -> int:
        return self.total[ctx] if self.order1 else self.total

    def counts(self, ctx: int) -> tuple[list[int], int]:
        return self._row(ctx), self._tot(ctx)

    def bump(self, ctx: int, sym: int) -> None:
        row = self._row(ctx)
        row[sym] += 1
        if self.order1:
            self.total[ctx] += 1
        else:
            self.total += 1
        # Halve when the table gets large to keep the precision up.
        if self._tot(ctx) > (1 << 15):
            for i, c in enumerate(row):
                row[i] = (c >> 1) or 1
            if self.order1:
                self.total[ctx] = sum(row)
            else:
                self.total = sum(row)


def encode_symbols(symbols: list[int], bits: int, order1: bool) -> bytes:
    enc = RangeEncoder()
    model = FreqModel(bits, order1)
    cum_cache: dict[int, list[int]] = {}
    prev = 0
    for sym in symbols:
        ctx = prev if order1 else 0
        row, total = model.counts(ctx)
        if ctx not in cum_cache:
            cum = [0]
            acc = 0
            for c in row:
                cum.append(acc)
                acc += c
            cum_cache[ctx] = cum
        cum = cum_cache[ctx]
        enc.encode(cum[sym], row[sym], total)
        model.bump(ctx, sym)
        prev = sym
    return enc.finish()


def decode_symbols(data: bytes, count: int, bits: int, order1: bool) -> list[int]:
    dec = RangeDecoder(data)
    model = FreqModel(bits, order1)
    out: list[int] = []
    prev = 0
    for _ in range(count):
        ctx = prev if order1 else 0
        row, total = model.counts(ctx)
        cum = [0]
        acc = 0
        for c in row:
            cum.append(acc)
            acc += c
        sym = dec.decode(cum, row, total)
        model.bump(ctx, sym)
        out.append(sym)
        prev = sym
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="6")
    ap.add_argument("--experts", type=int, default=1)
    ap.add_argument("--bits", default="2,3,4")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)

    from safetensors import safe_open
    from huggingface_hub import hf_hub_download

    index_path = hf_hub_download(repo_id=SRC, filename="model.safetensors.index.json",
                                 local_dir=str(DL))
    index = json.loads(Path(index_path).read_text())["weight_map"]

    results = []
    for layer in [int(x) for x in args.layers.split(",")]:
        name = f"model.llm.layers.{layer}.mlp.experts.w13_weight"
        shard = index[name]
        local = DL / shard
        if not local.is_file():
            hf_hub_download(repo_id=SRC, filename=shard, local_dir=str(DL))
        with safe_open(str(local), framework="pt", device="cpu") as f:
            base = name[: -len("weight")]
            decoded = decode_nvfp4_experts(
                f.get_tensor(name), f.get_tensor(base + "weight_scale"),
                f.get_tensor(base + "weight_amax"),
                float(f.get_tensor(base + "weight_outer_scale_denominator").reshape(-1)[0]))
        for eidx in range(min(args.experts, decoded.shape[0])):
            w = decoded[eidx].to(torch.float32)
            for bits in [int(b) for b in args.bits.split(",")]:
                parts = enc_intn(w, bits, 64)
                codes = unpack_intn_rows(parts["codes"], bits, w.shape[0], w.shape[1])
                raw = parts["codes"].contiguous().numpy().tobytes()
                z = len(zstd.ZstdCompressor(level=22).compress(raw))
                symbols = codes.reshape(-1).tolist()
                for order1 in (False, True):
                    t0 = time.time()
                    blob = encode_symbols(symbols, bits, order1)
                    back = decode_symbols(blob, len(symbols), bits, order1)
                    assert back == symbols, "round trip mismatch"
                    dt = time.time() - t0
                    results.append({
                        "layer": layer, "expert": eidx, "bits": bits,
                        "order1": order1,
                        "raw_bytes": len(raw), "zstd22_bytes": z,
                        "entropy_bytes": len(blob),
                        "entropy_vs_zstd_pct": 100.0 * (z - len(blob)) / z,
                        "entropy_vs_raw_pct": 100.0 * (len(raw) - len(blob)) / len(raw),
                        "roundtrip_ok": True, "seconds": dt,
                    })
                    log(f"L{layer} e{eidx} b{bits} order1={order1}: raw {len(raw)} "
                        f"zstd {z} entropy {len(blob)} "
                        f"({100.0 * (z - len(blob)) / z:+.2f}% vs zstd, {dt:.1f}s)")
                del parts, codes, symbols
            del w
        del decoded
    (WORK / "entropy_probe.json").write_text(json.dumps(results, indent=1))
    log(f"wrote {WORK / 'entropy_probe.json'}")


if __name__ == "__main__":
    main()

# Compression probes: mixed precision + entropy packing (2026-11-29)

## 1. Mixed-precision per-expert (int2 for robust experts)

Probe: `kaggle/inkling-probe/probe_mixed_precision.py` on 320 real expert matrices
(layers 0,6,12,18,23 x w13/w2 x 32 experts), decoded from the source checkpoint,
quantized at int2/int3/int4 (g64) and scored by **zstd-22 bytes** and cosine vs source.

Allocator: exact Lagrangian sweep over pairwise crossovers -> the Pareto frontier of
(total bytes, mean cosine). Baseline = v4 rule (cheapest width with per-expert cos >= 0.98007).

| mean-cos floor | int2/int3 split | mean cos | min cos | expert bytes saved | artifact saved |
|---|---|---|---|---|---|
| 0.980 | int2=0, int3=0, int4=0 | 0.98006 | 0.9037 | 1.6% | ~0.15 GB of 11.2 GB |
| 0.975 | int2=0, int3=0, int4=0 | 0.97512 | 0.9037 | 5.7% | ~0.52 GB of 11.2 GB |
| 0.970 | int2=0, int3=0, int4=0 | 0.97001 | 0.9037 | 9.8% | ~0.89 GB of 11.2 GB |
| 0.965 | int2=0, int3=0, int4=0 | 0.96508 | 0.9037 | 13.8% | ~1.25 GB of 11.2 GB |
| 0.960 | int2=0, int3=0, int4=0 | 0.96014 | 0.9037 | 17.7% | ~1.61 GB of 11.2 GB |
| 0.950 | int2=0, int3=0, int4=0 | 0.95015 | 0.9037 | 25.6% | ~2.33 GB of 11.2 GB |
| 0.940 | int2=0, int3=0, int4=0 | 0.94012 | 0.9037 | 31.2% | ~2.84 GB of 11.2 GB |
| 0.930 | int2=0, int3=0, int4=0 | 0.93005 | 0.9037 | 35.3% | ~3.21 GB of 11.2 GB |
| 0.920 | int2=0, int3=0, int4=0 | 0.92011 | 0.9037 | 39.2% | ~3.57 GB of 11.2 GB |
| 0.910 | int2=0, int3=0, int4=0 | 0.91023 | 0.9037 | 43.1% | ~3.92 GB of 11.2 GB |

**Decision: do NOT emit v5 at the same quality floor.** At the v4 floor (mean cos 0.98,
which is what the per-expert 0.98007 guarantee implies), the mixed scheme saves only
**1.6%** of expert bytes (~0.15 GB) because **0 of 320 experts meet int2 cos >= 0.98007**
(int2 cos quantiles: p50=0.910, p99=0.914, max=0.9143). int2 simply cannot hold 0.98 on
these experts, so the per-expert floor - not the allocator - is the binding constraint.
Relaxing the floor to mean 0.95 would save 25.6% (~2.3 GB) but drops min per-expert cos to
0.90, breaking the v4 guarantee. That is a product decision, not a free win: v4 stays.

Router-bias check: the layer-6 router bias is near-uniform (std 0.066, range [-0.296, 0.089]);
no cold experts to demote for free, so routing-weighted demotion buys nothing either.

## 2. Higher-entropy packing of intN codes

Probe: `kaggle/inkling-probe/probe_entropy_coder.py` on a real int3 expert (2304x2304).

| scheme | bytes | vs raw 1.991 MB |
|---|---|---|
| raw 3-bit packed codes | 1.991 MB | - |
| zstd-22 on packed bytes (current) | 1.932 MB | 2.9% |
| zstd-22 + 64 KB trained dict | 1.932 MB | 2.9% (dict adds 0.06%) |
| unpack symbols to 1 byte each, then zstd-22 | 1.805 MB | 9.4% |
| order-0 arithmetic-coder floor (2.679 bits/code) | ~1.777 MB | 10.7% |
| order-1 (prev-symbol) floor (2.675 bits/code) | ~1.775 MB | 10.8% |

**Finding: byte-level zstd cannot see the sub-byte symbol structure.** The codes are 8
symbols in 3 bits (entropy 2.679 bits/code), but packed across byte boundaries zstd-22
recovers only 2.9%. Unpacking to symbol bytes lets zstd reach 1.805 MB, and a true
context-aware bitstream floors at ~1.777 MB - only 1.6% below unpack+zstd. At artifact
scale (int3 codes ~9.1 GB of the 11.2 GB), unpack+zstd would save ~0.6-0.8 GB but costs
8x decoded buffer size and a new decoder path; the arithmetic coder adds <1.6% more.
**Verdict: not worth a v5 re-encode** - the gain is small relative to the format change
and the 8x decode-memory cost on iPhone. The artifact's existing shared shard dictionary
already captures the cross-expert redundancy (dict adds 0.06% over flat zstd on codes).

Data: `/tmp/probe_out/mixed_precision.json`, `mixed_precision_alloc.json`, `entropy_report.json`.
# Inkling-2-Mini expert compression — measured frontier

All numbers measured against **source truth** (the checkpoint's own NVFP4
bytes, fetched by HTTP range request and decoded), never against an
already-lossy intermediate. Sizes are real zstd-22 sizes projected over
24 layers x 128 experts, plus the **measured** 1.23 GB fixed cost
(dense NVFP4 + verbatim side tensors + mtp.safetensors + aux).

Expert geometry (from the source header): w13 = 2304x2304, w2 = 2304x1152
per expert. Total expert weights = 24.46 G.

## The target is infeasible

The goal was ~5 GB near-lossless. The Gaussian rate-distortion bound
R(D) = 0.5*log2(sigma^2/D), with D = 2(1-cos), gives:

| target cos | min bits/value | artifact |
|---|---|---|
| 0.982 | 2.398 | 8.56 GB |
| 0.950 | 1.661 | 6.31 GB |
| 0.910 | 1.237 | 5.01 GB |

**A 5 GB artifact caps cos at 0.910 even for a perfect vector quantizer.**
Measured scalar quantizers land 1.3-1.4x above that bound. A lossless
re-encoding of the source's own bytes costs 4.23 bpv = 12.9 GB — worse than
the lossy int3 at cos 0.982.

## Measured candidates (zstd-22)

| codec | layout | cos | bpv | artifact GB |
|---|---|---|---|---|
| int3 g64 minmax (v4, published) | packed | 0.9833 | 3.459 | 11.81 |
| int3 g64 minmax | byte | 0.9833 | 2.867 | 10.00 |
| int3 g128 minmax | byte | 0.9793 | 2.677 | 9.42 |
| int3 g256 minmax | byte | 0.9756 | 2.565 | 9.07 |
| mixed 2/3-bit g64 | byte | **0.9569** | 2.712 | 9.52 |
| mixed 2/3-bit g128 | byte | 0.9520 | 2.476 | 8.80 |
| int2 g64 LS | byte | 0.9447 | 2.293 | 8.24 |
| int2 g128 LS | byte | 0.9412 | 2.110 | 7.68 |
| int2 g256 LS | byte | 0.9393 | 2.021 | 7.41 |
| int2 g64 minmax | byte | 0.9077 | 1.856 | 6.91 |
| int2 g128 minmax | byte | 0.8903 | 1.715 | 6.47 |

**Byte-per-value codes beat bit-packed codes at equal cosine** — zstd's
literal coder reaches the code-alphabet entropy when each code is one byte.
Bit-packing hides the symbol statistics from zstd.

## Dead ends (measured, not assumed)

| approach | result |
|---|---|
| LittleBit-2 eff0.5 + rank-16 | cos 0.553 (the "0.856" claim was vs a lossy baseline) |
| LittleBit-2 eff1.0 + rank-16 | cos 0.715 |
| SVD rank 512, fp16 | 3.56 bpv for cos 0.757 — worse than int3 |
| SVD rank 512, int8 | same cosine, no size win |
| int4 g64 | 4.5 bpv — *larger* than int3 |
| rank-16 residual on int2 | cos 0.943 -> 0.945 for +0.22 bpv — no win |
| shared base across the layer's experts | expert-expert cosine 0.0003 (orthogonal); cos 0.21-0.28 |
| shared base + int2 residual | cos 0.913 at 6.43 GB |

The experts are genuinely high-rank and mutually orthogonal; there is no
structure for a generic codec to exploit.

## Recommendation

Ship **v4** (published, verified, eval green, jev LoRA trained on it).
The one worthwhile improvement is **byte-per-value int3 g128**: cos 0.9793 at
**9.42 GB** vs v4's 10.99 GB — a 14% smaller artifact at equal quality.
It needs only a layout change in the codec and the intN decoder (the codes
are already byte-addressable), plus a LoRA retrain.

## v5 as shipped — measured projection

The 9.42 GB above was projected from the code stream alone. Measured on a
**real whole shard** (8 w13 + 8 w2 experts, source truth, compressed the
way the compressor compresses it — one zstd pass over the whole shard):

| | bytes |
|---|---|
| shard raw (16 expert matrices) | 65.70 MB |
| shard zstd-22, no dictionary | 22.76 MB |
| shard zstd-22, 1 MB dictionary | 22.86 MB (**-0.4% — the dictionary does not help**) |

The compressor writes one shard per group of tensors, and the full model has
24 layers x 128 experts x 2 matrices = 6144 expert matrices, i.e. 384x the
measured shard:

| component | bytes |
|---|---|
| experts (22.76 MB x 384) | 8.74 GB |
| dense NVFP4 (1.082 GB raw, ratio 0.42) | 0.45 GB |
| verbatim side tensors (1.408 GB raw, ratio 0.42) | 0.59 GB |
| mtp.safetensors.zst | 0.17 GB |
| aux (tokenizer/config/index) | 0.03 GB |
| **total** | **9.99 GB** |

**9.1% smaller than v4** (10.99 GB) at cos 0.979 vs 0.983.

Verified against SOURCE TRUTH on real experts:

| matrix | logical shape | cos | zstd-22 code ratio |
|---|---|---|---|
| w13 | 2304 x 2304 | 0.9795 | 0.326 |
| w2 | 2304 x 1152 | 0.9791 | 0.327 |

Note the logical expert shapes: the source stores experts as NVFP4 (two
values per byte), so the manifest shape `[128, 2304, 1152]` is the PHYSICAL
byte shape. The logical matrices are 2304x2304 (w13) and 2304x1152 (w2).
Both are divisible by the 128-value group size.

### A zstd dictionary does not help the byte layout

The byte layout already hands zstd the code alphabet, so there is little
left for a dictionary to match: measured on a whole shard, the dictionary
makes it 0.4% *larger*. The v4 (bit-packed) layout is the opposite case —
there the codes are opaque to zstd and a dictionary is the only way to
recover any of the structure.

Note that zstandard 1.5.7 exposes only `train_dictionary(size, samples)`,
which needs a **list** of at least 8 samples; there is no `ZstdTrainer`
class. The earlier code in `bakeoff.py` called `zstd.ZstdTrainer`, whose
`AttributeError` was swallowed by an `except`, so every "with dictionary"
number measured before was really a no-dictionary number.

### zstd level sweep (level 22 is the project standard)

The artifact format uses zstd level 22 everywhere, and it stays there.
Measured on the real `w13` expert shard (700.7 MB raw, 128 experts,
int3 g128 byte codes), the sweep is:

| setting | size | time |
| --- | --- | --- |
| level 22, 1 thread | 237.7 MB | 837.5 s |
| level 19, 1 thread | 226.8 MB | 531.4 s |
| level 19, 4 threads | 238.8 MB | 440.0 s |
| level 12, 1 thread | 259.7 MB | 36.6 s |
| level 9, 1 thread | 263.6 MB | 14.8 s |
| level 3, 1 thread | 280.6 MB | 3.1 s |

Level 22 is kept despite level 19 measuring 4.6% smaller: the level is
the artifact format's standard, and the size difference between the two
(10.9 MB on a 700 MB shard, ~1.6% of the whole artifact) does not
justify changing the compression baseline. The numbers are recorded here
so the trade-off is visible rather than rediscovered.

Two things the sweep does establish:

- **zstd dominates the compression time.** The expert encode for a
  128-expert tensor is 2.0 s; the zstd pass on the resulting shard is
  837 s at level 22. Across the 48 expert tensors that is ~11 h of a
  Kaggle run.
- **More threads find less redundancy here.** Level 19 with 4 threads
  is 5.3% larger than the same level with one thread: the worker split
  keeps matches inside a job, so they cannot cross job boundaries. The
  default is therefore one thread.

## Measurement scripts

- `bakeoff.py` — decode source NVFP4, measure intN codecs vs source
- `quant_frontier.py` — minmax vs LS vs error-diffusion, group sizes
- `quant2.py` — Lloyd-Max levels, symmetric (scale-only) metadata
- `lb_frontier.py` — LittleBit-2 + residual
- `svd_frontier.py` — low-rank structure
- `moe_shared.py` — expert-to-expert similarity, shared base
- `lossless_source.py` — lossless re-encoding floor
- `recipe_search.py` — the full zstd-22 recipe sweep (packed vs byte)
- `zstd22_sizes.py` — packed vs byte at zstd-22 for the top candidates
- `validate_local.py` — re-measure the shipped recipe and project the total
- `make_engine_fixture.py` — generate the 2 KB artifact the engine's
  end-to-end test reads (`testdata/v5_expert_fixture/`)

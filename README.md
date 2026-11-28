# p-gochi

Compress `thinkingmachines/Inkling-2-Mini` (19.53 GB) to a **11.2 GB** artifact with a
**guaranteed per-expert cosine floor of 0.98007** vs the source weights, and run it on
Mac / iPhone with a from-scratch Rust inference engine (`gochi-engine`).

## Results (measured, not estimated)

| Stage | Result |
|---|---|
| Source model | 19.53 GB (NVFP4/MXFP8 experts, BF16 dense) |
| **v4 artifact** (published) | **11.2 GB**, `debanjanbasuaus/littlebit2-inkling2mini-v4` on Kaggle |
| Expert quality floor | cos ≥ **0.98007** on every one of 6144 experts (6039 int3, 105 int4) |
| Codec frontier (measured on real decoded experts, zstd-22 bytes) | NVFP4 verbatim 1.000 @ 4.25 bpw · int4_g64 0.9964 @ 3.90 · **int3_g64 0.9826 @ 3.07** · int2_g64 0.9101 @ 1.76 · PTQ1 0.8975 @ 1.68 · LittleBit 0.735 @ 1.57 (dropped: strictly dominated) |
| Expert redundancy probe | experts are orthogonal (mean \|cos\| 0.0006); merging/shared-base is a dead end |
| Engine forward pass | matches HuggingFace reference logits to **7.5e-8** on a golden fixture (tiny synthetic Inkling2Loop) |
| Engine generation on the real 26B artifact | runs end-to-end on M2 (see below) |
| Hot path (int3 expert matvec, M2) | 0.147 ms per 2304×2304 expert = **36 GMAC/s** NEON+rayon (single unaligned u32 load per 8 codes; was 0.378 ms / 14 GMAC/s) |
| Hot path (dense NVFP4 matvec, M2) | wq 3072×2304 in 1.0 ms parallel row chunks (was 5.5 ms scalar-LUT); unembed 201024×2304 in 52 ms |
| End-to-end decode, real v4 artifact (M2, CPU) | **2.1 tok/s** (was 0.6) — 0.38 s/token: experts ~82 ms + dense projections ~110 ms + embed/unembed ~104 ms |
| Metal GPU backend | `src/metal/` + `shaders/intn.metal`, validated int2/3/4 + NVFP4 parity vs CPU |

A ~5 GB near-lossless artifact is **not physically achievable** on this checkpoint with the
measured codecs: 24.4B of the 26B parameters are MoE experts, and int2 (the smallest codec
that stays usable) already costs ~7.5 GB at cos 0.91. The v4 point is the best
compression-per-quality on the measured frontier with a hard quality floor.

## Layout

```
kaggle/inkling-compress-v4/   # the compressor that produced the artifact (compress.py, quantize.py, nvfp4.py, ...)
kaggle/inkling-probe/         # measured codec bake-off + expert-redundancy probe + frontier probe
kaggle/inkling-golden/        # HF golden-fixture generator used to validate the Rust forward
kaggle/with_kaggle_auth.sh    # Kaggle CLI wrapper that refreshes the OAuth token before every call
gochi-engine/                 # the Rust inference engine (this is the main deliverable)
```

## Artifact format (v4)

- `hybrid-0000N.safetensors.zst` — zstd-22 shards (trained dictionary in `zstd.dict`), safetensors payload.
- Dense 2-D matrices (`kind=matrix2d`): NVFP4 — `<name>.weight{,.weight_scale,.weight_amax,.weight_denom}`.
- MoE experts, **one tensor set per expert** so only routed experts are paged in:
  `<base>.expertNNNN.{codes,scale,bias}` (affine intN, group 64) or `{codes,scale,amax}`
  (lossless NVFP4 fallback), plus `<base>.expert_codecs`, `<base>.orig_shape`, `<base>.denom`.
- Verbatim side tensors (norms, conv taps, router bias, queries, scales) stored directly.
- `mtp.safetensors.zst` — the speculative-draft (DSpark) head, int4_g64 + zstd-22.
- `manifest.json` — per-tensor codec, shape, cosine, byte counts; `model.safetensors.index.json`; config/tokenizer files.

## Engine

`gochi-engine` is a zero-copy, mmap-based engine: shards are streamed to a decompressed
cache and memory-mapped, weights are decoded on the fly, and no weight is ever
duplicated into RAM.

```
src/hybrid.rs       multi-shard zstd+dict artifact loader (streaming decompress -> mmap)
src/nvfp4.rs        NVFP4 decode + fused matvec (E2M1/E4M3, never materializes)
src/intn.rs         affine intN (2/3/4) decode + NEON SIMD + rayon matvec
src/weights.rs      zero-copy WeightRef views + per-expert ExpertBank
src/load_artifact.rs v4 artifact -> forward Model
src/model.rs        the Inkling-2-Mini text forward pass (48-visit loop, cross-pass
                    messages, block-attention residuals, rel-bias, sinks, MoE)
src/ops.rs          rms_norm / L2 clip / softmax / block mix / message gate / convs / router
src/kv.rs           per-visit GQA KV cache with sliding window + rollback
src/sampler.rs      deterministic temperature/top-k/top-p sampler
src/text.rs         tokenizer.json via the HF `tokenizers` crate
src/metal/          optional Metal backend (feature `metal`)
```

Run it:

```sh
cd gochi-engine
cargo run --release --example generate -- /path/to/v4_artifact/output "Hello" 32
cargo run --release --example golden            # HF golden-fixture check (needs /tmp/inkling_golden)
cargo run --release --example bench_matvec -- /tmp/v4_artifact/output   # hot-path benchmark
cargo test --release
```

The text forward pass reproduces the reference exactly (no RoPE; relative-position bias;
L2-clipped Q/K; RMS-normalized V; attention sinks in the softmax denominator; looped core
with per-pass hidden-state resets and Q/K/V/MLP messages; block-attention residuals;
nonstandard block-boundary residuals; sigmoid MoE router with selection-only bias and
route_scale 8; capped SwiGLU expert activation; untied LM head truncated to the unpadded
vocab with logit softcap 30).

## Speculative decoding

Inkling-2-Mini ships a DSpark draft head (`mtp.safetensors`, compressed above). Research
on Tencent AngelSpec's DFly2 concluded it is **not portable** to this model (it reuses a
natively sparse target's MLA latents; Inkling uses local/global GQA). The engine therefore
uses the bundled DSpark head with ordinary linear speculative verification; KV rollback
is supported in `kv.rs`.

## Reproduce the compression

```sh
LB_SKIP_SETUP=1 LB_DL=/tmp/inkling_src LB_OUT=/tmp/v4_artifact/output \
  .venv/bin/python kaggle/inkling-compress-v4/compress.py --keep_source --train_zstd_dict --expert_cos_target 0.98
```

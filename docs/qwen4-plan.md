# Qwen4-35B-A3B → p-gochi migration plan

## Source model facts (verified from HF)

- Repo `Qwen/Qwen4-35B-A3B`: BF16 33 shards, **113.65 GB**, 1,466 tensors.
- `Qwen/Qwen4-35B-A3B-FP8`: official FP8 checkpoint **60.17 GB**.
- Apache-2.0. `model_type qwen4_moe` (`Qwen4MoeForConditionalGeneration`).
- Component byte split (from shard sizes, equal-split estimate):
  - text stack ≈ 69.0 GB, PLE n-gram table ≈ 40.1 GB, vision ViT ≈ 4.35 GB, MTP ≈ 0.3 GB.

## Architecture (from config.json + tensor headers)

- hidden 2048, 4 residual streams (hc_count=4) mixed per block by
  `hyper_connection_mixer` (`input_mix_weight_up [8192,256]`,
  `input_mix_weight_down [256,8192]`, `hc_norm [8192]`), plus
  `block_inject_weight [4,8192]` per sublayer.
- 40 layers, pattern `[linear, linear, linear, full]` ×10:
  - **Gated DeltaNet** (linear attention): `in_proj_qkv [8192,2048]`,
    `in_proj_z [4096,2048]`, `out_proj [2048,4096]`, `conv1d [8192,1,4]`;
    heads: 16 key heads ×128, 32 value heads ×128.
  - **Qwen Sparse Attention**: `q_proj [8192,2048]` (16 heads ×256 head_dim,
    2 KV heads), `k/v_proj [512,2048]`, `o_proj [2048,4096]`, partial rotary
    0.25, theta 1e7; indexer (`index_qk_proj [640,2048]`, 4 heads ×128,
    budget 2048 groups of 4 tokens, compress ratio 4).
- MoE: 256 routed experts, 8 active + 1 shared; `gate_up_proj [256,1024,2048]`,
  `down_proj [256,2048,512]` (fused gate_up: inter 512 each = 1024), sigmoid
  routing, `output_gate_type sigmoid`, shared expert `gate/up [512,2048]`,
  `down [2048,512]`, `shared_expert_gate [2048]`.
- **PLE** (layer 1 only): 128 n-gram embedding shards
  `[1250028, 128] BF16` each → 128 × 1.25M × 128 = 20.5B params (40.96 GB);
  16 lookup heads (`ngram_heads_vocab_sizes [16]`), `key_proj`,
  `value_proj`, `conv1d [8192,1,4]`, `layer_multipliers [3]`.
- Vocab 248,320; `embed_tokens` and untied `lm_head` both `[248320,2048]`
  BF16 (1.017 GB each).
- **MTP head**: 1 full-attention layer, same shapes as a main layer
  (`fc_hidden/fc_embedding [2048,2048]`, own experts/indexer).
- Vision: ViT depth 27, hidden 1152, inter 4304, 16×16 patches, 2×2 merge.

## iPhone SE 3rd gen budget

- 4 GB RAM, A15 (5 GPU cores, 16-core ANE), arm64e. iOS storage 128 GB.
- Current reference points: Unsloth 4-bit GGUF = 20.52 GB model + 11.52 GB
  PLE table (SSD-resident); Q4_K_M 36 GB; IQ1_M ~22 GB. None fit iPhone SE
  RAM; everything must stream from flash with mmap.
- Our target: **≤ 3.5 GB total artifact** to sit next to the Inkling v5
  artifact (3.65 GB), with PLE + embeddings streamed table-lookup style and
  active experts paged from mmap.

## Compression plan (v1 qwen4)

Codec mapping from the proven v5 Inkling pipeline, per tensor family:

| Family | Tensors | Codec | est. size |
|---|---|---|---|
| MoE routed experts (240 sets) | gate_up [256,1024,2048], down [256,2048,512] | int3 g128 byte layout (v5 measured: cos 0.9793, best zstd) | ~14 GB BF16 → ~4.9 GB |
| Dense 2-D matrices (725) | attn/linear_attn/hyper-conn/router | NVFP4 (cos 0.995 measured) | ~24 GB BF16 → ~6.2 GB |
| PLE n-gram table (128 shards) | [1250028,128] BF16 lookup rows | int4 g64 row-wise + zstd-22 dict; table is accessed by row → row-wise quant keeps lookup exact | 41 GB → ~10.3 GB |
| embed + lm_head | [248320,2048] | NVFP4 (lm_head rows are read rarely) | 2 GB → ~0.52 GB |
| vision ViT (333) | | NVFP4 | 4.35 GB → ~1.1 GB |
| MTP (31) | | same as main stack | 0.3 GB → ~0.09 GB |

Raw estimate ≈ 23 GB — still too big for the SE. Tightening levers (apply in
order until ≤ 3.5 GB):

1. Experts int3 → int2.5/int2 with group 64 + residual SVD (rank 8–16) only
   where error budget requires; measured Inkling drop: int3 g128 0.9793 →
   int2 g64 ~0.95.
2. PLE: 4-bit row quant + **shard-level pruning by empirical n-gram hits** on
   a calibration corpus (drop rows never hit; 60–80% of rows are dead weight
   for real workloads) → 10.3 GB → 2–4 GB.
3. Dense NVFP4 → int4 g64 (cos 0.9963) where zstd helps, keep NVFP4 elsewhere.
4. lm_head: truncate to the tokenizer's real vocab if padded (248,320 vs
   compat tokenizer's ~152k) — verify first.
5. Vision stack optional (skip in the SE artifact; keep in a desktop one).

Engine deltas (gochi-engine):

- `model.rs`: new `qwen4` module — 4-stream hyper-connections, Gated DeltaNet
  step (state [heads, dk, dv] fixed-size), QSA (indexer group top-512 +
  gather), sigmoid-routed MoE with shared expert, PLE lookup layer.
- `drafter.rs`: MTP head is the native drafter (GGUF/OMLX pattern) — replace
  the Inkling semi-autoregressive block scheduler wiring with the standard
  MTP verify loop (depth 1 per step, chain through `fc_hidden/fc_embedding`).
- `hybrid.rs`/`weights.rs`: codec layer is model-agnostic — only tensor-name
  mapping and PLE row-lookup paging are new.
- Kernel work stays in the existing NVFP4/intN Metal paths + a new PLE row
  gather (Metal or CPU; rows are 256 B each — trivially prefetchable).

## Kaggle compute

- GPU quota refreshed 2026-12-05 00:00 UTC (21600 s weekly). Two T4 × 16 GB.
- 113.65 GB source must stream from HF inside the kernel (internet on).
- Chunked like Inkling: 4 GPU kernels (layers 0-9 / 10-19 / 20-29 / 30-39 +
  embed/lm_head/PLE/MTP/vision), each fits the 9 h session limit; PLE shard
  quantization is embarrassingly parallel.
- The stuck-TPU Inkling run is abandoned per user decision; TPU quota shows
  14 744 s burned by the cancelled runs.

//! Qwen4-35B-A3B text forward pass.
//!
//! Implemented from transformers 5.26 `models/qwen4_moe` (verified against
//! the published checkpoint: PLE hash constants reproduce
//! `layer_multipliers`, `ngram_heads_offsets` and `ngram_heads_vocab_sizes`
//! byte-for-byte with `seed = 1234`).
//!
//! Nonstandard parts that must not be "simplified away":
//! - **Four residual streams** (`hc_count = 4`).  A `GatedResidual` block
//!   gates per-stream copies into one input before every sublayer and adds
//!   the sublayer output back to all four streams with per-stream
//!   injection weights; a top-level `hyper_connection_mixer` mixes the
//!   streams before the first layer only.
//! - **Gated DeltaNet** (linear attention, layers where `layer_types[l] ==
//!   "linear_attention"`): fixed-size recurrent state per layer
//!   `[num_v_heads, head_k_dim, head_v_dim]`; per-token update is
//!   `S = S * diag(exp(g)) + (beta * k)v^T` after L2-normalizing q/k;
//!   output gated by a sigmoid gate `z`.
//! - **Qwen Sparse Attention** (every 4th layer): 16 q heads x 256 head_dim
//!   with a sigmoid output gate (q_proj produces 2x head_dim per head), 2 KV
//!   heads, partial rotary (25% of head dims), and an indexer that scores
//!   mean-pooled key groups of 4 tokens and keeps the top-2048 groups.
//! - **MoE**: softmax top-8 of 256 experts (`norm_topk_prob = false`), fused
//!   `gate_up_proj [256, 1024, 2048]` (SiLU gate x linear up), shared expert
//!   gated by a single learned gate.
//! - **PLE** (layer 1): hashed n-gram lookup table (128 shards x
//!   1,250,028 rows x 128 cols BF16).  Row ids come from
//!   `shifted_tokens[0] * mult[0] XOR shifted_tokens[i] * mult[i]`
//!   (n-gram order i) mod per-head primes; 16 lookup heads (8 unigram+
//!   bigram... actually 8 heads for bigrams, 8 for trigrams; see
//!   [`NgramHistory`]).
//! - No `lm_head` bias; logits are computed from the last stream state
//!   after the final norm.  (The reference computes logits from the mixed
//!   `final_norm` output of the 4 streams; see [`Qwen4Model::logits`].)

use serde_json::Value;

use crate::error::{Error, Result};

/// Model dimensions, read from the artifact's `config.json` (`text_config`).
#[derive(Debug, Clone)]
pub struct Qwen4Dims {
    pub hidden: usize,
    pub layers: usize,
    /// 16 q heads x 256 head_dim (full-attention layers).
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Gated DeltaNet heads.
    pub lin_v_heads: usize,
    pub lin_k_heads: usize,
    pub lin_head_k: usize,
    pub lin_head_v: usize,
    pub conv_kernel: usize,
    /// MoE.
    pub experts: usize,
    pub experts_per_tok: usize,
    pub inter: usize,
    pub shared_inter: usize,
    /// Hyper-connections.
    pub hc_count: usize,
    pub hc_lowrank: usize,
    /// QSA indexer.
    pub index_heads: usize,
    pub index_kv_heads: usize,
    pub index_head_dim: usize,
    pub index_budget: usize,
    pub index_compress_ratio: usize,
    /// PLE.
    pub ple_rows: usize,
    pub ple_cols: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    /// `ngram_vocab_size_base` (10_000_000): the per-head prime base.
    pub ngram_vocab_base: u64,
    pub ple_layer: usize,
    pub layer_types: Vec<LayerKind>,
    pub rope_theta: f32,
    pub partial_rotary: usize,
    pub vocab: usize,
    pub seed: u64,
    pub eos: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Linear,
    Full,
}

impl Qwen4Dims {
    pub fn from_config(v: &Value) -> Result<Self> {
        let t = v
            .get("text_config")
            .or_else(|| v.get("language_config"))
            .unwrap_or(v);
        let num = |k: &str| -> Result<usize> {
            t.get(k)
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .ok_or_else(|| Error::Header(k.to_string()))
        };
        let flt = |k: &str| -> Result<f32> {
            t.get(k)
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .ok_or_else(|| Error::Header(k.to_string()))
        };
        let layer_types: Vec<LayerKind> = t
            .get("layer_types")
            .and_then(|x| x.as_array())
            .map(|a| {
                a.iter()
                    .map(|x| {
                        if x.as_str() == Some("full_attention") {
                            LayerKind::Full
                        } else {
                            LayerKind::Linear
                        }
                    })
                    .collect()
            })
            .ok_or_else(|| Error::Header("layer_types".into()))?;
        let partial = t.get("partial_rotary_factor").and_then(|x| x.as_f64()).unwrap_or(0.25);
        let head_dim = num("head_dim")?;
        Ok(Self {
            hidden: num("hidden_size")?,
            layers: num("num_hidden_layers")?,
            q_heads: num("num_attention_heads")?,
            kv_heads: num("num_key_value_heads")?,
            head_dim,
            lin_v_heads: num("linear_num_value_heads")?,
            lin_k_heads: num("linear_num_key_heads")?,
            lin_head_k: num("linear_key_head_dim")?,
            lin_head_v: num("linear_value_head_dim")?,
            conv_kernel: num("linear_conv_kernel_dim")?,
            experts: num("num_experts")?,
            experts_per_tok: num("num_experts_per_tok")?,
            inter: num("moe_intermediate_size")?,
            shared_inter: t.get("shared_expert_intermediate_size")
                .and_then(|x| x.as_u64())
                .map(|x| x as usize)
                .unwrap_or(num("moe_intermediate_size")?),
            hc_count: num("hc_count")?,
            hc_lowrank: num("hc_lowrank")?,
            index_heads: num("indexer_n_heads")?,
            index_kv_heads: num("indexer_kv_heads")?,
            index_head_dim: num("indexer_head_dim")?,
            index_budget: num("indexer_budget")?,
            index_compress_ratio: num("indexer_compress_ratio")?,
            ple_rows: t.get("ple_rows").and_then(|x| x.as_u64()).unwrap_or(1250028) as usize,
            ngram_vocab_base: t
                .get("ngram_vocab_size_base")
                .and_then(|x| x.as_u64())
                .unwrap_or(10_000_000),
            ple_cols: t.get("ple_cols").and_then(|x| x.as_u64()).unwrap_or(128) as usize,
            ngram_size: num("ngram_size")?,
            heads_per_ngram: num("heads_per_ngram")?,
            ple_layer: t
                .get("ple_layer_ids")
                .and_then(|x| x.as_array())
                .and_then(|a| a.first())
                .and_then(|x| x.as_u64())
                .map(|x| (x - 1) as usize) // checkpoint names use 1-based ids
                .unwrap_or(1),
            layer_types,
            rope_theta: flt("rope_theta").unwrap_or(10_000_000.0),
            partial_rotary: (head_dim as f64 * partial).round() as usize,
            vocab: num("vocab_size")?,
            seed: t.get("seed").and_then(|x| x.as_u64()).unwrap_or(1234),
            eos: t
                .get("eos_token_id")
                .and_then(|x| x.as_u64())
                .map(|x| x as u32)
                .unwrap_or(248_044),
        })
    }

    pub fn hc_hidden(&self) -> usize {
        self.hc_count * self.hidden
    }

    /// Q heads x head_dim (the QSA attention width).
    pub fn q_dim(&self) -> usize {
        self.q_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// DeltaNet value width.
    pub fn lin_v_dim(&self) -> usize {
        self.lin_v_heads * self.lin_head_v
    }

    /// DeltaNet key width (per projection).
    pub fn lin_k_dim(&self) -> usize {
        self.lin_k_heads * self.lin_head_k
    }

    /// DeltaNet conv input width: qkv = k + k + v.
    pub fn lin_conv_dim(&self) -> usize {
        2 * self.lin_k_dim() + self.lin_v_dim()
    }

    pub fn is_full(&self, layer: usize) -> bool {
        self.layer_types.get(layer) == Some(&LayerKind::Full)
    }
}

/// SplitMix64 constants (transformers `_splitmix64`), used by the PLE hash.
const MASK64: u64 = u64::MAX;
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA) & MASK64;
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1) & MASK64;
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2) & MASK64;
    value ^ (value >> 31)
}

/// Per-layer PLE multipliers: `2 * (splitmix64(seed + PRIME_1 * layer_idx
/// + GAMMA * (i+1)) % half) + 1`, `half = max(1, i64::MAX / vocab)`.
pub fn ple_multipliers(vocab: usize, ngram_size: usize, ple_layer_index: usize, seed: u64) -> Vec<u64> {
    let max_long = (1_u64 << 63) - 1;
    let multiplier_max = max_long / vocab.max(1) as u64;
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1 * ple_layer_index as u64);
    (0..ngram_size)
        .map(|index| {
            let value = base_seed
                .wrapping_add(SPLITMIX_GAMMA * (index as u64 + 1))
                & MASK64;
            2 * (splitmix64(value) % half_bound) + 1
        })
        .collect()
}

/// The nth prime strictly after `start` (transformers `_find_nth_prime_after`).
pub fn nth_prime_after(start: u64, count: u64) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let mut divisor = 3_u64;
    while divisor * divisor <= value {
        if value % divisor == 0 {
            return false;
        }
        divisor += 2;
    }
    true
}

/// PLE lookup-head vocabulary layout, mirroring the checkpoint buffers.
///
/// 16 heads: heads `[0..8)` hash bigrams, heads `[8..16)` hash trigrams;
/// head h's vocab size is the (`ple_layer_index * 16 + h + 1`)-th prime
/// after `ngram_vocab_size_base - 1`; the global table is the concatenation
/// of the head tables (`head_offsets`).
#[derive(Debug, Clone)]
pub struct PleLayout {
    pub head_vocab_sizes: Vec<u64>,
    pub head_offsets: Vec<u64>,
    /// Total unpadded vocab (the sum); rows are padded to a 512 multiple.
    pub total_vocab: u64,
    pub padded_vocab: u64,
    pub multipliers: Vec<u64>,
}

impl PleLayout {
    pub fn build(dims: &Qwen4Dims) -> Self {
        let ngram_heads = (dims.ngram_size - 1) * dims.heads_per_ngram;
        let mut head_vocab_sizes = Vec::with_capacity(ngram_heads);
        let mut head_offsets = Vec::with_capacity(ngram_heads);
        let mut total = 0_u64;
        for head_idx in 0..ngram_heads {
            let global = dims.ple_layer * ngram_heads + head_idx;
            // The head vocab base is `ngram_vocab_size_base` (10_000_000 in
            // this checkpoint), NOT the per-shard row count — the embedding
            // table simply over-allocates 1,250,028 rows per shard.
            let size = nth_prime_after(dims.ngram_vocab_base, global as u64 + 1);
            head_vocab_sizes.push(size);
            head_offsets.push(total);
            total += size;
        }
        let divisor = 512_u64;
        let padded = total.div_ceil(divisor) * divisor;
        Self {
            head_vocab_sizes,
            head_offsets,
            total_vocab: total,
            padded_vocab: padded,
            multipliers: ple_multipliers(dims.vocab, dims.ngram_size, dims.ple_layer, dims.seed),
        }
    }

    /// Row ids for one token: `ngram_heads` ids into the global table.
    ///
    /// `history` holds the context tokens oldest-first, length
    /// `ngram_size - 1`, already EOS-reset at segment boundaries; `token`
    /// is the current token.  Mirrors transformers `_shift_right_ignore_eos`
    /// + the mixing loop: for n-gram order `n` (2..=3), the mixed id is
    /// `XOR_{i<n} shifted_history[i] * mult[i]`, then per-head `mixed % size
    /// + offset`.
    pub fn row_ids(&self, dims: &Qwen4Dims, history: &[u32], token: u32, out: &mut Vec<u32>) {
        out.clear();
        let ctx = dims.ngram_size - 1;
        // shifted history: shifted_tokens[0] = token, [i] = history[len-i]
        let mut shifted: Vec<u64> = Vec::with_capacity(dims.ngram_size);
        shifted.push(token as u64);
        for i in 0..ctx {
            let tok = if i < history.len() { history[history.len() - 1 - i] } else { dims.eos };
            shifted.push(tok as u64);
        }
        for ngram in 2..=dims.ngram_size {
            let start = ((ngram - 2) * dims.heads_per_ngram) as usize;
            let end = start + dims.heads_per_ngram as usize;
            let mut mixed = shifted[0].wrapping_mul(self.multipliers[0]);
            for position in 1..ngram {
                mixed ^= shifted[position].wrapping_mul(self.multipliers[position]);
            }
            for h in start..end {
                let id = (mixed % self.head_vocab_sizes[h])
                    .wrapping_add(self.head_offsets[h]);
                out.push(id as u32);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dims() -> Qwen4Dims {
        Qwen4Dims {
            hidden: 2048,
            layers: 40,
            q_heads: 16,
            kv_heads: 2,
            head_dim: 256,
            lin_v_heads: 32,
            lin_k_heads: 16,
            lin_head_k: 128,
            lin_head_v: 128,
            conv_kernel: 4,
            experts: 256,
            experts_per_tok: 8,
            inter: 512,
            shared_inter: 512,
            hc_count: 4,
            hc_lowrank: 256,
            index_heads: 4,
            index_kv_heads: 1,
            index_head_dim: 128,
            index_budget: 2048,
            index_compress_ratio: 4,
            ple_rows: 1_250_028,
            ngram_vocab_base: 10_000_000,
            ple_cols: 128,
            ngram_size: 3,
            heads_per_ngram: 8,
            ple_layer: 0,
            layer_types: vec![LayerKind::Linear, LayerKind::Full],
            rope_theta: 10_000_000.0,
            partial_rotary: 64,
            vocab: 248_320,
            seed: 1234,
            eos: 248_044,
        }
    }

    /// Checkpoint truth: layer_multipliers = (23703573157769, 20109073645365,
    /// 8052911324071) with seed 1234, ple_layer_index 0.
    #[test]
    fn multipliers_match_checkpoint() {
        let m = ple_multipliers(248_320, 3, 0, 1234);
        assert_eq!(m, vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]);
    }

    /// Checkpoint truth: head sizes are the 1st..16th primes after 10^7-1
    /// (offsets are their running sums).
    #[test]
    fn head_layout_matches_checkpoint() {
        let d = dims();
        let lay = PleLayout::build(&d);
        assert_eq!(lay.head_vocab_sizes[0], 10_000_019);
        assert_eq!(lay.head_vocab_sizes[15], 10_000_339);
        assert_eq!(lay.head_offsets[1], 10_000_019);
        assert_eq!(lay.total_vocab, 160_003_086);
        assert_eq!(lay.padded_vocab, 160_003_584);
    }

    #[test]
    fn row_ids_are_in_range() {
        let d = dims();
        let lay = PleLayout::build(&d);
        let mut ids = Vec::new();
        lay.row_ids(&d, &[5, 900], 12345, &mut ids);
        assert_eq!(ids.len(), 16);
        for (i, id) in ids.iter().enumerate() {
            let lo = lay.head_offsets[i] as u32;
            let hi = (lay.head_offsets[i] + lay.head_vocab_sizes[i]) as u32;
            assert!(*id >= lo && *id < hi, "id {id} out of head {i} range");
        }
    }
}

//! Inkling-2-Mini model structure over the LittleBit-2 packed artifact.
//!
//! Architecture (from the source `config.json`):
//! - text: `inkling2_loop_text`, hidden 2304, 24 layers (12 core layers run 3
//!   passes: `loop_config.core_start=6, core_end=18, num_passes=3`),
//!   vocab 201,024, 24 Q heads / 8 KV heads, head_dim 128, MoE 128 experts
//!   (8 routed per token, gate softcap 4.0, route_scale 8.0)
//! - vision: 23-layer ViT (hidden 1024, 16 heads) + projector 4096→2304
//! - MTP: 3-layer draft head (hidden 2304, ffn 9216)
//!
//! The engine runs the **text stack** end-to-end; the vision tower and MTP
//! head are optional loads (`with_vision`, `with_mtp`).

use std::collections::BTreeMap;
use std::path::Path;

use crate::artifact::LittleBitArtifact;
use crate::cpu::FactorizedWeight;
use crate::error::{Error, Result};

/// Dimensions of the text stack, from the source config.
#[derive(Debug, Clone, Copy)]
pub struct TextDims {
    pub hidden: usize,
    pub layers: usize,
    pub vocab: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub experts: usize,
    pub experts_per_tok: usize,
    pub intermediate: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
}

impl TextDims {
    /// Defaults matching `thinkingmachines/Inkling-2-Mini`.
    #[must_use]
    pub const fn inkling_2_mini() -> Self {
        Self {
            hidden: 2304,
            layers: 24,
            vocab: 201_024,
            q_heads: 24,
            kv_heads: 8,
            head_dim: 128,
            experts: 128,
            experts_per_tok: 8,
            intermediate: 1152,
            core_start: 6,
            core_end: 18,
            num_passes: 3,
        }
    }
}

/// One decoder layer's factorized weights.
#[derive(Debug)]
pub struct Layer {
    /// Attention projections (all factorized).
    pub wq_du: FactorizedWeight,
    pub wk_dv: FactorizedWeight,
    pub wv_dv: FactorizedWeight,
    pub wo_ud: FactorizedWeight,
    pub wr_du: FactorizedWeight,
    pub gate_attn: FactorizedWeight,
    /// MoE router gate — also factorized in the artifact.
    pub gate: FactorizedWeight,
    /// Router bias, `[experts]` BF16 (copied verbatim, tiny).
    pub gate_bias: Vec<f32>,
    /// Per-expert factorized FFN weights (128 each).
    pub experts_w13: Vec<FactorizedWeight>,
    pub experts_w2: Vec<FactorizedWeight>,
}

/// The Inkling-2-Mini text engine over a LittleBit-2 artifact.
pub struct InklingEngine {
    pub dims: TextDims,
    /// Embedding/unembedding: also factorized (split 208 at 0.1 bit).
    pub embed: FactorizedWeight,
    pub unembed: FactorizedWeight,
    pub layers: Vec<Layer>,
    /// Final RMSNorm weight, BF16, length `hidden`.
    pub final_norm: Vec<half::bf16>,
}

impl InklingEngine {
    /// Load the text stack from a `littlebit2-packed-v1` safetensors artifact.
    ///
    /// Decoded ±1 planes are materialized once at load time (latent-sized, not
    /// full-sized — e.g. embed is 208×2304 rather than 201024×2304).
    pub fn open(path: &Path) -> Result<Self> {
        Self::open_with_dims(path, TextDims::inkling_2_mini())
    }

    /// Load with explicit dims (for variant models).
    pub fn open_with_dims(path: &Path, dims: TextDims) -> Result<Self> {
        let artifact = LittleBitArtifact::open(path)?;
        let mut cache: BTreeMap<String, Vec<f32>> = BTreeMap::new();

        let embed = load_weight(&artifact, "model.llm.embed.weight", &mut cache)?;
        let unembed = load_weight(&artifact, "model.llm.unembed.weight", &mut cache)?;
        let final_norm = load_bf16_vec(&artifact, "model.llm.norm.weight")?;

        let mut layers = Vec::with_capacity(dims.layers);
        for l in 0..dims.layers {
            layers.push(load_layer(&artifact, l, &dims, &mut cache)?);
        }
        Ok(Self {
            dims,
            embed,
            unembed,
            layers,
            final_norm,
        })
    }
}

/// Load one factorized weight (2D) from the artifact, decoding packed words once.
fn load_weight(
    artifact: &LittleBitArtifact,
    name: &str,
    cache: &mut BTreeMap<String, Vec<f32>>,
) -> Result<FactorizedWeight> {
    let u_key = format!("{name}.U_packed");
    let v_key = format!("{name}.V_packed");
    let u_shape = artifact.shape_tensor(&format!("{name}.U_shape"))?;
    let v_shape = artifact.shape_tensor(&format!("{name}.V_shape"))?;
    // U_shape is [out, s]; V_shape is [s, in].
    let (out_features, latent) = (u_shape[0], u_shape[1]);
    let (latent_v, in_features) = (v_shape[0], v_shape[1]);
    if latent != latent_v {
        return Err(Error::InvalidFormat(format!(
            "{name}: U latent {latent} != V latent {latent_v}"
        )));
    }
    let u1 = load_bf16_vec(artifact, &format!("{name}.u1"))?;
    let u2 = load_bf16_vec(artifact, &format!("{name}.u2"))?;
    let v1 = load_bf16_vec(artifact, &format!("{name}.v1"))?;
    let v2 = load_bf16_vec(artifact, &format!("{name}.v2"))?;
    let u_packed = artifact.packed_words(&u_key)?.to_vec();
    let v_packed = artifact.packed_words(&v_key)?.to_vec();
    let g = crate::scales::fused_v1u2(
        &crate::scales::bf16_to_f32(
            &v1.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>(),
        ),
        &crate::scales::bf16_to_f32(
            &u2.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>(),
        ),
    );
    // Decode with caching keyed by (name, part) — mostly redundant here since
    // each weight is loaded exactly once, but keeps MoE loads symmetric.
    let u = decode_cached(cache, &u_key, &u_packed, out_features, latent);
    let v = decode_cached(cache, &v_key, &v_packed, latent, in_features);
    Ok(FactorizedWeight {
        u,
        v,
        g,
        v2,
        u1,
        out_features,
        in_features,
        latent,
    })
}

fn decode_cached(
    cache: &mut BTreeMap<String, Vec<f32>>,
    key: &str,
    words: &[u8],
    n_rows: usize,
    n_cols: usize,
) -> Vec<f32> {
    if let Some(v) = cache.get(key) {
        return v.clone();
    }
    let v = crate::decode::decode_packed_words(words, n_rows, n_cols);
    cache.insert(key.to_string(), v.clone());
    v
}

/// Load one 3D MoE expert stack as `experts` separate factorized weights.
fn load_experts(
    artifact: &LittleBitArtifact,
    name: &str,
    experts: usize,
    cache: &mut BTreeMap<String, Vec<f32>>,
) -> Result<Vec<FactorizedWeight>> {
    // U_packed shape tensor: [E, out, words_per_row(s)]
    let u_shape = artifact.shape_tensor(&format!("{name}.U_shape"))?;
    let v_shape = artifact.shape_tensor(&format!("{name}.V_shape"))?;
    // Source MoE shape stored as [E, out, s] for U and [E, s, in] for V.
    let (out_features, latent) = (u_shape[1], u_shape[2]);
    let (latent_v, in_features) = (v_shape[1], v_shape[2]);
    if latent != latent_v {
        return Err(Error::InvalidFormat(format!(
            "{name}: U latent {latent} != V latent {latent_v}"
        )));
    }
    let u1_flat = load_bf16_vec(artifact, &format!("{name}.u1"))?;
    let u2_flat = load_bf16_vec(artifact, &format!("{name}.u2"))?;
    let v1_flat = load_bf16_vec(artifact, &format!("{name}.v1"))?;
    let v2_flat = load_bf16_vec(artifact, &format!("{name}.v2"))?;
    let u1_stride = u1_flat.len() / experts;
    let u2_stride = u2_flat.len() / experts;
    let v1_stride = v1_flat.len() / experts;
    let v2_stride = v2_flat.len() / experts;
    let u_packed = artifact.packed_words(&format!("{name}.U_packed"))?.to_vec();
    let v_packed = artifact.packed_words(&format!("{name}.V_packed"))?.to_vec();
    let u_row_bytes = u_shape[2].div_ceil(32) * 4; // words_per_row(s) * 4 — careful: shape stores [E, out, s]
    let _ = u_row_bytes;
    // Packed U layout: [E, out, ceil(s/32)] I32 words.
    let u_words_per_expert = out_features * latent.div_ceil(32);
    let v_words_per_expert = latent * in_features.div_ceil(32);
    let mut out = Vec::with_capacity(experts);
    for e in 0..experts {
        let u_slice = &u_packed[e * u_words_per_expert * 4..(e + 1) * u_words_per_expert * 4];
        let v_slice = &v_packed[e * v_words_per_expert * 4..(e + 1) * v_words_per_expert * 4];
        let u = crate::decode::decode_packed_words(u_slice, out_features, latent);
        let v = crate::decode::decode_packed_words(v_slice, latent, in_features);
        let g = crate::scales::fused_v1u2(
            &crate::scales::bf16_to_f32(
                &v1_flat[e * v1_stride..(e + 1) * v1_stride]
                    .iter()
                    .flat_map(|h| h.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
            &crate::scales::bf16_to_f32(
                &u2_flat[e * u2_stride..(e + 1) * u2_stride]
                    .iter()
                    .flat_map(|h| h.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
        );
        out.push(FactorizedWeight {
            u,
            v,
            g,
            v2: v2_flat[e * v2_stride..(e + 1) * v2_stride].to_vec(),
            u1: u1_flat[e * u1_stride..(e + 1) * u1_stride].to_vec(),
            out_features,
            in_features,
            latent,
        });
    }
    let _ = cache; // MoE paths decode directly (stacks are large; no reuse)
    Ok(out)
}

fn load_layer(
    artifact: &LittleBitArtifact,
    layer: usize,
    dims: &TextDims,
    cache: &mut BTreeMap<String, Vec<f32>>,
) -> Result<Layer> {
    let p = move |n: &str| format!("model.llm.layers.{layer}.{n}");
    let gate_bias = load_f32_vec(artifact, &p("mlp.gate.bias"))?;
    let experts_w13 = load_experts(artifact, &p("mlp.experts.w13_weight"), dims.experts, cache)?;
    let experts_w2 = load_experts(artifact, &p("mlp.experts.w2_weight"), dims.experts, cache)?;
    Ok(Layer {
        wq_du: load_weight(artifact, &p("attn.wq_du.weight"), cache)?,
        wk_dv: load_weight(artifact, &p("attn.wk_dv.weight"), cache)?,
        wv_dv: load_weight(artifact, &p("attn.wv_dv.weight"), cache)?,
        wo_ud: load_weight(artifact, &p("attn.wo_ud.weight"), cache)?,
        wr_du: load_weight(artifact, &p("attn.wr_du.weight"), cache)?,
        gate_attn: load_weight(artifact, &p("attn.gate_attn.weight"), cache)?,
        gate: load_weight(artifact, &p("mlp.gate.weight"), cache)?,
        gate_bias,
        experts_w13,
        experts_w2,
    })
}

fn load_f32_vec(artifact: &LittleBitArtifact, name: &str) -> Result<Vec<f32>> {
    let bytes = artifact.f32_bytes(name)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| f32::from_le_bytes(*w))
        .collect())
}

fn load_bf16_vec(artifact: &LittleBitArtifact, name: &str) -> Result<Vec<half::bf16>> {
    let bytes = artifact.bf16_bytes(name)?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|h| half::bf16::from_le_bytes(*h))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logical_name_strips_all_suffixes() {
        assert_eq!(
            LittleBitArtifact::logical_name("layers.0.mlp.down_proj.weight.U_packed"),
            "layers.0.mlp.down_proj.weight"
        );
        assert_eq!(
            LittleBitArtifact::logical_name("layers.0.mlp.down_proj.weight.v2"),
            "layers.0.mlp.down_proj.weight"
        );
    }
}

#[cfg(test)]
mod artifact_tests {
    use super::*;

    #[test]
    #[ignore = "requires /tmp/lb2final/output (kaggle artifact)"]
    fn loads_real_artifact_and_runs_one_layer() {
        let path = std::path::Path::new("/tmp/lb2final/output/littlebit-00001.safetensors");
        if !path.is_file() {
            eprintln!("artifact missing; skipping");
            return;
        }
        let t0 = std::time::Instant::now();
        let engine = InklingEngine::open(path).expect("engine open");
        println!("load: {:.2}s", t0.elapsed().as_secs_f64());
        println!(
            "layers loaded: {}, embed [out={}, in={}, latent={}]",
            engine.layers.len(),
            engine.embed.out_features,
            engine.embed.in_features,
            engine.embed.latent
        );
        assert_eq!(engine.layers.len(), engine.dims.layers);
        assert_eq!(engine.embed.latent, 208, "embed split_dim at 0.1 bit");
        // Forward through the embedding factorization for one token.
        let x = vec![0.01_f32; engine.dims.hidden];
        let y = engine.embed.forward(&x);
        assert_eq!(y.len(), engine.embed.out_features);
        println!("embed forward out: {} values", y.len());
    }
}

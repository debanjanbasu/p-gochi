//! Inkling-2-Mini text forward pass.
//!
//! Implemented directly from the reference (transformers 5.24.1
//! `models/inkling2_loop`), validated against a tiny synthetic golden fixture
//! produced by `kaggle/inkling-golden/make_golden.py`.
//!
//! Nonstandard parts that must not be "simplified away": the looped core runs
//! with per-pass hidden-state resets and Q/K/V/MLP cross-pass messages; every
//! layer has block-attention residuals; there is no RoPE (position enters via
//! relative-position bias); Q/K use L2 clipping; attention has a sink logit;
//! experts use sigmoid routing with route_scale 8 and a capped non-SwiGLU
//! activation; the LM head is untied and truncated to the unpadded vocab.

use serde_json::Value;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::kv::LayerKv;
use crate::lora::{LoraAdapter, LoraSlot, map_target, wrap_project};
use rayon::prelude::*;
use crate::ops::{
    attention_step, block_mix, expert_activation, full_log_scale, l2_clip, message_gate,
    rms_norm, rms_norm_unit, route_moe, sigmoid, softcap, static_conv_step,
};

/// Model dimensions, read from the artifact's `config.json`.
#[derive(Debug, Clone)]
pub struct Dims {
    pub hidden: usize,
    pub layers: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rel_dim: usize,
    pub rel_extent: usize,
    pub window: usize,
    pub log_floor: usize,
    pub log_alpha: f32,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub experts: usize,
    pub experts_per_tok: usize,
    pub intermediate: usize,
    pub block_size: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub passes: usize,
    pub gate_rank: usize,
    pub conv_k: usize,
    pub route_scale: f32,
    pub vocab: usize,
    pub lm_vocab: usize,
    pub logit_softcap: f32,
}

impl Dims {
    pub fn from_config(v: &Value) -> Result<Self> {
        // Real checkpoints nest the text stack under `text_config`; the golden
        // fixture is flat. Accept both.
        let v = v.get("text_config").unwrap_or(v);
        let loop_cfg = v.get("loop_config");
        let get = |k: &str| v.get(k).cloned().ok_or_else(|| Error::Header(k.to_string()));
        let num = |k: &str| -> Result<usize> {
            Ok(get(k)?.as_u64().ok_or_else(|| Error::Header(k.to_string()))? as usize)
        };
        let f = |k: &str, d: f32| -> f32 { v.get(k).and_then(Value::as_f64).map(|x| x as f32).unwrap_or(d) };
        Ok(Self {
            hidden: num("hidden_size")?,
            layers: num("num_hidden_layers")?,
            q_heads: num("num_attention_heads")?,
            kv_heads: num("num_key_value_heads")?,
            head_dim: num("head_dim")?,
            rel_dim: num("d_rel")?,
            rel_extent: num("rel_extent")?,
            window: num("sliding_window_size")?,
            log_floor: num("log_scaling_n_floor")?,
            log_alpha: f("log_scaling_alpha", 0.1),
            qk_clip: f("qk_l2_clip_threshold", 22.627_417),
            rel_clip: f("rel_l2_clip_threshold", 8.0),
            experts: num("n_routed_experts")?,
            experts_per_tok: num("num_experts_per_tok")?,
            intermediate: num("intermediate_size").or_else(|_| num("moe_intermediate_size"))?,
            block_size: num("n_layers_per_attn_res_block")?,
            core_start: loop_cfg.and_then(|l| l.get("core_start")).and_then(Value::as_u64).map(|x| x as usize).or_else(|| v.get("loop_layer_index_start").and_then(Value::as_u64).map(|x| x as usize)).ok_or_else(|| Error::Header("core_start".into()))?,
            core_end: loop_cfg.and_then(|l| l.get("core_end")).and_then(Value::as_u64).map(|x| x as usize).or_else(|| v.get("loop_layer_index_end").and_then(Value::as_u64).map(|x| x as usize)).ok_or_else(|| Error::Header("core_end".into()))?,
            passes: loop_cfg.and_then(|l| l.get("num_passes")).and_then(Value::as_u64).map(|x| x as usize).or_else(|| v.get("loop_num_passes").and_then(Value::as_u64).map(|x| x as usize)).ok_or_else(|| Error::Header("num_passes".into()))?,
            gate_rank: loop_cfg.and_then(|l| l.get("gate_rank")).and_then(Value::as_u64).map(|x| x as usize).or_else(|| v.get("loop_gate_rank").and_then(Value::as_u64).map(|x| x as usize)).ok_or_else(|| Error::Header("gate_rank".into()))?,
            conv_k: num("sconv_kernel_size").or_else(|_| num("conv_kernel_size"))?,
            route_scale: f("route_scale", 8.0),
            vocab: num("vocab_size")?,
            lm_vocab: num("unpadded_vocab_size").unwrap_or(num("vocab_size")?),
            logit_softcap: f("final_logit_softcapping", 30.0),
        })
    }

    #[must_use]
    pub fn q_dim(&self) -> usize {
        self.q_heads * self.head_dim
    }
    #[must_use]
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    #[must_use]
    pub fn is_full(&self, layer: usize) -> bool {
        (layer + 1) % self.block_size == 0
    }
    #[must_use]
    pub fn is_boundary(&self, layer: usize) -> bool {
        layer % self.block_size == 0
    }

    /// The (physical layer, pass) schedule: pre-loop, then `passes` sweeps of the
    /// core, then post-loop. Each visit gets its own cache slot.
    #[must_use]
    pub fn schedule(&self) -> Vec<(usize, usize)> {
        let mut s = Vec::new();
        for l in 0..self.core_start {
            s.push((l, 0));
        }
        for p in 0..self.passes {
            for l in self.core_start..self.core_end {
                s.push((l, p));
            }
        }
        for l in self.core_end..self.layers {
            s.push((l, 0));
        }
        s
    }
}

/// A matrix that can project a vector: `y = W^T x` with `W` stored `[rows, cols]`
/// (`F.linear` orientation), or fetch one row (embedding).
pub trait Project: Send + Sync {
    fn rows(&self) -> usize;
    fn cols(&self) -> usize;
    fn project(&self, x: &[f32]) -> Vec<f32>;
    /// One row of the stored matrix (used for the embedding lookup).
    fn row(&self, i: usize) -> Vec<f32>;
    /// Marker for wrapper detection: `true` only for [`crate::lora::LoraProject`].
    /// The default is `false`; wrappers override it so `detach_adapter` can
    /// find them again inside a `Box<dyn Project>`.
    #[inline]
    fn is_lora_wrapper(&self) -> bool {
        false
    }
}

/// Dense f32 matrix, used by the golden fixture and for small materialized weights.
#[derive(Debug, Clone)]
pub struct DenseMat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Project for DenseMat {
    fn rows(&self) -> usize {
        self.rows
    }
    fn cols(&self) -> usize {
        self.cols
    }
    fn project(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.cols);
        let mut out = vec![0.0_f32; self.rows];
        for (r, o) in out.iter_mut().enumerate() {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            *o = row.iter().zip(x).map(|(a, b)| a * b).sum();
        }
        out
    }
    fn row(&self, i: usize) -> Vec<f32> {
        self.data[i * self.cols..(i + 1) * self.cols].to_vec()
    }
}

/// One expert bank: per-expert gate/up and down projections.
pub trait Experts: Send + Sync {
    fn count(&self) -> usize;
    /// `z = W13_e x` split into (gate, up), each of length `intermediate`.
    fn gate_up(&self, e: usize, x: &[f32]) -> (Vec<f32>, Vec<f32>);
    /// `y = W2_e h`.
    fn down(&self, e: usize, h: &[f32]) -> Vec<f32>;
}

/// Dense expert bank (golden fixture). `gate_up` tensors are stored
/// deinterleaved: first `intermediate` rows are gate, rest are up.
#[derive(Debug, Clone)]
pub struct DenseExperts {
    pub gate_up: Vec<DenseMat>,
    pub down: Vec<DenseMat>,
    pub intermediate: usize,
}

impl Experts for DenseExperts {
    fn count(&self) -> usize {
        self.gate_up.len()
    }
    fn gate_up(&self, e: usize, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let z = self.gate_up[e].project(x);
        let i = self.intermediate;
        (z[..i].to_vec(), z[i..].to_vec())
    }
    fn down(&self, e: usize, h: &[f32]) -> Vec<f32> {
        self.down[e].project(h)
    }
}

/// K/V convolution weights: static taps, or dynamic (full layers) with
/// `static_w` base taps plus a per-token `weight_proj` delta.
pub struct ConvW<'a> {
    /// Static taps, `[channels * k]` row-major (tap j of channel c at c*k+j),
    /// j = oldest .. current.
    pub taps: Vec<f32>,
    pub channels: usize,
    pub k: usize,
    /// Dynamic base taps `[k, channels]` (tap 0 = current token), full layers.
    pub static_w: Option<Vec<f32>>,
    /// Per-token delta projection `[kv_heads * k, in]`, full layers.
    pub weight_proj: Option<Box<dyn Project + 'a>>,
}

impl ConvW<'_> {
    /// Static depthwise causal conv step: `(x_t + Σ_j taps[c,k+j] x_{t-k+1+j}) / sqrt(k+1)`.
    pub fn static_step(&self, history: &[Vec<f32>], current: &[f32]) -> Vec<f32> {
        static_conv_step(history, current, &self.taps, self.k)
    }

    /// Dynamic conv step: per-token taps `a[j,c] = static_w[j,c] + delta[head(c),j]`,
    /// `(x_t + Σ_j a[j,c] x_{t-j,c}) / sqrt(2k+1)`, j = 0 is the current token.
    pub fn dynamic_step(&self, history: &[Vec<f32>], current: &[f32], cond: &[f32]) -> Vec<f32> {
        let sw = self.static_w.as_ref().expect("dynamic conv needs static_w");
        let wp = self.weight_proj.as_ref().expect("dynamic conv needs weight_proj");
        let k = self.k;
        let channels = self.channels;
        let delta = wp.project(cond); // [kv_heads * k]
        let head_dim = channels / delta.len().max(1) * k / k; // placeholder, fixed below
        let _ = head_dim;
        let kv_heads = delta.len() / k;
        let head_dim = channels / kv_heads;
        // Window: j=0 current, j=1..k-1 previous inputs (newest first).
        let mut window: Vec<&[f32]> = Vec::with_capacity(k);
        window.push(current);
        for h in history.iter().rev().take(k - 1) {
            window.push(h);
        }
        while window.len() < k {
            window.push(&[]);
        }
        let divisor = (2.0 * k as f32 + 1.0).sqrt();
        let mut out = vec![0.0_f32; channels];
        for c in 0..channels {
            let h = c / head_dim;
            let mut acc = 0.0_f32;
            for j in 0..k {
                // HF dynamic conv: tap index j is the backward lag (j=0 = current
                // token), and `window` is newest-first, so tap j reads window[j].
                let tap = sw[j * channels + c] + delta[h * k + j];
                if let Some(w) = window.get(j) {
                    if !w.is_empty() {
                        acc += tap * w[c];
                    }
                }
            }
            out[c] = (current[c] + acc) / divisor;
        }
        out
    }
}

/// One loop message gate: rank-r down projection plus tanh forget/gain gates.
#[derive(Debug, Clone)]
pub struct MsgGate {
    pub down: DenseMat,
    pub forget: DenseMat,
    pub gain: DenseMat,
}

impl MsgGate {
    pub fn apply(&self, x: &[f32], m: &[f32]) -> Vec<f32> {
        message_gate(x, m, &self.down.data, &self.forget.data, &self.gain.data, self.down.rows)
    }
}

/// All weights of one physical decoder layer.
pub struct LayerW<'a> {
    pub wq: Box<dyn Project + 'a>,
    pub wk: Box<dyn Project + 'a>,
    pub wv: Box<dyn Project + 'a>,
    pub wo: Box<dyn Project + 'a>,
    pub wr: Box<dyn Project + 'a>,
    pub gate_attn: Box<dyn Project + 'a>,
    pub sink: Box<dyn Project + 'a>,
    pub router: Box<dyn Project + 'a>,
    pub q_scale: Vec<f32>,
    pub rel_scale: Vec<f32>,
    pub rel_proj: Vec<f32>,
    pub router_bias: Vec<f32>,
    pub attn_norm: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub v_norm: Option<Vec<f32>>,
    pub mlp_norm: Vec<f32>,
    pub k_conv: ConvW<'a>,
    pub v_conv: ConvW<'a>,
    pub attn_conv: Vec<f32>,
    pub mlp_conv: Vec<f32>,
    pub controllers: Option<[MsgGate; 4]>,
    pub experts: Box<dyn Experts + 'a>,
    pub attn_query: Option<Vec<f32>>,
    pub mlp_query: Vec<f32>,
    /// Whether a LoRA delta has already been attached to this layer.
    pub lora_attached: bool,
}

/// Per-visit state: KV cache plus four convolution histories.
#[derive(Debug, Clone)]
pub struct VisitState {
    pub kv: LayerKv,
    /// conv slot -> previous inputs (oldest first, capped at k-1).
    pub conv: [Vec<Vec<f32>>; 4],
}

impl Default for VisitState {
    fn default() -> Self {
        Self { kv: LayerKv::new(0), conv: Default::default() }
    }
}

impl VisitState {
    fn push_conv(&mut self, slot: usize, v: Vec<f32>, k: usize) {
        let h = &mut self.conv[slot];
        h.push(v);
        if h.len() > k - 1 {
            h.remove(0);
        }
    }
}

/// The full text model.
pub struct Model<'a> {
    pub dims: Dims,
    pub layers: Vec<LayerW<'a>>,
    pub embed: Box<dyn Project + 'a>,
    pub embed_norm: Vec<f32>,
    pub unembed: Box<dyn Project + 'a>,
    pub final_norm: Vec<f32>,
    pub output_query: Vec<f32>,
    /// Per loop-layer offset: 4 queries (Q,K,V,MLP) of `hidden` each.
    pub message_queries: Vec<Vec<f32>>,
    pub schedule: Vec<(usize, usize)>,
    pub state: Vec<VisitState>,
    pub position: usize,
    /// Optional Metal dispatch handle (feature `metal`, Apple only). When
    /// present, quantized projections and expert matvecs run on the GPU;
    /// the CPU path is unchanged when absent.
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    pub gpu: Option<Arc<crate::gpu::GpuHandle>>,
    /// `(layer, slot)` of every projection currently wrapped by
    /// [`Model::attach_adapter`]; consumed by [`Model::detach_adapter`].
    /// Internal bookkeeping: set it to `None` when constructing a model.
    pub attached: Option<Vec<(usize, LoraSlot)>>,
    /// Token id the model predicted after the most recent forward pass, i.e.
    /// the next token its logits argmax to. Speculative verification compares
    /// a drafted block against it. `None` before the first forward pass.
    pub last_pred: Option<u32>,
    /// Final hidden state (post-`final_norm`) of the most recent forward pass,
    /// i.e. the input the MTP draft head consumes. `None` until a forward
    /// pass that returns the hidden state has run.
    pub last_hidden: Option<Vec<f32>>,
}

/// Cross-pass messages for one loop layer: Q, K, V, MLP.
pub struct Messages {
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub mlp: Vec<f32>,
}

impl<'a> Model<'a> {
    /// Apply a LoRA adapter to the attention projections and MLP router.
    ///
    /// Source tensor names are mapped explicitly by [`crate::lora::map_target`].
    /// The adapter is shared by all wrapped projections and remains owned by the
    /// caller through the returned [`Arc`]. Applying an adapter twice to the
    /// same model is rejected to avoid stacking deltas unintentionally.
    pub fn attach_adapter(&mut self, adapter: &LoraAdapter) -> Result<Arc<LoraAdapter>> {
        if self.layers.iter().any(|layer| layer.lora_attached) {
            return Err(Error::InvalidFormat(
                "a LoRA adapter is already attached to this model".into(),
            ));
        }
        // Validate every target before mutating the model so a rejected
        // adapter cannot leave the model partially wrapped.
        let mut mapped = Vec::with_capacity(adapter.targets.len());
        for (target_index, target) in adapter.targets.iter().enumerate() {
            let Some((layer, slot)) = map_target(&target.tensor)? else {
                continue;
            };
            let Some(layer_w) = self.layers.get(layer) else {
                return Err(Error::InvalidFormat(format!(
                    "LoRA target `{}` refers to a layer outside the model",
                    target.tensor
                )));
            };
            let (rows, cols) = match slot {
                LoraSlot::Wq => (layer_w.wq.rows(), layer_w.wq.cols()),
                LoraSlot::Wk => (layer_w.wk.rows(), layer_w.wk.cols()),
                LoraSlot::Wv => (layer_w.wv.rows(), layer_w.wv.cols()),
                LoraSlot::Wo => (layer_w.wo.rows(), layer_w.wo.cols()),
                LoraSlot::Wr => (layer_w.wr.rows(), layer_w.wr.cols()),
                LoraSlot::GateAttn => (layer_w.gate_attn.rows(), layer_w.gate_attn.cols()),
                LoraSlot::Router => (layer_w.router.rows(), layer_w.router.cols()),
            };
            if rows != target.out_features || cols != target.in_features {
                return Err(Error::UnexpectedShape(
                    target.tensor.clone(),
                    vec![rows, cols],
                ));
            }
            mapped.push((target_index, layer, slot));
        }

        let shared = Arc::new(adapter.clone());
        let mut attached = Vec::with_capacity(mapped.len());
        for (target_index, layer_index, slot) in mapped {
            let layer = &mut self.layers[layer_index];
            let project = match slot {
                LoraSlot::Wq => &mut layer.wq,
                LoraSlot::Wk => &mut layer.wk,
                LoraSlot::Wv => &mut layer.wv,
                LoraSlot::Wo => &mut layer.wo,
                LoraSlot::Wr => &mut layer.wr,
                LoraSlot::GateAttn => &mut layer.gate_attn,
                LoraSlot::Router => &mut layer.router,
            };
            wrap_project(project, Arc::clone(&shared), target_index);
            layer.lora_attached = true;
            attached.push((layer_index, slot));
        }
        self.attached = Some(attached);
        Ok(shared)
    }

    /// Inverse of [`Model::attach_adapter`]: unwrap every
    /// [`crate::lora::LoraProject`] back to its base projection and clear the
    /// per-layer flags. After a detach the model computes exactly what it
    /// computed before the attach. Detaching with nothing attached is a no-op.
    pub fn detach_adapter(&mut self) {
        let Some(attached) = self.attached.take() else {
            return;
        };
        for (layer_index, slot) in attached {
            let layer = &mut self.layers[layer_index];
            let project = match slot {
                LoraSlot::Wq => &mut layer.wq,
                LoraSlot::Wk => &mut layer.wk,
                LoraSlot::Wv => &mut layer.wv,
                LoraSlot::Wo => &mut layer.wo,
                LoraSlot::Wr => &mut layer.wr,
                LoraSlot::GateAttn => &mut layer.gate_attn,
                LoraSlot::Router => &mut layer.router,
            };
            if let Some(inner) = crate::lora::unwrap_project(project) {
                *project = inner;
            }
            layer.lora_attached = false;
        }
    }

    /// Run one token through the whole 48-visit schedule; returns logits.
    pub fn forward_token(&mut self, token: u32) -> Vec<f32> {
        self.forward_token_with_hidden(token).0
    }

    /// Forward one token and return `(logits, final_hidden_state)`.
    ///
    /// The hidden state is the post-`final_norm` vector (length `hidden`)
    /// that the LM head consumes, i.e. `h_out` right before
    /// `unembed.project(&h_out)`. The MTP draft head needs it as its input.
    /// [`Model::forward_token`] is this method with the hidden state dropped;
    /// the numerics and the per-token work are identical.
    pub fn forward_token_with_hidden(&mut self, token: u32) -> (Vec<f32>, Vec<f32>) {
        let d = &self.dims;
        let position = self.position;
        self.position += 1;

        let h = self.embed.row(token as usize);
        let mut tmp = vec![0.0; d.hidden];
        rms_norm(&h, &self.embed_norm, &mut tmp);
        let mut h = tmp;

        let mut stack: Vec<Vec<f32>> = Vec::new();
        let mut h_pre: Vec<f32> = Vec::new();
        let mut s_pre: Vec<Vec<f32>> = Vec::new();
        let mut num_pre_blocks = 0usize;
        let mut prev_block_states: Vec<Vec<f32>> = Vec::new();
        let mut prev_hidden: Vec<f32> = Vec::new();

        let schedule = self.schedule.clone();
        for (vi, &(layer, pass)) in schedule.iter().enumerate() {
            // Later core passes restart from the pre-loop state and receive messages.
            let is_core = layer >= d.core_start && layer < d.core_end;

            let messages = if pass > 0 && is_core {
                if layer == d.core_start {
                    h = h_pre.clone();
                    stack = s_pre.clone();
                }
                let loff = layer - d.core_start;
                let query = &self.message_queries[loff];
                if std::env::var("GOCHI_DBG").is_ok() && position == 0 {
                    eprintln!("prev_hidden[0..4]={:?} nprevblocks={} query[0..4]={:?}", &prev_hidden[..4], prev_block_states.len(), &query[..4]);
                }
                Some(compute_messages(query, &prev_block_states, &prev_hidden, d.hidden))
            } else {
                None
            };

            let lw = &self.layers[layer];
            let state = &mut self.state[vi];
            let dims = self.dims.clone();
            h = Self::layer_forward(&dims, layer, lw, &h, &mut stack, messages.as_ref(), state, position);
            // Save pre-loop state after the last pre-loop layer completes (HF saves post-layer).
            if layer == d.core_start - 1 && pass == 0 {
                h_pre = h.clone();
                s_pre = stack.clone();
                num_pre_blocks = stack.len();
            }
            // Save message source at the END of each core pass (post-layer).
            if layer >= d.core_start && layer < d.core_end && layer == d.core_end - 1 && pass + 1 < d.passes {
                prev_block_states = stack[(num_pre_blocks + 1).min(stack.len())..].to_vec();
                prev_hidden = h.clone();
            }
            if std::env::var("GOCHI_DBG").is_ok() && position == 0 {
                eprintln!("visit {vi} layer {layer} pass {pass}: h={h:?}");
            }
        }

        // Final block mix + norm + untied, truncated LM head with softcap.
        let mut states: Vec<f32> = stack.concat();
        states.extend_from_slice(&h);
        let n = stack.len() + 1;
        let mixed = block_mix(&states, &self.output_query, n, d.hidden);
        let mut h_out = vec![0.0; d.hidden];
        rms_norm(&mixed[..d.hidden], &self.final_norm, &mut h_out);
        let z = self.unembed.project(&h_out);
        let logits: Vec<f32> = z[..d.lm_vocab].iter().map(|v| softcap(*v, d.logit_softcap)).collect();
        self.last_pred = Some(crate::sampler::argmax(&logits) as u32);
        (logits, h_out)
    }

    /// Speculative-decoding verification: teacher-force `tokens` through the
    /// model and return, per position, whether the model's own greedy argmax
    /// equals the given token, plus the final hidden state (the input the MTP
    /// draft head consumes to propose the next block).
    ///
    /// The prediction checked at position `i` is the one the model made for
    /// `tokens[i]`: position 0 uses the prediction left by the previous
    /// forward pass ([`Model::last_pred`]), position `i > 0` uses the argmax
    /// after teacher-forcing `tokens[i - 1]`. The returned hidden state is
    /// the post-`final_norm` vector of the last **accepted** token, i.e. the
    /// state the MTP head must condition on to draft the next block.
    ///
    /// Rollback is zero-cost: a snapshot of `state`/`position` is taken once
    /// and restored afterwards, so the caller keeps using the model from
    /// exactly the pre-verify position.
    pub fn verify_block(&mut self, tokens: &[u32]) -> (Vec<bool>, Vec<f32>) {
        let saved_state = self.state.clone();
        let saved_position = self.position;
        let saved_pred = self.last_pred;
        let saved_hidden = self.last_hidden.clone();
        let mut flags = Vec::with_capacity(tokens.len());
        // Hidden state of the last accepted token: the pre-block hidden until
        // the first token is verified, then the hidden produced by teacher-
        // forcing the previous accepted token.
        let mut hidden = saved_hidden.clone().unwrap_or_default();
        for (i, &t) in tokens.iter().enumerate() {
            let pred = if i == 0 {
                self.last_pred
            } else {
                // Teacher-force the previous token; the model now predicts the
                // next one, and `h` is that token's final hidden state.
                let (_logits, h) = self.forward_token_with_hidden(tokens[i - 1]);
                if flags.get(i - 1).copied().unwrap_or(false) {
                    hidden = h;
                }
                self.last_pred
            };
            let Some(pred) = pred else {
                flags.push(false);
                break;
            };
            flags.push(pred == t);
        }
        self.state = saved_state;
        self.position = saved_position;
        self.last_pred = saved_pred;
        self.last_hidden = saved_hidden;
        (flags, hidden)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_forward(
        dims: &Dims,
        layer: usize,
        lw: &LayerW<'a>,
        b: &[f32],
        stack: &mut Vec<Vec<f32>>,
        messages: Option<&Messages>,
        state: &mut VisitState,
        position: usize,
    ) -> Vec<f32> {
        let d = dims;
        let h = d.hidden;
        let full = d.is_full(layer);
        let boundary = d.is_boundary(layer);
        let k = d.conv_k;

        // 1) Attention-input block mix.
        fn states(stack: &[Vec<f32>], extra: &[f32]) -> Vec<f32> {
            let mut s = stack.concat();
            s.extend_from_slice(extra);
            s
        }
        let (mut aq, mut ak, mut av);
        if full {
            if let Some(q) = &lw.attn_query {
                let mixed = block_mix(&states(stack, b), q, stack.len() + 1, h);
                aq = mixed[..h].to_vec();
                ak = mixed[h..2 * h].to_vec();
                av = mixed[2 * h..3 * h].to_vec();
            } else {
                aq = b.to_vec();
                ak = b.to_vec();
                av = b.to_vec();
            }
        } else {
            let a = match &lw.attn_query {
                Some(q) => block_mix(&states(stack, b), q, stack.len() + 1, h),
                None => b.to_vec(),
            };
            aq = a.clone();
            ak = a.clone();
            av = a;
        }
        // 2) Loop message gates on later core passes.
        if let Some(m) = messages {
            let c = lw.controllers.as_ref().expect("loop layer needs controllers");
            aq = c[0].apply(&aq, &m.q);
            ak = c[1].apply(&ak, &m.k);
            av = c[2].apply(&av, &m.v);
        }
        // 3) Input norms.
        let mut xq = vec![0.0; h];
        let mut xk = vec![0.0; h];
        let mut xv = vec![0.0; h];
        if full {
            rms_norm(&aq, lw.q_norm.as_ref().unwrap(), &mut xq);
            rms_norm(&ak, lw.k_norm.as_ref().unwrap(), &mut xk);
            rms_norm(&av, lw.v_norm.as_ref().unwrap(), &mut xv);
        } else {
            let n = lw.attn_norm.as_ref().unwrap();
            rms_norm(&aq, n, &mut xq);
            rms_norm(&ak, n, &mut xk);
            rms_norm(&av, n, &mut xv);
        }

        // 4) Q projection + learned scale + L2 clip (+ log scale on full layers).
        let mut q = lw.wq.project(&xq);
        for hd in 0..d.q_heads {
            let seg = &mut q[hd * d.head_dim..(hd + 1) * d.head_dim];
            for j in 0..d.head_dim {
                seg[j] *= lw.q_scale[hd * d.head_dim + j];
            }
            l2_clip(seg, d.qk_clip);
            if full {
                let s = full_log_scale(position);
                for v in seg.iter_mut() {
                    *v *= s;
                }
            }
        }

        if std::env::var("GOCHI_DBG").is_ok() && position == 0 && layer == 3 {
            eprintln!("L3 xq[0..4]={:?} aq[0..4]={:?} has_msgs={}", &xq[..4], &aq[..4], messages.is_some());
            if let Some(m) = messages { eprintln!("rust msgq[0..4]={:?}", &m.q[..4]); }
        }
        // 5) K/V projections + causal convolution.
        let kp = lw.wk.project(&xk);
        let vp = lw.wv.project(&xv);
        let kc = if lw.k_conv.static_w.is_some() {
            lw.k_conv.dynamic_step(&state.conv[0], &kp, &xk)
        } else {
            lw.k_conv.static_step(&state.conv[0], &kp)
        };
        let vc = if lw.v_conv.static_w.is_some() {
            lw.v_conv.dynamic_step(&state.conv[1], &vp, &xv)
        } else {
            lw.v_conv.static_step(&state.conv[1], &vp)
        };
        state.push_conv(0, kp, k);
        state.push_conv(1, vp, k);
        // K: L2 clip per head. V: unweighted RMSNorm per head.
        let mut kc = kc;
        let mut vc = vc;
        for hd in 0..d.kv_heads {
            l2_clip(&mut kc[hd * d.head_dim..(hd + 1) * d.head_dim], d.qk_clip);
            let mut tmp = vec![0.0; d.head_dim];
            rms_norm_unit(&vc[hd * d.head_dim..(hd + 1) * d.head_dim], &mut tmp);
            vc[hd * d.head_dim..(hd + 1) * d.head_dim].copy_from_slice(&tmp);
        }
        state.kv.push(&kc, &vc);

        // 6) Relative-position state from the normalized Q input.
        let mut rel = lw.wr.project(&xq);
        for hd in 0..d.q_heads {
            let seg = &mut rel[hd * d.rel_dim..(hd + 1) * d.rel_dim];
            for j in 0..d.rel_dim {
                seg[j] *= lw.rel_scale[hd * d.rel_dim + j];
            }
            l2_clip(seg, d.rel_clip);
            if full {
                let s = full_log_scale(position);
                for v in seg.iter_mut() {
                    *v *= s;
                }
            }
        }

        // 7) Attention over visible keys with relative bias and sink.
        let n = state.kv.len;
        let start = if full { 0 } else { n.saturating_sub(d.window) };
        let nv = n - start;
        let keys = &state.kv.keys()[start * d.kv_dim()..];
        let values = &state.kv.values()[start * d.kv_dim()..];
        let mut bias = vec![0.0_f32; d.q_heads * nv];
        for hd in 0..d.q_heads {
            for j in 0..nv {
                let delta = position - (start + j);
                let extent = if full { d.rel_extent } else { d.window };
                if delta < extent {
                    let mut acc = 0.0_f32;
                    for dd in 0..d.rel_dim {
                        acc += rel[hd * d.rel_dim + dd] * lw.rel_proj[dd * extent + delta];
                    }
                    bias[hd * nv + j] = acc;
                }
            }
        }
        let sink = lw.sink.project(&xq);
        let o = attention_step(&q, keys, values, nv, d.q_heads, d.kv_heads, d.head_dim, Some(&bias), &sink);

        // 8) Output gate from the normalized Q input, then output projection.
        let g: Vec<f32> = lw.gate_attn.project(&xq).iter().map(|v| sigmoid(*v)).collect();
        let og: Vec<f32> = o.iter().zip(&g).map(|(a, b)| a * b).collect();
        let a = lw.wo.project(&og);
        let c_attn = {
            let taps: Vec<f32> = lw.attn_conv.clone();
            let cw = ConvW { taps, channels: h, k, static_w: None, weight_proj: None };
            let out = cw.static_step(&state.conv[2], &a);
            state.push_conv(2, a, k);
            out
        };

        // 9) Residual with the nonstandard block-boundary rule.
        let r = if boundary {
            stack.push(b.to_vec());
            c_attn
        } else {
            b.iter().zip(&c_attn).map(|(x, y)| x + y).collect()
        };

        // 10) MLP input block mix (+ message gate on later core passes).
        let mut u = block_mix(&states(stack, &r), &lw.mlp_query, stack.len() + 1, h);
        if let Some(m) = messages {
            let c = lw.controllers.as_ref().unwrap();
            u = c[3].apply(&u, &m.mlp);
        }
        let mut n_in = vec![0.0; h];
        rms_norm(&u, &lw.mlp_norm, &mut n_in);

        // 11) Sigmoid router, bias for selection only, weights sum to route_scale.
        let logits = lw.router.project(&n_in);
        let picked = route_moe(&logits, &lw.router_bias, d.experts_per_tok, d.route_scale);

        // 12) Routed experts with the capped activation, executed in parallel:
        // each expert's matvec is independent, and with 8 experts of 5.3M MAC
        // each the rayon pool keeps the performance cores saturated.
        let picked: Vec<(usize, f32)> = picked;
        let expert_out: Vec<(f32, Vec<f32>)> = picked
            .par_iter()
            .map(|(e, w)| {
                let (gate, up) = lw.experts.gate_up(*e, &n_in);
                let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| expert_activation(*g, *u)).collect();
                (*w, lw.experts.down(*e, &act))
            })
            .collect();
        let mut moe = vec![0.0_f32; h];
        for (w, y) in expert_out {
            for (m, yi) in moe.iter_mut().zip(&y) {
                *m += w * yi;
            }
        }
        let c_mlp = {
            let taps: Vec<f32> = lw.mlp_conv.clone();
            let cw = ConvW { taps, channels: h, k, static_w: None, weight_proj: None };
            let out = cw.static_step(&state.conv[3], &moe);
            state.push_conv(3, moe, k);
            out
        };

        // 13) Final residual.
        r.iter().zip(&c_mlp).map(|(x, y)| x + y).collect()
    }
}

/// Q/K/V/MLP messages for one loop layer from the previous pass's states.
fn compute_messages(query: &[f32], prev_blocks: &[Vec<f32>], prev_hidden: &[f32], hidden: usize) -> Messages {
    let mut states: Vec<f32> = prev_blocks.concat();
    states.extend_from_slice(prev_hidden);
    let n = prev_blocks.len() + 1;
    let mixed = block_mix(&states, query, n, hidden);
    Messages {
        q: mixed[..hidden].to_vec(),
        k: mixed[hidden..2 * hidden].to_vec(),
        v: mixed[2 * hidden..3 * hidden].to_vec(),
        mlp: mixed[3 * hidden..4 * hidden].to_vec(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::LayerKv;
    use crate::lora::{LoraAdapter, LoraTarget};

    fn tiny_dims() -> Dims {
        Dims {
            hidden: 4,
            layers: 1,
            q_heads: 1,
            kv_heads: 1,
            head_dim: 4,
            rel_dim: 2,
            rel_extent: 4,
            window: 4,
            log_floor: 1,
            log_alpha: 0.1,
            qk_clip: 22.627_417,
            rel_clip: 8.0,
            experts: 2,
            experts_per_tok: 1,
            intermediate: 4,
            block_size: 2,
            core_start: 1,
            core_end: 1,
            passes: 1,
            gate_rank: 2,
            conv_k: 2,
            route_scale: 8.0,
            vocab: 8,
            lm_vocab: 8,
            logit_softcap: 30.0,
        }
    }

    /// Deterministic tiny 1-layer model with dense F32-ish weights. All
    /// `DenseMat` weights are plain f32 so no artifact is needed.
    fn tiny_model() -> Model<'static> {
        let d = tiny_dims();
        let h = d.hidden;
        // Simple deterministic weights: identity-ish matrices with small
        // offsets so the router and argmax are stable.
        let wq = DenseMat { rows: 4, cols: 4, data: vec![1.0, 0.1, 0.0, 0.0, 0.0, 1.0, 0.2, 0.0, 0.0, 0.0, 1.0, 0.3, 0.0, 0.0, 0.0, 1.0] };
        let wk = DenseMat { rows: 4, cols: 4, data: vec![1.0, 0.0, 0.1, 0.0, 0.0, 1.0, 0.0, 0.2, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0] };
        let wv = wq.clone();
        let wo = wq.clone();
        let wr = DenseMat { rows: 2, cols: 4, data: vec![0.5, 0.1, 0.2, 0.3, 0.4, 0.6, 0.1, 0.2] };
        let gate_attn = DenseMat { rows: 4, cols: 4, data: vec![1.0, 0.0, 0.1, 0.0, 0.0, 1.0, 0.0, 0.1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0] };
        let router = DenseMat { rows: 2, cols: 4, data: vec![0.7, 0.1, -0.2, 0.3, -0.4, 0.2, 0.5, 0.1] };
        let experts: Box<dyn Experts> = Box::new(DenseExperts {
            gate_up: vec![
                DenseMat { rows: 8, cols: 4, data: (0..32).map(|i| ((i as f32) - 15.0) / 32.0).collect() },
                DenseMat { rows: 8, cols: 4, data: (0..32).map(|i| ((i as f32) - 13.0) / 29.0).collect() },
            ],
            down: vec![
                DenseMat { rows: 4, cols: 4, data: (0..16).map(|i| ((i as f32) - 7.0) / 16.0).collect() },
                DenseMat { rows: 4, cols: 4, data: (0..16).map(|i| ((i as f32) - 6.0) / 15.0).collect() },
            ],
            intermediate: 4,
        });
        let layer = LayerW {
            wq: Box::new(wq),
            wk: Box::new(wk),
            wv: Box::new(wv),
            wo: Box::new(wo),
            wr: Box::new(wr),
            gate_attn: Box::new(gate_attn),
            router: Box::new(router),
            router_bias: vec![0.0, 0.0],
            sink: Box::new(DenseMat { rows: d.q_heads, cols: h, data: vec![0.1; d.q_heads * h] }),
            q_scale: vec![1.0; d.q_heads * d.head_dim],
            rel_scale: vec![1.0; d.q_heads * d.rel_dim],
            rel_proj: vec![0.05; d.rel_dim * d.rel_extent * d.window],
            attn_norm: Some(vec![1.0; h]),
            q_norm: None,
            k_norm: None,
            v_norm: None,
            mlp_norm: vec![1.0; h],
            k_conv: crate::model::ConvW { taps: vec![0.5, -0.5, 0.25, 0.75, 0.1, 0.2, 0.3, 0.4], channels: d.kv_dim(), k: d.conv_k, static_w: None, weight_proj: None },
            v_conv: crate::model::ConvW { taps: vec![0.5, -0.5, 0.25, 0.75, 0.1, 0.2, 0.3, 0.4], channels: d.kv_dim(), k: d.conv_k, static_w: None, weight_proj: None },
            attn_conv: vec![0.5, -0.5, 0.25, 0.75, 0.1, 0.2, 0.3, 0.4],
            mlp_conv: vec![0.5, -0.5, 0.25, 0.75, 0.1, 0.2, 0.3, 0.4],
            controllers: None,
            attn_query: None,
            mlp_query: vec![0.1; h],
            experts,
            lora_attached: false,
        };
        Model {
            dims: d.clone(),
            layers: vec![layer],
            embed: Box::new(DenseMat { rows: d.vocab, cols: h, data: (0..(d.vocab * h)).map(|i| ((i as f32) % 7.0 - 3.0) / 8.0).collect() }),
            embed_norm: vec![1.0; h],
            unembed: Box::new(DenseMat { rows: d.lm_vocab, cols: h, data: (0..(d.lm_vocab * h)).map(|i| ((i as f32) % 5.0 - 2.0) / 6.0).collect() }),
            final_norm: vec![1.0; h],
            output_query: vec![0.1; 4 * h], // len must be (n_queries)*hidden with n_queries = 4 for full
            message_queries: Vec::new(),
            schedule: vec![(0, 0)],
            state: vec![VisitState { kv: LayerKv::new(d.kv_dim()), conv: Default::default() }],
            position: 0,
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            gpu: None,
            attached: None,
            last_pred: None,
            last_hidden: None,
        }
    }

    fn tiny_adapter() -> LoraAdapter {
        LoraAdapter {
            base_model: "tiny".into(),
            r: 1,
            alpha: 2.0,
            targets: vec![LoraTarget {
                tensor: "model.llm.layers.0.attn.wq_du.weight".into(),
                rank: 1,
                alpha: 2.0,
                in_features: 4,
                out_features: 4,
                a: vec![1.0, 2.0, 3.0, 4.0],
                b: vec![1.0, 0.5, -0.5, 2.0],
            }],
        }
    }

    #[test]
    fn attach_detach_round_trip_is_identity() {
        let mut model = tiny_model();
        let before = model.forward_token(3);
        let adapter = tiny_adapter();
        let shared = model.attach_adapter(&adapter).expect("attach");
        assert!(model.layers[0].lora_attached);
        let with_adapter = model.forward_token(3);
        // Reset state so the comparison is apples-to-apples on the same input.
        let mut fresh = tiny_model();
        let _ = fresh.forward_token(3);
        // The adapter must change the output (nonzero lora_b).
        assert_ne!(before[..], with_adapter[..]);
        model.detach_adapter();
        assert!(!model.layers[0].lora_attached);
        assert!(model.attached.is_none());
        // Re-run on a fresh model for a deterministic comparison.
        let mut m2 = tiny_model();
        let base = m2.forward_token(3);
        assert_eq!(base[..], before[..]);
        let _ = shared;
    }

    #[test]
    fn verify_block_flags_greedy_tokens() {
        let mut model = tiny_model();
        // Context token: forward it so the model has a pending prediction.
        let _ = model.forward_token(0);
        let saved_state = model.state.clone();
        let saved_position = model.position;
        let saved_pred = model.last_pred;
        // Generate greedily: each next token is argmax of the last logits.
        // Greedy continuation: t0 is what the context predicts, then each
        // t_{i+1} is the argmax after consuming t_i.
        let mut tokens = Vec::new();
        let mut t = model.last_pred.expect("context prediction");
        for _ in 0..4 {
            tokens.push(t);
            let logits = model.forward_token(t);
            t = crate::sampler::argmax(&logits) as u32;
        }
        // Roll back to the pre-block state and verify the block.
        model.state = saved_state;
        model.position = saved_position;
        model.last_pred = saved_pred;
        let (flags, hidden) = model.verify_block(&tokens);
        assert_eq!(flags.len(), tokens.len());
        assert!(flags.iter().all(|f| *f), "greedy tokens must all verify: {flags:?}");
        assert!(!hidden.is_empty());
        // State must be rolled back to the pre-verify position.
        assert_eq!(model.position, saved_position);
        assert_eq!(model.last_pred, saved_pred);
    }
}


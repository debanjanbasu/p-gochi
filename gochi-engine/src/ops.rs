//! Math primitives for the Inkling-2-Mini text forward pass.
//!
//! Every rule here follows the reference implementation (transformers 5.24.1,
//! `models/inkling2_loop`), not generic transformer conventions:
//!
//! * **No RoPE.** Position enters through relative-position bias, masks and
//!   full-layer log scaling.
//! * Norms are RMSNorm with epsilon `1e-6`, computed in f32.
//! * Q/K conditioning is **L2 clipping**, not QK-RMSNorm; V uses unweighted
//!   RMSNorm after its convolution.
//! * Attention has a learned **sink logit** that stays in the softmax
//!   denominator but contributes no value.
//! * Block-attention residuals mix *block states* per token, not time.
//!
//! All functions operate on single-token vectors (decode) unless noted; the
//! prefill path calls the same kernels per row.

/// RMS epsilon used throughout the text stack.
pub const RMS_EPS: f32 = 1e-6;

/// Weighted RMSNorm: `weight * x * rsqrt(mean(x^2) + eps)`.
pub fn rms_norm(x: &[f32], weight: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), weight.len());
    debug_assert_eq!(x.len(), out.len());
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = (mean_sq + RMS_EPS).sqrt().recip();
    for ((o, v), w) in out.iter_mut().zip(x).zip(weight) {
        *o = w * v * inv;
    }
}

/// Unweighted RMSNorm (values, block/message attention inputs).
pub fn rms_norm_unit(x: &[f32], out: &mut [f32]) {
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = (mean_sq + RMS_EPS).sqrt().recip();
    for (o, v) in out.iter_mut().zip(x) {
        *o = v * inv;
    }
}

/// Per-vector L2 clipping: `x * min(1, tau / (||x|| + eps))`.
pub fn l2_clip(x: &mut [f32], tau: f32) {
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    let scale = (tau / (norm + RMS_EPS)).min(1.0);
    if scale < 1.0 {
        for v in x {
            *v *= scale;
        }
    }
}

/// Full-attention position-dependent log scale:
/// `1 + 0.1 * ln(max((pos+1)/8192, 1))`.
#[must_use]
pub fn full_log_scale(position: usize) -> f32 {
    let ratio = (position + 1) as f32 / 8192.0;
    1.0 + 0.1 * ratio.max(1.0).ln()
}

/// Softmax in f32 with the max subtracted for stability.
pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in x {
            *v /= sum;
        }
    }
}

/// Numerically stable sigmoid.
#[inline]
#[must_use]
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// `cap_c(x) = c * tanh(x / c)`.
#[inline]
#[must_use]
pub fn softcap(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

/// Expert nonlinearity (NOT plain SwiGLU):
/// `softcap(g,4) * sigmoid(g) * softcap(u,25)`.
///
/// The sigmoid consumes the **raw** gate while a separately capped gate
/// multiplies the result; `mlp_gate_softcap=4`, `mlp_up_softcap=25`.
#[inline]
#[must_use]
pub fn expert_activation(gate: f32, up: f32) -> f32 {
    softcap(gate, 4.0) * sigmoid(gate) * softcap(up, 25.0)
}

/// Block-attention residual: per-token attention over block states.
///
/// `states` is `n * dim` row-major block states (the current value already
/// appended by the caller), `query` is one or more `dim` vectors of length
/// `n_queries * dim`. Each state row is RMS-normalized (unweighted) first, then
/// `out_q = softmax(query_q . Z^T / sqrt(dim)) @ Z`.
///
/// Returns `n_queries * dim` values.
#[must_use]
pub fn block_mix(states: &[f32], query: &[f32], n: usize, dim: usize) -> Vec<f32> {
    debug_assert_eq!(states.len(), n * dim);
    debug_assert_eq!(query.len() % dim, 0);
    let n_queries = query.len() / dim;
    // Z: normalized states.
    let mut z = vec![0.0_f32; n * dim];
    for i in 0..n {
        rms_norm_unit(&states[i * dim..(i + 1) * dim], &mut z[i * dim..(i + 1) * dim]);
    }
    let scale = (dim as f32).sqrt().recip();
    let mut out = vec![0.0_f32; n_queries * dim];
    let mut logits = vec![0.0_f32; n];
    for q in 0..n_queries {
        let query = &query[q * dim..(q + 1) * dim];
        for i in 0..n {
            let zi = &z[i * dim..(i + 1) * dim];
            logits[i] = query.iter().zip(zi).map(|(a, b)| a * b).sum::<f32>() * scale;
        }
        softmax(&mut logits);
        for i in 0..n {
            let p = logits[i];
            if p == 0.0 {
                continue;
            }
            let zi = &z[i * dim..(i + 1) * dim];
            for d in 0..dim {
                out[q * dim + d] += p * zi[d];
            }
        }
    }
    out
}

/// Loop message gate (rank-64 down projection, **tanh** forget/gain gates):
///
/// `u = W_down [RMS(x); RMS(m)]` with `W_down: [64, 2*dim]`,
/// `f = tanh(W_forget u)`, `g = tanh(W_gain u)`,
/// `out = (1-f) * x + g * m`.
///
/// Weights are given as flat row-major f32 slices.
#[must_use]
pub fn message_gate(
    x: &[f32],
    m: &[f32],
    down: &[f32],
    forget: &[f32],
    gain: &[f32],
    rank: usize,
) -> Vec<f32> {
    let dim = x.len();
    debug_assert_eq!(m.len(), dim);
    debug_assert_eq!(down.len(), rank * 2 * dim);
    debug_assert_eq!(forget.len(), dim * rank);
    debug_assert_eq!(gain.len(), dim * rank);
    let mut concat = vec![0.0_f32; 2 * dim];
    rms_norm_unit(x, &mut concat[..dim]);
    rms_norm_unit(m, &mut concat[dim..]);
    let mut u = vec![0.0_f32; rank];
    for (r, o) in u.iter_mut().enumerate() {
        let w = &down[r * 2 * dim..(r + 1) * 2 * dim];
        *o = w.iter().zip(&concat).map(|(a, b)| a * b).sum();
    }
    let mut out = vec![0.0_f32; dim];
    for d in 0..dim {
        let f = (0..rank).map(|r| forget[d * rank + r] * u[r]).sum::<f32>().tanh();
        let g = (0..rank).map(|r| gain[d * rank + r] * u[r]).sum::<f32>().tanh();
        out[d] = (1.0 - f) * x[d] + g * m[d];
    }
    out
}

/// Static depthwise causal convolution with residual:
/// `SC(x)_t = (x_t + sum_j w[j] * x_{t-K+1+j}) / sqrt(K+1)`.
///
/// `history` holds the previous `K-1` inputs **excluding** the current one,
/// oldest first; `current` is `x_t`. `taps` is `channels * K` row-major.
/// `K` is 4 in the text stack, so the divisor is `sqrt(5)`.
#[must_use]
pub fn static_conv_step(
    history: &[Vec<f32>],
    current: &[f32],
    taps: &[f32],
    k: usize,
) -> Vec<f32> {
    let channels = current.len();
    debug_assert_eq!(taps.len(), channels * k);
    let mut window: Vec<&[f32]> = Vec::with_capacity(k);
    // Oldest to newest: history covers t-K+1 .. t-1, then the current token.
    let skip = (history.len() + 1).saturating_sub(k);
    for h in &history[skip..] {
        window.push(h);
    }
    while window.len() < k - 1 {
        window.insert(0, &[]);
    }
    window.push(current);
    let divisor = (k as f32 + 1.0).sqrt();
    let mut out = vec![0.0_f32; channels];
    for c in 0..channels {
        let mut acc = 0.0_f32;
        for j in 0..k {
            if let Some(row) = window.get(j) {
                if !row.is_empty() {
                    acc += taps[c * k + j] * row[c];
                }
            }
        }
        out[c] = (current[c] + acc) / divisor;
    }
    out
}

/// GQA attention for one query position with a learned sink logit.
///
/// * `q`: `heads * head_dim`
/// * `keys`/`values`: `n * (kv_heads * head_dim)` row-major cached states
/// * `rel_bias`: optional `heads * n` additive relative-position bias
/// * `sink`: `heads` learned sink logits, appended with a zero value and kept
///   in the softmax denominator
///
/// Returns `heads * head_dim`.
#[must_use]
pub fn attention_step(
    q: &[f32],
    keys: &[f32],
    values: &[f32],
    n: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    rel_bias: Option<&[f32]>,
    sink: &[f32],
) -> Vec<f32> {
    debug_assert_eq!(q.len(), heads * head_dim);
    debug_assert_eq!(keys.len(), n * kv_heads * head_dim);
    debug_assert_eq!(values.len(), n * kv_heads * head_dim);
    debug_assert_eq!(sink.len(), heads);
    let group = heads / kv_heads;
    let scale = (head_dim as f32).sqrt().recip();
    let mut out = vec![0.0_f32; heads * head_dim];
    let mut logits = vec![0.0_f32; n + 1];
    for h in 0..heads {
        let kv = h / group;
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        for j in 0..n {
            let kj = &keys[(j * kv_heads + kv) * head_dim..(j * kv_heads + kv + 1) * head_dim];
            let mut score = qh.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale;
            if let Some(bias) = rel_bias {
                score += bias[h * n + j];
            }
            logits[j] = score;
        }
        logits[n] = sink[h];
        softmax(&mut logits);
        for j in 0..n {
            let p = logits[j];
            if p == 0.0 {
                continue;
            }
            let vj = &values[(j * kv_heads + kv) * head_dim..(j * kv_heads + kv + 1) * head_dim];
            for d in 0..head_dim {
                out[h * head_dim + d] += p * vj[d];
            }
        }
        // logits[n] (the sink) contributes no value, by design.
    }
    out
}

/// Router: sigmoid scores, bias for **selection only**, normalized selected
/// scores scaled by `route_scale` (8), so the weights sum to 8, not 1.
///
/// Returns `(expert_index, weight)` pairs, highest selection score first.
#[must_use]
pub fn route_moe(logits: &[f32], bias: &[f32], top_k: usize, route_scale: f32) -> Vec<(usize, f32)> {
    debug_assert_eq!(logits.len(), bias.len());
    let scores: Vec<f32> = logits.iter().map(|l| sigmoid(*l)).collect();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| {
        (scores[*b] + bias[*b])
            .partial_cmp(&(scores[*a] + bias[*a]))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    order.truncate(top_k.min(order.len()));
    let sum: f32 = order.iter().map(|i| scores[*i]).sum();
    order
        .into_iter()
        .map(|i| (i, route_scale * scores[i] / (sum + 1e-20)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_norm_matches_manual_value() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let w = [1.0, 1.0, 1.0, 1.0];
        let mut out = [0.0; 4];
        rms_norm(&x, &w, &mut out);
        let mean_sq = (1.0 + 4.0 + 9.0 + 16.0) / 4.0;
        let inv = (mean_sq + RMS_EPS).sqrt().recip();
        for (o, v) in out.iter().zip(x) {
            assert!((o - v * inv).abs() < 1e-6);
        }
    }

    #[test]
    fn l2_clip_only_scales_when_above_tau() {
        let mut small = [0.1, 0.2];
        l2_clip(&mut small, 10.0);
        assert!((small[0] - 0.1).abs() < 1e-6);
        let mut big = [30.0, 40.0]; // norm 50
        l2_clip(&mut big, 10.0);
        assert!((big[0] - 6.0).abs() < 1e-4, "{}", big[0]);
        assert!((big[1] - 8.0).abs() < 1e-4);
    }

    #[test]
    fn log_scale_is_one_below_the_floor() {
        assert_eq!(full_log_scale(0), 1.0);
        assert_eq!(full_log_scale(8191), 1.0);
        let s = full_log_scale(16_383);
        assert!((s - (1.0 + 0.1 * 2.0_f32.ln())).abs() < 1e-6);
    }

    #[test]
    fn expert_activation_uses_raw_gate_in_the_sigmoid() {
        let g = 8.0; // capped to 4*tanh(2) but sigmoid sees 8
        let u = 1.0;
        let expect = softcap(g, 4.0) * sigmoid(8.0) * softcap(u, 25.0);
        assert!((expert_activation(g, u) - expect).abs() < 1e-6);
        assert!((expert_activation(g, u) - 4.0 * 2.0_f32.tanh() * sigmoid(8.0) * softcap(1.0, 25.0)).abs() < 1e-6);
    }

    #[test]
    fn block_mix_with_one_state_returns_the_normalized_state() {
        let states = [3.0, 4.0];
        let out = block_mix(&states, &[1.0, 0.0], 1, 2);
        let inv = (25.0_f32 / 2.0 + RMS_EPS).sqrt().recip();
        assert!((out[0] - 3.0 * inv).abs() < 1e-5);
        assert!((out[1] - 4.0 * inv).abs() < 1e-5);
    }

    #[test]
    fn message_gate_zero_gains_pass_x_through() {
        let rank = 2;
        let dim = 4;
        let down = vec![0.0; rank * 2 * dim];
        let forget = vec![0.0; dim * rank];
        let gain = vec![0.0; dim * rank];
        let x = [1.0, 2.0, 3.0, 4.0];
        let m = [9.0, 9.0, 9.0, 9.0];
        let out = message_gate(&x, &m, &down, &forget, &gain, rank);
        assert_eq!(out, x); // f = g = tanh(0) = 0 -> (1-0)x + 0*m
    }

    #[test]
    fn static_conv_step_zero_taps_is_scaled_identity() {
        let current = [1.0, 2.0];
        let taps = [0.0; 8];
        let out = static_conv_step(&[], &current, &taps, 4);
        let d = 5.0_f32.sqrt();
        assert!((out[0] - 1.0 / d).abs() < 1e-6);
        assert!((out[1] - 2.0 / d).abs() < 1e-6);
    }

    #[test]
    fn attention_sink_dilutes_but_adds_no_value() {
        // Single key with value 1; without sink the output is exactly 1.
        let q = [1.0, 0.0];
        let keys = [1.0, 0.0];
        let values = [1.0, 1.0];
        // The sink logit is always appended, so even a zero sink dilutes the
        // single key: p = e^s / (e^s + 1) with s = dot(q,k)/sqrt(2) = 1/sqrt(2).
        let no_sink = attention_step(&q, &keys, &values, 1, 1, 1, 2, None, &[0.0]);
        let s = std::f32::consts::FRAC_1_SQRT_2;
        let expect = s.exp() / (s.exp() + 1.0);
        assert!((no_sink[0] - expect).abs() < 1e-6, "{} vs {expect}", no_sink[0]);
        // A large sink logit steals probability mass, shrinking the output.
        let with_sink = attention_step(&q, &keys, &values, 1, 1, 1, 2, None, &[20.0]);
        assert!(with_sink[0] < 1e-6, "{}", with_sink[0]);
    }

    #[test]
    fn router_bias_changes_selection_not_weights() {
        let logits = vec![0.0; 4];
        let mut bias = vec![0.0; 4];
        bias[3] = 100.0; // expert 3 wins selection although all sigmoids are equal
        let picked = route_moe(&logits, &bias, 2, 8.0);
        assert_eq!(picked[0].0, 3);
        let total: f32 = picked.iter().map(|(_, w)| w).sum();
        assert!((total - 8.0).abs() < 1e-4, "weights sum to route_scale, got {total}");
    }
}

//! LittleBit-2 quantization codec: packed-word forward without materializing
//! the full weight matrix, plus 3D MoE stack unpacking helpers.
//!
//! Forward per weight (exact repo semantics):
//! `y = ((x ⊙ v2) @ Vqᵀ ⊙ (v1 ⊙ u2)) @ Uqᵀ ⊙ u1`
//!
//! where `Uq`/`Vq` are ±1 matrices decoded on the fly from LSB-first packed
//! I32 words (bit 1 → −1, bit 0 → +1). Decoding row-by-row inside the matvec
//! avoids materializing `[out, in]` planes — the working set stays at the
//! latent size `[out, s] + [s, in]`.

/// Decode one packed I32 word row into `dst[0..cols]` as f32 ±1.
///
/// `word_bytes` is 4×`words_per_row` bytes; trailing pad bits (≥ `cols`)
/// produce `+1` and are discarded by the caller's slice bound.
#[inline]
pub fn decode_word_row_into(word_bytes: &[u8], dst: &mut [f32]) {
    let words = word_bytes.as_chunks::<4>().0;
    for (w, hw) in words.iter().enumerate() {
        let word = u32::from_le_bytes(*hw);
        let base = w * 32;
        for k in 0..32 {
            let c = base + k;
            if c >= dst.len() {
                return;
            }
            dst[c] = if (word >> k) & 1 == 1 { -1.0 } else { 1.0 };
        }
    }
}

/// Fused LittleBit-2 matvec against packed U/V without materializing either
/// ±1 plane.
///
/// - `packed_u`: `[out, ceil(s/32)]` I32 words (little-endian bytes)
/// - `packed_v`: `[s, ceil(in/32)]` I32 words
/// - `u1 [out]`, `u2 [s]`, `v1 [s]`, `v2 [in]`: BF16 scale vectors
/// - `x [in]`: activation row
///
/// Returns `y [out]`.
#[must_use]
pub fn littlebit2_matvec(
    packed_u: &[u8],
    packed_v: &[u8],
    u1: &[half::bf16],
    u2: &[half::bf16],
    v1: &[half::bf16],
    v2: &[half::bf16],
    x: &[f32],
    out_features: usize,
    in_features: usize,
    latent: usize,
) -> Vec<f32> {
    debug_assert_eq!(x.len(), in_features);
    let u_wpr = latent.div_ceil(32) * 4;
    let v_wpr = in_features.div_ceil(32) * 4;
    // g = v1 ⊙ u2 (latent-length), decoded to f32 once.
    let g: Vec<f32> = v1
        .iter()
        .zip(u2.iter())
        .map(|(a, b)| f32::from(*a) * f32::from(*b))
        .collect();

    // t[k] = (Σ_i x[i]·v2[i]·Vq[k][i]) · g[k]
    let mut v_row = vec![0.0_f32; in_features];
    let mut t = vec![0.0_f32; latent];
    for k in 0..latent {
        let row = &packed_v[k * v_wpr..(k + 1) * v_wpr];
        decode_word_row_into(row, &mut v_row);
        let mut acc = 0.0_f32;
        for i in 0..in_features {
            acc += x[i] * f32::from(v2[i]) * v_row[i];
        }
        t[k] = acc * g[k];
    }

    // y[o] = (Σ_k t[k]·Uq[o][k]) · u1[o]
    let mut u_row = vec![0.0_f32; latent];
    let mut y = vec![0.0_f32; out_features];
    for o in 0..out_features {
        let row = &packed_u[o * u_wpr..(o + 1) * u_wpr];
        decode_word_row_into(row, &mut u_row);
        let mut acc = 0.0_f32;
        for k in 0..latent {
            acc += t[k] * u_row[k];
        }
        y[o] = acc * f32::from(u1[o]);
    }
    y
}

/// Per-expert byte-layout plan for a 3D MoE stack `[E, rows, words]`.
#[derive(Debug, Clone, Copy)]
pub struct MoeStackPlan {
    pub experts: usize,
    pub rows: usize,
    pub latent_or_cols: usize,
    pub words_per_row: usize,
}

impl MoeStackPlan {
    /// Build a plan from the artifact's `[E, A, B]` shape tensor entry
    /// (B is the *element* count of the last dim, already the word count for
    /// packed tensors).
    #[must_use]
    pub fn from_shape(shape: &[usize]) -> Self {
        Self {
            experts: shape[0],
            rows: shape[1],
            latent_or_cols: shape[2],
            words_per_row: shape[2],
        }
    }

    /// Byte offset of expert `e`'s contiguous slab.
    #[must_use]
    pub fn expert_offset(&self, e: usize) -> usize {
        e * self.rows * self.words_per_row * 4
    }

    /// Byte length of one expert's slab.
    #[must_use]
    pub fn expert_bytes(&self) -> usize {
        self.rows * self.words_per_row * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack(signs: &[f32], rows: usize, cols: usize) -> Vec<u8> {
        let wpr = cols.div_ceil(32);
        let mut words = vec![0_u32; rows * wpr];
        for r in 0..rows {
            for c in 0..cols {
                if signs[r * cols + c] < 0.0 {
                    words[r * wpr + c / 32] |= 1 << (c % 32);
                }
            }
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn matvec_matches_decoded_reference() {
        let (out_f, in_f, s) = (12, 20, 8);
        let su: Vec<f32> = (0..out_f * s).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 }).collect();
        let sv: Vec<f32> = (0..s * in_f).map(|i| if i % 4 == 1 { -1.0 } else { 1.0 }).collect();
        let u1: Vec<half::bf16> = (0..out_f).map(|i| half::bf16::from_f32(0.9 + 0.01 * i as f32)).collect();
        let u2: Vec<half::bf16> = (0..s).map(|i| half::bf16::from_f32(0.5 + 0.1 * i as f32)).collect();
        let v1: Vec<half::bf16> = (0..s).map(|i| half::bf16::from_f32(0.4 + 0.05 * i as f32)).collect();
        let v2: Vec<half::bf16> = (0..in_f).map(|i| half::bf16::from_f32(0.3 + 0.01 * i as f32)).collect();
        let x: Vec<f32> = (0..in_f).map(|i| 0.05 * i as f32).collect();

        let pu = pack(&su, out_f, s);
        let pv = pack(&sv, s, in_f);
        let y = littlebit2_matvec(&pu, &pv, &u1, &u2, &v1, &v2, &x, out_f, in_f, s);

        // Reference via full decode.
        let u = crate::decode::decode_packed_words(&pu, out_f, s);
        let v = crate::decode::decode_packed_words(&pv, s, in_f);
        let mut t = vec![0.0_f32; s];
        for k in 0..s {
            let mut acc = 0.0;
            for i in 0..in_f {
                acc += x[i] * f32::from(v2[i]) * v[k * in_f + i];
            }
            t[k] = acc * f32::from(v1[k]) * f32::from(u2[k]);
        }
        for o in 0..out_f {
            let mut acc = 0.0;
            for k in 0..s {
                acc += t[k] * u[o * s + k];
            }
            let want = acc * f32::from(u1[o]);
            assert!((y[o] - want).abs() < 1e-4, "y[{o}] {} vs {want}", y[o]);
        }
    }

    #[test]
    fn moe_plan_offsets_slice_experts() {
        let plan = MoeStackPlan::from_shape(&[128, 2304, 6]);
        assert_eq!(plan.expert_bytes(), 2304 * 6 * 4);
        assert_eq!(plan.expert_offset(2), 2 * plan.expert_bytes());
    }
}

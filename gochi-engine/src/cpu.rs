//! Threaded CPU reference engine.
//!
//! Implements the exact LittleBit forward per weight:
//! `y = ((x ⊙ v2) @ Vq^T ⊙ g) @ Uq^T ⊙ u1` with `g = v1 ⊙ u2` precomputed.
//!
//! The packed I32 words are decoded once per weight at load time (the decoded
//! ±1 planes are the same size as the *latent* matrices, e.g. `[out, s]` +
//! `[s, in]` — tiny compared to the original `[out, in]`), then reused across
//! every forward pass. This is the golden path the Metal kernels must match.

use rayon::prelude::*;

use crate::decode::decode_packed_words;

/// A decoded LittleBit factorized weight.
#[derive(Debug, Clone)]
pub struct FactorizedWeight {
    /// Decoded ±1 `Uq` matrix, row-major `[out, s]`.
    pub u: Vec<f32>,
    /// Decoded ±1 `Vq` matrix, row-major `[s, in]`.
    pub v: Vec<f32>,
    /// Fused `v1 ⊙ u2` BF16 vector, length `s`.
    pub g: Vec<half::bf16>,
    /// `v2` BF16 vector, length `in`.
    pub v2: Vec<half::bf16>,
    /// `u1` BF16 vector, length `out`.
    pub u1: Vec<half::bf16>,
    /// Original weight shape `(out, in)`.
    pub out_features: usize,
    pub in_features: usize,
    /// Latent rank `s`.
    pub latent: usize,
}

impl FactorizedWeight {
    /// Assemble from raw parts (already decoded or read from the artifact).
    #[must_use]
    pub fn new(
        packed_u: &[u8],
        packed_v: &[u8],
        u1: Vec<half::bf16>,
        u2: Vec<half::bf16>,
        v1: Vec<half::bf16>,
        v2: Vec<half::bf16>,
        out_features: usize,
        in_features: usize,
        latent: usize,
    ) -> Self {
        let u = decode_packed_words(packed_u, out_features, latent);
        let v = decode_packed_words(packed_v, latent, in_features);
        let g = crate::scales::fused_v1u2(
            &crate::scales::bf16_to_f32(
                &v1.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>(),
            ),
            &crate::scales::bf16_to_f32(
                &u2.iter().flat_map(|h| h.to_le_bytes()).collect::<Vec<u8>>(),
            ),
        );
        Self {
            u,
            v,
            g,
            v2,
            u1,
            out_features,
            in_features,
            latent,
        }
    }

    /// Forward pass for a single token activation `x` (length `in_features`).
    ///
    /// Returns `y` (length `out_features`).
    #[must_use]
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_features);
        let s = self.latent;
        // t = (x ⊙ v2) @ V^T  →  length s
        let mut t = vec![0.0_f32; s];
        for (si, row) in self.v.chunks_exact(self.in_features).enumerate() {
            let g = f32::from(self.g[si]);
            let mut acc = 0.0_f32;
            for (xi, vi) in x.iter().zip(row.iter()) {
                acc += xi * vi;
            }
            t[si] = acc * g;
        }
        // y = t @ U^T ⊙ u1  →  length out
        let mut y = vec![0.0_f32; self.out_features];
        for (oi, row) in self.u.chunks_exact(s).enumerate() {
            let mut acc = 0.0_f32;
            for (ti, ui) in t.iter().zip(row.iter()) {
                acc += ti * ui;
            }
            y[oi] = acc * f32::from(self.u1[oi]);
        }
        y
    }

    /// Forward pass for a batch of tokens `[T, in]`, threaded across rows.
    #[must_use]
    pub fn forward_batch(&self, x: &[f32], tokens: usize) -> Vec<f32> {
        debug_assert_eq!(x.len(), tokens * self.in_features);
        let row_len = self.in_features;
        let mut out = vec![0.0_f32; tokens * self.out_features];
        out.par_chunks_mut(self.out_features)
            .zip(x.par_chunks(row_len))
            .for_each(|(dst, src)| {
                let y = self.forward(src);
                dst.copy_from_slice(&y);
            });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference LittleBit forward from the repo, on decoded ±1 matrices.
    fn reference_forward(
        u: &[f32],
        v: &[f32],
        g: &[f32],
        v2: &[f32],
        u1: &[f32],
        x: &[f32],
        out_features: usize,
        in_features: usize,
        latent: usize,
    ) -> Vec<f32> {
        let mut t = vec![0.0_f32; latent];
        for si in 0..latent {
            let mut acc = 0.0;
            for ci in 0..in_features {
                acc += x[ci] * v[si * in_features + ci];
            }
            t[si] = acc * g[si];
        }
        let mut y = vec![0.0_f32; out_features];
        for oi in 0..out_features {
            let mut acc = 0.0;
            for si in 0..latent {
                acc += t[si] * u[oi * latent + si];
            }
            y[oi] = acc * u1[oi];
        }
        y
    }

    #[test]
    fn forward_matches_reference_on_random_small_weight() {
        let (out_f, in_f, latent) = (16, 24, 8);
        // Build deterministic ±1 matrices, pack, decode, then compare.
        let signs_u: Vec<f32> = (0..out_f * latent)
            .map(|i| if (i * 13 + 5) % 5 == 0 { -1.0 } else { 1.0 })
            .collect();
        let signs_v: Vec<f32> = (0..latent * in_f)
            .map(|i| if (i * 7 + 1) % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let g: Vec<half::bf16> = (0..latent)
            .map(|i| half::bf16::from_f32(0.5 + f32::from(i as u8) * 0.125))
            .collect();
        let v2: Vec<half::bf16> = (0..in_f)
            .map(|i| half::bf16::from_f32(0.25 + f32::from(i as u8) * 0.01))
            .collect();
        let u1: Vec<half::bf16> = (0..out_f)
            .map(|i| half::bf16::from_f32(0.75 + f32::from(i as u8) * 0.02))
            .collect();
        let pack = |signs: &[f32], rows: usize, cols: usize| -> Vec<u8> {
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
        };
        let w = FactorizedWeight::new(
            &pack(&signs_u, out_f, latent),
            &pack(&signs_v, latent, in_f),
            u1.clone(),
            g.clone().iter().map(|h| half::bf16::from_f32(f32::from(*h) * 2.0)).collect(), // u2 = g / v1
            g.clone(),
            v2.clone(),
            out_f,
            in_f,
            latent,
        );
        // Use u2 = 1 so that g == v1 for the reference check.
        let u2_ones: Vec<half::bf16> = vec![half::bf16::from_f32(1.0); latent];
        let w = FactorizedWeight::new(
            &pack(&signs_u, out_f, latent),
            &pack(&signs_v, latent, in_f),
            u1.clone(),
            u2_ones,
            g.clone(),
            v2.clone(),
            out_f,
            in_f,
            latent,
        );
        let x: Vec<f32> = (0..in_f).map(|i| 0.1 * f32::from(i as i8)).collect();
        let got = w.forward(&x);
        let v2f: Vec<f32> = v2.iter().map(|h| f32::from(*h)).collect();
        let u1f: Vec<f32> = u1.iter().map(|h| f32::from(*h)).collect();
        let gf: Vec<f32> = g.iter().map(|h| f32::from(*h)).collect();
        let want = reference_forward(&w.u, &w.v, &gf, &v2f, &u1f, &x, out_f, in_f, latent);
        for (a, b) in got.iter().zip(want.iter()) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }
}

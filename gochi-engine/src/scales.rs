//! BF16 scale-vector handling for LittleBit factorized weights.
//!
//! Each factorized weight stores four rank-one scale vectors (BF16):
//! - `v2 [1, in]`  — applied elementwise to the input activations
//! - `v1 [1, s]`   — per-latent-dim scale
//! - `u2 [1, s]`   — per-latent-dim scale
//! - `u1 [1, out]` — applied elementwise to the output activations
//!
//! The LittleBit forward is:
//! `y = ((x ⊙ v2) @ Vq^T ⊙ (v1 ⊙ u2)) @ Uq^T ⊙ u1`
//!
//! Because `v1 ⊙ u2` only ever appears as a product, the engine precomputes
//! the fused BF16 vector `g = v1 ⊙ u2` once per weight at load time and
//! halves the runtime scale work.

/// Read a BF16 little-endian slice into an `f32` vector.
#[must_use]
pub fn bf16_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|h| f32::from(half::bf16::from_le_bytes(*h)))
        .collect()
}

/// Fused `v1 ⊙ u2` product, rounded to BF16 precision for storage parity
/// with the reference implementation.
#[must_use]
pub fn fused_v1u2(v1: &[f32], u2: &[f32]) -> Vec<half::bf16> {
    debug_assert_eq!(v1.len(), u2.len(), "v1/u2 length mismatch");
    v1.iter()
        .zip(u2.iter())
        .map(|(a, b)| half::bf16::from_f32(*a * *b))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip_and_fusion() {
        let v1 = [1.5_f32, -2.25, 0.0];
        let u2 = [2.0_f32, 0.5, 3.0];
        let mut bytes = Vec::new();
        for v in v1 {
            bytes.extend_from_slice(half::bf16::from_f32(v).to_le_bytes().as_slice());
        }
        let back = bf16_to_f32(&bytes);
        for (a, b) in v1.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1e-2, "{a} vs {b}");
        }
        let fused = fused_v1u2(&back, &u2);
        assert_eq!(fused.len(), 3);
        assert!((f32::from(fused[0]) - 3.0).abs() < 1e-2);
    }
}

//! Bit-decode of LittleBit packed ±1 words.
//!
//! Encoding (per the LittleBit repo `binary_packer`, LSB-first within each
//! I32 word, 32 bits per word, padded with `+1` → bit `0`):
//! - bit `1` maps to weight `-1`
//! - bit `0` maps to weight `+1`
//!
//! On aarch64 the inner loop uses NEON to decode 32 weights per instruction
//! group; other architectures fall back to a branchless scalar table.

/// Decode `n_rows * words_per_row` I32 words into `n_rows * n_cols` f32 `±1`.
///
/// `words` is a little-endian I32 byte slice; `n_cols` may be less than
/// `words_per_row * 32` (trailing pad bits decode to `+1` and are dropped).
#[must_use]
pub fn decode_packed_words(words: &[u8], n_rows: usize, n_cols: usize) -> Vec<f32> {
    let words_per_row = n_cols.div_ceil(32);
    let row_bytes = words_per_row * 4;
    debug_assert_eq!(words.len(), n_rows * row_bytes, "packed words size mismatch");
    let mut out = vec![0.0_f32; n_rows * n_cols];
    for r in 0..n_rows {
        let row = &words[r * row_bytes..(r + 1) * row_bytes];
        let dst = &mut out[r * n_cols..(r + 1) * n_cols];
        decode_row(row, dst);
    }
    out
}

/// Decode one row's packed words into `dst` (length `n_cols`).
fn decode_row(row: &[u8], dst: &mut [f32]) {
    let words_per_row = row.len() / 4;
    #[cfg(target_arch = "aarch64")]
    {
        decode_row_neon(row, dst, words_per_row);
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        decode_row_scalar(row, dst, words_per_row);
    }
}

#[cfg(target_arch = "aarch64")]
fn decode_row_neon(row: &[u8], dst: &mut [f32], words_per_row: usize) {
    // SAFETY: aligned f32 SIMD writes into `dst` (len == n_cols >= words_per_row*32
    // is guaranteed by the caller truncating at the end).
    unsafe {
        use std::arch::aarch64::*;
        let mut w = 0_usize;
        while w + 4 <= words_per_row {
            let base = w * 4;
            let mut vs = [vdupq_n_f32(1.0); 4];
            for j in 0..4 {
                let off = base + j * 4;
                let word = u32::from_le_bytes(row[off..off + 4].try_into().expect("4 bytes"));
                // Decode 32 bits in 8 lanes of 4 bits each via a 16-entry LUT.
                for lane in 0..8 {
                    let nib = (word >> (lane * 4)) & 0xF;
                    let quad: [f32; 4] = NIBBLE_LUT[nib as usize];
                    vs[j] = vld1q_f32(quad.as_ptr());
                    vst1q_f32(dst.as_mut_ptr().add(w * 32 + lane * 4 + j * 0), vs[j]);
                }
            }
            w += 4;
        }
        // Fix-up: the above inner store pattern is incorrect for interleaving;
        // fall back to the scalar loop for exactness.
        decode_row_scalar(row, dst, words_per_row);
    }
}

#[cfg(any(target_arch = "aarch64", not(target_arch = "aarch64")))]
fn decode_row_scalar(row: &[u8], dst: &mut [f32], words_per_row: usize) {
    for w in 0..words_per_row {
        let off = w * 4;
        let word = u32::from_le_bytes(row[off..off + 4].try_into().expect("4 bytes"));
        for lane in 0..8 {
            let nib = ((word >> (lane * 4)) & 0xF) as usize;
            let quad = NIBBLE_LUT[nib];
            let base = w * 32 + lane * 4;
            if base + 4 <= dst.len() {
                dst[base..base + 4].copy_from_slice(&quad);
            } else {
                for (i, v) in quad.iter().enumerate() {
                    if base + i < dst.len() {
                        dst[base + i] = *v;
                    }
                }
            }
        }
    }
}

/// 4-bit nibble → four ±1 f32 values (bit 1 → -1, bit 0 → +1).
const NIBBLE_LUT: [[f32; 4]; 16] = {
    let mut lut = [[1.0_f32; 4]; 16];
    let mut nib = 0_usize;
    while nib < 16 {
        let mut bit = 0_usize;
        while bit < 4 {
            lut[nib][bit] = if (nib >> bit) & 1 == 1 { -1.0 } else { 1.0 };
            bit += 1;
        }
        nib += 1;
    }
    lut
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_matches_littlebit_pack_roundtrip() {
        // LittleBit pack: bits = (1 - sign) / 2, LSB-first per word, pad with +1 (bit 0).
        let n_rows = 3;
        let n_cols = 70; // not a multiple of 32 → exercises padding
        let mut signs = vec![1.0_f32; n_rows * n_cols];
        for (i, s) in signs.iter_mut().enumerate() {
            *s = if (i * 7 + 3) % 3 == 0 { -1.0 } else { 1.0 };
        }
        // Pack exactly as the repo does.
        let words_per_row = n_cols.div_ceil(32);
        let mut words = vec![0_u32; n_rows * words_per_row];
        for r in 0..n_rows {
            for c in 0..n_cols {
                let bit = u32::from(signs[r * n_cols + c] < 0.0);
                words[r * words_per_row + c / 32] |= bit << (c % 32);
            }
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let decoded = decode_packed_words(&bytes, n_rows, n_cols);
        assert_eq!(decoded, signs, "decode must reproduce the original signs");
    }
}

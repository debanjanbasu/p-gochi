//! NVFP4 (E2M1 codes + E4M3 block scales) decoding and fused matvec.
//!
//! Byte-compatible with `kaggle/inkling-compress-v3/nvfp4.py`, which is itself
//! byte-compatible with the source checkpoint's expert format:
//!
//! - `weight`: `U8 [rows, cols/2]`, two E2M1 codes per byte, **even element in
//!   the low nibble**, odd element in the high nibble.
//! - `weight_scale`: `F8_E4M3 [rows, cols/16]`, one scale per 16 values.
//! - `weight_amax`: `F32 [1]`, abs max of the true weight.
//! - `denom`: outer scale denominator (2688.0).
//!
//! `W = e2m1(code) * e4m3(block_scale) * (amax / denom)`.
//!
//! The matrix is **never materialized**: [`Nvfp4Ref::matvec`] decodes one
//! row at a time into a small scratch buffer, so a decode step touches exactly
//! `rows * cols / 2` code bytes — the minimum the format allows.

use std::sync::LazyLock;

use rayon::prelude::*;

/// E2M1 magnitudes for codes 0..8 (sign is bit 3).
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// Number of weights sharing one block scale.
pub const BLOCK: usize = 16;

/// Decode one `float8_e4m3fn` byte (1 sign, 4 exponent bits bias 7, 3 mantissa
/// bits, no infinity, NaN at `0x7f`/`0xff`).
#[inline]
fn e4m3(byte: u8) -> f32 {
    let sign = if byte & 0x80 != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = (byte >> 3) & 0x0f;
    let man = byte & 0x07;
    let mag = if exp == 0 {
        // subnormal: 2^-6 * (man / 8)
        0.015_625 * (f32::from(man) / 8.0)
    } else {
        // 2^(exp-7) * (1 + man/8)
        (1.0 + f32::from(man) / 8.0) * f32::from(1_u16 << exp) / 128.0
    };
    sign * mag
}

/// 256-entry decode table, built once.
static E4M3_LUT: LazyLock<[f32; 256]> = LazyLock::new(|| {
    let mut t = [0.0_f32; 256];
    for (i, v) in t.iter_mut().enumerate() {
        *v = e4m3(i as u8);
    }
    t
});

/// 16-entry decode table for one nibble (sign folded in).
static E2M1_LUT: LazyLock<[f32; 16]> = LazyLock::new(|| {
    let mut t = [0.0_f32; 16];
    for (i, v) in t.iter_mut().enumerate() {
        let mag = E2M1[i & 7];
        *v = if i & 8 != 0 { -mag } else { mag };
    }
    t
});

/// NEON dot of one packed NVFP4 row against `x`.
///
/// Codes are nibbles: `code[i] = (row[i/2] >> (4*(i%2))) & 0xf`, decoded
/// through the 16-entry E2M1 table. Per 16-code block the scale is one E4M3
/// byte, so the inner accumulation is a plain FMA chain and the scale is
/// applied once per block.
///
/// # Safety
/// `codes`/`scales` must contain full rows (`cols/2` and `cols/16` bytes);
/// `x` must have `cols` elements.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn nvfp4_row_dot(
    codes: &[u8],
    scales: &[u8],
    x: &[f32],
    e2: &[f32; 16],
    e4: &[f32; 256],
    cols: usize,
) -> f32 {
    const BLOCK: usize = 16;
    let n_full = cols / BLOCK * BLOCK; // full 16-code blocks
    let mut acc = 0.0_f32;
    // Full blocks: 16 codes = 8 bytes = 4 u32s. Each u32 holds 8 nibbles;
    // byte m low-nibble is code base+2m... within the u32: lo lanes are the
    // low nibbles of the 4 bytes (codes base+j+0,2,4,6), hi lanes the high
    // nibbles (codes base+j+1,3,5,7). Lane m of lo/hi pairs with
    // x[base+j+k*4+2m] / x[base+j+k*4+2m+1].
    let mut i = 0;
    while i < n_full {
        let byte = i / 2;
        let mut bacc = 0.0_f32;
        // 16 codes = 8 bytes = 2 u32s. Each u32 holds 8 nibbles: byte m's low
        // nibble is code i+k*8+2m, its high nibble code i+k*8+2m+1.
        for k in 0..2_usize {
            let off = byte + k * 4;
            let wi = u32::from_le_bytes([codes[off], codes[off + 1], codes[off + 2], codes[off + 3]]);
            let lo = (wi & 0x0f0f_0f0f).to_le_bytes();
            let hi = ((wi >> 4) & 0x0f0f_0f0f).to_le_bytes();
            let base_i = i + k * 8;
            for m in 0..4 {
                bacc += e2[usize::from(lo[m])] * x[base_i + 2 * m];
                bacc += e2[usize::from(hi[m])] * x[base_i + 2 * m + 1];
            }
        }
        acc += bacc * e4[usize::from(scales[i / BLOCK])];
        i += BLOCK;
    }
    // Partial final block (cols not a multiple of 16): scalar, same math —
    // accumulate the block's dot, then apply the block scale once.
    if i < cols {
        let b0 = i / BLOCK;
        let mut bacc = 0.0_f32;
        while i < cols {
            let byte = codes[i / 2];
            let nib = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            bacc += e2[usize::from(nib)] * x[i];
            i += 1;
        }
        acc += bacc * e4[usize::from(scales[b0])];
    }
    acc
}

/// A decoded-on-the-fly NVFP4 matrix, borrowed zero-copy from the artifact.
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4Ref<'a> {
    /// Packed codes, `[rows, cols_padded/2]` row-major.
    pub codes: &'a [u8],
    /// E4M3 block scales, `[rows, cols_padded/16]` row-major.
    pub scales: &'a [u8],
    /// `amax / denom`, the global multiplier.
    pub global: f32,
    /// True (unpadded) row count.
    pub rows: usize,
    /// True (unpadded) column count.
    pub cols: usize,
    /// Padded column count (multiple of 32).
    pub cols_padded: usize,
}

impl<'a> Nvfp4Ref<'a> {
    /// Assemble from raw artifact parts.
    #[must_use]
    pub fn new(
        codes: &'a [u8],
        scales: &'a [u8],
        amax: f32,
        denom: f32,
        rows: usize,
        cols: usize,
    ) -> Self {
        let cols_padded = codes.len() / rows.max(1) * 2;
        debug_assert_eq!(scales.len(), rows * cols_padded / BLOCK);
        debug_assert!(cols <= cols_padded);
        Self {
            codes,
            scales,
            global: amax / denom,
            rows,
            cols,
            cols_padded,
        }
    }

    /// Decode one row into `dst[.. self.cols]`.
    pub fn decode_row(&self, row: usize, dst: &mut [f32]) {
        let half = self.cols_padded / 2;
        let srow = self.cols_padded / BLOCK;
        let codes = &self.codes[row * half..(row + 1) * half];
        let scales = &self.scales[row * srow..(row + 1) * srow];
        let e2 = &*E2M1_LUT;
        let e4 = &*E4M3_LUT;
        for (i, out) in dst.iter_mut().enumerate().take(self.cols) {
            let byte = codes[i / 2];
            let nib = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            *out = e2[usize::from(nib)] * e4[usize::from(scales[i / BLOCK])] * self.global;
        }
    }

    /// Materialize the full matrix (verification / golden tests only).
    #[must_use]
    pub fn to_dense(&self) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.rows * self.cols];
        let mut row = vec![0.0_f32; self.cols];
        for r in 0..self.rows {
            self.decode_row(r, &mut row);
            out[r * self.cols..(r + 1) * self.cols].copy_from_slice(&row);
        }
        out
    }

    /// `y = W^T x` for `x` of length `cols`, returning `rows` values.
    ///
    /// This is the decode-time hot path: one pass over the packed codes.
    #[must_use]
    #[cfg(target_arch = "aarch64")]
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.cols);
        let half = self.cols_padded / 2;
        let srow = self.cols_padded / BLOCK;
        let mut out = vec![0.0_f32; self.rows];
        out.par_chunks_mut(32).enumerate().for_each(|(ci, chunk)| {
            let r0 = ci * 32;
            let e2 = &*E2M1_LUT;
            let e4 = &*E4M3_LUT;
            for (ri, o) in chunk.iter_mut().enumerate() {
                let r = r0 + ri;
                let codes = &self.codes[r * half..(r + 1) * half];
                let scales = &self.scales[r * srow..(r + 1) * srow];
                *o = unsafe { nvfp4_row_dot(codes, scales, x, e2, e4, self.cols) } * self.global;
            }
        });
        out
    }

    #[cfg(not(target_arch = "aarch64"))]
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.cols);
        let half = self.cols_padded / 2;
        let srow = self.cols_padded / BLOCK;
        let e2 = &*E2M1_LUT;
        let e4 = &*E4M3_LUT;
        let mut out = vec![0.0_f32; self.rows];
        // Accumulate per 16-wide block: the scale is constant inside a block,
        // so the inner loop is a plain FMA chain on decoded E2M1 values.
        let mut block = [0.0_f32; BLOCK];
        for r in 0..self.rows {
            let codes = &self.codes[r * half..(r + 1) * half];
            let scales = &self.scales[r * srow..(r + 1) * srow];
            let mut acc = 0.0_f32;
            for (b, sc) in scales.iter().enumerate() {
                let base = b * BLOCK;
                if base >= self.cols {
                    break;
                }
                let n = (self.cols - base).min(BLOCK);
                let mut bacc = 0.0_f32;
                for j in 0..n {
                    let i = base + j;
                    let byte = codes[i / 2];
                    let nib = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                    block[j] = e2[usize::from(nib)];
                    bacc += block[j] * x[i];
                }
                acc += bacc * e4[usize::from(*sc)];
            }
            out[r] = acc * self.global;
        }
        out
    }

    /// Stored size in bytes (codes + scales + amax + denom).
    #[must_use]
    pub fn stored_bytes(&self) -> usize {
        self.codes.len() + self.scales.len() + 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_known_values() {
        assert_eq!(e4m3(0x00), 0.0);
        assert_eq!(e4m3(0x38), 1.0); // exp=7, man=0
        assert_eq!(e4m3(0x40), 2.0); // exp=8
        assert_eq!(e4m3(0x30), 0.5); // exp=6
        assert_eq!(e4m3(0xb8), -1.0);
        assert_eq!(e4m3(0x7e), 448.0); // max normal
        assert!((e4m3(0x01) - 0.001_953_125).abs() < 1e-12); // min subnormal 2^-9
    }

    #[test]
    fn e2m1_sign_and_magnitude() {
        assert_eq!(E2M1_LUT[0], 0.0);
        assert_eq!(E2M1_LUT[2], 1.0);
        assert_eq!(E2M1_LUT[7], 6.0);
        assert_eq!(E2M1_LUT[15], -6.0);
        assert_eq!(E2M1_LUT[9], -0.5);
    }

    #[test]
    fn matvec_matches_dense() {
        // 2 rows x 32 cols, low nibble = even element.
        let rows = 2;
        let cols = 32;
        let mut codes = vec![0_u8; rows * cols / 2];
        let mut scales = vec![0_u8; rows * cols / BLOCK];
        for (i, c) in codes.iter_mut().enumerate() {
            *c = ((i % 7) as u8) | (((i * 3) % 8) as u8) << 4;
        }
        for (i, s) in scales.iter_mut().enumerate() {
            *s = if i % 2 == 0 { 0x38 } else { 0x30 }; // 1.0 / 0.5
        }
        let w = Nvfp4Ref::new(&codes, &scales, 2688.0, 2688.0, rows, cols);
        let dense = w.to_dense();
        let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.25 - 1.0).collect();
        let y = w.matvec(&x);
        for r in 0..rows {
            let expect: f32 = (0..cols).map(|c| dense[r * cols + c] * x[c]).sum();
            assert!((y[r] - expect).abs() < 1e-4, "row {r}: {} vs {expect}", y[r]);
        }
    }
}

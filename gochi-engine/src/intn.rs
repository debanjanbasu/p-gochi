//! Affine intN (N = 2, 3, 4) codec with per-64-group FP16 scale and bias.
//!
//! Chosen by measuring real decoded Inkling-2-Mini expert weights
//! (`kaggle/inkling-probe/probe_codecs.py`):
//!
//! | codec | cosine vs source | bpw after zstd-22 |
//! |-------|------------------|-------------------|
//! | int2  | 0.910            | 1.76              |
//! | int3  | 0.983            | 3.07              |
//! | int4  | 0.996            | 3.90              |
//!
//! ## Byte layout (identical to `quantize.py::pack_intn_rows`)
//!
//! * Values enter an **LSB-first bit stream**: value `i` occupies stream bits
//!   `[i*bits, (i+1)*bits)`; stream byte `j` holds bits `[8j, 8j+8)`.
//! * Every row is packed independently into exactly `cols*bits/8` bytes, so a
//!   row never shares a byte with its neighbour and matvec stays row-local.
//! * `scale`/`bias` are little-endian FP16, one pair per 64 values:
//!   `w = code*scale + bias`.
//!
//! ## Zero-copy
//!
//! [`IntnRef`] borrows the artifact's `mmap` directly. Scales are decoded from
//! their bytes inline (one pair per 64 values) rather than cast to a `&[f16]`
//! slice, which also sidesteps safetensors' arbitrary payload alignment.
//!
//! ## Matvec without dequantizing
//!
//! `Σ (code*sc + bs)*x = sc * Σ code*x + bs * Σ x`, so the inner loop is one
//! FMA plus one add per weight and the scale is applied once per group.

/// Number of values sharing one scale/bias pair.
pub const GROUP: usize = 64;

/// `Σ code[i] * x[i]` over one 64-code group, decoded with NEON.
///
/// Eight codes always fit a single u32 (8 * 4 = 32 bits). Each u32 is
/// broadcast into four lanes and shifted by a *signed* per-lane amount, so one
/// `vshlq_u32` + `vandq_u32` yields four codes ready for `vcvtq_f32_u32` and an
/// FMA — roughly ten instructions per eight weights instead of ~six scalar ops
/// per weight.
///
/// # Safety
/// Requires `base` to be a multiple of 64 and `x.len() == 64`; the caller
/// guarantees `row` holds the packed bytes for those 64 codes.
#[cfg(target_arch = "aarch64")]
unsafe fn code_dot_neon(row: &[u8], base: usize, bits: u8, x: &[f32]) -> f32 {
    use core::arch::aarch64::{
        vaddvq_f32, vandq_u32, vcvtq_f32_u32, vdupq_n_u32, vfmaq_f32, vld1q_f32, vld1q_s32,
        vshlq_u32,
    };
    let b = usize::from(bits);
    let mask = (1_u32 << bits) - 1;
    let maskv = unsafe { vdupq_n_u32(mask) };
    // Lane shift amounts for the low and high half of each 8-code word.
    let shifts: [i32; 8] = [0, 1, 2, 3, 4, 5, 6, 7].map(|j| -(j as i32 * b as i32));
    let sh_lo = unsafe { vld1q_s32(shifts.as_ptr()) };
    let sh_hi = unsafe { vld1q_s32(shifts.as_ptr().add(4)) };
    let mut acc_f = unsafe { core::arch::aarch64::vdupq_n_f32(0.0) };
    let mut acc_f2 = acc_f;
    for c in 0..8 {
        let byte = (base / 8 + c) * b;
        // One unaligned load covers the whole window. For bits=2/3 the bytes
        // past the 8-code span are never used (lanes are shift+mask gated to
        // bits 0..16 / 0..24); for bits=4 the 4th byte IS used and the window
        // ends exactly at the row's last byte. The only over-read is up to 3
        // bytes past the row end (bits=3), within the next row or the codes
        // buffer's tail: shards are cached with 8 zero bytes of padding
        // (Shard cache writer) and test fixtures pad their codes Vec.
        let word = unsafe { row.as_ptr().add(byte).cast::<u32>().read_unaligned() };
        let wv = unsafe { vdupq_n_u32(word) };
        let codes_lo = unsafe { vandq_u32(vshlq_u32(wv, sh_lo), maskv) };
        let codes_hi = unsafe { vandq_u32(vshlq_u32(wv, sh_hi), maskv) };
        let x0 = unsafe { vld1q_f32(x.as_ptr().add(c * 8)) };
        let x1 = unsafe { vld1q_f32(x.as_ptr().add(c * 8 + 4)) };
        acc_f = unsafe { vfmaq_f32(acc_f, vcvtq_f32_u32(codes_lo), x0) };
        acc_f2 = unsafe { vfmaq_f32(acc_f2, vcvtq_f32_u32(codes_hi), x1) };
    }
    unsafe { vaddvq_f32(acc_f) + vaddvq_f32(acc_f2) }
}

/// Read a little-endian FP16 out of a byte slice.
#[inline(always)]
pub fn f16_at(bytes: &[u8], index: usize) -> f32 {
    f32::from(half::f16::from_le_bytes([bytes[2 * index], bytes[2 * index + 1]]))
}

/// A borrowed affine intN matrix in packed row-major form.
#[derive(Debug, Clone, Copy)]
pub struct IntnRef<'a> {
    /// Packed codes, `[rows, cols*bits/8]` row-major.
    pub codes: &'a [u8],
    /// Little-endian FP16 scales, `[rows, cols/64]` row-major.
    pub scales: &'a [u8],
    /// Little-endian FP16 biases, `[rows, cols/64]` row-major.
    pub biases: &'a [u8],
    /// Bits per code (2, 3 or 4).
    pub bits: u8,
    pub rows: usize,
    pub cols: usize,
}

impl<'a> IntnRef<'a> {
    #[must_use]
    pub fn new(
        codes: &'a [u8],
        scales: &'a [u8],
        biases: &'a [u8],
        bits: u8,
        rows: usize,
        cols: usize,
    ) -> Self {
        debug_assert!(matches!(bits, 2 | 3 | 4));
        debug_assert_eq!(cols % GROUP, 0);
        debug_assert_eq!(codes.len(), rows * cols * usize::from(bits) / 8);
        debug_assert_eq!(scales.len(), 2 * rows * cols / GROUP);
        debug_assert_eq!(biases.len(), scales.len());
        Self {
            codes,
            scales,
            biases,
            bits,
            rows,
            cols,
        }
    }

    /// Bytes in one packed row.
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        self.cols * usize::from(self.bits) / 8
    }

    /// Extract the code at `index` within a packed row.
    ///
    /// A code spans at most two bytes for every supported width, because the
    /// stream is LSB-first and `bits <= 4`.
    #[inline(always)]
    fn code_at(row: &[u8], index: usize, bits: u8) -> u32 {
        let bit = index * usize::from(bits);
        let byte = bit / 8;
        let shift = bit % 8;
        let lo = u32::from(row[byte]);
        let hi = if shift + usize::from(bits) > 8 {
            u32::from(row[byte + 1]) << 8
        } else {
            0
        };
        ((lo | hi) >> shift) & ((1_u32 << bits) - 1)
    }

    /// Decode one row into `dst[.. self.cols]`.
    pub fn decode_row(&self, r: usize, dst: &mut [f32]) {
        let rb = self.row_bytes();
        let groups = self.cols / GROUP;
        let row = &self.codes[r * rb..(r + 1) * rb];
        for g in 0..groups {
            let sc = f16_at(self.scales, r * groups + g);
            let bs = f16_at(self.biases, r * groups + g);
            for j in 0..GROUP {
                let i = g * GROUP + j;
                let code = Self::code_at(row, i, self.bits);
                dst[i] = code as f32 * sc + bs;
            }
        }
    }

    /// Materialize the matrix (golden tests only).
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
    /// `Σ_g bias[r,g] * Σ_j x[g*64+j]` depends on `x` only through the 64-wide
    /// group sums, so those are computed **once per call** instead of once per
    /// row: with 2304 columns and 2304 rows this removes 2303/2304 of the
    /// `x_sum` work, leaving one FMA per weight in the inner loop.
    #[must_use]
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.rows];
        let mut x_group_sum = vec![0.0_f32; self.cols / GROUP];
        self.matvec_into(x, &mut out, &mut x_group_sum);
        out
    }

    /// Allocation-free form of [`IntnRef::matvec`], for the per-token hot loop.
    pub fn matvec_into(&self, x: &[f32], out: &mut [f32], x_group_sum: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        for (g, s) in x_group_sum.iter_mut().enumerate() {
            *s = x[g * GROUP..(g + 1) * GROUP].iter().sum();
        }
        self.matvec_rows(x, out, x_group_sum, 0, self.rows);
    }

    /// Row range of the matvec; shared by the serial and threaded drivers.
    #[cfg(target_arch = "aarch64")]
    fn matvec_rows(&self, x: &[f32], out: &mut [f32], x_group_sum: &[f32], r0: usize, r1: usize) {
        let rb = self.row_bytes();
        let groups = self.cols / GROUP;
        let bits = self.bits;
        for r in r0..r1 {
            let row = &self.codes[r * rb..(r + 1) * rb];
            let mut acc = 0.0_f32;
            for g in 0..groups {
                let base = g * GROUP;
                let code_dot = unsafe { code_dot_neon(row, base, bits, &x[base..base + GROUP]) };
                let sc = f16_at(self.scales, r * groups + g);
                let bs = f16_at(self.biases, r * groups + g);
                acc += sc * code_dot + bs * x_group_sum[g];
            }
            out[r - r0] = acc;
        }
    }

    /// Row range of the matvec; shared by the serial and threaded drivers.
    #[cfg(not(target_arch = "aarch64"))]
    fn matvec_rows(&self, x: &[f32], out: &mut [f32], x_group_sum: &[f32], r0: usize, r1: usize) {
        let rb = self.row_bytes();
        let groups = self.cols / GROUP;
        let bits = self.bits;
        for r in r0..r1 {
            let row = &self.codes[r * rb..(r + 1) * rb];
            let mut acc = 0.0_f32;
            for g in 0..groups {
                let base = g * GROUP;
                let mut code_dot = 0.0_f32;
                // Eight codes always fit one u32 (8 * 4 bits = 32), so a whole
                // group-of-eight is decoded from a single unaligned load rather
                // than two byte loads per code.
                let xs = &x[base..base + GROUP];
                for (c, x8) in xs.chunks_exact(8).enumerate() {
                    let byte = (base / 8 + c) * usize::from(bits);
                    let word = u32::from_le_bytes([
                        row[byte],
                        row[byte + 1],
                        if bits == 2 { 0 } else { row[byte + 2] },
                        if bits == 4 { row[byte + 3] } else { 0 },
                    ]);
                    for j in 0..8 {
                        let code = (word >> (j * usize::from(bits))) & ((1_u32 << bits) - 1);
                        code_dot += code as f32 * x8[j];
                    }
                }
                let sc = f16_at(self.scales, r * groups + g);
                let bs = f16_at(self.biases, r * groups + g);
                acc += sc * code_dot + bs * x_group_sum[g];
            }
            // `out` is a row *chunk* in the threaded driver, so index it
            // relative to the chunk start; scales/codes stay globally indexed.
            out[r - r0] = acc;
        }
    }

    /// Threaded matvec: rows are independent, so the output is split into
    /// chunks and processed on rayon's pool. On an M2 this scales with the
    /// performance cores, which is the single largest CPU lever.
    pub fn matvec_par(&self, x: &[f32], out: &mut [f32], x_group_sum: &mut [f32]) {
        use rayon::prelude::*;
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        for (g, s) in x_group_sum.iter_mut().enumerate() {
            *s = x[g * GROUP..(g + 1) * GROUP].iter().sum();
        }
        let x_group_sum: &[f32] = x_group_sum;
        const ROWS_PER_CHUNK: usize = 48;
        out.par_chunks_mut(ROWS_PER_CHUNK)
            .enumerate()
            .for_each(|(ci, chunk)| {
                let r0 = ci * ROWS_PER_CHUNK;
                let r1 = r0 + chunk.len();
                self.matvec_rows(x, chunk, x_group_sum, r0, r1);
            });
    }

    /// Stored bytes (codes + scales + biases).
    #[must_use]
    pub fn stored_bytes(&self) -> usize {
        self.codes.len() + self.scales.len() + self.biases.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fixture generated by `quantize.py::pack_intn_rows` (torch), so the Rust
    /// bit reader is pinned to the encoder's exact byte stream rather than to a
    /// re-implementation of the same idea.
    #[test]
    fn int3_row_matches_python_fixture() {
        let codes: [u32; 64] = [
            4, 3, 0, 2, 2, 6, 3, 7, 7, 5, 2, 7, 3, 5, 4, 4, 7, 5, 0, 6, 6, 5, 6, 5, 4, 3, 7, 1, 2,
            7, 5, 4, 4, 1, 1, 5, 2, 0, 4, 6, 6, 2, 4, 6, 0, 2, 3, 2, 6, 4, 1, 5, 6, 2, 1, 5, 7, 1,
            6, 4, 1, 0, 4, 6,
        ];
        let packed: [u8; 24] = [
            28, 36, 239, 175, 190, 146, 47, 236, 186, 220, 163, 151, 76, 42, 208, 22, 13, 77, 102,
            106, 165, 143, 25, 208,
        ];
        for (i, want) in codes.iter().enumerate() {
            assert_eq!(IntnRef::code_at(&packed, i, 3), *want, "code {i}");
        }
    }

    #[test]
    fn int2_row_matches_python_fixture() {
        let codes: [u32; 16] = [3, 0, 1, 2, 3, 3, 3, 3, 0, 1, 2, 3, 0, 1, 2, 2];
        let packed: [u8; 4] = [147, 255, 228, 164];
        for (i, want) in codes.iter().enumerate() {
            assert_eq!(IntnRef::code_at(&packed, i, 2), *want, "code {i}");
        }
    }

    #[test]
    fn int4_row_matches_python_fixture() {
        let codes: [u32; 8] = [13, 5, 11, 1, 15, 14, 0, 0];
        let packed: [u8; 4] = [93, 27, 239, 0];
        for (i, want) in codes.iter().enumerate() {
            assert_eq!(IntnRef::code_at(&packed, i, 4), *want, "code {i}");
        }
    }

    #[test]
    fn threaded_matches_serial() {
        // 130 rows deliberately straddles the 48-row thread chunks.
        let (rows, cols, bits) = (130, 256, 3_u8);
        let rb = cols * usize::from(bits) / 8;
        let mut codes = vec![0_u8; rows * rb + 8]; // +8: trailing pad for unaligned u32 loads
        let mut state = 0xdead_beef_u32;
        for c in codes.iter_mut() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *c = (state >> 24) as u8;
        }
        let n = rows * cols / GROUP;
        let mut scales = Vec::with_capacity(n * 2);
        let mut biases = Vec::with_capacity(n * 2);
        for i in 0..n {
            scales.extend_from_slice(&half::f16::from_f32(0.02 + 0.001 * i as f32).to_le_bytes());
            biases.extend_from_slice(&half::f16::from_f32(-0.1 + 0.005 * i as f32).to_le_bytes());
        }
        // codes carries +8 trailing pad; IntnRef wants exactly rows*rb bytes.
        let w = IntnRef::new(&codes[..rows * rb], &scales, &biases, bits, rows, cols);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.05).sin()).collect();
        let serial = w.matvec(&x);
        let mut parallel = vec![0.0_f32; rows];
        let mut scratch = vec![0.0_f32; cols / GROUP];
        w.matvec_par(&x, &mut parallel, &mut scratch);
        for (i, (a, b)) in serial.iter().zip(parallel.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "row {i}: {a} vs {b}");
        }
    }

    #[test]
    fn matvec_matches_dense_for_all_widths() {
        for bits in [2_u8, 3, 4] {
            let (rows, cols) = (3, 128);
            let rb = cols * usize::from(bits) / 8;
            let mut codes = vec![0_u8; rows * rb + 8]; // +8: trailing pad for unaligned u32 loads
            // Deterministic pseudo-random bytes exercise boundary-crossing codes.
            let mut state = 0x1234_5678_u32;
            for c in codes.iter_mut() {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *c = (state >> 24) as u8;
            }
            let n_scales = rows * cols / GROUP;
            let mut scales = Vec::with_capacity(n_scales * 2);
            let mut biases = Vec::with_capacity(n_scales * 2);
            for i in 0..n_scales {
                scales.extend_from_slice(&half::f16::from_f32(0.01 + 0.001 * i as f32).to_le_bytes());
                biases.extend_from_slice(&half::f16::from_f32(-0.2 + 0.01 * i as f32).to_le_bytes());
            }
            // codes carries +8 trailing pad for unaligned u32 loads; IntnRef
            // wants exactly rows*rb bytes, so slice the pad off.
            let w = IntnRef::new(&codes[..rows * rb], &scales, &biases, bits, rows, cols);
            let dense = w.to_dense();
            let x: Vec<f32> = (0..cols).map(|i| 0.05 * i as f32 - 1.0).collect();
            let y = w.matvec(&x);
            for r in 0..rows {
                let expect: f32 = (0..cols).map(|c| dense[r * cols + c] * x[c]).sum();
                assert!(
                    (y[r] - expect).abs() < 2e-3,
                    "bits={bits} row {r}: {} vs {expect}",
                    y[r]
                );
            }
        }
    }
}

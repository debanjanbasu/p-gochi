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
//! ## The byte-per-code layout (v5)
//!
//! [`IntnLayout::Byte`] stores one code per byte instead of bit-packing the
//! row. Bit-packing hides the code-alphabet statistics from zstd's literal
//! coder, so zstd cannot compress the codes at all (measured ratio 0.97);
//! one code per byte lets it reach the code entropy (ratio 0.33) and shrinks
//! the artifact 14% at the same cosine. The two layouts decode to
//! *identical* values -- only the stored bytes differ -- so this is a
//! storage-format choice, not a numerical one.
//!
//! ## Zero-copy
//!
//! [`IntnRef`] borrows the artifact's `mmap` directly. Scales are decoded from
//! their bytes inline (one pair per group) rather than cast to a `&[f16]`
//! slice, which also sidesteps safetensors' arbitrary payload alignment.
//!
//! ## Matvec without dequantizing
//!
//! `Σ (code*sc + bs)*x = sc * Σ code*x + bs * Σ x`, so the inner loop is one
//! FMA plus one add per weight and the scale is applied once per group.

/// Number of values sharing one scale/bias pair in the packed (v4) layout.
pub const GROUP: usize = 64;

/// Number of values sharing one scale/bias pair in the byte (v5) layout.
pub const GROUP_BYTE: usize = 128;

/// How the per-value integer codes are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntnLayout {
    /// LSB-first bit-packed row, `cols*bits/8` bytes per row (v4 and earlier).
    Packed,
    /// One code per byte, `cols` bytes per row (v5).
    Byte,
}

impl IntnLayout {
    /// Decode the layout id stored in the artifact's `<base>.expert_meta`.
    ///
    /// The wire format is `0 = packed, 1 = byte per code`.
    #[must_use]
    pub fn from_id(id: u64) -> Option<Self> {
        match id {
            0 => Some(Self::Packed),
            1 => Some(Self::Byte),
            _ => None,
        }
    }

    /// The wire id for this layout.
    #[must_use]
    pub fn id(self) -> u64 {
        match self {
            Self::Packed => 0,
            Self::Byte => 1,
        }
    }

    /// Values per scale/bias group for this layout.
    #[must_use]
    pub fn group(self) -> usize {
        match self {
            Self::Packed => GROUP,
            Self::Byte => GROUP_BYTE,
        }
    }
}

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

/// A borrowed affine intN matrix in row-major form.
#[derive(Debug, Clone, Copy)]
pub struct IntnRef<'a> {
    /// Codes, row-major: `cols*bits/8` bytes per row when packed, `cols`
    /// bytes per row in the byte layout.
    pub codes: &'a [u8],
    /// Little-endian FP16 scales, `[rows, cols/group]` row-major.
    pub scales: &'a [u8],
    /// Little-endian FP16 biases, `[rows, cols/group]` row-major.
    pub biases: &'a [u8],
    /// Bits per code (2, 3 or 4).
    pub bits: u8,
    /// How the codes are stored.
    pub layout: IntnLayout,
    pub rows: usize,
    pub cols: usize,
}

impl<'a> IntnRef<'a> {
    /// Build a reference to a packed-layout matrix (group 64).
    ///
    /// This is the v4 layout and the default for every artifact published so
    /// far.
    #[must_use]
    pub fn new(
        codes: &'a [u8],
        scales: &'a [u8],
        biases: &'a [u8],
        bits: u8,
        rows: usize,
        cols: usize,
    ) -> Self {
        Self::with_layout(codes, scales, biases, bits, rows, cols, IntnLayout::Packed)
    }

    /// Build a reference to a matrix in an explicit layout.
    #[must_use]
    pub fn with_layout(
        codes: &'a [u8],
        scales: &'a [u8],
        biases: &'a [u8],
        bits: u8,
        rows: usize,
        cols: usize,
        layout: IntnLayout,
    ) -> Self {
        let group = layout.group();
        debug_assert!((2..=4).contains(&bits));
        debug_assert_eq!(cols % group, 0);
        debug_assert_eq!(codes.len(), rows * Self::row_bytes_for(layout, bits, cols));
        debug_assert_eq!(scales.len(), 2 * rows * cols / group);
        debug_assert_eq!(biases.len(), scales.len());
        Self {
            codes,
            scales,
            biases,
            bits,
            layout,
            rows,
            cols,
        }
    }

    /// Bytes in one row for a given layout.
    #[must_use]
    pub fn row_bytes_for(layout: IntnLayout, bits: u8, cols: usize) -> usize {
        match layout {
            IntnLayout::Packed => cols * usize::from(bits) / 8,
            IntnLayout::Byte => cols,
        }
    }

    /// Bytes in one row.
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        Self::row_bytes_for(self.layout, self.bits, self.cols)
    }

    /// Values per scale/bias group.
    #[must_use]
    pub fn group(&self) -> usize {
        self.layout.group()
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
        let group = self.group();
        let groups = self.cols / group;
        let row = &self.codes[r * rb..(r + 1) * rb];
        for g in 0..groups {
            let sc = f16_at(self.scales, r * groups + g);
            let bs = f16_at(self.biases, r * groups + g);
            let base = g * group;
            match self.layout {
                IntnLayout::Packed => {
                    for j in 0..group {
                        let i = base + j;
                        let code = Self::code_at(row, i, self.bits);
                        dst[i] = code as f32 * sc + bs;
                    }
                }
                IntnLayout::Byte => {
                    for j in 0..group {
                        let i = base + j;
                        dst[i] = f32::from(row[i]) * sc + bs;
                    }
                }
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
    /// `Σ_g bias[r,g] * Σ_j x[g*group+j]` depends on `x` only through the
    /// group-width sums, so those are computed **once per call** instead of
    /// once per row: with 2304 columns and 2304 rows this removes 2303/2304 of
    /// the `x_sum` work, leaving one FMA per weight in the inner loop.
    #[must_use]
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0_f32; self.rows];
        let mut x_group_sum = vec![0.0_f32; self.cols / self.group()];
        self.matvec_into(x, &mut out, &mut x_group_sum);
        out
    }

    /// Allocation-free form of [`IntnRef::matvec`], for the per-token hot loop.
    pub fn matvec_into(&self, x: &[f32], out: &mut [f32], x_group_sum: &mut [f32]) {
        let group = self.group();
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        debug_assert_eq!(x_group_sum.len(), self.cols / group);
        for (g, s) in x_group_sum.iter_mut().enumerate() {
            *s = x[g * group..(g + 1) * group].iter().sum();
        }
        self.matvec_rows(x, out, x_group_sum, 0, self.rows);
    }

    /// Row range of the matvec; shared by the serial and threaded drivers.
    #[cfg(target_arch = "aarch64")]
    fn matvec_rows(&self, x: &[f32], out: &mut [f32], x_group_sum: &[f32], r0: usize, r1: usize) {
        let rb = self.row_bytes();
        let group = self.group();
        let groups = self.cols / group;
        let bits = self.bits;
        for r in r0..r1 {
            let row = &self.codes[r * rb..(r + 1) * rb];
            let mut acc = 0.0_f32;
            for g in 0..groups {
                let base = g * group;
                let code_dot = match self.layout {
                    IntnLayout::Packed => unsafe {
                        code_dot_neon(row, base, bits, &x[base..base + group])
                    },
                    // One code per byte: the code IS the byte, so the dot
                    // product is a plain FMA over the byte values.
                    IntnLayout::Byte => {
                        let mut dot = 0.0_f32;
                        for j in 0..group {
                            dot += f32::from(row[base + j]) * x[base + j];
                        }
                        dot
                    }
                };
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
        let group = self.group();
        let groups = self.cols / group;
        let bits = self.bits;
        for r in r0..r1 {
            let row = &self.codes[r * rb..(r + 1) * rb];
            let mut acc = 0.0_f32;
            for g in 0..groups {
                let base = g * group;
                let mut code_dot = 0.0_f32;
                match self.layout {
                    IntnLayout::Byte => {
                        // One code per byte: the code IS the byte.
                        let xs = &x[base..base + group];
                        for j in 0..group {
                            code_dot += f32::from(row[base + j]) * xs[j];
                        }
                    }
                    IntnLayout::Packed => {
                        // Eight codes always fit one u32 (8 * 4 bits = 32), so a whole
                        // group-of-eight is decoded from a single unaligned load rather
                        // than two byte loads per code.
                        let xs = &x[base..base + group];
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
        let group = self.group();
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(out.len(), self.rows);
        debug_assert_eq!(x_group_sum.len(), self.cols / group);
        for (g, s) in x_group_sum.iter_mut().enumerate() {
            *s = x[g * group..(g + 1) * group].iter().sum();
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

    /// Byte-layout fixture generated by `quantize.py::enc_intn(w, 3, 128,
    /// layout='byte')` (torch, seed 42), so the Rust byte decoder is pinned to
    /// the encoder's exact output rather than to a re-implementation.
    #[test]
    fn byte_layout_matches_python_fixture() {
        const CODES: [[u8; 256]; 3] = [
            [7, 6, 5, 1, 5, 2, 4, 1, 3, 6, 3, 2, 3, 3, 3, 5, 6, 3, 3, 4, 3, 5, 5, 6, 6, 6, 5, 6, 3, 4, 3, 5, 2, 2, 3, 6, 4, 3, 4, 3, 1, 5, 2, 3, 2, 7, 2, 3, 2, 3, 4, 4, 3, 5, 3, 3, 2, 4, 4, 5, 4, 6, 2, 6, 6, 5, 7, 4, 4, 3, 2, 6, 3, 4, 4, 4, 5, 3, 0, 3, 4, 3, 2, 3, 5, 4, 5, 4, 5, 3, 2, 5, 1, 2, 6, 4, 0, 4, 5, 4, 5, 5, 5, 3, 3, 5, 4, 4, 4, 6, 4, 3, 2, 4, 3, 4, 5, 4, 3, 4, 4, 4, 4, 5, 5, 4, 5, 4, 7, 5, 2, 2, 4, 6, 5, 5, 6, 4, 1, 5, 3, 5, 3, 5, 2, 5, 6, 6, 4, 3, 3, 4, 4, 5, 3, 6, 0, 3, 2, 5, 1, 4, 4, 3, 4, 3, 4, 2, 1, 6, 6, 4, 1, 5, 5, 7, 4, 4, 3, 3, 2, 1, 2, 3, 3, 1, 1, 4, 5, 3, 5, 5, 6, 2, 5, 3, 2, 4, 5, 6, 5, 7, 3, 2, 4, 5, 6, 4, 3, 2, 3, 3, 4, 4, 4, 0, 3, 5, 1, 6, 4, 3, 5, 6, 4, 6, 4, 2, 3, 4, 4, 7, 4, 2, 1, 2, 4, 4, 4, 4, 2, 4, 3, 4, 2, 4, 3, 6, 6, 3, 5, 5, 5, 5, 5, 4],
            [3, 5, 2, 1, 2, 4, 4, 5, 1, 4, 5, 4, 6, 4, 1, 4, 2, 5, 0, 4, 4, 3, 6, 4, 6, 7, 5, 5, 4, 6, 4, 4, 5, 2, 3, 3, 3, 4, 3, 4, 7, 4, 5, 5, 4, 4, 6, 5, 4, 3, 5, 2, 4, 6, 0, 2, 4, 1, 4, 2, 3, 4, 6, 2, 4, 3, 5, 2, 5, 4, 4, 4, 4, 5, 1, 3, 4, 4, 3, 4, 5, 4, 5, 4, 5, 3, 3, 4, 5, 6, 4, 5, 5, 3, 3, 3, 3, 4, 4, 2, 3, 3, 3, 7, 7, 6, 4, 4, 1, 3, 3, 7, 4, 4, 7, 6, 4, 5, 4, 5, 4, 2, 2, 4, 3, 5, 3, 3, 4, 3, 3, 4, 5, 2, 3, 3, 2, 0, 3, 4, 5, 3, 2, 4, 3, 2, 2, 3, 5, 3, 4, 3, 5, 1, 5, 5, 3, 3, 3, 4, 4, 2, 3, 4, 3, 3, 3, 1, 3, 2, 4, 4, 5, 3, 3, 4, 3, 5, 3, 5, 4, 3, 4, 5, 4, 2, 3, 2, 3, 5, 4, 2, 2, 4, 2, 3, 3, 2, 2, 4, 5, 3, 3, 3, 3, 2, 2, 5, 5, 2, 3, 3, 4, 5, 2, 2, 2, 4, 4, 2, 7, 6, 6, 2, 5, 4, 3, 3, 3, 3, 1, 2, 3, 3, 3, 2, 3, 3, 4, 3, 5, 3, 4, 3, 2, 2, 2, 6, 2, 0, 4, 4, 4, 4, 3, 4],
            [2, 4, 3, 4, 6, 4, 3, 2, 4, 3, 4, 3, 1, 4, 1, 3, 5, 2, 5, 4, 4, 0, 2, 2, 4, 3, 5, 3, 5, 4, 5, 3, 1, 3, 2, 5, 3, 2, 3, 6, 6, 2, 5, 6, 1, 3, 2, 3, 6, 7, 4, 4, 4, 3, 4, 3, 4, 4, 5, 4, 4, 3, 3, 4, 2, 2, 4, 2, 1, 3, 3, 6, 3, 2, 4, 4, 3, 3, 2, 2, 4, 4, 5, 3, 2, 4, 5, 2, 4, 2, 4, 4, 4, 4, 6, 4, 1, 7, 2, 4, 3, 0, 5, 4, 2, 6, 6, 3, 4, 4, 5, 5, 3, 4, 3, 3, 4, 4, 4, 3, 2, 3, 5, 6, 4, 5, 4, 4, 2, 3, 6, 4, 4, 2, 2, 4, 4, 4, 2, 6, 3, 3, 2, 3, 3, 3, 3, 1, 3, 5, 3, 3, 2, 3, 2, 3, 3, 4, 3, 1, 6, 2, 4, 2, 3, 5, 4, 3, 0, 3, 4, 1, 4, 3, 4, 4, 4, 4, 4, 7, 4, 3, 3, 5, 3, 3, 5, 3, 2, 7, 5, 4, 4, 4, 5, 5, 3, 5, 3, 2, 2, 3, 3, 3, 3, 4, 5, 5, 5, 3, 4, 6, 4, 4, 4, 4, 3, 5, 2, 4, 4, 2, 2, 3, 4, 3, 5, 5, 4, 4, 2, 2, 4, 4, 2, 6, 5, 2, 2, 1, 3, 2, 1, 4, 5, 4, 3, 7, 4, 4, 6, 4, 3, 1, 3, 4],
        ];
        const SCALE: [[f32; 2]; 3] = [
            [0.0135040283203125, 0.01312255859375],
            [0.01351165771484375, 0.01543426513671875],
            [0.01505279541015625, 0.016632080078125],
        ];
        const BIAS: [[f32; 2]; 3] = [
            [-0.050201416015625, -0.049591064453125],
            [-0.05169677734375, -0.05133056640625],
            [-0.052947998046875, -0.055877685546875],
        ];
        const EXPECTED: [[f32; 256]; 3] = [
            [0.0443267822265625, 0.03082275390625, 0.0173187255859375, -0.0366973876953125, 0.0173187255859375, -0.023193359375, 0.003814697265625, -0.0366973876953125, -0.0096893310546875, 0.03082275390625, -0.0096893310546875, -0.023193359375, -0.0096893310546875, -0.0096893310546875, -0.0096893310546875, 0.0173187255859375, 0.03082275390625, -0.0096893310546875, -0.0096893310546875, 0.003814697265625, -0.0096893310546875, 0.0173187255859375, 0.0173187255859375, 0.03082275390625, 0.03082275390625, 0.03082275390625, 0.0173187255859375, 0.03082275390625, -0.0096893310546875, 0.003814697265625, -0.0096893310546875, 0.0173187255859375, -0.023193359375, -0.023193359375, -0.0096893310546875, 0.03082275390625, 0.003814697265625, -0.0096893310546875, 0.003814697265625, -0.0096893310546875, -0.0366973876953125, 0.0173187255859375, -0.023193359375, -0.0096893310546875, -0.023193359375, 0.0443267822265625, -0.023193359375, -0.0096893310546875, -0.023193359375, -0.0096893310546875, 0.003814697265625, 0.003814697265625, -0.0096893310546875, 0.0173187255859375, -0.0096893310546875, -0.0096893310546875, -0.023193359375, 0.003814697265625, 0.003814697265625, 0.0173187255859375, 0.003814697265625, 0.03082275390625, -0.023193359375, 0.03082275390625, 0.03082275390625, 0.0173187255859375, 0.0443267822265625, 0.003814697265625, 0.003814697265625, -0.0096893310546875, -0.023193359375, 0.03082275390625, -0.0096893310546875, 0.003814697265625, 0.003814697265625, 0.003814697265625, 0.0173187255859375, -0.0096893310546875, -0.050201416015625, -0.0096893310546875, 0.003814697265625, -0.0096893310546875, -0.023193359375, -0.0096893310546875, 0.0173187255859375, 0.003814697265625, 0.0173187255859375, 0.003814697265625, 0.0173187255859375, -0.0096893310546875, -0.023193359375, 0.0173187255859375, -0.0366973876953125, -0.023193359375, 0.03082275390625, 0.003814697265625, -0.050201416015625, 0.003814697265625, 0.0173187255859375, 0.003814697265625, 0.0173187255859375, 0.0173187255859375, 0.0173187255859375, -0.0096893310546875, -0.0096893310546875, 0.0173187255859375, 0.003814697265625, 0.003814697265625, 0.003814697265625, 0.03082275390625, 0.003814697265625, -0.0096893310546875, -0.023193359375, 0.003814697265625, -0.0096893310546875, 0.003814697265625, 0.0173187255859375, 0.003814697265625, -0.0096893310546875, 0.003814697265625, 0.003814697265625, 0.003814697265625, 0.003814697265625, 0.0173187255859375, 0.0173187255859375, 0.003814697265625, 0.0173187255859375, 0.003814697265625, 0.042266845703125, 0.016021728515625, -0.023345947265625, -0.023345947265625, 0.002899169921875, 0.029144287109375, 0.016021728515625, 0.016021728515625, 0.029144287109375, 0.002899169921875, -0.036468505859375, 0.016021728515625, -0.010223388671875, 0.016021728515625, -0.010223388671875, 0.016021728515625, -0.023345947265625, 0.016021728515625, 0.029144287109375, 0.029144287109375, 0.002899169921875, -0.010223388671875, -0.010223388671875, 0.002899169921875, 0.002899169921875, 0.016021728515625, -0.010223388671875, 0.029144287109375, -0.049591064453125, -0.010223388671875, -0.023345947265625, 0.016021728515625, -0.036468505859375, 0.002899169921875, 0.002899169921875, -0.010223388671875, 0.002899169921875, -0.010223388671875, 0.002899169921875, -0.023345947265625, -0.036468505859375, 0.029144287109375, 0.029144287109375, 0.002899169921875, -0.036468505859375, 0.016021728515625, 0.016021728515625, 0.042266845703125, 0.002899169921875, 0.002899169921875, -0.010223388671875, -0.010223388671875, -0.023345947265625, -0.036468505859375, -0.023345947265625, -0.010223388671875, -0.010223388671875, -0.036468505859375, -0.036468505859375, 0.002899169921875, 0.016021728515625, -0.010223388671875, 0.016021728515625, 0.016021728515625, 0.029144287109375, -0.023345947265625, 0.016021728515625, -0.010223388671875, -0.023345947265625, 0.002899169921875, 0.016021728515625, 0.029144287109375, 0.016021728515625, 0.042266845703125, -0.010223388671875, -0.023345947265625, 0.002899169921875, 0.016021728515625, 0.029144287109375, 0.002899169921875, -0.010223388671875, -0.023345947265625, -0.010223388671875, -0.010223388671875, 0.002899169921875, 0.002899169921875, 0.002899169921875, -0.049591064453125, -0.010223388671875, 0.016021728515625, -0.036468505859375, 0.029144287109375, 0.002899169921875, -0.010223388671875, 0.016021728515625, 0.029144287109375, 0.002899169921875, 0.029144287109375, 0.002899169921875, -0.023345947265625, -0.010223388671875, 0.002899169921875, 0.002899169921875, 0.042266845703125, 0.002899169921875, -0.023345947265625, -0.036468505859375, -0.023345947265625, 0.002899169921875, 0.002899169921875, 0.002899169921875, 0.002899169921875, -0.023345947265625, 0.002899169921875, -0.010223388671875, 0.002899169921875, -0.023345947265625, 0.002899169921875, -0.010223388671875, 0.029144287109375, 0.029144287109375, -0.010223388671875, 0.016021728515625, 0.016021728515625, 0.016021728515625, 0.016021728515625, 0.016021728515625, 0.002899169921875],
            [-0.01116180419921875, 0.01586151123046875, -0.0246734619140625, -0.03818511962890625, -0.0246734619140625, 0.002349853515625, 0.002349853515625, 0.01586151123046875, -0.03818511962890625, 0.002349853515625, 0.01586151123046875, 0.002349853515625, 0.0293731689453125, 0.002349853515625, -0.03818511962890625, 0.002349853515625, -0.0246734619140625, 0.01586151123046875, -0.05169677734375, 0.002349853515625, 0.002349853515625, -0.01116180419921875, 0.0293731689453125, 0.002349853515625, 0.0293731689453125, 0.04288482666015625, 0.01586151123046875, 0.01586151123046875, 0.002349853515625, 0.0293731689453125, 0.002349853515625, 0.002349853515625, 0.01586151123046875, -0.0246734619140625, -0.01116180419921875, -0.01116180419921875, -0.01116180419921875, 0.002349853515625, -0.01116180419921875, 0.002349853515625, 0.04288482666015625, 0.002349853515625, 0.01586151123046875, 0.01586151123046875, 0.002349853515625, 0.002349853515625, 0.0293731689453125, 0.01586151123046875, 0.002349853515625, -0.01116180419921875, 0.01586151123046875, -0.0246734619140625, 0.002349853515625, 0.0293731689453125, -0.05169677734375, -0.0246734619140625, 0.002349853515625, -0.03818511962890625, 0.002349853515625, -0.0246734619140625, -0.01116180419921875, 0.002349853515625, 0.0293731689453125, -0.0246734619140625, 0.002349853515625, -0.01116180419921875, 0.01586151123046875, -0.0246734619140625, 0.01586151123046875, 0.002349853515625, 0.002349853515625, 0.002349853515625, 0.002349853515625, 0.01586151123046875, -0.03818511962890625, -0.01116180419921875, 0.002349853515625, 0.002349853515625, -0.01116180419921875, 0.002349853515625, 0.01586151123046875, 0.002349853515625, 0.01586151123046875, 0.002349853515625, 0.01586151123046875, -0.01116180419921875, -0.01116180419921875, 0.002349853515625, 0.01586151123046875, 0.0293731689453125, 0.002349853515625, 0.01586151123046875, 0.01586151123046875, -0.01116180419921875, -0.01116180419921875, -0.01116180419921875, -0.01116180419921875, 0.002349853515625, 0.002349853515625, -0.0246734619140625, -0.01116180419921875, -0.01116180419921875, -0.01116180419921875, 0.04288482666015625, 0.04288482666015625, 0.0293731689453125, 0.002349853515625, 0.002349853515625, -0.03818511962890625, -0.01116180419921875, -0.01116180419921875, 0.04288482666015625, 0.002349853515625, 0.002349853515625, 0.04288482666015625, 0.0293731689453125, 0.002349853515625, 0.01586151123046875, 0.002349853515625, 0.01586151123046875, 0.002349853515625, -0.0246734619140625, -0.0246734619140625, 0.002349853515625, -0.01116180419921875, 0.01586151123046875, -0.01116180419921875, -0.01116180419921875, 0.010406494140625, -0.00502777099609375, -0.00502777099609375, 0.010406494140625, 0.02584075927734375, -0.0204620361328125, -0.00502777099609375, -0.00502777099609375, -0.0204620361328125, -0.05133056640625, -0.00502777099609375, 0.010406494140625, 0.02584075927734375, -0.00502777099609375, -0.0204620361328125, 0.010406494140625, -0.00502777099609375, -0.0204620361328125, -0.0204620361328125, -0.00502777099609375, 0.02584075927734375, -0.00502777099609375, 0.010406494140625, -0.00502777099609375, 0.02584075927734375, -0.03589630126953125, 0.02584075927734375, 0.02584075927734375, -0.00502777099609375, -0.00502777099609375, -0.00502777099609375, 0.010406494140625, 0.010406494140625, -0.0204620361328125, -0.00502777099609375, 0.010406494140625, -0.00502777099609375, -0.00502777099609375, -0.00502777099609375, -0.03589630126953125, -0.00502777099609375, -0.0204620361328125, 0.010406494140625, 0.010406494140625, 0.02584075927734375, -0.00502777099609375, -0.00502777099609375, 0.010406494140625, -0.00502777099609375, 0.02584075927734375, -0.00502777099609375, 0.02584075927734375, 0.010406494140625, -0.00502777099609375, 0.010406494140625, 0.02584075927734375, 0.010406494140625, -0.0204620361328125, -0.00502777099609375, -0.0204620361328125, -0.00502777099609375, 0.02584075927734375, 0.010406494140625, -0.0204620361328125, -0.0204620361328125, 0.010406494140625, -0.0204620361328125, -0.00502777099609375, -0.00502777099609375, -0.0204620361328125, -0.0204620361328125, 0.010406494140625, 0.02584075927734375, -0.00502777099609375, -0.00502777099609375, -0.00502777099609375, -0.00502777099609375, -0.0204620361328125, -0.0204620361328125, 0.02584075927734375, 0.02584075927734375, -0.0204620361328125, -0.00502777099609375, -0.00502777099609375, 0.010406494140625, 0.02584075927734375, -0.0204620361328125, -0.0204620361328125, -0.0204620361328125, 0.010406494140625, 0.010406494140625, -0.0204620361328125, 0.05670928955078125, 0.0412750244140625, 0.0412750244140625, -0.0204620361328125, 0.02584075927734375, 0.010406494140625, -0.00502777099609375, -0.00502777099609375, -0.00502777099609375, -0.00502777099609375, -0.03589630126953125, -0.0204620361328125, -0.00502777099609375, -0.00502777099609375, -0.00502777099609375, -0.0204620361328125, -0.00502777099609375, -0.00502777099609375, 0.010406494140625, -0.00502777099609375, 0.02584075927734375, -0.00502777099609375, 0.010406494140625, -0.00502777099609375, -0.0204620361328125, -0.0204620361328125, -0.0204620361328125, 0.0412750244140625, -0.0204620361328125, -0.05133056640625, 0.010406494140625, 0.010406494140625, 0.010406494140625, 0.010406494140625, -0.00502777099609375, 0.010406494140625],
            [-0.0228424072265625, 0.00726318359375, -0.00778961181640625, 0.00726318359375, 0.0373687744140625, 0.00726318359375, -0.00778961181640625, -0.0228424072265625, 0.00726318359375, -0.00778961181640625, 0.00726318359375, -0.00778961181640625, -0.03789520263671875, 0.00726318359375, -0.03789520263671875, -0.00778961181640625, 0.02231597900390625, -0.0228424072265625, 0.02231597900390625, 0.00726318359375, 0.00726318359375, -0.052947998046875, -0.0228424072265625, -0.0228424072265625, 0.00726318359375, -0.00778961181640625, 0.02231597900390625, -0.00778961181640625, 0.02231597900390625, 0.00726318359375, 0.02231597900390625, -0.00778961181640625, -0.03789520263671875, -0.00778961181640625, -0.0228424072265625, 0.02231597900390625, -0.00778961181640625, -0.0228424072265625, -0.00778961181640625, 0.0373687744140625, 0.0373687744140625, -0.0228424072265625, 0.02231597900390625, 0.0373687744140625, -0.03789520263671875, -0.00778961181640625, -0.0228424072265625, -0.00778961181640625, 0.0373687744140625, 0.05242156982421875, 0.00726318359375, 0.00726318359375, 0.00726318359375, -0.00778961181640625, 0.00726318359375, -0.00778961181640625, 0.00726318359375, 0.00726318359375, 0.02231597900390625, 0.00726318359375, 0.00726318359375, -0.00778961181640625, -0.00778961181640625, 0.00726318359375, -0.0228424072265625, -0.0228424072265625, 0.00726318359375, -0.0228424072265625, -0.03789520263671875, -0.00778961181640625, -0.00778961181640625, 0.0373687744140625, -0.00778961181640625, -0.0228424072265625, 0.00726318359375, 0.00726318359375, -0.00778961181640625, -0.00778961181640625, -0.0228424072265625, -0.0228424072265625, 0.00726318359375, 0.00726318359375, 0.02231597900390625, -0.00778961181640625, -0.0228424072265625, 0.00726318359375, 0.02231597900390625, -0.0228424072265625, 0.00726318359375, -0.0228424072265625, 0.00726318359375, 0.00726318359375, 0.00726318359375, 0.00726318359375, 0.0373687744140625, 0.00726318359375, -0.03789520263671875, 0.05242156982421875, -0.0228424072265625, 0.00726318359375, -0.00778961181640625, -0.052947998046875, 0.02231597900390625, 0.00726318359375, -0.0228424072265625, 0.0373687744140625, 0.0373687744140625, -0.00778961181640625, 0.00726318359375, 0.00726318359375, 0.02231597900390625, 0.02231597900390625, -0.00778961181640625, 0.00726318359375, -0.00778961181640625, -0.00778961181640625, 0.00726318359375, 0.00726318359375, 0.00726318359375, -0.00778961181640625, -0.0228424072265625, -0.00778961181640625, 0.02231597900390625, 0.0373687744140625, 0.00726318359375, 0.02231597900390625, 0.00726318359375, 0.00726318359375, -0.022613525390625, -0.0059814453125, 0.043914794921875, 0.010650634765625, 0.010650634765625, -0.022613525390625, -0.022613525390625, 0.010650634765625, 0.010650634765625, 0.010650634765625, -0.022613525390625, 0.043914794921875, -0.0059814453125, -0.0059814453125, -0.022613525390625, -0.0059814453125, -0.0059814453125, -0.0059814453125, -0.0059814453125, -0.03924560546875, -0.0059814453125, 0.02728271484375, -0.0059814453125, -0.0059814453125, -0.022613525390625, -0.0059814453125, -0.022613525390625, -0.0059814453125, -0.0059814453125, 0.010650634765625, -0.0059814453125, -0.03924560546875, 0.043914794921875, -0.022613525390625, 0.010650634765625, -0.022613525390625, -0.0059814453125, 0.02728271484375, 0.010650634765625, -0.0059814453125, -0.055877685546875, -0.0059814453125, 0.010650634765625, -0.03924560546875, 0.010650634765625, -0.0059814453125, 0.010650634765625, 0.010650634765625, 0.010650634765625, 0.010650634765625, 0.010650634765625, 0.060546875, 0.010650634765625, -0.0059814453125, -0.0059814453125, 0.02728271484375, -0.0059814453125, -0.0059814453125, 0.02728271484375, -0.0059814453125, -0.022613525390625, 0.060546875, 0.02728271484375, 0.010650634765625, 0.010650634765625, 0.010650634765625, 0.02728271484375, 0.02728271484375, -0.0059814453125, 0.02728271484375, -0.0059814453125, -0.022613525390625, -0.022613525390625, -0.0059814453125, -0.0059814453125, -0.0059814453125, -0.0059814453125, 0.010650634765625, 0.02728271484375, 0.02728271484375, 0.02728271484375, -0.0059814453125, 0.010650634765625, 0.043914794921875, 0.010650634765625, 0.010650634765625, 0.010650634765625, 0.010650634765625, -0.0059814453125, 0.02728271484375, -0.022613525390625, 0.010650634765625, 0.010650634765625, -0.022613525390625, -0.022613525390625, -0.0059814453125, 0.010650634765625, -0.0059814453125, 0.02728271484375, 0.02728271484375, 0.010650634765625, 0.010650634765625, -0.022613525390625, -0.022613525390625, 0.010650634765625, 0.010650634765625, -0.022613525390625, 0.043914794921875, 0.02728271484375, -0.022613525390625, -0.022613525390625, -0.03924560546875, -0.0059814453125, -0.022613525390625, -0.03924560546875, 0.010650634765625, 0.02728271484375, 0.010650634765625, -0.0059814453125, 0.060546875, 0.010650634765625, 0.010650634765625, 0.043914794921875, 0.010650634765625, -0.0059814453125, -0.03924560546875, -0.0059814453125, 0.010650634765625],
        ];

        let (rows_n, cols) = (3_usize, 256_usize);
        let mut scales = Vec::with_capacity(rows_n * 2);
        let mut biases = Vec::with_capacity(rows_n * 2);
        for r in 0..rows_n {
            for g in 0..2 {
                scales.extend_from_slice(&half::f16::from_f32(SCALE[r][g]).to_le_bytes());
                biases.extend_from_slice(&half::f16::from_f32(BIAS[r][g]).to_le_bytes());
            }
        }
        let mut codes_flat = Vec::with_capacity(rows_n * cols);
        for r in 0..rows_n {
            codes_flat.extend_from_slice(&CODES[r]);
        }
        let w = IntnRef::with_layout(
            &codes_flat, &scales, &biases, 3, rows_n, cols, IntnLayout::Byte,
        );
        let dense = w.to_dense();
        for r in 0..rows_n {
            for c in 0..cols {
                let got = dense[r * cols + c];
                assert!(
                    (got - EXPECTED[r][c]).abs() < 1e-6,
                    "row {r} col {c}: {got} vs {}",
                    EXPECTED[r][c]
                );
            }
        }
    }

    /// The byte and packed layouts are a storage-format choice only: the same
    /// logical codes must decode to the same values.
    #[test]
    fn byte_and_packed_layouts_decode_identically() {
        let (rows, cols) = (5_usize, 256_usize);
        let bits = 3_u8;
        // 36 groups of 64 values for the packed layout, 2 groups of 128 for
        // the byte layout -- same logical codes, different scale table shape.
        let n_packed_groups = rows * cols / GROUP;
        let n_byte_groups = rows * cols / GROUP_BYTE;
        // Deterministic pseudo-random codes, in range for 3 bits.
        let mut state = 0xfeed_beef_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 27) & 0x7
        };
        let logical: Vec<Vec<u32>> = (0..rows)
            .map(|_| (0..cols).map(|_| next()).collect())
            .collect();

        // packed: 3 bits per code, LSB-first, 8 codes per 3 bytes
        let packed_bytes = cols * usize::from(bits) / 8;
        let mut packed = vec![0_u8; rows * packed_bytes];
        for (r, codes) in logical.iter().enumerate() {
            for (i, &code) in codes.iter().enumerate() {
                let bit = i * usize::from(bits);
                let byte = r * packed_bytes + bit / 8;
                let shift = bit % 8;
                packed[byte] |= (code as u8) << shift;
                if shift + usize::from(bits) > 8 {
                    packed[byte + 1] |= (code as u8) >> (8 - shift);
                }
            }
        }
        // byte: one code per byte
        let mut byte_codes = vec![0_u8; rows * cols];
        for (r, codes) in logical.iter().enumerate() {
            for (i, &code) in codes.iter().enumerate() {
                byte_codes[r * cols + i] = code as u8;
            }
        }

        // Scale/bias tables. The packed layout needs one pair per 64 values,
        // the byte layout one pair per 128. To compare the two layouts
        // value-for-value, the packed table repeats each byte-layout group
        // twice, so both assign the SAME scale/bias to every value.
        let mut byte_scales = Vec::new();
        let mut byte_biases = Vec::new();
        for i in 0..n_byte_groups {
            let v = 0.01 + 0.002 * i as f32;
            let b = -0.2 + 0.02 * i as f32;
            byte_scales.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
            byte_biases.extend_from_slice(&half::f16::from_f32(b).to_le_bytes());
        }
        let mut packed_scales = Vec::new();
        let mut packed_biases = Vec::new();
        for i in 0..n_byte_groups {
            let v = 0.01 + 0.002 * i as f32;
            let b = -0.2 + 0.02 * i as f32;
            for _ in 0..2 {
                packed_scales.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
                packed_biases.extend_from_slice(&half::f16::from_f32(b).to_le_bytes());
            }
        }
        // The packed table has one fp16 pair per 64 values, the byte table one
        // per 128, so the packed table is twice as long.
        assert_eq!(packed_scales.len(), 2 * rows * cols / GROUP);
        assert_eq!(byte_scales.len(), 2 * rows * cols / GROUP_BYTE);
        assert_eq!(packed_scales.len(), 2 * byte_scales.len());
        assert_eq!(packed_biases.len(), 2 * byte_biases.len());

        let packed_ref = IntnRef::new(&packed, &packed_scales, &packed_biases, bits, rows, cols);
        let byte_ref = IntnRef::with_layout(
            &byte_codes,
            &byte_scales,
            &byte_biases,
            bits,
            rows,
            cols,
            IntnLayout::Byte,
        );
        let a = packed_ref.to_dense();
        let b = byte_ref.to_dense();
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert!((x - y).abs() < 1e-6, "value {i}: {x} vs {y}");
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

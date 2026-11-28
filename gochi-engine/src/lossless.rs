//! Lossless storage layer: Zstd with byte-plane shuffling for the
//! copied-verbatim tensors (norms, queries, conv kernels, gate biases,
//! NVFP4 scales) — mirrors the proven `nano-ai` `zstd_col_delta` pattern.
//!
//! BF16/F32 tensors have far higher entropy in their low mantissa bytes than
//! in their exponent bytes. Transposing into byte planes (`byte_shuffle4`)
//! before Zstd typically doubles the compression ratio on weights with no
//! loss of fidelity.
//!
//! Bit-packed LittleBit factors (`*_packed` I32) are already near-incompressible
//! (±1 bits, ~1 bit entropy per weight) — they are stored raw, only the
//! verbatim BF16/F32 planes and the I64 shape tensors are repacked.

use crate::error::Result;
use std::io::Read;
use std::io::Write;

/// Transpose 4-byte streams `(b0,b1,b2,b3)` → `[all b0, all b1, all b2, all b3]`.
#[must_use]
pub fn byte_shuffle4_encode(input: &[u8]) -> Vec<u8> {
    let n4 = input.len() / 4;
    let rem = input.len() % 4;
    let mut out = vec![0_u8; input.len()];
    let (p0, rest) = out.split_at_mut(n4);
    let (p1, rest) = rest.split_at_mut(n4);
    let (p2, p3) = rest.split_at_mut(n4);
    for j in 0..n4 {
        p0[j] = input[j * 4];
        p1[j] = input[j * 4 + 1];
        p2[j] = input[j * 4 + 2];
        p3[j] = input[j * 4 + 3];
    }
    let tail = &input[n4 * 4..];
    out[input.len() - rem..].copy_from_slice(tail);
    out
}

/// Inverse of [`byte_shuffle4_encode`].
#[must_use]
pub fn byte_shuffle4_decode(planes: &[u8]) -> Vec<u8> {
    let n4 = planes.len() / 4;
    let rem = planes.len() % 4;
    let (p0, rest) = planes.split_at(n4);
    let (p1, rest) = rest.split_at(n4);
    let (p2, p3) = rest.split_at(n4);
    let mut out = vec![0_u8; planes.len()];
    for j in 0..n4 {
        out[j * 4] = p0[j];
        out[j * 4 + 1] = p1[j];
        out[j * 4 + 2] = p2[j];
        out[j * 4 + 3] = p3[j];
    }
    out[planes.len() - rem..].copy_from_slice(&planes[planes.len() - rem..]);
    out
}

/// Zstd-compress with the given level.
///
/// # Errors
/// Propagates zstd write errors as [`crate::Error::Zstd`].
pub fn zstd_compress(data: &[u8], level: i32) -> Result<Vec<u8>> {
    let mut enc = zstd::stream::write::Encoder::new(Vec::new(), level)
        .map_err(crate::Error::Zstd)?;
    std::io::Write::write_all(&mut enc, data).map_err(crate::Error::Zstd)?;
    enc.finish().map_err(crate::Error::Zstd)
}

/// Zstd-decompress, guarding against decompression bombs with `limit`.
///
/// # Errors
/// Propagates zstd read errors as [`crate::Error::Zstd`]; oversized payloads
/// yield [`crate::Error::InvalidFormat`].
pub fn zstd_decompress(data: &[u8], limit: usize) -> Result<Vec<u8>> {
    let mut dec = zstd::stream::read::Decoder::new(data).map_err(crate::Error::Zstd)?;
    let mut out = Vec::with_capacity(limit.min(64 << 20));
    std::io::Read::take(&mut dec, limit as u64)
        .read_to_end(&mut out)
        .map_err(crate::Error::Zstd)?;
    if out.len() >= limit {
        return Err(crate::Error::InvalidFormat(format!(
            "decompressed payload exceeds limit {limit}"
        )));
    }
    Ok(out)
}

/// Compress a verbatim tensor: byte-shuffle4 then zstd.
#[must_use]
pub fn compress_verbatim(data: &[u8], level: i32) -> Vec<u8> {
    let shuffled = byte_shuffle4_encode(data);
    zstd_compress(&shuffled, level).unwrap_or_else(|_| data.to_vec())
}

/// Decompress a verbatim tensor produced by [`compress_verbatim`].
///
/// # Errors
/// Propagates zstd errors.
pub fn decompress_verbatim(data: &[u8], original_len: usize) -> Result<Vec<u8>> {
    let shuffled = zstd_decompress(data, original_len + 1)?;
    Ok(byte_shuffle4_decode(&shuffled))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shuffle4_roundtrip() {
        let src: Vec<u8> = (0..1000_u32).map(|i| (i * 31 % 251) as u8).collect();
        let enc = byte_shuffle4_encode(&src);
        let dec = byte_shuffle4_decode(&enc);
        assert_eq!(dec, src);
    }

    #[test]
    fn verbatim_compression_beats_raw_zstd_on_smooth_bf16() {
        // Simulate a BF16 weight plane: consistent exponent (same magnitude
        // band) with high-mantissa entropy — the case byte-shuffling wins on.
        // Sign bit and 5 mantissa bits vary; exponent stays fixed.
        let mut raw = Vec::new();
        let mut state = 0x1234_5678_u64;
        for _ in 0..8192 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // bf16: sign in bit 15, exp bits 14..7 fixed at 0x3C (≈0.5-1.0),
            // mantissa bits 6..0 random.
            let mantissa = (state >> 33) as u16 & 0x7F;
            let half_bits: u16 = 0x3C00 | mantissa;
            raw.extend_from_slice(&half_bits.to_le_bytes());
        }
        let plain = zstd_compress(&raw, 19).unwrap();
        let shuffled = compress_verbatim(&raw, 19);
        // On this data the exponent plane is constant → shuffling must win.
        assert!(
            shuffled.len() < plain.len(),
            "shuffled {} < plain {}",
            shuffled.len(),
            plain.len()
        );
        let back = decompress_verbatim(&shuffled, raw.len()).unwrap();
        assert_eq!(back, raw);
    }
}

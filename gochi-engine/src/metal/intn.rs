//! Safe, synchronous device-weight wrappers for intN and NVFP4 matvec.
//!
//! Weights are uploaded once by the `from_ref` constructors. Each matvec then
//! uploads `x`, allocates its small group-sum/output buffers, dispatches, waits,
//! and copies the result back. intN uses a separate `group_sum64` kernel: doing
//! this on the GPU avoids a CPU reduction and an extra synchronous readback,
//! while computing each input sum once instead of once per matrix row.

use std::ffi::c_void;
use std::ptr::NonNull;

use objc2::rc::autoreleasepool;
use objc2_metal::{
    MTLBarrierScope, MTLCommandBuffer, MTLCommandEncoder, MTLComputeCommandEncoder, MTLSize,
};

use crate::intn::{GROUP, IntnLayout, IntnRef};
use crate::nvfp4::{BLOCK, Nvfp4Ref};

use super::{
    MetalBuffer, MetalContext, MetalError, Result, THREADS, checked_u32, command_buffer, wait,
};

/// An affine intN matrix uploaded to shared Metal buffers.
pub struct IntnDeviceWeight {
    codes: MetalBuffer<'static>,
    scales: MetalBuffer<'static>,
    biases: MetalBuffer<'static>,
    bits: u32,
    rows: usize,
    cols: usize,
    row_bytes: u32,
    groups: u32,
}

impl IntnDeviceWeight {
    /// Validate and upload a borrowed CPU intN matrix.
    pub fn from_ref(ctx: &MetalContext, weight: &IntnRef<'_>) -> Result<Self> {
        if !matches!(weight.bits, 2..=4) {
            return Err(MetalError::InvalidInput(format!(
                "intN bits must be 2, 3, or 4, got {}",
                weight.bits
            )));
        }
        if weight.rows == 0 || weight.cols == 0 {
            return Err(MetalError::InvalidInput(
                "intN rows and columns must both be nonzero".into(),
            ));
        }
        // The Metal kernel implements the v4 packed/group-64 layout only. The
        // v5 byte layout is served by the CPU decoder, which the GPU dispatch
        // falls back to when the upload is rejected.
        if weight.layout != IntnLayout::Packed || weight.group() != GROUP {
            return Err(MetalError::InvalidInput(format!(
                "intN Metal kernel supports the packed/group-{GROUP} layout only, got {:?}/group {}",
                weight.layout,
                weight.group()
            )));
        }
        if weight.cols % GROUP != 0 {
            return Err(MetalError::InvalidInput(format!(
                "intN columns {} are not a multiple of {GROUP}",
                weight.cols
            )));
        }
        let row_bytes = weight
            .cols
            .checked_mul(usize::from(weight.bits))
            .and_then(|bits| bits.checked_div(8))
            .ok_or_else(|| MetalError::InvalidInput("intN row byte length overflow".into()))?;
        let groups = weight.cols / GROUP;
        let scale_values = weight
            .rows
            .checked_mul(groups)
            .ok_or_else(|| MetalError::InvalidInput("intN scale count overflow".into()))?;
        let scale_bytes = scale_values
            .checked_mul(2)
            .ok_or_else(|| MetalError::InvalidInput("intN scale byte length overflow".into()))?;
        let code_bytes = weight
            .rows
            .checked_mul(row_bytes)
            .ok_or_else(|| MetalError::InvalidInput("intN code byte length overflow".into()))?;
        expect_len("intN codes", weight.codes.len(), code_bytes)?;
        expect_len("intN scales", weight.scales.len(), scale_bytes)?;
        expect_len("intN biases", weight.biases.len(), scale_bytes)?;
        checked_u32(weight.rows, "intN rows")?;
        checked_u32(weight.cols, "intN cols")?;

        Ok(Self {
            codes: MetalBuffer::from_slice(ctx, weight.codes)?,
            scales: MetalBuffer::from_slice(ctx, weight.scales)?,
            biases: MetalBuffer::from_slice(ctx, weight.biases)?,
            bits: u32::from(weight.bits),
            rows: weight.rows,
            cols: weight.cols,
            row_bytes: checked_u32(row_bytes, "intN row_bytes")?,
            groups: checked_u32(groups, "intN groups")?,
        })
    }

    /// Number of output rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of input columns.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }
}

/// An NVFP4 matrix uploaded to shared Metal buffers.
pub struct Nvfp4DeviceWeight {
    codes: MetalBuffer<'static>,
    scales: MetalBuffer<'static>,
    rows: usize,
    cols: usize,
    cols_padded: u32,
    global: f32,
}

impl Nvfp4DeviceWeight {
    /// Validate and upload a borrowed CPU NVFP4 matrix.
    pub fn from_ref(ctx: &MetalContext, weight: &Nvfp4Ref<'_>) -> Result<Self> {
        if weight.rows == 0 || weight.cols == 0 {
            return Err(MetalError::InvalidInput(
                "NVFP4 rows and columns must both be nonzero".into(),
            ));
        }
        if weight.cols_padded < weight.cols || weight.cols_padded % 32 != 0 {
            return Err(MetalError::InvalidInput(format!(
                "NVFP4 padded columns {} must be a multiple of 32 and at least {}",
                weight.cols_padded, weight.cols
            )));
        }
        let row_code_bytes = weight.cols_padded / 2;
        let row_scale_bytes = weight.cols_padded / BLOCK;
        let code_bytes = weight
            .rows
            .checked_mul(row_code_bytes)
            .ok_or_else(|| MetalError::InvalidInput("NVFP4 code byte length overflow".into()))?;
        let scale_bytes = weight
            .rows
            .checked_mul(row_scale_bytes)
            .ok_or_else(|| MetalError::InvalidInput("NVFP4 scale byte length overflow".into()))?;
        expect_len("NVFP4 codes", weight.codes.len(), code_bytes)?;
        expect_len("NVFP4 scales", weight.scales.len(), scale_bytes)?;
        checked_u32(weight.rows, "NVFP4 rows")?;
        checked_u32(weight.cols, "NVFP4 cols")?;

        Ok(Self {
            codes: MetalBuffer::from_slice(ctx, weight.codes)?,
            scales: MetalBuffer::from_slice(ctx, weight.scales)?,
            rows: weight.rows,
            cols: weight.cols,
            cols_padded: checked_u32(weight.cols_padded, "NVFP4 cols_padded")?,
            global: weight.global,
        })
    }

    /// Number of output rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of unpadded input columns.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }
}

/// Multiply an uploaded intN matrix by `x` and return one value per row.
///
/// This implements `IntnRef::matvec`, including `bias * group_x_sum`. The call
/// is synchronous and propagates shader execution failures.
pub fn intn_matvec(ctx: &MetalContext, weight: &IntnDeviceWeight, x: &[f32]) -> Result<Vec<f32>> {
    if x.len() != weight.cols {
        return Err(MetalError::InvalidInput(format!(
            "intN x has length {}, expected {}",
            x.len(),
            weight.cols
        )));
    }
    autoreleasepool(|_| {
        let x_buffer = MetalBuffer::from_slice(ctx, x)?;
        let group_sums =
            MetalBuffer::uninitialized(ctx, weight.groups as usize * size_of::<f32>())?;
        let output = MetalBuffer::uninitialized(ctx, weight.rows * size_of::<f32>())?;
        let command_buffer = command_buffer(ctx)?;
        let encoder = command_buffer
            .computeCommandEncoder()
            .ok_or(MetalError::CommandEncoder)?;

        // SAFETY: all buffer sizes and scalar layouts were checked above and in
        // from_ref. The fixed 64-thread dispatch matches the shader's barriers;
        // grid sizes exactly cover groups/rows. Resources stay alive until the
        // completed command buffer has been waited on below.
        unsafe {
            encoder.setComputePipelineState(&ctx.shaders.group_sum64);
            set_buffer(&encoder, 0, &x_buffer);
            set_buffer(&encoder, 1, &group_sums);
            set_scalar(&encoder, 2, &weight.groups);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(
                size(weight.groups as usize),
                size(THREADS),
            );
            encoder.memoryBarrierWithScope(MTLBarrierScope::Buffers);

            encoder.setComputePipelineState(&ctx.shaders.intn_matvec);
            set_buffer(&encoder, 0, &weight.codes);
            set_buffer(&encoder, 1, &weight.scales);
            set_buffer(&encoder, 2, &weight.biases);
            set_buffer(&encoder, 3, &x_buffer);
            set_buffer(&encoder, 4, &group_sums);
            set_buffer(&encoder, 5, &output);
            set_scalar(&encoder, 6, &weight.bits);
            set_scalar(&encoder, 7, &weight.row_bytes);
            set_scalar(&encoder, 8, &weight.groups);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size(weight.rows), size(THREADS));
            encoder.endEncoding();
        }
        wait(&command_buffer)?;
        output.to_vec()
    })
}

/// Multiply an uploaded NVFP4 matrix by `x` and return one value per row.
///
/// Padded columns are ignored and the final dot product is multiplied by the
/// reference's `amax / denom`. The call is synchronous.
pub fn nvfp4_matvec(ctx: &MetalContext, weight: &Nvfp4DeviceWeight, x: &[f32]) -> Result<Vec<f32>> {
    if x.len() != weight.cols {
        return Err(MetalError::InvalidInput(format!(
            "NVFP4 x has length {}, expected {}",
            x.len(),
            weight.cols
        )));
    }
    autoreleasepool(|_| {
        let x_buffer = MetalBuffer::from_slice(ctx, x)?;
        let output = MetalBuffer::uninitialized(ctx, weight.rows * size_of::<f32>())?;
        let command_buffer = command_buffer(ctx)?;
        let encoder = command_buffer
            .computeCommandEncoder()
            .ok_or(MetalError::CommandEncoder)?;
        let cols = checked_u32(weight.cols, "NVFP4 cols")?;

        // SAFETY: from_ref checked padded row strides and buffer lengths; cols
        // bounds every x access. The 64-thread grid and resources match the
        // shader and remain live until wait returns.
        unsafe {
            encoder.setComputePipelineState(&ctx.shaders.nvfp4_matvec);
            set_buffer(&encoder, 0, &weight.codes);
            set_buffer(&encoder, 1, &weight.scales);
            set_buffer(&encoder, 2, &x_buffer);
            set_buffer(&encoder, 3, &output);
            set_scalar(&encoder, 4, &cols);
            set_scalar(&encoder, 5, &weight.cols_padded);
            set_scalar(&encoder, 6, &weight.global);
            encoder.dispatchThreadgroups_threadsPerThreadgroup(size(weight.rows), size(THREADS));
            encoder.endEncoding();
        }
        wait(&command_buffer)?;
        output.to_vec()
    })
}

fn expect_len(name: &str, actual: usize, expected: usize) -> Result<()> {
    if actual != expected {
        return Err(MetalError::InvalidInput(format!(
            "{name} has {actual} bytes, expected {expected}"
        )));
    }
    Ok(())
}

fn size(width: usize) -> MTLSize {
    MTLSize {
        width,
        height: 1,
        depth: 1,
    }
}

unsafe fn set_buffer(
    encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
    index: usize,
    buffer: &MetalBuffer<'_>,
) {
    // SAFETY: caller binds the buffer to the matching validated kernel argument.
    unsafe { encoder.setBuffer_offset_atIndex(Some(buffer.raw()), 0, index) };
}

unsafe fn set_scalar<T>(
    encoder: &objc2::runtime::ProtocolObject<dyn MTLComputeCommandEncoder>,
    index: usize,
    value: &T,
) {
    let pointer = NonNull::from(value).cast::<c_void>();
    // SAFETY: setBytes copies size_of::<T>() bytes from the live reference
    // synchronously; callers use scalar types matching the kernel signature.
    unsafe { encoder.setBytes_length_atIndex(pointer, size_of::<T>(), index) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(gpu: &[f32], cpu: &[f32]) {
        assert_eq!(gpu.len(), cpu.len());
        for (row, (&gpu, &cpu)) in gpu.iter().zip(cpu).enumerate() {
            let tolerance = 1e-4 * cpu.abs().max(1.0);
            assert!(
                (gpu - cpu).abs() <= tolerance,
                "row {row}: gpu={gpu}, cpu={cpu}, tolerance={tolerance}"
            );
        }
    }

    #[test]
    fn intn_gpu_matches_cpu_for_all_widths() -> Result<()> {
        let ctx = MetalContext::new()?;
        for bits in [2_u8, 3, 4] {
            let (rows, cols) = (5, 256);
            let row_bytes = cols * usize::from(bits) / 8;
            let mut codes = vec![0_u8; rows * row_bytes];
            let mut state = 0x1234_5678_u32;
            for code in &mut codes {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *code = (state >> 24) as u8;
            }
            let count = rows * cols / GROUP;
            let mut scales = Vec::with_capacity(count * 2);
            let mut biases = Vec::with_capacity(count * 2);
            for index in 0..count {
                scales.extend_from_slice(
                    &half::f16::from_f32(0.01 + index as f32 * 0.001).to_le_bytes(),
                );
                biases.extend_from_slice(
                    &half::f16::from_f32(-0.2 + index as f32 * 0.005).to_le_bytes(),
                );
            }
            let reference = IntnRef::new(&codes, &scales, &biases, bits, rows, cols);
            let device = IntnDeviceWeight::from_ref(&ctx, &reference)?;
            let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.05).sin()).collect();
            assert_close(&intn_matvec(&ctx, &device, &x)?, &reference.matvec(&x));
        }
        Ok(())
    }

    #[test]
    fn nvfp4_gpu_matches_cpu_with_partial_last_block() -> Result<()> {
        let ctx = MetalContext::new()?;
        let (rows, cols, cols_padded) = (3, 40, 64);
        let mut codes = vec![0_u8; rows * cols_padded / 2];
        let mut scales = vec![0_u8; rows * cols_padded / BLOCK];
        for (index, code) in codes.iter_mut().enumerate() {
            *code = ((index % 13) as u8) | (((index * 5) % 16) as u8) << 4;
        }
        for (index, scale) in scales.iter_mut().enumerate() {
            *scale = [0x38, 0x30, 0xb8, 0x01][index % 4];
        }
        let reference = Nvfp4Ref::new(&codes, &scales, 1344.0, 2688.0, rows, cols);
        assert_eq!(reference.cols_padded, cols_padded);
        let device = Nvfp4DeviceWeight::from_ref(&ctx, &reference)?;
        let x: Vec<f32> = (0..cols).map(|i| i as f32 * 0.25 - 1.0).collect();
        assert_close(&nvfp4_matvec(&ctx, &device, &x)?, &reference.matvec(&x));
        Ok(())
    }
}

//! Minimal Apple Metal backend for the hybrid intN and NVFP4 weight formats.
//!
//! [`MetalContext`] compiles the embedded shader source and creates all three
//! compute pipelines once. Device weights own shared-storage buffers, while
//! [`MetalBuffer::from_bytes_no_copy`] additionally supports borrowing suitably
//! page-aligned memory. Calls are synchronous: they commit one command buffer,
//! wait for completion, and only then read the output.
//!
//! The GPU reductions change floating-point association relative to the CPU
//! reference. Exact bit equality is therefore not promised. For ordinary
//! finite model inputs, parity checks use `abs(gpu - cpu) <= 1e-4 *
//! max(1, abs(cpu))`; this allowance covers reduction order, not decoding
//! differences. NaNs and infinities are not normalized or otherwise handled
//! specially.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::NonNull;

use bytemuck::Pod;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSPageSize, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandQueue, MTLCompileOptions,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary,
    MTLResourceOptions,
};

pub mod intn;

// MTLCreateSystemDefaultDevice has a CoreGraphics dependency on Apple targets.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

pub(crate) const THREADS: usize = 64;

/// Errors produced by Metal setup, allocation, validation, or execution.
#[derive(Debug, thiserror::Error)]
pub enum MetalError {
    /// No system default Metal device was available.
    #[error("no system default Metal device is available")]
    NoDevice,
    /// The device could not create a command queue.
    #[error("could not create a Metal command queue")]
    CommandQueue,
    /// Embedded Metal source failed to compile.
    #[error("Metal shader compilation failed: {0}")]
    ShaderCompilation(String),
    /// A required kernel was absent from the compiled library.
    #[error("Metal shader function `{0}` was not found")]
    MissingFunction(String),
    /// A compute pipeline could not be created.
    #[error("could not create Metal pipeline `{name}`: {message}")]
    Pipeline {
        /// Name of the requested kernel.
        name: String,
        /// Diagnostic returned by Metal.
        message: String,
    },
    /// A shared-storage buffer allocation failed.
    #[error("could not allocate a {0}-byte Metal buffer")]
    Allocation(usize),
    /// The command queue could not provide a command buffer.
    #[error("could not create a Metal command buffer")]
    CommandBuffer,
    /// The command buffer could not provide a compute encoder.
    #[error("could not create a Metal compute command encoder")]
    CommandEncoder,
    /// GPU execution reported an error or an unexpected completion status.
    #[error("Metal command buffer failed: {0}")]
    Execution(String),
    /// Host data did not satisfy the selected kernel's shape or size contract.
    #[error("invalid Metal input: {0}")]
    InvalidInput(String),
}

/// Result type used by the Metal backend.
pub type Result<T, E = MetalError> = std::result::Result<T, E>;

/// Compiled shader library and the compute pipelines used by this backend.
///
/// The source is embedded with `include_str!` and compiled once by
/// [`MetalContext::new`], not on individual matvec calls.
pub struct ShaderLibrary {
    // Retain the source library for the lifetime of its functions/pipelines.
    _library: Retained<ProtocolObject<dyn MTLLibrary>>,
    pub(crate) group_sum64: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(crate) intn_matvec: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    pub(crate) nvfp4_matvec: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
}

impl ShaderLibrary {
    fn new(device: &ProtocolObject<dyn MTLDevice>) -> Result<Self> {
        const SOURCE: &str = include_str!("../../shaders/intn.metal");
        let source = NSString::from_str(SOURCE);
        let library = device
            .newLibraryWithSource_options_error(&source, None::<&MTLCompileOptions>)
            .map_err(|error| {
                MetalError::ShaderCompilation(error.localizedDescription().to_string())
            })?;
        let group_sum64 = Self::pipeline(device, library.as_ref(), "group_sum64")?;
        let intn_matvec = Self::pipeline(device, library.as_ref(), "intn_matvec")?;
        let nvfp4_matvec = Self::pipeline(device, library.as_ref(), "nvfp4_matvec")?;
        Ok(Self {
            _library: library,
            group_sum64,
            intn_matvec,
            nvfp4_matvec,
        })
    }

    fn pipeline(
        device: &ProtocolObject<dyn MTLDevice>,
        library: &ProtocolObject<dyn MTLLibrary>,
        name: &str,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        let function_name = NSString::from_str(name);
        let function = library
            .newFunctionWithName(&function_name)
            .ok_or_else(|| MetalError::MissingFunction(name.to_string()))?;
        device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|error| MetalError::Pipeline {
                name: name.to_string(),
                message: error.localizedDescription().to_string(),
            })
    }
}

/// A Metal device, its command queue, and precompiled shader pipelines.
pub struct MetalContext {
    pub(crate) device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub(crate) queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pub(crate) shaders: ShaderLibrary,
}

impl MetalContext {
    /// Create a context on the system default device and compile all kernels.
    pub fn new() -> Result<Self> {
        autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
            let queue = device.newCommandQueue().ok_or(MetalError::CommandQueue)?;
            let shaders = ShaderLibrary::new(&device)?;
            Ok(Self {
                device,
                queue,
                shaders,
            })
        })
    }

    /// Return the underlying device for advanced Metal interoperation.
    #[must_use]
    pub fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }
}

/// A shared-storage `MTLBuffer`, optionally borrowing its original CPU bytes.
///
/// The lifetime prevents a no-copy allocation from outliving the wrapped slice.
/// Buffers returned by [`MetalBuffer::from_slice`] own Metal-managed copies and
/// therefore have a `'static` lifetime.
pub struct MetalBuffer<'a> {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
    _borrow: PhantomData<&'a [u8]>,
}

impl MetalBuffer<'static> {
    /// Copy a typed slice into a new shared-storage Metal buffer.
    pub fn from_slice<T: Pod>(ctx: &MetalContext, data: &[T]) -> Result<Self> {
        if std::mem::size_of::<T>() == 0 {
            return Err(MetalError::InvalidInput(
                "zero-sized buffer element types are unsupported".into(),
            ));
        }
        copy_bytes(ctx, bytemuck::cast_slice(data))
    }

    pub(crate) fn uninitialized(ctx: &MetalContext, len: usize) -> Result<Self> {
        let allocation_len = len.max(1);
        let raw = ctx
            .device
            .newBufferWithLength_options(allocation_len, MTLResourceOptions::StorageModeShared)
            .ok_or(MetalError::Allocation(allocation_len))?;
        Ok(Self {
            raw,
            len,
            _borrow: PhantomData,
        })
    }
}

impl<'a> MetalBuffer<'a> {
    /// Wrap bytes without copying when Metal's page requirements are met.
    ///
    /// Both the starting address and byte length must be aligned to
    /// [`NSPageSize`]. Otherwise (or if Metal rejects the wrapping allocation),
    /// this falls back to `newBufferWithBytes:length:options:` and copies. An
    /// empty slice is also copied into a minimal allocation. The returned
    /// buffer borrows `bytes` even when the fallback path is taken.
    pub fn from_bytes_no_copy(ctx: &MetalContext, bytes: &'a [u8]) -> Result<Self> {
        let page_size = NSPageSize();
        let address = bytes.as_ptr() as usize;
        if !bytes.is_empty() && address % page_size == 0 && bytes.len() % page_size == 0 {
            let pointer = NonNull::new(bytes.as_ptr().cast_mut().cast::<c_void>())
                .expect("a nonempty slice has a non-null pointer");
            // SAFETY: the pointer and page-multiple length describe `bytes`;
            // the returned value's `'a` borrow keeps that allocation alive and
            // immutable. A None deallocator leaves ownership with the caller.
            let raw = unsafe {
                ctx.device
                    .newBufferWithBytesNoCopy_length_options_deallocator(
                        pointer,
                        bytes.len(),
                        MTLResourceOptions::StorageModeShared,
                        None,
                    )
            };
            if let Some(raw) = raw {
                return Ok(Self {
                    raw,
                    len: bytes.len(),
                    _borrow: PhantomData,
                });
            }
        }
        copy_bytes(ctx, bytes)
    }

    /// Number of logical bytes in the buffer.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the logical buffer length is zero.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Copy the buffer contents into a typed vector.
    ///
    /// This is intended for shared-storage buffers after GPU completion. The
    /// logical byte length must be an exact multiple of `size_of::<T>()`.
    pub fn to_vec<T: Pod>(&self) -> Result<Vec<T>> {
        let element_size = std::mem::size_of::<T>();
        if element_size == 0 || self.len % element_size != 0 {
            return Err(MetalError::InvalidInput(format!(
                "{} buffer bytes are not a nonzero whole number of requested elements",
                self.len
            )));
        }
        // SAFETY: contents is valid for at least the allocation length, which
        // is max(self.len, 1); this slice is bounded by the logical length.
        let bytes = unsafe {
            std::slice::from_raw_parts(self.raw.contents().as_ptr().cast::<u8>(), self.len)
        };
        // pod_read_unaligned does not require the source pointer to be aligned.
        Ok(bytes
            .chunks_exact(element_size)
            .map(bytemuck::pod_read_unaligned)
            .collect())
    }

    pub(crate) fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }
}

fn copy_bytes<'a>(ctx: &MetalContext, bytes: &[u8]) -> Result<MetalBuffer<'a>> {
    if bytes.is_empty() {
        return MetalBuffer::uninitialized(ctx, 0);
    }
    let pointer = NonNull::new(bytes.as_ptr().cast_mut().cast::<c_void>())
        .expect("a nonempty slice has a non-null pointer");
    // SAFETY: pointer is valid for bytes.len() bytes and Metal copies them
    // synchronously before this call returns.
    let raw = unsafe {
        ctx.device.newBufferWithBytes_length_options(
            pointer,
            bytes.len(),
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(MetalError::Allocation(bytes.len()))?;
    Ok(MetalBuffer {
        raw,
        len: bytes.len(),
        _borrow: PhantomData,
    })
}

pub(crate) fn command_buffer(
    ctx: &MetalContext,
) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
    ctx.queue.commandBuffer().ok_or(MetalError::CommandBuffer)
}

pub(crate) fn wait(command_buffer: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<()> {
    command_buffer.commit();
    command_buffer.waitUntilCompleted();
    let status = command_buffer.status();
    if status == MTLCommandBufferStatus::Completed {
        return Ok(());
    }
    let message = command_buffer
        .error()
        .map(|error| error.localizedDescription().to_string())
        .unwrap_or_else(|| format!("unexpected status {status:?}"));
    Err(MetalError::Execution(message))
}

pub(crate) fn checked_u32(value: usize, name: &str) -> Result<u32> {
    u32::try_from(value).map_err(|_| {
        MetalError::InvalidInput(format!("{name}={value} exceeds the Metal u32 limit"))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn buffer_copy_and_page_aligned_no_copy() -> Result<()> {
        let ctx = MetalContext::new()?;
        let copied = MetalBuffer::from_bytes_no_copy(&ctx, &[1, 2, 3, 4])?;
        assert_eq!(copied.to_vec::<u8>()?, vec![1, 2, 3, 4]);

        let page_size = NSPageSize();
        let layout = std::alloc::Layout::from_size_align(page_size, page_size).unwrap();
        // SAFETY: layout is nonzero and valid; the allocation is initialized,
        // borrowed by `buffer`, and deallocated only after that borrow ends.
        unsafe {
            let ptr = std::alloc::alloc(layout);
            assert!(!ptr.is_null());
            let bytes = std::slice::from_raw_parts_mut(ptr, page_size);
            for (index, byte) in bytes.iter_mut().enumerate() {
                *byte = index as u8;
            }
            {
                let buffer = MetalBuffer::from_bytes_no_copy(&ctx, bytes)?;
                assert_eq!(buffer.raw.contents().as_ptr().cast::<u8>(), ptr);
                assert_eq!(buffer.to_vec::<u8>()?, bytes);
            }
            std::alloc::dealloc(ptr, layout);
        }
        Ok(())
    }
}

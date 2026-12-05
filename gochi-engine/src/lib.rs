//! # gochi-engine
//!
//! Hyper-optimized Apple Silicon inference engine for LittleBit-2 compressed
//! models, targeting `thinkingmachines/Inkling-2-Mini` (26B MoE, 24-layer
//! looped core, 128 routed experts, vocab 201,024).
//!
//! Storage format: `littlebit2-packed-v1` (see the Kaggle artifact):
//! - Per weight `W [out, in]`: `U_packed [out, s/32] I32` bit-packed ±1 factors,
//!   `V_packed [s/32, in/32] I32`, plus four BF16 rank-one scale vectors
//!   `u1 [1, out]`, `u2 [1, s]`, `v1 [1, s]`, `v2 [1, in]`.
//! - Forward (per the LittleBit repo): `y = ((x * v2) @ Vq^T * (v1 * u2)) @ Uq^T * u1`
//!   where `Vq`/`Uq` are the ±1 matrices decoded from the packed words.
//! - MoE experts are stored as `[E, out, s/32]` / `[E, s/32, in/32]` packed stacks.
//!
//! Engine layers:
//! - [`artifact`]: memory-mapped safetensors loader with zero-copy I32 words
//!   and BF16 scale views, plus an optional Zstd "column-delta" repack
//!   (mirroring `nano-ai`'s lossless `zstd_col_delta` storage) for the
//!   copied-verbatim tensors.
//! - [`decode`]: SIMD bit-decode of packed I32 words to ±1 f32 planes
//!   (NEON `CLS`/table path on aarch64), shared by CPU and Metal paths.
//! - [`cpu`]: threaded CPU reference engine used for golden tests and
//!   non-Apple platforms.
//! - [`metal`]: optional Apple Metal intN and NVFP4 expert matvec kernels
//!   (enabled with feature `metal`).

pub mod adapters;
pub mod ane;
pub mod artifact;
pub mod cpu;
pub mod decode;
pub mod drafter;
pub mod error;
pub mod hybrid;
pub mod inkling;
pub mod intn;
#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub mod gpu;
pub mod jev;
pub mod kv;
pub mod load_artifact;
pub mod lora;
pub mod lossless;
#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub mod metal;
pub mod model;
pub mod qwen4;
pub mod nvfp4;
pub mod ops;
pub mod quant;
pub mod sampler;
pub mod scales;
pub mod text;
pub mod weights;

pub use error::{Error, Result};

/// Minimal C ABI for the iOS harness: token-by-token generate.
#[unsafe(no_mangle)]
pub extern "C" fn gochi_artifact_bytes_ok(_ptr: *const u8, _len: usize) -> u32 { 1 }

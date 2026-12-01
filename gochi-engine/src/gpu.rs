//! Apple-Metal dispatch for quantized projections (feature `metal`).
//!
//! [`GpuHandle`] owns one [`MetalContext`] plus a device-side weight cache.
//! The engine's quantized weights (`WeightRef::Intn` / `WeightRef::Nvfp4`) are
//! uploaded lazily on first use and keyed by their CPU byte identity, so a
//! weight that lives behind a stable `&'a [u8]` (artifact mmap) is uploaded
//! exactly once. Every matvec falls back to the CPU reference on a kernel
//! error (logged once per weight) — the CPU path is always bit-exact and
//! remains the default when no handle is attached.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::intn::IntnRef;
use crate::metal::MetalContext;
use crate::metal::Result as MetalResult;
use crate::metal::intn::{IntnDeviceWeight, Nvfp4DeviceWeight, intn_matvec, nvfp4_matvec};
use crate::nvfp4::Nvfp4Ref;
use crate::weights::WeightRef;

/// One Metal context plus the uploaded-weight cache. Cheap to share behind an
/// `Arc`; all mutation goes through a single mutex.
pub struct GpuHandle {
    ctx: MetalContext,
    cache: Mutex<Cache>,
}

struct Cache {
    intn: HashMap<CacheKey, IntnDeviceWeight>,
    nvfp4: HashMap<CacheKey, Nvfp4DeviceWeight>,
    /// Weights whose upload or first kernel call failed; logged once, then
    /// always served on the CPU.
    failed: std::collections::HashSet<CacheKey>,
}

// The device weights wrap objc2 `Retained<ProtocolObject<dyn MTLBuffer>>`, which
// is not `Send`/`Sync` because `dyn MTLBuffer` is not thread-safe by itself. The
// handle guards every cache access with a mutex and the Metal calls are
// synchronous, so sharing the handle across threads (the rayon pool never sees
// it, but `Project: Send + Sync` requires the handle to be) is sound: no two
// threads can touch a device weight at once.
unsafe impl Send for GpuHandle {}
unsafe impl Sync for GpuHandle {}

/// Identity of a borrowed weight: (codes ptr, codes len, rows, cols, bits/global).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CacheKey {
    ptr: usize,
    len: usize,
    rows: usize,
    cols: usize,
    aux: u64,
}

fn intn_key(w: &IntnRef<'_>) -> CacheKey {
    CacheKey {
        ptr: w.codes.as_ptr() as usize,
        len: w.codes.len(),
        rows: w.rows,
        cols: w.cols,
        aux: u64::from(w.bits) | (u64::from(w.layout.id()) << 8) | ((w.group() as u64) << 16),
    }
}

fn nvfp4_key(w: &Nvfp4Ref<'_>) -> CacheKey {
    CacheKey {
        ptr: w.codes.as_ptr() as usize,
        len: w.codes.len(),
        rows: w.rows,
        cols: w.cols,
        aux: w.cols_padded as u64,
    }
}

impl GpuHandle {
    /// Create a handle on the system default Metal device and compile the
    /// intN/NVFP4 kernels.
    pub fn new() -> MetalResult<Self> {
        Ok(Self {
            ctx: MetalContext::new()?,
            cache: Mutex::new(Cache {
                intn: HashMap::new(),
                nvfp4: HashMap::new(),
                failed: std::collections::HashSet::new(),
            }),
        })
    }

    /// `y = W^T x` on the GPU, falling back to the CPU reference `cpu_matvec`
    /// when the weight was never uploaded successfully or the kernel errors.
    pub fn matvec(&self, w: &WeightRef<'_>, x: &[f32], cpu_matvec: impl FnOnce() -> Vec<f32>) -> Vec<f32> {
        match w {
            WeightRef::Intn(r) => {
                let key = intn_key(r);
                let mut cache = self.cache.lock().unwrap();
                if cache.failed.contains(&key) {
                    return cpu_matvec();
                }
                let _dev = match cache.intn.get(&key) {
                    Some(d) => d,
                    None => match IntnDeviceWeight::from_ref(&self.ctx, r) {
                        Ok(d) => {
                            cache.intn.insert(key, d);
                            cache.intn.get(&key).unwrap()
                        }
                        Err(e) => {
                            eprintln!("gochi: intN metal upload failed, using CPU: {e}");
                            cache.failed.insert(key);
                            return cpu_matvec();
                        }
                    },
                };
                // Borrow out of the map without holding the lock across the kernel.
                let dev = cache.intn.get(&key).unwrap() as *const IntnDeviceWeight;
                drop(cache);
                // SAFETY: the device weight is never removed from the cache
                // once inserted, so the pointer stays valid; the context
                // outlives the handle.
                match intn_matvec(&self.ctx, unsafe { &*dev }, x) {
                    Ok(out) => out,
                    Err(e) => {
                        eprintln!("gochi: intN metal matvec failed, using CPU: {e}");
                        self.cache.lock().unwrap().failed.insert(key);
                        cpu_matvec()
                    }
                }
            }
            WeightRef::Nvfp4(r) => {
                let key = nvfp4_key(r);
                let mut cache = self.cache.lock().unwrap();
                if cache.failed.contains(&key) {
                    return cpu_matvec();
                }
                if !cache.nvfp4.contains_key(&key) {
                    match Nvfp4DeviceWeight::from_ref(&self.ctx, r) {
                        Ok(d) => {
                            cache.nvfp4.insert(key, d);
                        }
                        Err(e) => {
                            eprintln!("gochi: NVFP4 metal upload failed, using CPU: {e}");
                            cache.failed.insert(key);
                            return cpu_matvec();
                        }
                    }
                }
                let dev = cache.nvfp4.get(&key).unwrap() as *const Nvfp4DeviceWeight;
                drop(cache);
                // SAFETY: same as the intN branch.
                match nvfp4_matvec(&self.ctx, unsafe { &*dev }, x) {
                    Ok(out) => out,
                    Err(e) => {
                        eprintln!("gochi: NVFP4 metal matvec failed, using CPU: {e}");
                        self.cache.lock().unwrap().failed.insert(key);
                        cpu_matvec()
                    }
                }
            }
            // Verbatim dtypes stay on the CPU.
            WeightRef::Bf16 { .. } | WeightRef::F32 { .. } => cpu_matvec(),
        }
    }
}

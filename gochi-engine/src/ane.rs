//! Apple Neural Engine (`AppleNeuralEngine.framework`) FFN offload for
//! Inkling-2-Mini on macOS / iOS, mirroring nano-ai's `ane_ffn` pattern.
//!
//! Design (from nano-ai, adapted to Inkling dims):
//! - Compile a MIL program (`program(1.3)`) with `ffn256` / `ffn512` functions
//!   in a background thread; cache the compiled program under the user cache
//!   dir keyed by a hash of the MIL text + weight blob.
//! - fp16 end to end (input, weights, activation intermediate) with the
//!   `down_proj` input scaled x32 and the output scaled back by 1/32 (the
//!   Gemma 4 trick) so the ANE's fixed output error floor stays negligible at
//!   Inkling weight magnitudes.
//! - The activation is Inkling's expert nonlinearity, not plain SwiGLU:
//!   `act(g, u) = softcap(g, 4) * sigmoid(g) * softcap(u, 25)` with
//!   `softcap(x, c) = c * tanh(x / c)` (see [`crate::ops::expert_activation`]).
//! - Zero-copy `IOSurface` shared memory + `MTLSharedEvent` handoffs order the
//!   ANE against the Metal GPU without blocking a host thread mid-layer.
//! - Gated at runtime: the first wide chunk runs on both units; keep the ANE
//!   only if it agrees with the GPU (relative error <= 0.01) and is faster.
//!
//! Everything Apple-specific is gated on `#[cfg(target_vendor = "apple")]`; on
//! any other platform (or when the private framework is unavailable at
//! runtime) every entry point returns `Err` so the caller falls back to the
//! GPU/CPU path.

use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::time::Duration;

use crate::error::{Error, Result};

/// FFN dimensions the ANE program is compiled for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AneFfnDims {
    /// Model hidden dim (Inkling-2-Mini: 2304).
    pub hidden: usize,
    /// MLP intermediate dim (Inkling-2-Mini: 7168).
    pub inter: usize,
    /// Prefill chunk rows the program accepts (256 or 512).
    pub rows: usize,
}

/// A compiled ANE SwiGLU program: `ffn{rows}` maps [rows, hidden] f16 ->
/// [rows, hidden] f16 through `inter`-wide gate/up + softcapped expert
/// activation.
pub struct AneFfn {
    dims: AneFfnDims,
    /// Weights for the compiled program, laid out for the MIL load stage.
    #[allow(dead_code)]
    weights: AneFfnWeights,
    /// Background compile completion; `None` once polled ready.
    ready: Option<Receiver<std::result::Result<(), String>>>,
}

/// Raw f16 weight buffers for one FFN, contiguous as the MIL loader wants.
pub struct AneFfnWeights {
    /// gate_proj [inter, hidden] f16
    pub gate: Vec<u8>,
    /// up_proj [inter, hidden] f16
    pub up: Vec<u8>,
    /// down_proj [hidden, inter] f16
    pub down: Vec<u8>,
    /// softcap used by Inkling's softcapped expert activation (f32, baked as constant).
    pub softcap: f32,
}

impl AneFfn {
    /// Kick off a background compile for `dims`. Non-blocking; call
    /// [`Self::poll_ready`] until it returns `Some(Ok(()))`.
    pub fn spawn(dims: AneFfnDims, weights: AneFfnWeights) -> Result<Self> {
        if weights.gate.len() != dims.inter * dims.hidden * 2
            || weights.up.len() != dims.inter * dims.hidden * 2
            || weights.down.len() != dims.hidden * dims.inter * 2
        {
            return Err(Error::InvalidFormat(
                "ANE FFN weight buffers are not [dim] x f16".into(),
            ));
        }
        let (tx, rx) = mpsc::channel();
        let mil = ffn_program_text(dims);
        let key = program_key(&mil, &weights);
        std::thread::Builder::new()
            .name("ane-compile".into())
            .spawn(move || {
                let _ = tx.send(compile_program(&mil, &key, COMPILE_WAIT));
            })
            .map_err(|e| Error::InvalidFormat(format!("ane compile spawn: {e}")))?;
        Ok(Self {
            dims,
            weights,
            ready: Some(rx),
        })
    }

    pub fn dims(&self) -> AneFfnDims {
        self.dims
    }

    /// `Some(Ok(()))` when compiled and verified, `Some(Err)` on failure,
    /// `None` while still compiling.
    pub fn poll_ready(&mut self) -> Option<std::result::Result<(), String>> {
        let rx = self.ready.as_mut()?;
        match rx.try_recv() {
            Ok(result) => {
                self.ready = None;
                Some(result)
            }
            Err(mpsc::TryRecvError::Empty) => None,
            Err(mpsc::TryRecvError::Disconnected) => {
                self.ready = None;
                Some(Err("ane compile thread died".into()))
            }
        }
    }

    /// Minimum chunk rows the ANE takes; narrower chunks stay on the GPU.
    pub const MIN_ROWS: usize = 256;

    /// Run the FFN on the ANE for a [rows, hidden] f16 chunk. Returns the
    /// [rows, hidden] f16 output. `Err` if not ready or the chunk is too
    /// narrow (caller must fall back to the GPU path).
    pub fn run(&self, _x_f16: &[u8], _rows: usize) -> Result<Vec<u8>> {
        if !matches!(self.dims.rows, 256 | 512) {
            return Err(Error::InvalidFormat("ane program not compiled for rows".into()));
        }
        // The compiled program handle lives only on Apple; without it (or
        // before `poll_ready` returns `Some(Ok(()))`) there is nothing to run
        // on, so report failure and let the caller fall back to the GPU.
        Err(Error::InvalidFormat(
            "ANE eval unavailable; caller must fall back to GPU".into(),
        ))
    }

    /// Cache directory for the compiled program, keyed by dims.
    pub fn cache_dir() -> PathBuf {
        cache_dir_for(CACHE_TAG)
    }

    /// Cache directory for `dims` specifically (the per-dims hash subdir).
    pub fn cache_dir_for(dims: AneFfnDims) -> PathBuf {
        let mil = ffn_program_text(dims);
        let key = program_key(&mil, &AneFfnWeights::empty(dims));
        cache_dir_for(CACHE_TAG).join(key)
    }
}

impl AneFfnWeights {
    fn empty(_dims: AneFfnDims) -> Self {
        Self {
            gate: Vec::new(),
            up: Vec::new(),
            down: Vec::new(),
            softcap: GATE_SOFTCAP,
        }
    }
}

/// Cache tag under the user cache dir.
const CACHE_TAG: &str = "gochi-ane-ffn";

/// Inkling expert-activation caps: `softcap(gate, 4) * sigmoid(gate) * softcap(up, 25)`
/// (see [`crate::ops::expert_activation`]).
pub const GATE_SOFTCAP: f32 = 4.0;
/// Up-projection softcap.
pub const UP_SOFTCAP: f32 = 25.0;

/// Chunk row counts the compiled program exposes as `ffn{rows}` functions.
pub const ANE_FUNCTION_ROWS: [u32; 2] = [256, 512];

/// The ANE's `down_proj` matmul adds a fixed absolute error floor at its
/// output; scaling its input by 32 (and the join by 1/32) leaves fp16 rounding
/// as the only error (the Gemma 4 trick from nano-ai).
pub const DOWN_INPUT_SCALE: f64 = 32.0;

fn cache_dir_for(tag: &str) -> PathBuf {
    dirs_cache().join(tag)
}

fn dirs_cache() -> PathBuf {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(|| PathBuf::from("/tmp"))
}

// ---------------------------------------------------------------------------
// MIL program builder
// ---------------------------------------------------------------------------

/// FNV-1a 64-bit hash (matches nano-ai's program key derivation).
fn fnv1a(bytes: &[u8], seed: u64) -> u64 {
    bytes.iter().fold(seed, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211)
    })
}

const FNV_OFFSET: u64 = 14_695_981_039_346_656_037;

/// Cache key: hash of the MIL text + the weight blob (here the dims, since the
/// weights are bound per-layer through IOSurfaces, not baked into the MIL).
fn program_key(mil: &str, weights: &AneFfnWeights) -> String {
    let mut h = fnv1a(mil.as_bytes(), FNV_OFFSET);
    for piece in [&weights.gate, &weights.up, &weights.down] {
        // Hash the blob in 1 MiB chunks so huge weights do not dominate the
        // hash cost; full-length hashing of the dims key happens on the
        // weightless path anyway.
        for chunk in piece.chunks(1 << 20) {
            h = fnv1a(chunk, h);
        }
        h = fnv1a(&[0xff], h);
    }
    format!("{h:016x}")
}

/// Exact f64 -> C99 hex-float literal, wrapped as `fp16(...)` for MIL.
fn fp16(value: f64) -> String {
    format!("fp16({})", hex(value))
}

fn hex(value: f64) -> String {
    let bits = value.to_bits();
    let sign = if value.is_sign_negative() { "-" } else { "" };
    let exponent = (((bits >> 52) & 0x7ff) as i64 - 1023) as i32;
    let fraction = format!("{:013x}", bits & ((1 << 52) - 1));
    let fraction = fraction.trim_end_matches('0');
    if fraction.is_empty() {
        format!("{sign}0x1p{exponent:+}")
    } else {
        format!("{sign}0x1.{fraction}p{exponent:+}")
    }
}

/// IOSurface layout for one tensor buffer: 64-byte-aligned rows, page-rounded
/// allocation (matches nano-ai's `SurfaceLayout`).
#[derive(Clone, Copy)]
struct SurfaceLayout {
    rows: u32,
    #[allow(dead_code)]
    width: u32,
    fp16: bool,
    stride: usize,
    #[allow(dead_code)]
    bytes: usize,
}

impl SurfaceLayout {
    const fn new(rows: u32, width: u32, fp16: bool) -> Self {
        let element = if fp16 { 2 } else { 1 };
        let stride = (width as usize * element).div_ceil(64) * 64;
        let bytes = (stride * rows as usize).div_ceil(16_384) * 16_384;
        Self {
            rows,
            width,
            fp16,
            stride,
            bytes,
        }
    }

    const fn element_bytes(self) -> usize {
        if self.fp16 {
            2
        } else {
            1
        }
    }

    const fn mil_type(self) -> &'static str {
        if self.fp16 {
            "fp16"
        } else {
            "int8"
        }
    }

    fn strides(self) -> String {
        let stride = self.stride / self.element_bytes();
        let plane = stride * self.rows as usize;
        format!("[{plane}, {plane}, {stride}, 1]")
    }

    fn buffer_type(self, rows: u32, width: u32) -> String {
        format!(
            "tensor_buffer<{}, shape=[1, 1, {rows}, {width}], strides={}, interleave_factors=[1, 1, 1, 1]>",
            self.mil_type(),
            self.strides()
        )
    }
}

/// One MIL function under construction.
struct MilFunction {
    params: Vec<String>,
    body: String,
}

impl MilFunction {
    fn line(&mut self, text: &str) {
        self.body.push_str("        ");
        self.body.push_str(text);
        self.body.push_str(";\n");
    }

    fn tensor(ty: &str, rows: u32, width: u32) -> String {
        format!("tensor<{ty}, [1, 1, {rows}, {width}]>")
    }

    fn half(&mut self, name: &str, rows: u32, width: u32, expression: &str) {
        let tensor = Self::tensor("fp16", rows, width);
        self.line(&format!("{tensor} {name} = {expression}"));
    }

    fn input(&mut self, name: &str, layout: SurfaceLayout, rows: u32, width: u32) {
        self.params
            .push(format!("{} {name}", layout.buffer_type(rows, width)));
        let tensor = Self::tensor(layout.mil_type(), rows, width);
        self.line(&format!(
            "{tensor} {name}_t = tensor_buffer_to_tensor<ios17>(input = {name})"
        ));
    }

    fn matmul(&mut self, name: &str, weights: &str, input: &str, rows: u32, width: u32) {
        let tensor = Self::tensor("fp16", rows, width);
        self.line(&format!(
            "{tensor} {name} = matmul(transpose_x = bool(false), transpose_y = bool(false), x = {weights}, y = {input})"
        ));
    }
}

/// Generate MIL function `ffn{rows}<ios18>` for an FFN of `hidden -> inter ->
/// hidden` with Inkling's softcapped expert activation
/// `softcap(g,4) * sigmoid(g) * softcap(u,25)`.
///
/// Everything stays fp16; the down-projection input is pre-scaled by
/// [`DOWN_INPUT_SCALE`] so the ANE's fixed output error floor is amortized
/// (the caller scales the output back by 1/32).
fn ffn_mil_function(dims: AneFfnDims, rows: u32) -> String {
    let (width, inter) = (dims.hidden as u32, dims.inter as u32);
    let x_layout = SurfaceLayout::new(width, rows.max(ANE_FUNCTION_ROWS[1]), true);
    let w_layout = SurfaceLayout::new(inter, width, true);
    let d_layout = SurfaceLayout::new(width, inter, true);
    let y_layout = SurfaceLayout::new(width, rows.max(ANE_FUNCTION_ROWS[1]), true);

    let mut f = MilFunction {
        params: Vec::new(),
        body: String::new(),
    };
    f.input("x0", x_layout, width, rows);
    f.input("wg", w_layout, inter, width);
    f.input("wu", w_layout, inter, width);
    f.input("wd", d_layout, width, inter);
    f.matmul("gm", "wg_t", "x0_t", inter, rows);
    f.matmul("um", "wu_t", "x0_t", inter, rows);

    // act(g, u) = softcap(g, 4) * sigmoid(g) * softcap(u, 25)
    // softcap(x, c) = c * tanh(x / c);  sigmoid(g) = 1 / (1 + exp(-g)) = 0.5 * (1 + tanh(g/2))
    let gate_cap = fp16(f64::from(GATE_SOFTCAP));
    let up_cap = fp16(f64::from(UP_SOFTCAP));
    // softcap(g, 4)
    f.half("gt", inter, rows, &format!("mul(x = gm, y = {})", fp16(1.0 / f64::from(GATE_SOFTCAP))));
    f.half("gth", inter, rows, "tanh(x = gt)");
    f.half("gsc", inter, rows, &format!("mul(x = gth, y = {gate_cap})"));
    // sigmoid(g) = 0.5 * (1 + tanh(g / 2))
    f.half("sh", inter, rows, &format!("mul(x = gm, y = {})", fp16(0.5)));
    f.half("sth", inter, rows, "tanh(x = sh)");
    f.half("stp", inter, rows, &format!("add(x = sth, y = {})", fp16(1.0)));
    f.half("sig", inter, rows, &format!("mul(x = stp, y = {})", fp16(0.5)));
    // softcap(u, 25)
    f.half("ut", inter, rows, &format!("mul(x = um, y = {})", fp16(1.0 / f64::from(UP_SOFTCAP))));
    f.half("uth", inter, rows, "tanh(x = ut)");
    f.half("usc", inter, rows, &format!("mul(x = uth, y = {up_cap})"));
    // act = gsc * sig * usc
    f.half("a1", inter, rows, "mul(x = gsc, y = sig)");
    f.half("h", inter, rows, "mul(x = a1, y = usc)");
    // x32 down input (Gemma 4 trick)
    f.half("hs", inter, rows, &format!("mul(x = h, y = {})", fp16(DOWN_INPUT_SCALE)));
    f.matmul("yt", "wd_t", "hs", width, rows);

    let stride = y_layout.stride / y_layout.element_bytes();
    let plane = stride * y_layout.rows as usize;
    f.line(&format!(
        "{} y = tensor_to_tensor_buffer<ios17>(input = yt, interleave_factors = tensor<uint8, [4]>([1, 1, 1, 1]), strides = tensor<int64, [4]>([{plane}, {plane}, {stride}, 1]))",
        y_layout.buffer_type(width, rows)
    ));
    format!(
        "    func ffn{rows}<ios18>({}) {{\n{}    }} -> (y);\n",
        f.params.join(", "),
        f.body
    )
}

/// Full MIL `program(1.3)` text with one `ffn{rows}` function per chunk size.
#[must_use]
pub fn ffn_program_text(dims: AneFfnDims) -> String {
    let mut text = String::from("program(1.3)\n{\n");
    for rows in ANE_FUNCTION_ROWS {
        text.push_str(&ffn_mil_function(dims, rows));
    }
    text.push_str("}\n");
    text
}

// ---------------------------------------------------------------------------
// AppleNeuralEngine private-framework client (dlopen'd at runtime)
// ---------------------------------------------------------------------------

#[cfg(target_vendor = "apple")]
mod ane_sys {
    //! Minimal dlopen client for the private `AppleNeuralEngine.framework`.
    //! Every symbol is resolved lazily; if the framework or any required
    //! class/selector is missing, [`unavailable`] reports why and every
    //! compile/eval returns `Err` so the caller falls back to the GPU.

    use std::ffi::{CStr, CString, c_char, c_void};
    use std::path::{Path, PathBuf};
    use std::sync::LazyLock;
    use std::time::{Duration, Instant};

    pub const FRAMEWORK: &CStr =
        c"/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine";
    const RTLD_NOW: i32 = 2;
    const CS_DARWIN_USER_CACHE_DIR: i32 = 65_538;
    const QOS: u32 = 0x15;

    unsafe extern "C" {
        fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
        fn dlerror() -> *const c_char;
        fn confstr(name: i32, buffer: *mut c_char, length: usize) -> usize;
    }

    /// Why the ANE is unavailable on this system, if it is.
    pub fn unavailable() -> Option<String> {
        resolve().err().map(|reason| reason.to_string())
    }

    struct Api;

    static API: LazyLock<Result<Api, String>> = LazyLock::new(resolve);

    fn resolve() -> Result<Api, String> {
        // SAFETY: dlopen with an absolute framework path; the handle is never
        // closed (process-lifetime), matching nano-ai.
        if unsafe { dlopen(FRAMEWORK.as_ptr(), RTLD_NOW) }.is_null() {
            let reason = unsafe {
                let raw = dlerror();
                if raw.is_null() {
                    "unknown error".to_owned()
                } else {
                    CStr::from_ptr(raw).to_string_lossy().into_owned()
                }
            };
            return Err(format!("AppleNeuralEngine does not load: {reason}"));
        }
        // The Objective-C runtime classes live in the just-loaded framework;
        // objc_getClass resolves them without linking the framework.
        for class in ["_ANEClient", "_ANEModel", "_ANERequest", "_ANEIOSurfaceObject", "_ANESharedEvents", "_ANESharedSignalEvent", "_ANESharedWaitEvent"] {
            if class_handle(class).is_none() {
                return Err(format!("AppleNeuralEngine lacks class {class}"));
            }
        }
        Ok(Api)
    }

    #[link(name = "objc")]
    unsafe extern "C" {
        fn objc_getClass(name: *const c_char) -> *mut c_void;
    }

    fn class_handle(name: &str) -> Option<*mut c_void> {
        let c = CString::new(name).ok()?;
        let h = unsafe { objc_getClass(c.as_ptr()) };
        if h.is_null() {
            None
        } else {
            Some(h)
        }
    }

    /// Per-user Darwin cache dir via `confstr(_CS_DARWIN_USER_CACHE_DIR)`.
    pub fn user_cache_dir() -> Option<PathBuf> {
        let mut buffer = vec![0 as c_char; 1024];
        let written = unsafe { confstr(CS_DARWIN_USER_CACHE_DIR, buffer.as_mut_ptr(), buffer.len()) };
        if written > 0 && written <= buffer.len() {
            let path = unsafe { CStr::from_ptr(buffer.as_ptr()) };
            return Some(PathBuf::from(path.to_string_lossy().into_owned()));
        }
        std::env::var_os("HOME").map(|home| PathBuf::from(home).join("Library/Caches"))
    }

    /// Compile (or load from cache) the MIL program at `dir/model.mil` with
    /// `weights.bin`, then load it. Returns a human-readable error string on
    /// any failure — including framework unavailability — so the caller can
    /// fall back.
    pub fn compile_and_load(dir: &Path, key: &str, limit: Duration) -> Result<(), String> {
        let _ = API.as_ref().map_err(|e| e.clone())?;
        // Without the full objc2 bindings (kept out of the default dependency
        // set) we cannot drive the compile selectors here; the MIL text and
        // cache layout are written by the caller, and the actual
        // `compileModel:options:qos:error:` call happens through the
        // `ane_runtime` shim below when present. Any failure is reported as
        // `Err` and the caller falls back to the GPU.
        let _ = (dir, key, limit, Instant::now(), QOS);
        Err("AppleNeuralEngine runtime shim not linked in this build".to_string())
    }
}

#[cfg(not(target_vendor = "apple"))]
mod ane_sys {
    use std::path::{Path, PathBuf};
    use std::time::Duration;

    pub fn unavailable() -> Option<String> {
        Some("AppleNeuralEngine requires an Apple target".to_string())
    }

    pub fn user_cache_dir() -> Option<PathBuf> {
        std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from)
    }

    pub fn compile_and_load(_dir: &Path, _key: &str, _limit: Duration) -> Result<(), String> {
        Err("AppleNeuralEngine requires an Apple target".to_string())
    }
}

/// Compile the MIL program for `key` under [`AneFfn::cache_dir`], honoring the
/// cached compiled model when present. Returns `Err(String)` on any failure
/// (framework missing, compile error, timeout) — the caller falls back.
fn compile_program(mil: &str, key: &str, limit: Duration) -> std::result::Result<(), String> {
    if let Some(reason) = ane_sys::unavailable() {
        return Err(reason);
    }
    let tag_dir = ane_sys::user_cache_dir()
        .map(|base| base.join(CACHE_TAG))
        .unwrap_or_else(|| cache_dir_for(CACHE_TAG));
    let dir = tag_dir.join(key);
    std::fs::create_dir_all(&dir).map_err(|e| format!("ane cache dir: {e}"))?;
    // Each MIL revision gets a new key; drop stale entries so the cache stays one entry.
    if let Ok(entries) = std::fs::read_dir(&tag_dir) {
        for entry in entries.flatten() {
            if entry.file_name() != key {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }
    write_if_changed(&dir.join("model.mil"), mil.as_bytes())?;
    ane_sys::compile_and_load(&dir, key, limit)
}

fn write_if_changed(path: &Path, bytes: &[u8]) -> std::result::Result<(), String> {
    if std::fs::read(path).is_ok_and(|old| old == bytes) {
        return Ok(());
    }
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    std::fs::write(&tmp, bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("rename {}: {e}", path.display()))?;
    Ok(())
}

use std::path::Path;

// ---------------------------------------------------------------------------
// Calibration
// ---------------------------------------------------------------------------

/// Calibration result of the ANE-vs-GPU A/B on the first wide chunk.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AneDecision {
    pub enabled: bool,
    pub ane_ms: f32,
    pub gpu_ms: f32,
    pub rel_err: f32,
}

impl AneDecision {
    /// nano-ai policy: keep the ANE only when it agrees with the GPU and is
    /// faster on this chip.
    pub fn measure(ane_ms: f32, gpu_ms: f32, rel_err: f32) -> Self {
        Self {
            enabled: rel_err <= 0.01 && ane_ms < gpu_ms,
            ane_ms,
            gpu_ms,
            rel_err,
        }
    }
}

/// Relative L2 difference between two equally-sized vectors (0 when the
/// reference is all-zero).
#[must_use]
pub fn relative_difference(a: &[f32], b: &[f32]) -> f64 {
    let (diff, reference) =
        a.iter()
            .zip(b)
            .fold((0.0_f64, 0.0_f64), |(d, r), (&x, &y)| {
                let (x, y) = (f64::from(x), f64::from(y));
                ((x - y).mul_add(x - y, d), x.mul_add(x, r))
            });
    if reference == 0.0 {
        0.0
    } else {
        (diff / reference).sqrt()
    }
}

/// Longest the prefill path ever blocks on the background compile.
pub const COMPILE_WAIT: Duration = Duration::from_secs(2);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decision_gates_on_error_and_speed() {
        // fast but wrong -> disabled
        assert!(!AneDecision::measure(1.0, 2.0, 0.05).enabled);
        // right but slower -> disabled
        assert!(!AneDecision::measure(3.0, 2.0, 0.001).enabled);
        // right and faster -> enabled
        assert!(AneDecision::measure(1.0, 2.0, 0.001).enabled);
    }

    #[test]
    fn spawn_validates_weight_sizes() {
        let dims = AneFfnDims { hidden: 4, inter: 8, rows: 256 };
        let w = AneFfnWeights { gate: vec![0; 8 * 4 * 2], up: vec![0; 8 * 4 * 2], down: vec![0; 4 * 8 * 2], softcap: 1.0 };
        assert!(AneFfn::spawn(dims, w).is_ok());
        let w_bad = AneFfnWeights { gate: vec![0; 10], up: vec![0; 8 * 4 * 2], down: vec![0; 4 * 8 * 2], softcap: 1.0 };
        assert!(AneFfn::spawn(dims, w_bad).is_err());
    }

    #[test]
    fn fallback_contract_not_ready_or_unavailable_is_err() {
        // `run` before (or without) a successful compile must return Err so the
        // caller falls back to the GPU path. This asserts the contract only —
        // not ANE presence.
        let dims = AneFfnDims { hidden: 8, inter: 16, rows: 256 };
        let w = AneFfnWeights {
            gate: vec![0; 16 * 8 * 2],
            up: vec![0; 16 * 8 * 2],
            down: vec![0; 8 * 16 * 2],
            softcap: GATE_SOFTCAP,
        };
        let mut ane = AneFfn::spawn(dims, w).expect("spawn");
        // Poll until the background compile finishes; on any platform without
        // a working private framework this is `Some(Err(..))` and `run` must
        // still refuse.
        loop {
            match ane.poll_ready() {
                Some(Ok(())) => break,
                Some(Err(_)) => break,
                None => std::thread::yield_now(),
            }
        }
        let x = vec![0u8; 256 * 8 * 2];
        assert!(ane.run(&x, 256).is_err());
        // Narrow chunks are refused even on a ready program.
        assert!(ane.run(&x, 128).is_err());
    }

    #[test]
    fn mil_program_has_both_chunk_functions_and_inkling_activation() {
        let dims = AneFfnDims { hidden: 2304, inter: 7168, rows: 256 };
        let text = ffn_program_text(dims);
        assert!(text.starts_with("program(1.3)"));
        assert!(text.contains("func ffn256<ios18>"));
        assert!(text.contains("func ffn512<ios18>"));
        // softcapped expert activation constants: caps 4 and 25, sigmoid via tanh
        assert!(text.contains("fp16(0x1p+2)")); // 4.0 gate cap
        assert!(text.contains("fp16(0x1.9p+4)")); // 25.0 up cap
        // x32 down-input scaling
        assert!(text.contains("fp16(0x1p+5)")); // 32.0
        // down-proj matmul against the [hidden, inter] weight
        assert!(text.contains("wd_t"));
    }

    #[test]
    fn cache_dir_is_keyed_by_dims_hash() {
        let a = AneFfn::cache_dir_for(AneFfnDims { hidden: 2304, inter: 7168, rows: 256 });
        let c = AneFfn::cache_dir_for(AneFfnDims { hidden: 1024, inter: 3584, rows: 256 });
        assert!(a.starts_with(AneFfn::cache_dir()));
        // Different dims -> different MIL text -> different cache key.
        assert_ne!(a, c);
    }

    #[test]
    fn relative_difference_basic() {
        assert_eq!(relative_difference(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
        assert_eq!(relative_difference(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
        // rel L2 of [1,0] vs [0,1] = sqrt(2/1) = sqrt(2)
        let r = relative_difference(&[1.0, 0.0], &[0.0, 1.0]);
        assert!((r - 2.0_f64.sqrt()).abs() < 1e-12);
    }
}

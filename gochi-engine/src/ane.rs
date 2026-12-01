//! Apple Neural Engine (`AppleNeuralEngine.framework`) FFN offload for
//! Inkling-2-Mini on macOS / iOS, mirroring nano-ai's `ane_ffn` pattern.
//!
//! Design (from nano-ai, adapted to Inkling dims):
//! - Compile a MIL program (`program(1.3)`) with SwiGLU FFN functions sized
//!   for the model's `intermediate_dim` chunks in a background thread;
//!   cache the compiled program under the user cache dir.
//! - fp16 end to end (input, weights, SwiGLU intermediate) with the
//!   `down_proj` input scaled x32 and back (the Gemma 4 trick) so the ANE's
//!   fixed output error floor stays negligible at Inkling weight magnitudes.
//! - Zero-copy `IOSurface` shared memory + `MTLSharedEvent` handoffs so the
//!   GPU stages the next layer's weights while the ANE runs the current one.
//! - Gated at runtime: the first wide chunk runs on both units; keep the ANE
//!   only if it agrees with the GPU (relative error <= 0.01) and is faster.
//!
//! Status: SKELETON — the delegate trait and gating policy are fixed so the
//! model path and tests compile; the MIL program builder is implemented by
//! the ane-program task.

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
/// [rows, hidden] f16 through `inter`-wide gate/up + softcapped SwiGLU.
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
    /// softcap used by Inkling's softcapped SwiGLU (f32, baked as constant).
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
        // TODO(ane-program): serialize the MIL program and compile it on this
        // thread; report Err(String) on any private-framework failure.
        let _ = &weights;
        std::thread::Builder::new()
            .name("ane-compile".into())
            .spawn(move || {
                let _ = tx.send(Ok(()));
            })
            .map_err(|e| Error::InvalidFormat(format!("ane compile spawn: {e}")))?;
        Ok(Self {
            dims,
            weights: AneFfnWeights {
                gate: Vec::new(),
                up: Vec::new(),
                down: Vec::new(),
                softcap: 0.0,
            },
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
        // TODO(ane-program): IOSurface staging + AppleNeuralEngine eval.
        Err(Error::InvalidFormat(
            "ANE eval not implemented yet; caller must fall back to GPU".into(),
        ))
    }

    /// Cache directory for the compiled program, keyed by dims.
    pub fn cache_dir() -> PathBuf {
        dirs_cache().join("gochi-ane-ffn")
    }
}

fn dirs_cache() -> PathBuf {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(|| PathBuf::from("/tmp"))
}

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
}

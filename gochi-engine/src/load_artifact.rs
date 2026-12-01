//! Load a v4 hybrid artifact (`HybridArtifact`) into the forward-pass [`Model`].
//!
//! v4 tensor naming (see `kaggle/inkling-compress-v4/compress.py`):
//! - Dense 2-D matrices (`kind == "matrix2d"`): NVFP4 as
//!   `<name>.weight` / `.weight_scale` / `.weight_amax` / `.weight_denom`, with
//!   the true shape in `manifest.json`.
//! - MoE experts: per-expert sets `<base>.expertNNNN.{codes,scale,bias}` (intN)
//!   or `{codes,scale,amax}` (NVFP4 verbatim fallback), plus
//!   `<base>.expert_codecs`, `<base>.orig_shape`, `<base>.denom`.
//! - Verbatim side tensors: BF16/F32 stored directly under their source name.
//!
//! Artifact names use `model.llm.layers.{l}.attn.*` / `mlp.*` and
//! `model.llm.attn_res.*`; the model expects HF-ish field names, mapped here.

use std::path::Path;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::hybrid::HybridArtifact;
use crate::lora::LoraAdapter;
use crate::model::{
    ConvW, DenseMat, Dims, Experts, LayerW, Model, MsgGate, Project, VisitState,
};
use crate::weights::{dense_nvfp4, ExpertBank, WeightRef};

/// A `Project` backed by a borrowed artifact weight.
struct ArtProject<'a> {
    w: WeightRef<'a>,
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    gpu: Option<Arc<crate::gpu::GpuHandle>>,
}

impl<'a> Project for ArtProject<'a> {
    fn rows(&self) -> usize {
        self.w.rows()
    }
    fn cols(&self) -> usize {
        self.w.cols()
    }
    fn project(&self, x: &[f32]) -> Vec<f32> {
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        if let Some(gpu) = &self.gpu {
            return self.w.matvec_gpu(gpu, x);
        }
        self.w.matvec(x)
    }
    fn row(&self, i: usize) -> Vec<f32> {
        match &self.w {
            WeightRef::Nvfp4(w) => {
                let mut r = vec![0.0; w.cols];
                w.decode_row(i, &mut r);
                r
            }
            WeightRef::Intn(w) => w.to_dense()[i * w.cols..(i + 1) * w.cols].to_vec(),
            WeightRef::Bf16 { data, cols, .. } => {
                (0..*cols).map(|c| {
                    let j = 2 * (i * cols + c);
                    f32::from(half::bf16::from_le_bytes([data[j], data[j + 1]]))
                }).collect()
            }
            WeightRef::F32 { data, cols, .. } => {
                (0..*cols).map(|c| {
                    let j = 4 * (i * cols + c);
                    f32::from_le_bytes([data[j], data[j + 1], data[j + 2], data[j + 3]])
                }).collect()
            }
        }
    }
}

/// An `Experts` backed by a per-expert [`ExpertBank`]. The artifact stores the
/// raw (interleaved) `w13` rows, so gate/up are deinterleaved here.
struct BankExperts<'a> {
    bank13: ExpertBank<'a>,
    bank2: ExpertBank<'a>,
    intermediate: usize,
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    gpu: Option<Arc<crate::gpu::GpuHandle>>,
}

impl<'a> Experts for BankExperts<'a> {
    fn count(&self) -> usize {
        self.bank13.experts
    }
    fn gate_up(&self, e: usize, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        let z = if let Some(gpu) = &self.gpu {
            self.bank13.matvec_gpu(e, x, gpu).expect("expert w13")
        } else {
            self.bank13.matvec(e, x).expect("expert w13")
        };
        #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
        let z = self.bank13.matvec(e, x).expect("expert w13");
        let i = self.intermediate;
        // Raw rows are interleaved gate[0], up[0], gate[1], up[1], ...
        let gate: Vec<f32> = (0..i).map(|j| z[2 * j]).collect();
        let up: Vec<f32> = (0..i).map(|j| z[2 * j + 1]).collect();
        (gate, up)
    }
    fn down(&self, e: usize, h: &[f32]) -> Vec<f32> {
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        if let Some(gpu) = &self.gpu {
            return self.bank2.matvec_gpu(e, h, gpu).expect("expert w2");
        }
        self.bank2.matvec(e, h).expect("expert w2")
    }
}

/// Read a small verbatim tensor as f32 (BF16 or F32).
fn small_vec(a: &HybridArtifact, name: &str) -> Result<Vec<f32>> {
    match a.dtype(name)?.as_str() {
        "F32" => Ok(a.f32(name)?),
        "BF16" => Ok(a.bf16(name)?.iter().map(|v| f32::from(*v)).collect()),
        "F16" => {
            let raw = a.bytes(name)?;
            Ok(raw.as_chunks::<2>().0.iter()
                .map(|b| f32::from(half::f16::from_le_bytes(*b))).collect())
        }
        other => Err(Error::UnexpectedDtype(name.to_string(), other.to_string())),
    }
}

/// A dense matrix for a small verbatim tensor that must be projected.
fn small_mat(a: &HybridArtifact, name: &str) -> Result<DenseMat> {
    let shape = a.shape(name)?;
    Ok(DenseMat { rows: shape[0], cols: shape[1], data: small_vec(a, name)? })
}

/// A projectable weight: NVFP4 dense matrix, or small verbatim matrix.
/// When a Metal handle is supplied (feature `metal`), NVFP4 matrices keep it
/// and dispatch their projections on the GPU.
#[cfg(all(feature = "metal", target_vendor = "apple"))]
fn proj<'a>(
    a: &'a HybridArtifact,
    name: &str,
    gpu: Option<&Arc<crate::gpu::GpuHandle>>,
) -> Result<Box<dyn Project + 'a>> {
    if std::env::var("GOCHI_DBG").is_ok() { eprintln!("proj {name} kind={:?}", a.kind(name)); }
    // Dense NVFP4 matrices are keyed by their source name in the manifest, with
    // pieces at `<name>.weight` etc. Verbatim tensors sit under the plain name.
    // `name` is the piece prefix (e.g. `...wq_du.weight`); the manifest key is
    // `name` with a trailing `.weight` stripped.
    if a.kind(name) == Some("matrix2d") {
        let w = dense_nvfp4(a, name)?;
        Ok(Box::new(ArtProject {
            w: WeightRef::Nvfp4(w),
            gpu: gpu.cloned(),
        }))
    } else {
        Ok(Box::new(small_mat(a, name)?))
    }
}

/// Non-Apple / non-metal build: no GPU handle exists.
#[cfg(not(all(feature = "metal", target_vendor = "apple")))]
fn proj<'a>(a: &'a HybridArtifact, name: &str) -> Result<Box<dyn Project + 'a>> {
    if std::env::var("GOCHI_DBG").is_ok() { eprintln!("proj {name} kind={:?}", a.kind(name)); }
    if a.kind(name) == Some("matrix2d") {
        let w = dense_nvfp4(a, name)?;
        Ok(Box::new(ArtProject { w: WeightRef::Nvfp4(w) }))
    } else {
        Ok(Box::new(small_mat(a, name)?))
    }
}

fn opt_vec(a: &HybridArtifact, name: &str) -> Result<Option<Vec<f32>>> {
    Ok(if a.contains(name) { Some(small_vec(a, name)?) } else { None })
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
fn conv_w<'a>(
    a: &'a HybridArtifact,
    base: &str,
    channels: usize,
    k: usize,
    dynamic: bool,
    gpu: Option<&Arc<crate::gpu::GpuHandle>>,
) -> Result<ConvW<'a>> {
    if dynamic {
        Ok(ConvW {
            taps: Vec::new(),
            channels,
            k,
            static_w: Some(small_vec(a, &format!("{base}.static_w"))?),
            weight_proj: Some(proj(a, &format!("{base}.weight_proj"), gpu)?),
        })
    } else {
        Ok(ConvW {
            taps: small_vec(a, &format!("{base}.weight"))?,
            channels,
            k,
            static_w: None,
            weight_proj: None,
        })
    }
}

/// Non-metal build: no GPU handle exists.
#[cfg(not(all(feature = "metal", target_vendor = "apple")))]
fn conv_w<'a>(a: &'a HybridArtifact, base: &str, channels: usize, k: usize, dynamic: bool) -> Result<ConvW<'a>> {
    if dynamic {
        Ok(ConvW {
            taps: Vec::new(),
            channels,
            k,
            static_w: Some(small_vec(a, &format!("{base}.static_w"))?),
            weight_proj: Some(proj(a, &format!("{base}.weight_proj"))?),
        })
    } else {
        Ok(ConvW {
            taps: small_vec(a, &format!("{base}.weight"))?,
            channels,
            k,
            static_w: None,
            weight_proj: None,
        })
    }
}

/// Load the whole text stack from an already-open artifact. The returned model
/// borrows the artifact, so the caller keeps the artifact alive.
pub fn load_artifact<'a>(a: &'a HybridArtifact) -> Result<Model<'a>> {
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    {
        load_artifact_impl(a, None)
    }
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    {
        load_artifact_impl(a)
    }
}

/// Load the whole text stack, optionally dispatching quantized projections and
/// expert matvecs through a Metal handle (feature `metal`, Apple only).
/// `gpu == None` is exactly [`load_artifact`]: every matvec stays on the CPU.
#[cfg(all(feature = "metal", target_vendor = "apple"))]
pub fn load_artifact_with<'a>(
    a: &'a HybridArtifact,
    gpu: Option<Arc<crate::gpu::GpuHandle>>,
) -> Result<Model<'a>> {
    load_artifact_impl(a, gpu)
}

/// Non-metal build: the GPU parameter does not exist.
#[cfg(not(all(feature = "metal", target_vendor = "apple")))]
pub fn load_artifact_with<'a>(a: &'a HybridArtifact) -> Result<Model<'a>> {
    load_artifact_impl(a)
}

fn load_artifact_impl<'a>(
    a: &'a HybridArtifact,
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    gpu: Option<Arc<crate::gpu::GpuHandle>>,
) -> Result<Model<'a>> {
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    let gpu_ref = gpu.as_ref();
    let cfg: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(a.dir.join("config.json"))
            .map_err(|e| Error::Io { path: a.dir.join("config.json"), source: e })?,
    ).map_err(|e| Error::Header(format!("config.json: {e}")))?;
    let d = Dims::from_config(&cfg)?;
    let l = |i: usize| format!("model.llm.layers.{i}");

    let mut layers = Vec::new();
    for i in 0..d.layers {
        let p = l(i);
        let full = d.is_full(i);
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        let (k_conv, v_conv) = (
            conv_w(a, &format!("{p}.attn.k_sconv"), d.kv_dim(), d.conv_k, full, gpu_ref)?,
            conv_w(a, &format!("{p}.attn.v_sconv"), d.kv_dim(), d.conv_k, full, gpu_ref)?,
        );
        #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
        let (k_conv, v_conv) = (
            conv_w(a, &format!("{p}.attn.k_sconv"), d.kv_dim(), d.conv_k, full)?,
            conv_w(a, &format!("{p}.attn.v_sconv"), d.kv_dim(), d.conv_k, full)?,
        );
        let controllers = if i >= d.core_start && i < d.core_end {
            let mut c = Vec::new();
            for g in ["attn", "k", "v", "mlp"] {
                let b = format!("{p}.controllers.{g}");
                let dm = |n: String| -> Result<DenseMat> {
                    if a.kind(&n) == Some("matrix2d") {
                        let w = dense_nvfp4(a, &n)?;
                        Ok(DenseMat { rows: w.rows, cols: w.cols, data: w.to_dense() })
                    } else {
                        small_mat(a, &n)
                    }
                };
                c.push(MsgGate {
                    down: dm(format!("{b}.down_weight"))?,
                    forget: dm(format!("{b}.forget_weight"))?,
                    gain: dm(format!("{b}.gain_weight"))?,
                });
            }
            Some([c[0].clone(), c[1].clone(), c[2].clone(), c[3].clone()])
        } else {
            None
        };
        let experts = Box::new(BankExperts {
            bank13: ExpertBank::load(a, &format!("{p}.mlp.experts.w13_weight"))?,
            bank2: ExpertBank::load(a, &format!("{p}.mlp.experts.w2_weight"))?,
            intermediate: d.intermediate,
            #[cfg(all(feature = "metal", target_vendor = "apple"))]
            gpu: gpu.clone(),
        });
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        let proj_at_layer = |name: &str| proj(a, name, gpu_ref);
        #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
        let proj_at_layer = |name: &str| proj(a, name);
        layers.push(LayerW {
            wq: proj_at_layer(&format!("{p}.attn.wq_du.weight")).map_err(|e| { eprintln!("WQ at layer {i}: {e}"); e })?,
            wk: proj_at_layer(&format!("{p}.attn.wk_dv.weight"))?,
            wv: proj_at_layer(&format!("{p}.attn.wv_dv.weight"))?,
            wo: proj_at_layer(&format!("{p}.attn.wo_ud.weight"))?,
            wr: proj_at_layer(&format!("{p}.attn.wr_du.weight"))?,
            gate_attn: proj_at_layer(&format!("{p}.attn.gate_attn.weight"))?,
            sink: proj_at_layer(&format!("{p}.attn.attn_sink_proj.weight"))?,
            router: proj_at_layer(&format!("{p}.mlp.gate.weight"))?,
            q_scale: small_vec(a, &format!("{p}.attn.q_l2_clip.scale"))?,
            rel_scale: small_vec(a, &format!("{p}.attn.rel_l2_clip.scale"))?,
            rel_proj: small_vec(a, &format!("{p}.attn.rel_logits_proj.proj"))?,
            router_bias: small_vec(a, &format!("{p}.mlp.gate.bias"))?,
            attn_norm: opt_vec(a, &format!("{p}.attn_norm.weight"))?,
            q_norm: opt_vec(a, &format!("{p}.q_input_norm.weight"))?,
            k_norm: opt_vec(a, &format!("{p}.k_input_norm.weight"))?,
            v_norm: opt_vec(a, &format!("{p}.v_input_norm.weight"))?,
            mlp_norm: small_vec(a, &format!("{p}.mlp_norm.weight"))?,
            k_conv,
            v_conv,
            attn_conv: small_vec(a, &format!("{p}.attn_sconv.weight"))?,
            mlp_conv: small_vec(a, &format!("{p}.mlp_sconv.weight"))?,
            controllers,
            experts,
            attn_query: if i > 0 {
                Some(small_vec(a, &format!("model.llm.attn_res.attn_queries.{}", i - 1))?)
            } else {
                None
            },
            mlp_query: small_vec(a, &format!("model.llm.attn_res.mlp_queries.{i}"))?,
            lora_attached: false,
        });
    }
    // The two raw message-query banks merge into [n_loop, 4, hidden] in Q,K,V,MLP order.
    let n_loop = d.core_end - d.core_start;
    let q_raw = small_vec(a, "model.llm.middle_cycle_cross_pass_queries")?; // [n_loop*2, hidden] -> [n_loop, 2, hidden] (Q, MLP)
    let kv_raw = small_vec(a, "model.llm.middle_cycle_cross_pass_kv_queries")?; // [n_loop*2, hidden] (K, V)
    let mut message_queries = Vec::with_capacity(n_loop);
    for i in 0..n_loop {
        let mut q = Vec::with_capacity(4 * d.hidden);
        q.extend_from_slice(&q_raw[(i * 2) * d.hidden..(i * 2 + 1) * d.hidden]); // Q
        q.extend_from_slice(&kv_raw[(i * 2) * d.hidden..(i * 2 + 1) * d.hidden]); // K
        q.extend_from_slice(&kv_raw[(i * 2 + 1) * d.hidden..(i * 2 + 2) * d.hidden]); // V
        q.extend_from_slice(&q_raw[(i * 2 + 1) * d.hidden..(i * 2 + 2) * d.hidden]); // MLP
        message_queries.push(q);
    }

    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    let model = Model {
        schedule: d.schedule(),
        state: d.schedule().iter().map(|_| VisitState {
            kv: crate::kv::LayerKv::new(d.kv_dim()),
            conv: Default::default(),
        }).collect(),
        position: 0,
        dims: d.clone(),
        layers,
        embed: proj(a, "model.llm.embed.weight", gpu_ref)?,
        embed_norm: small_vec(a, "model.llm.embed_norm.weight")?,
        unembed: proj(a, "model.llm.unembed.weight", gpu_ref)?,
        final_norm: small_vec(a, "model.llm.norm.weight")?,
        output_query: small_vec(a, "model.llm.attn_res.output_query")?,
        message_queries,
        gpu,
        attached: None,
        last_pred: None,
        last_hidden: None,
    };
    #[cfg(not(all(feature = "metal", target_vendor = "apple")))]
    let model = Model {
        schedule: d.schedule(),
        state: d.schedule().iter().map(|_| VisitState {
            kv: crate::kv::LayerKv::new(d.kv_dim()),
            conv: Default::default(),
        }).collect(),
        position: 0,
        dims: d.clone(),
        layers,
        embed: proj(a, "model.llm.embed.weight")?,
        embed_norm: small_vec(a, "model.llm.embed_norm.weight")?,
        unembed: proj(a, "model.llm.unembed.weight")?,
        final_norm: small_vec(a, "model.llm.norm.weight")?,
        output_query: small_vec(a, "model.llm.attn_res.output_query")?,
        message_queries,
        attached: None,
        last_pred: None,
        last_hidden: None,
    };
    Ok(model)
}

/// Attach a LoRA adapter to a loaded model.
///
/// This is a convenience wrapper around [`Model::attach_adapter`] for callers
/// that load the adapter from disk. The adapter is cloned into an [`Arc`] so
/// every wrapped projection shares one immutable copy.
pub fn attach_adapter<'a>(
    model: &mut Model<'a>,
    adapter: &LoraAdapter,
) -> Result<Arc<LoraAdapter>> {
    model.attach_adapter(adapter)
}

/// Convenience: open the directory, then load.
pub fn open_and_load(dir: &Path) -> Result<(HybridArtifact, Model<'static>)> {
    // The artifact is moved into the caller's scope; we return it alongside a
    // model that borrows it via a raw pointer is unsound, so instead the CLI
    // should call `HybridArtifact::open` then `load_artifact(&artifact)`.
    let _ = dir;
    unreachable!("use HybridArtifact::open(dir) then load_artifact(&a)")
}

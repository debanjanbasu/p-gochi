//! Typed, zero-copy weight views over a [`HybridArtifact`].
//!
//! Two storage families appear in the v4 artifact:
//! - **Dense 2-D matrices** (`kind == "matrix2d"`) are NVFP4: `<name>.weight`,
//!   `<name>.weight_scale`, `<name>.weight_amax`, `<name>.weight_denom`, with
//!   the true unpadded shape recorded in `manifest.json`.
//! - **MoE experts** are stored **one tensor set per expert** so the engine can
//!   touch only the experts the router picked:
//!   `<base>.expert_codecs` (`U8 [E]`), `<base>.orig_shape` (`I64 [2]`),
//!   `<base>.denom` (F32, NVFP4 sources), `<base>.expert_meta` (`I64 [2]` =
//!   code layout id + group size, v5 only), and per expert
//!   `<base>.expertNNNN.{codes,scale,bias}` for affine intN or
//!   `<base>.expertNNNN.{codes,scale,amax}` for the lossless NVFP4 fallback.
//!
//! Codec ids: `2 | 3 | 4` = affine intN, `250` = NVFP4 verbatim,
//! `251` = MXFP8 verbatim.

use crate::error::{Error, Result};
use crate::hybrid::HybridArtifact;
use crate::intn::{IntnLayout, IntnRef};
use crate::nvfp4::Nvfp4Ref;

/// Codec id marking an expert kept as source NVFP4 bytes (lossless).
pub const CODEC_NVFP4: u8 = 250;
/// Codec id marking an expert kept as source MXFP8 bytes (lossless).
pub const CODEC_MXFP8: u8 = 251;

/// Any matrix the engine can multiply by, borrowed from the artifact.
#[derive(Debug, Clone, Copy)]
pub enum WeightRef<'a> {
    Intn(IntnRef<'a>),
    Nvfp4(Nvfp4Ref<'a>),
    /// Row-major BF16 matrix (verbatim tensors, small).
    Bf16 {
        data: &'a [u8],
        rows: usize,
        cols: usize,
    },
    /// Row-major F32 matrix (verbatim tensors, small).
    F32 {
        data: &'a [u8],
        rows: usize,
        cols: usize,
    },
}

impl<'a> WeightRef<'a> {
    /// Output feature count (rows of the stored matrix).
    #[must_use]
    pub fn rows(&self) -> usize {
        match self {
            Self::Intn(w) => w.rows,
            Self::Nvfp4(w) => w.rows,
            Self::Bf16 { rows, .. } | Self::F32 { rows, .. } => *rows,
        }
    }

    /// Input feature count (columns of the stored matrix).
    #[must_use]
    pub fn cols(&self) -> usize {
        match self {
            Self::Intn(w) => w.cols,
            Self::Nvfp4(w) => w.cols,
            Self::Bf16 { cols, .. } | Self::F32 { cols, .. } => *cols,
        }
    }

    /// `y = W^T x`: the universal projection form, `x` length `cols`, output
    /// length `rows`.
    #[must_use]
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        match self {
            Self::Intn(w) => w.matvec(x),
            Self::Nvfp4(w) => w.matvec(x),
            Self::Bf16 { data, rows, cols } => {
                let mut out = vec![0.0_f32; *rows];
                for (r, o) in out.iter_mut().enumerate() {
                    let mut acc = 0.0_f32;
                    for c in 0..*cols {
                        let i = 2 * (r * cols + c);
                        let w = f32::from(half::bf16::from_le_bytes([data[i], data[i + 1]]));
                        acc += w * x[c];
                    }
                    *o = acc;
                }
                out
            }
            Self::F32 { data, rows, cols } => {
                let mut out = vec![0.0_f32; *rows];
                for (r, o) in out.iter_mut().enumerate() {
                    let mut acc = 0.0_f32;
                    for c in 0..*cols {
                        let i = 4 * (r * cols + c);
                        let w = f32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
                        acc += w * x[c];
                    }
                    *o = acc;
                }
                out
            }
        }
    }

    /// `y = W^T x` on Metal when `gpu` is a live handle, else on the CPU.
    ///
    /// Quantized variants (intN, NVFP4) dispatch through the device kernels
    /// and fall back to [`WeightRef::matvec`] on any kernel error; verbatim
    /// BF16/F32 matrices always use the CPU path.
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    #[must_use]
    pub fn matvec_gpu(&self, gpu: &crate::gpu::GpuHandle, x: &[f32]) -> Vec<f32> {
        gpu.matvec(self, x, || self.matvec(x))
    }

    /// Materialize the matrix (golden tests and debugging only).
    #[must_use]
    pub fn to_dense(&self) -> Vec<f32> {
        match self {
            Self::Intn(w) => w.to_dense(),
            Self::Nvfp4(w) => w.to_dense(),
            Self::Bf16 { data, rows, cols } => {
                let mut out = vec![0.0_f32; rows * cols];
                for (i, o) in out.iter_mut().enumerate() {
                    *o = f32::from(half::bf16::from_le_bytes([data[2 * i], data[2 * i + 1]]));
                }
                out
            }
            Self::F32 { data, rows, cols } => {
                let mut out = vec![0.0_f32; rows * cols];
                for (i, o) in out.iter_mut().enumerate() {
                    *o = f32::from_le_bytes([
                        data[4 * i],
                        data[4 * i + 1],
                        data[4 * i + 2],
                        data[4 * i + 3],
                    ]);
                }
                out
            }
        }
    }
}

/// Load one dense NVFP4 matrix (`kind == "matrix2d"`).
pub fn dense_nvfp4<'a>(artifact: &'a HybridArtifact, name: &str) -> Result<Nvfp4Ref<'a>> {
    // `name` may be the manifest key (`...wq_du.weight`) or the piece prefix
    // (`...wq_du`); pieces are at `<key>.weight{,_scale,_amax,_denom}` where the
    // key already ends in `.weight` for matrix2d tensors.
    let key = if artifact.original_shape(name).is_some() {
        name.to_string()
    } else {
        // `name` may already be the full piece prefix `...wq_du.weight`; the
        // manifest key is that minus the trailing `.weight`.
        name.strip_suffix(".weight").map(|b| b.to_string()).unwrap_or_else(|| format!("{name}.weight"))
    };
    if std::env::var("GOCHI_DBG").is_ok() { eprintln!("dense_nvfp4 name={name} key={key}"); }
    let shape = artifact
        .original_shape(&key)
        .ok_or_else(|| Error::MissingTensor(format!("{key} (manifest entry)")))?;
    if shape.len() != 2 {
        return Err(Error::UnexpectedShape(name.to_string(), shape.to_vec()));
    }
    let amax = artifact.f32(&format!("{key}.weight_amax"))?;
    let denom = artifact.f32(&format!("{key}.weight_denom"))?;
    Ok(Nvfp4Ref::new(
        artifact.bytes(&format!("{key}.weight"))?,
        artifact.bytes(&format!("{key}.weight_scale"))?,
        amax[0],
        denom[0],
        shape[0],
        shape[1],
    ))
}

/// Resolve the intN code layout and group size for one expert bank.
///
/// Priority: the per-bank metadata tensor written by the v5 compressor
/// (`<base>.expert_meta` = [layout id, group]), then the per-tensor manifest
/// entry, then the artifact-wide manifest default. Artifacts with none of
/// these (v4 and earlier) are all packed/group-64.
fn resolve_layout_group(
    manifest: &crate::hybrid::Manifest,
    base: &str,
    meta: Option<&[usize]>,
) -> Result<(IntnLayout, usize)> {
    let (layout, group) = match meta {
        Some(meta) if meta.len() >= 2 => {
            let layout = IntnLayout::from_id(meta[0] as u64).ok_or_else(|| {
                Error::InvalidFormat(format!("{base}: unknown intN code layout {}", meta[0]))
            })?;
            (layout, meta[1])
        }
        _ => {
            let tensor_meta = manifest.tensors.get(base);
            let spelling = tensor_meta
                .and_then(|m| m.code_layout.as_deref())
                .or(manifest.code_layout.as_deref());
            let layout = match spelling {
                None => IntnLayout::Packed,
                Some(s) => IntnLayout::parse(s).ok_or_else(|| {
                    Error::InvalidFormat(format!("{base}: unknown intN code layout `{s}`"))
                })?,
            };
            let group = tensor_meta
                .and_then(|m| m.group)
                .or(manifest.expert_group)
                .unwrap_or(layout.default_group());
            (layout, group)
        }
    };
    if group == 0 {
        return Err(Error::InvalidFormat(format!(
            "{base}: intN group size must be nonzero"
        )));
    }
    Ok((layout, group))
}

/// A lazily-indexed bank of per-expert matrices for one `w13_weight`/`w2_weight`.
pub struct ExpertBank<'a> {
    artifact: &'a HybridArtifact,
    base: String,
    pub experts: usize,
    pub out_features: usize,
    pub in_features: usize,
    codecs: Vec<u8>,
    denom: f32,
    /// How the expert codes are stored (packed in v4, byte-per-code in v5).
    layout: IntnLayout,
    /// Values per scale/bias group.
    group: usize,
}

impl<'a> ExpertBank<'a> {
    /// Read the bank's metadata (a few hundred bytes); no expert payload is
    /// touched until [`ExpertBank::expert`] is called.
    pub fn load(artifact: &'a HybridArtifact, base: &str) -> Result<Self> {
        let shape = artifact.i64_shape(&format!("{base}.orig_shape"))?;
        if shape.len() != 2 {
            return Err(Error::UnexpectedShape(base.to_string(), shape));
        }
        let codecs = artifact.bytes(&format!("{base}.expert_codecs"))?.to_vec();
        let denom = match artifact.f32(&format!("{base}.denom")) {
            Ok(d) => d[0],
            Err(_) => 2688.0,
        };
        // Layout and group size come from the per-bank metadata tensor written
        // by the v5 compressor (`<base>.expert_meta` = [layout id, group]),
        // falling back to the manifest (see `resolve_layout_group`).
        let meta = artifact
            .i64_shape(&format!("{base}.expert_meta"))
            .ok();
        let (layout, group) = resolve_layout_group(&artifact.manifest, base, meta.as_deref())?;
        Ok(Self {
            artifact,
            base: base.to_string(),
            experts: codecs.len(),
            out_features: shape[0],
            in_features: shape[1],
            codecs,
            denom,
            layout,
            group,
        })
    }

    /// Codec id of expert `e`.
    #[must_use]
    pub fn codec(&self, e: usize) -> u8 {
        self.codecs[e]
    }

    /// Borrow expert `e`'s matrix. Only that expert's pages are read.
    pub fn expert(&self, e: usize) -> Result<WeightRef<'a>> {
        if e >= self.experts {
            return Err(Error::InvalidFormat(format!(
                "{}: expert {e} out of range {}",
                self.base, self.experts
            )));
        }
        let name = format!("{}.expert{e:04}", self.base);
        let (out_f, in_f) = (self.out_features, self.in_features);
        let codes = self.artifact.bytes(&format!("{name}.codes"))?;
        let scale = self.artifact.bytes(&format!("{name}.scale"))?;
        match self.codecs[e] {
            bits @ (2 | 3 | 4) => {
                let bias = self.artifact.bytes(&format!("{name}.bias"))?;
                Ok(WeightRef::Intn(IntnRef::with_layout(
                    codes,
                    scale,
                    bias,
                    bits,
                    out_f,
                    in_f,
                    self.layout,
                    self.group,
                )))
            }
            CODEC_NVFP4 => {
                let amax = self.artifact.f32(&format!("{name}.amax"))?;
                Ok(WeightRef::Nvfp4(Nvfp4Ref::new(
                    codes, scale, amax[0], self.denom, out_f, in_f,
                )))
            }
            other => Err(Error::InvalidFormat(format!(
                "{name}: unsupported codec id {other}"
            ))),
        }
    }

    /// `y = W_e^T x` for one expert.
    pub fn matvec(&self, e: usize, x: &[f32]) -> Result<Vec<f32>> {
        Ok(self.expert(e)?.matvec(x))
    }

    /// Total stored bytes of expert `e` (codes + scales + bias/amax).
    pub fn expert_bytes(&self, e: usize) -> Result<usize> {
        let name = format!("{}.expert{e:04}", self.base);
        let mut total = self.artifact.bytes(&format!("{name}.codes"))?.len()
            + self.artifact.bytes(&format!("{name}.scale"))?.len();
        if matches!(self.codecs[e], 2 | 3 | 4) {
            total += self.artifact.bytes(&format!("{name}.bias"))?.len();
        }
        Ok(total)
    }

    /// `y = W_e^T x` for one expert, dispatched on Metal when `gpu` is given.
    #[cfg(all(feature = "metal", target_vendor = "apple"))]
    pub fn matvec_gpu(
        &self,
        e: usize,
        x: &[f32],
        gpu: &crate::gpu::GpuHandle,
    ) -> Result<Vec<f32>> {
        let w = self.expert(e)?;
        Ok(w.matvec_gpu(gpu, x))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hybrid::HybridArtifact;
    use crate::intn::GROUP;
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    /// The fixture directory is produced by
    /// `kaggle/inkling-compress-v5/make_engine_fixture.py`, which runs the
    /// REAL producer path (`quantize.py::enc_intn(..., layout='byte')`).
    ///
    /// The fixture is checked in (it is 2 KB), so a missing directory is a
    /// hard failure -- a silent skip would hide a broken producer contract.
    fn fixture_dir() -> PathBuf {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../kaggle/inkling-compress-v5/testdata/v5_expert_fixture");
        assert!(
            p.exists(),
            "missing fixture {p:?}; regenerate with \
             `python kaggle/inkling-compress-v5/make_engine_fixture.py \
             kaggle/inkling-compress-v5/testdata/v5_expert_fixture`"
        );
        p
    }

    #[test]
    fn expert_bank_decodes_byte_layout_artifact() {
        let dir = fixture_dir();
        let artifact = HybridArtifact::open(&dir).expect("open fixture artifact");
        let base = "model.llm.layers.0.mlp.experts.w13_weight";
        let bank = ExpertBank::load(&artifact, base).expect("load expert bank");
        assert_eq!(bank.out_features, 4);
        assert_eq!(bank.in_features, 256);
        assert_eq!(bank.experts, 1);

        let expected: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("expected.json")).expect("read expected.json"),
        )
        .expect("parse expected.json");
        let cols = bank.in_features;
        let want: Vec<Vec<f32>> = expected["values"]
            .as_array()
            .expect("values array")
            .iter()
            .map(|row| {
                row.as_array()
                    .expect("row array")
                    .iter()
                    .map(|v| v.as_f64().expect("number") as f32)
                    .collect()
            })
            .collect();

        let w = bank.expert(0).expect("expert 0");
        let WeightRef::Intn(intn) = w else {
            panic!("expected an intN expert, got {w:?}");
        };
        // The layout must have been discovered from expert_meta.
        assert_eq!(intn.layout, crate::intn::IntnLayout::Byte);
        assert_eq!(intn.group(), crate::intn::GROUP_BYTE);
        let dense = intn.to_dense();
        for (r, row) in want.iter().enumerate() {
            for (c, want_v) in row.iter().enumerate() {
                let got = dense[r * cols + c];
                assert!(
                    (got - want_v).abs() < 1e-6,
                    "row {r} col {c}: {got} vs {want_v}"
                );
            }
        }
    }

    /// The same fixture, compressed the way `compress.py` compresses a shard:
    /// one zstd-22 pass over the whole shard with a TRAINED dictionary, plus
    /// the dictionary's RAW bytes next to it.  This exercises the engine's
    /// dictionary decompression (`Decoder::with_dictionary`) and the raw
    /// on-disk dictionary form -- the compressor writes raw bytes because
    /// that is what the zstd crate reads, while Python's
    /// `ZstdCompressor(dict_data=...)` needs a `ZstdCompressionDict` object.
    #[test]
    fn expert_bank_decodes_dict_compressed_artifact() {
        let dir = fixture_dir().join("with_dict");
        assert!(
            dir.exists(),
            "missing dict fixture {dir:?}; regenerate with \
             `python kaggle/inkling-compress-v5/make_engine_fixture.py \
             kaggle/inkling-compress-v5/testdata/v5_expert_fixture`"
        );
        assert!(
            dir.join("zstd.dict").exists(),
            "the dict fixture must carry the raw dictionary bytes"
        );
        let artifact = HybridArtifact::open(&dir).expect("open dict fixture artifact");
        let base = "model.llm.layers.0.mlp.experts.w13_weight";
        let bank = ExpertBank::load(&artifact, base).expect("load expert bank");
        assert_eq!(bank.out_features, 4);
        assert_eq!(bank.in_features, 256);

        let expected: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(fixture_dir().join("expected.json"))
                .expect("read expected.json"),
        )
        .expect("parse expected.json");
        let cols = bank.in_features;
        let want: Vec<Vec<f32>> = expected["values"]
            .as_array()
            .expect("values array")
            .iter()
            .map(|row| {
                row.as_array()
                    .expect("row array")
                    .iter()
                    .map(|v| v.as_f64().expect("number") as f32)
                    .collect()
            })
            .collect();

        let w = bank.expert(0).expect("expert 0");
        let WeightRef::Intn(intn) = w else {
            panic!("expected an intN expert, got {w:?}");
        };
        assert_eq!(intn.layout, crate::intn::IntnLayout::Byte);
        let dense = intn.to_dense();
        for (r, row) in want.iter().enumerate() {
            for (c, want_v) in row.iter().enumerate() {
                let got = dense[r * cols + c];
                assert!(
                    (got - want_v).abs() < 1e-6,
                    "row {r} col {c}: {got} vs {want_v}"
                );
            }
        }
    }

    /// Build a manifest stub for the layout resolution rules.
    fn manifest_stub(
        artifact_layout: Option<&str>,
        artifact_group: Option<usize>,
        tensor_layout: Option<&str>,
        tensor_group: Option<usize>,
    ) -> crate::hybrid::Manifest {
        let mut tensors = BTreeMap::new();
        let meta = crate::hybrid::TensorMeta {
            kind: "intn_experts".to_string(),
            shape: vec![1, 4, 256],
            seconds: 0.0,
            bytes_after: 0,
            split_dim: None,
            eff_bit_actual: None,
            code_layout: tensor_layout.map(str::to_string),
            group: tensor_group,
        };
        tensors.insert("base".to_string(), meta);
        crate::hybrid::Manifest {
            source_model: "test".to_string(),
            strategy: "test".to_string(),
            expert_eff_bit: 0.0,
            residual_rank: 0,
            code_layout: artifact_layout.map(str::to_string),
            expert_group: artifact_group,
            tensors,
            totals: BTreeMap::new(),
        }
    }

    #[test]
    fn layout_resolution_defaults_to_packed_group_64() {
        let m = manifest_stub(None, None, None, None);
        assert_eq!(
            resolve_layout_group(&m, "base", None).unwrap(),
            (IntnLayout::Packed, GROUP)
        );
    }

    #[test]
    fn layout_resolution_reads_artifact_manifest_defaults() {
        let m = manifest_stub(Some("byte"), Some(128), None, None);
        assert_eq!(
            resolve_layout_group(&m, "base", None).unwrap(),
            (IntnLayout::Byte, 128)
        );
    }

    #[test]
    fn layout_resolution_prefers_per_tensor_manifest_entry() {
        let m = manifest_stub(Some("byte"), Some(128), Some("packed"), Some(64));
        assert_eq!(
            resolve_layout_group(&m, "base", None).unwrap(),
            (IntnLayout::Packed, 64)
        );
    }

    #[test]
    fn layout_resolution_prefers_expert_meta_tensor() {
        let m = manifest_stub(Some("packed"), Some(64), Some("packed"), Some(64));
        assert_eq!(
            resolve_layout_group(&m, "base", Some(&[1, 128])).unwrap(),
            (IntnLayout::Byte, 128)
        );
    }

    #[test]
    fn layout_resolution_rejects_unknown_layout() {
        let m = manifest_stub(Some("nonsense"), None, None, None);
        assert!(resolve_layout_group(&m, "base", None).is_err());
    }
}

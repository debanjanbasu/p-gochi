//! LoRA adapter loading and application.
//!
//! A `gochi-lora-v1` adapter is a JSON manifest plus a safetensors file. The
//! manifest names source-model tensors; the safetensors file contains the
//! corresponding F32 low-rank factors. For a base matrix `W` in F.linear
//! orientation (`[out_features, in_features]`), an adapter changes it to
//!
//! `W' = W + (alpha / rank) * (B @ A)`,
//!
//! where `A` is `[rank, in_features]` and `B` is `[out_features, rank]`.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use serde::Deserialize;

use crate::error::{Error, Result};
use crate::model::{DenseMat, Project};

/// The on-disk manifest format understood by this loader.
pub const ADAPTER_FORMAT: &str = "gochi-lora-v1";

/// A loaded LoRA adapter.
#[derive(Debug, Clone)]
pub struct LoraAdapter {
    /// Adapter targets, in manifest order.
    pub targets: Vec<LoraTarget>,
    /// Default scaling numerator from the manifest.
    pub alpha: f32,
    /// Default rank from the manifest.
    pub r: usize,
    /// The base model recorded by the trainer.
    pub base_model: String,
}

/// One low-rank update to one source-model tensor.
#[derive(Debug, Clone)]
pub struct LoraTarget {
    /// Source-model tensor name, for example `model.llm.layers.0.attn.wq_du.weight`.
    pub tensor: String,
    /// Rank of this update.
    pub rank: usize,
    /// Scaling numerator of this update.
    pub alpha: f32,
    /// F32 A factor, row-major `[rank, in_features]`.
    pub a: Vec<f32>,
    /// F32 B factor, row-major `[out_features, rank]`.
    pub b: Vec<f32>,
    /// Input width of the base matrix.
    pub in_features: usize,
    /// Output height of the base matrix.
    pub out_features: usize,
}

#[derive(Debug, Deserialize)]
struct Manifest {
    format: String,
    base_model: String,
    alpha: f32,
    r: usize,
    targets: Vec<ManifestTarget>,
}

#[derive(Debug, Deserialize)]
struct ManifestTarget {
    tensor: String,
    rank: usize,
    alpha: f32,
    lora_a: String,
    lora_b: String,
}

#[derive(Debug, Clone, Copy)]
struct TensorInfo {
    shape: [usize; 2],
    start: usize,
    end: usize,
}

#[derive(Debug)]
struct SafeTensors<'a> {
    tensors: HashMap<String, TensorInfo>,
    data: &'a [u8],
}

impl<'a> SafeTensors<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self> {
        if bytes.len() < 8 {
            return Err(Error::Header(
                "adapter safetensors file is too short".into(),
            ));
        }
        let header_len = usize::try_from(u64::from_le_bytes(
            bytes[0..8]
                .try_into()
                .map_err(|_| Error::Header("invalid adapter header length".into()))?,
        ))
        .map_err(|_| Error::Header("adapter header length does not fit usize".into()))?;
        let header_end = 8usize
            .checked_add(header_len)
            .ok_or_else(|| Error::Header("adapter header length overflows".into()))?;
        if header_end > bytes.len() {
            return Err(Error::Header(
                "adapter header extends past end of file".into(),
            ));
        }
        let header: serde_json::Value = serde_json::from_slice(&bytes[8..header_end])
            .map_err(|e| Error::Header(format!("adapter safetensors header: {e}")))?;
        let object = header
            .as_object()
            .ok_or_else(|| Error::Header("adapter safetensors header is not an object".into()))?;

        let mut tensors = HashMap::new();
        for (name, value) in object {
            if name == "__metadata__" {
                continue;
            }
            let dtype = value
                .get("dtype")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| Error::Header(format!("adapter tensor `{name}` has no dtype")))?;
            if dtype != "F32" {
                return Err(Error::UnexpectedDtype(name.clone(), dtype.to_string()));
            }
            let shape = value
                .get("shape")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| Error::Header(format!("adapter tensor `{name}` has no shape")))?;
            if shape.len() != 2 {
                return Err(Error::UnexpectedShape(
                    name.clone(),
                    shape
                        .iter()
                        .filter_map(serde_json::Value::as_u64)
                        .map(|v| v as usize)
                        .collect(),
                ));
            }
            let dims = shape
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| {
                            Error::Header(format!("adapter tensor `{name}` has invalid shape"))
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            let offsets = value
                .get("data_offsets")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| {
                    Error::Header(format!("adapter tensor `{name}` has no data_offsets"))
                })?;
            if offsets.len() != 2 {
                return Err(Error::Header(format!(
                    "adapter tensor `{name}` has invalid data_offsets"
                )));
            }
            let start = offsets[0]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| {
                    Error::Header(format!("adapter tensor `{name}` has invalid data offset"))
                })?;
            let end = offsets[1]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| {
                    Error::Header(format!("adapter tensor `{name}` has invalid data offset"))
                })?;
            if start > end || end > bytes.len() - header_end {
                return Err(Error::InvalidFormat(format!(
                    "adapter tensor `{name}` data offsets {start}..{end} are out of range"
                )));
            }
            tensors.insert(
                name.clone(),
                TensorInfo {
                    shape: [dims[0], dims[1]],
                    start,
                    end,
                },
            );
        }
        Ok(Self {
            tensors,
            data: &bytes[header_end..],
        })
    }

    fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        let count = info.shape[0].checked_mul(info.shape[1]).ok_or_else(|| {
            Error::InvalidFormat(format!("adapter tensor `{name}` shape overflows"))
        })?;
        let byte_len = count.checked_mul(4).ok_or_else(|| {
            Error::InvalidFormat(format!("adapter tensor `{name}` byte length overflows"))
        })?;
        if info.end - info.start != byte_len {
            return Err(Error::InvalidFormat(format!(
                "adapter tensor `{name}` has {} bytes, expected {byte_len}",
                info.end - info.start
            )));
        }
        let mut values = Vec::with_capacity(count);
        for chunk in self.data[info.start..info.end].chunks_exact(4) {
            values.push(f32::from_le_bytes(chunk.try_into().map_err(|_| {
                Error::InvalidFormat(format!("adapter tensor `{name}` is not aligned F32 data"))
            })?));
        }
        Ok(values)
    }
}

/// Load an adapter from `adapter.json` and `adapter.safetensors` in `dir`.
pub fn load(dir: &Path) -> Result<LoraAdapter> {
    let manifest_path = dir.join("adapter.json");
    let bytes = std::fs::read(&manifest_path).map_err(|source| Error::Io {
        path: manifest_path.clone(),
        source,
    })?;
    let manifest: Manifest = serde_json::from_slice(&bytes)
        .map_err(|e| Error::Header(format!("{}: {e}", manifest_path.display())))?;
    if manifest.format != ADAPTER_FORMAT {
        return Err(Error::InvalidFormat(format!(
            "unsupported adapter format `{}`, expected `{ADAPTER_FORMAT}`",
            manifest.format
        )));
    }
    if manifest.r == 0 {
        return Err(Error::InvalidFormat(
            "adapter manifest rank must be nonzero".into(),
        ));
    }

    let safetensors_path = dir.join("adapter.safetensors");
    let bytes = std::fs::read(&safetensors_path).map_err(|source| Error::Io {
        path: safetensors_path.clone(),
        source,
    })?;
    let tensors = SafeTensors::parse(&bytes)?;
    let mut targets = Vec::with_capacity(manifest.targets.len());
    for target in manifest.targets {
        if target.rank == 0 {
            return Err(Error::InvalidFormat(format!(
                "adapter target `{}` has rank zero",
                target.tensor
            )));
        }
        let a = tensors.f32(&target.lora_a)?;
        let b = tensors.f32(&target.lora_b)?;
        let a_info = tensors
            .tensors
            .get(&target.lora_a)
            .ok_or_else(|| Error::MissingTensor(target.lora_a.clone()))?;
        let b_info = tensors
            .tensors
            .get(&target.lora_b)
            .ok_or_else(|| Error::MissingTensor(target.lora_b.clone()))?;
        if a_info.shape[0] != target.rank {
            return Err(Error::InvalidFormat(format!(
                "adapter target `{}` has A rank {}, manifest says {}",
                target.tensor, a_info.shape[0], target.rank
            )));
        }
        if b_info.shape[1] != target.rank {
            return Err(Error::InvalidFormat(format!(
                "adapter target `{}` has B rank {}, manifest says {}",
                target.tensor, b_info.shape[1], target.rank
            )));
        }
        if a.len() != a_info.shape[0] * a_info.shape[1]
            || b.len() != b_info.shape[0] * b_info.shape[1]
        {
            return Err(Error::InvalidFormat(format!(
                "adapter target `{}` factor lengths do not match their shapes",
                target.tensor
            )));
        }
        targets.push(LoraTarget {
            tensor: target.tensor,
            rank: target.rank,
            alpha: target.alpha,
            a,
            b,
            in_features: a_info.shape[1],
            out_features: b_info.shape[0],
        });
    }
    Ok(LoraAdapter {
        targets,
        alpha: manifest.alpha,
        r: manifest.r,
        base_model: manifest.base_model,
    })
}

/// One engine projection that can receive a LoRA update.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraSlot {
    /// `attn.wq_du.weight`
    Wq,
    /// `attn.wk_dv.weight`
    Wk,
    /// `attn.wv_dv.weight`
    Wv,
    /// `attn.wo_ud.weight`
    Wo,
    /// `attn.wr_du.weight`
    Wr,
    /// `attn.gate_attn.weight`
    GateAttn,
    /// `mlp.gate.weight`
    Router,
}

/// Map a source-model tensor name to its layer and engine projection slot.
///
/// The explicit mapping is:
///
/// - `model.llm.layers.<L>.attn.wq_du.weight` -> `LayerW::wq`
/// - `model.llm.layers.<L>.attn.wk_dv.weight` -> `LayerW::wk`
/// - `model.llm.layers.<L>.attn.wv_dv.weight` -> `LayerW::wv`
/// - `model.llm.layers.<L>.attn.wo_ud.weight` -> `LayerW::wo`
/// - `model.llm.layers.<L>.attn.wr_du.weight` -> `LayerW::wr`
/// - `model.llm.layers.<L>.attn.gate_attn.weight` -> `LayerW::gate_attn`
/// - `model.llm.layers.<L>.mlp.gate.weight` -> `LayerW::router`
pub fn map_target(tensor: &str) -> Result<Option<(usize, LoraSlot)>> {
    let rest = tensor
        .strip_prefix("model.llm.layers.")
        .ok_or_else(|| Error::InvalidFormat(format!("unsupported LoRA target `{tensor}`")))?;
    let (layer_text, tail) = rest
        .split_once('.')
        .ok_or_else(|| Error::InvalidFormat(format!("invalid LoRA target `{tensor}`")))?;
    let layer = layer_text
        .parse::<usize>()
        .map_err(|_| Error::InvalidFormat(format!("invalid LoRA layer in `{tensor}`")))?;
    let slot = match tail {
        "attn.wq_du.weight" => LoraSlot::Wq,
        "attn.wk_dv.weight" => LoraSlot::Wk,
        "attn.wv_dv.weight" => LoraSlot::Wv,
        "attn.wo_ud.weight" => LoraSlot::Wo,
        "attn.wr_du.weight" => LoraSlot::Wr,
        "attn.gate_attn.weight" => LoraSlot::GateAttn,
        "mlp.gate.weight" => LoraSlot::Router,
        _ => {
            return Err(Error::InvalidFormat(format!(
                "unsupported LoRA target `{tensor}`"
            )));
        }
    };
    Ok(Some((layer, slot)))
}

thread_local! {
    static LORA_AX: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// A projection with one LoRA delta applied after the base projection.
///
/// The low-rank intermediate is kept in thread-local scratch storage, so a call
/// allocates only the returned output vector. The base matrix may be quantized;
/// the LoRA delta is therefore applied to its decoded output, exactly as
/// `base.project(x) + scale * B @ (A @ x)`.
pub struct LoraProject<'a> {
    inner: Box<dyn Project + 'a>,
    adapter: Arc<LoraAdapter>,
    target_index: usize,
}

impl<'a> LoraProject<'a> {
    /// Wrap `inner` with the selected target from `adapter`.
    pub fn new(
        inner: Box<dyn Project + 'a>,
        adapter: Arc<LoraAdapter>,
        target_index: usize,
    ) -> Self {
        Self {
            inner,
            adapter,
            target_index,
        }
    }

    /// Consume the wrapper and return the base projection plus the adapter
    /// bookkeeping. Used by [`unwrap_project`] to invert [`wrap_project`].
    pub fn into_inner(self) -> (Box<dyn Project + 'a>, Arc<LoraAdapter>, usize) {
        (self.inner, self.adapter, self.target_index)
    }

    /// Try to recover a `LoraProject` from a boxed `dyn Project`. On failure
    /// the original box is returned back so the caller can restore it.
    fn try_from_boxed(boxed: Box<dyn Project + 'a>) -> Result<Self, Box<dyn Project + 'a>> {
        // `Project` has no `Any`, so identify the wrapper through the private
        // marker: only LoraProject answers true to `is_lora_wrapper`.
        if boxed.is_lora_wrapper() {
            // SAFETY: `is_lora_wrapper` is overridden to `true` only by
            // `LoraProject`, so the fat pointer's data pointer really is a
            // `LoraProject`; reconstruct the typed box from the raw parts.
            let raw = Box::into_raw(boxed);
            // SAFETY: raw points to a LoraProject (see above).
            Ok(unsafe { *Box::from_raw(raw as *mut LoraProject<'a>) })
        } else {
            Err(boxed)
        }
    }
    fn target(&self) -> &LoraTarget {
        &self.adapter.targets[self.target_index]
    }

    fn scale(target: &LoraTarget) -> f32 {
        target.alpha / target.rank as f32
    }
}

impl Project for LoraProject<'_> {
    fn rows(&self) -> usize {
        self.inner.rows()
    }

    fn cols(&self) -> usize {
        self.inner.cols()
    }

    fn project(&self, x: &[f32]) -> Vec<f32> {
        let target = self.target();
        assert_eq!(x.len(), self.inner.cols());
        assert_eq!(target.in_features, self.inner.cols());
        assert_eq!(target.out_features, self.inner.rows());
        let scale = Self::scale(target);
        let mut out = self.inner.project(x);
        LORA_AX.with(|scratch| {
            let mut ax = scratch.borrow_mut();
            ax.resize(target.rank, 0.0);
            for (r, value) in ax.iter_mut().enumerate() {
                let row = &target.a[r * target.in_features..(r + 1) * target.in_features];
                *value = row.iter().zip(x).map(|(a, x)| a * x).sum();
            }
            for o in 0..target.out_features {
                let row = &target.b[o * target.rank..(o + 1) * target.rank];
                let delta = row.iter().zip(ax.iter()).map(|(b, x)| b * x).sum::<f32>() * scale;
                out[o] += delta;
            }
        });
        out
    }

    fn row(&self, i: usize) -> Vec<f32> {
        let target = self.target();
        assert_eq!(target.out_features, self.inner.rows());
        assert_eq!(target.in_features, self.inner.cols());
        let scale = Self::scale(target);
        let mut out = self.inner.row(i);
        let b_row = &target.b[i * target.rank..(i + 1) * target.rank];
        for (col, value) in out.iter_mut().enumerate() {
            let mut delta = 0.0;
            for k in 0..target.rank {
                delta += b_row[k] * target.a[k * target.in_features + col];
            }
            *value += scale * delta;
        }
        out
    }

    #[inline]
    fn is_lora_wrapper(&self) -> bool {
        true
    }
}

/// Replace a projection with a LoRA-wrapped projection while preserving its
/// existing lifetime.
pub(crate) fn wrap_project<'a>(
    project: &mut Box<dyn Project + 'a>,
    adapter: Arc<LoraAdapter>,
    target_index: usize,
) {
    let placeholder: Box<dyn Project + 'a> = Box::new(DenseMat {
        rows: 0,
        cols: 0,
        data: Vec::new(),
    });
    let inner = std::mem::replace(project, placeholder);
    *project = Box::new(LoraProject::new(inner, adapter, target_index));
}

/// Inverse of [`wrap_project`]: if `project` is a [`LoraProject`], replace it
/// with its base projection and return the base. When the box holds anything
/// else it is left untouched and `None` is returned.
pub(crate) fn unwrap_project<'a>(project: &mut Box<dyn Project + 'a>) -> Option<Box<dyn Project + 'a>> {
    let placeholder: Box<dyn Project + 'a> = Box::new(DenseMat {
        rows: 0,
        cols: 0,
        data: Vec::new(),
    });
    let taken = std::mem::replace(project, placeholder);
    match LoraProject::try_from_boxed(taken) {
        Ok(lora) => {
            let (inner, _adapter, _target_index) = lora.into_inner();
            Some(inner)
        }
        Err(not_a_wrapper) => {
            // Not a wrapper: restore the original box untouched.
            *project = not_a_wrapper;
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(name: &str) -> std::path::PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock before epoch")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("gochi-lora-{name}-{unique}"));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn safetensors_bytes(entries: &[(&str, &[usize], &[f32])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, values) in entries {
            let start = data.len();
            for value in *values {
                data.extend_from_slice(&value.to_le_bytes());
            }
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [start, data.len()]
                }),
            );
        }
        let header =
            serde_json::to_vec(&serde_json::Value::Object(header)).expect("serialize header");
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(&data);
        bytes
    }

    fn write_manifest(dir: &Path, manifest: &serde_json::Value) {
        std::fs::write(
            dir.join("adapter.json"),
            serde_json::to_vec_pretty(manifest).expect("serialize manifest"),
        )
        .expect("write manifest");
    }

    #[test]
    fn safetensors_header_parse() {
        let bytes = safetensors_bytes(&[("a", &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])]);
        let parsed = SafeTensors::parse(&bytes).expect("parse safetensors");
        assert_eq!(
            parsed.f32("a").expect("read tensor"),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
    }

    #[test]
    fn manifest_round_trip() {
        let dir = temp_dir("manifest");
        let tensor = "model.llm.layers.0.attn.wq_du.weight";
        write_manifest(
            &dir,
            &serde_json::json!({
                "format": ADAPTER_FORMAT,
                "base_model": "test/model",
                "alpha": 32.0,
                "r": 1,
                "targets": [{
                    "tensor": tensor,
                    "rank": 1,
                    "alpha": 2.0,
                    "lora_a": "lora.a",
                    "lora_b": "lora.b"
                }]
            }),
        );
        std::fs::write(
            dir.join("adapter.safetensors"),
            safetensors_bytes(&[
                ("lora.a", &[1, 2], &[1.0, 2.0]),
                ("lora.b", &[2, 1], &[3.0, 4.0]),
            ]),
        )
        .expect("write safetensors");

        let adapter = load(&dir).expect("load adapter");
        assert_eq!(adapter.base_model, "test/model");
        assert_eq!(adapter.targets.len(), 1);
        assert_eq!(adapter.targets[0].tensor, tensor);
        assert_eq!(adapter.targets[0].a, vec![1.0, 2.0]);
        assert_eq!(adapter.targets[0].b, vec![3.0, 4.0]);
        assert_eq!(
            map_target(tensor).expect("map target"),
            Some((0, LoraSlot::Wq))
        );
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn lora_project_matches_explicit_formula() {
        let base = DenseMat {
            rows: 2,
            cols: 2,
            data: vec![1.0, 2.0, 3.0, 4.0],
        };
        let adapter = Arc::new(LoraAdapter {
            targets: vec![LoraTarget {
                tensor: "model.llm.layers.0.attn.wq_du.weight".into(),
                rank: 1,
                alpha: 2.0,
                a: vec![1.0, 2.0],
                b: vec![3.0, 4.0],
                in_features: 2,
                out_features: 2,
            }],
            alpha: 2.0,
            r: 1,
            base_model: "test/model".into(),
        });
        let x = [1.0, 1.0];
        let base_y = base.project(&x);
        let project = LoraProject::new(Box::new(base), adapter, 0);
        let actual = project.project(&x);
        // Explicit: base + scale * B @ (A @ x), scale = 2 / 1.
        let ax = 1.0 * x[0] + 2.0 * x[1];
        let expected_explicit = vec![base_y[0] + 2.0 * (3.0 * ax), base_y[1] + 2.0 * (4.0 * ax)];
        assert_eq!(actual, expected_explicit);
        assert!((actual[0] - 21.0).abs() < 1e-4);
        assert!((actual[1] - 31.0).abs() < 1e-4);
    }
}

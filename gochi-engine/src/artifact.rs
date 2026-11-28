//! Memory-mapped loader for the `littlebit2-packed-v1` safetensors artifact.
//!
//! Layout of the source file (produced by the Kaggle kernel):
//! - `0..8`: little-endian u64 header length `H`
//! - `8..8+H`: JSON header `{"__metadata__": {...}, "tensor.name": {"dtype": "...", "shape": [...], "data_offsets": [a, b]}, ...}`
//! - `8+H..`: tensor payload, `data_offsets` relative to `8+H`
//!
//! All views are zero-copy over the `memmap2::Mmap`; every accessor validates
//! dtype/shape and returns typed slices.

use std::collections::BTreeMap;
use std::path::Path;

use memmap2::Mmap;

use crate::error::{Error, Result};

/// Raw safetensors tensor entry (after JSON parse).
#[derive(Debug, Clone, serde::Deserialize)]
pub struct TensorEntry {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: (u64, u64),
}

/// Memory-mapped artifact with a parsed tensor table.
pub struct LittleBitArtifact {
    map: Mmap,
    payload_start: u64,
    pub tensors: BTreeMap<String, TensorEntry>,
    /// Optional Zstd-compressed verbatim-tensor plane (see `repack_lossless`).
    pub lossless_blobs: BTreeMap<String, Vec<u8>>,
}

impl LittleBitArtifact {
    /// Open and parse an artifact, validating the safetensors header.
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)
            .map_err(|source| Error::Io { path: path.to_path_buf(), source })?;
        // SAFETY: read-only mapping of an immutable on-disk artifact; no writes occur.
        let map = unsafe { Mmap::map(&file) }
            .map_err(|source| Error::Io { path: path.to_path_buf(), source })?;
        if map.len() < 8 {
            return Err(Error::Header(format!("{}: file too short", path.display())));
        }
        let header_len = u64::from_le_bytes(map[0..8].try_into().expect("8 bytes")) as usize;
        let header_end = 8 + header_len;
        if header_end > map.len() {
            return Err(Error::Header(format!("{}: header length overrun", path.display())));
        }
        let header_json: serde_json::Value = serde_json::from_slice(&map[8..header_end])
            .map_err(|e| Error::Header(format!("{}: {e}", path.display())))?;
        let mut header = BTreeMap::new();
        for (name, value) in header_json.as_object().expect("header must be an object") {
            if name == "__metadata__" {
                continue;
            }
            let entry: TensorEntry = serde_json::from_value(value.clone())
                .map_err(|e| Error::Header(format!("{name}: {e}")))?;
            header.insert(name.clone(), entry);
        }
        let payload_start = header_end as u64;
        // Validate offsets fit inside the mapping.
        for (name, te) in &header {
            if te.dtype == "__metadata__" {
                continue;
            }
            let end = te.data_offsets.1;
            if payload_start + end > map.len() as u64 {
                return Err(Error::Header(format!(
                    "{}: tensor {} offsets overrun payload",
                    path.display(),
                    name
                )));
            }
        }
        Ok(Self {
            map,
            payload_start,
            tensors: header,
            lossless_blobs: BTreeMap::new(),
        })
    }

    fn view(&self, name: &str) -> Result<&TensorEntry> {
        self.tensors
            .get(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))
    }

    fn bytes(&self, name: &str) -> Result<&[u8]> {
        let te = self.view(name)?;
        if let Some(blob) = self.lossless_blobs.get(name) {
            return Ok(blob);
        }
        let s = self.payload_start as usize + te.data_offsets.0 as usize;
        let e = self.payload_start as usize + te.data_offsets.1 as usize;
        Ok(&self.map[s..e])
    }

    /// Raw I32 words of a packed binary factor (`*_packed`).
    pub fn packed_words(&self, name: &str) -> Result<&[u8]> {
        let te = self.view(name)?;
        if te.dtype != "I32" {
            return Err(Error::UnexpectedDtype(name.to_string(), te.dtype.clone()));
        }
        self.bytes(name)
    }

    /// BF16 scale vector contents (`u1`/`u2`/`v1`/`v2`) as raw little-endian halves.
    pub fn bf16_bytes(&self, name: &str) -> Result<&[u8]> {
        let te = self.view(name)?;
        if te.dtype != "BF16" {
            return Err(Error::UnexpectedDtype(name.to_string(), te.dtype.clone()));
        }
        self.bytes(name)
    }

    /// Raw F32 tensor contents as a byte slice.
    pub fn f32_bytes(&self, name: &str) -> Result<&[u8]> {
        let te = self.view(name)?;
        if te.dtype != "F32" {
            return Err(Error::UnexpectedDtype(name.to_string(), te.dtype.clone()));
        }
        self.bytes(name)
    }

    /// Raw bytes of any tensor, regardless of dtype.
    pub fn shape_tensor_raw(&self, name: &str) -> Result<&[u8]> {
        self.bytes(name)
    }

    /// Raw bytes of an `I64` tensor as little-endian i64 values.
    pub fn i64_bytes(&self, name: &str) -> Result<Vec<i64>> {
        let te = self.view(name)?;
        if te.dtype != "I64" {
            return Err(Error::UnexpectedDtype(name.to_string(), te.dtype.clone()));
        }
        let raw = self.bytes(name)?;
        Ok(raw.as_chunks::<8>().0.iter().map(|b| i64::from_le_bytes(*b)).collect())
    }

    /// Read an `I64` shape tensor (`*_shape`) into `Vec<usize>`.
    pub fn shape_tensor(&self, name: &str) -> Result<Vec<usize>> {
        let te = self.view(name)?;
        if te.dtype != "I64" {
            return Err(Error::UnexpectedDtype(name.to_string(), te.dtype.clone()));
        }
        let bytes = self.bytes(name)?;
        Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|w| usize::try_from(i64::from_le_bytes(*w)).unwrap_or(0))
            .collect())
    }

    /// Shape of a tensor.
    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.view(name)?.shape.clone())
    }

    /// Enumerate all tensor names matching `suffix`.
    pub fn keys_with_suffix(&self, suffix: &str) -> Vec<String> {
        self.tensors
            .keys()
            .filter(|k| k.ends_with(suffix))
            .cloned()
            .collect()
    }

    /// Strip the trailing `.U_packed` / `.u1` / … suffix from a tensor name,
    /// yielding the logical weight name (e.g. `layers.0.mlp.down_proj.weight`).
    pub fn logical_name(tensor_key: &str) -> &str {
        for suffix in [".U_packed", ".V_packed", ".U_shape", ".V_shape", ".u1", ".u2", ".v1", ".v2"] {
            if let Some(stripped) = tensor_key.strip_suffix(suffix) {
                return stripped;
            }
        }
        tensor_key
    }
}

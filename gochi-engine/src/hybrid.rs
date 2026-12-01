//! Loader for the **hybrid multi-codec artifact** (`hybrid-*.safetensors[.zst]`).
//!
//! Layout produced by `kaggle/inkling-compress-v3`:
//! - `model.safetensors.index.json`: tensor name -> shard file name.
//! - `manifest.json`: per-source-tensor codec kind, original shape, byte counts.
//! - `hybrid-0000N.safetensors.zst`: zstd-22 compressed safetensors shards,
//!   optionally with a shared trained dictionary in `zstd.dict`.
//! - `mtp.safetensors.zst`: the compressed MTP draft head.
//!
//! ## Memory strategy (matters on a 16 GB Mac and on iPhone)
//!
//! Shards are **streamed** to a decompressed cache file once, then opened with
//! `mmap`, so tensor payloads stay file-backed instead of resident. Decompression
//! never holds a whole shard in RAM: it goes through an 8 MiB copy buffer and is
//! renamed into place atomically, so an interrupted run cannot leave a truncated
//! cache file that looks valid.
//!
//! Cache location: `$GOCHI_CACHE` if set, else `<artifact dir>/.decoded`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use memmap2::Mmap;

use crate::artifact::TensorEntry;
use crate::error::{Error, Result};

/// Per-source-tensor compression metadata from `manifest.json`.
#[derive(Debug, Clone, serde::Deserialize)]
pub struct TensorMeta {
    pub kind: String,
    pub shape: Vec<usize>,
    #[serde(default)]
    pub seconds: f64,
    #[serde(default)]
    pub bytes_after: u64,
    #[serde(default)]
    pub split_dim: Option<usize>,
    #[serde(default)]
    pub eff_bit_actual: Option<f64>,
    /// How intN expert codes are stored (`"packed"` or `"byte"`).
    #[serde(default)]
    pub code_layout: Option<String>,
    /// Values per intN scale/bias group.
    #[serde(default)]
    pub group: Option<usize>,
}

#[derive(Debug, Clone, serde::Deserialize)]
pub struct Manifest {
    pub source_model: String,
    pub strategy: String,
    #[serde(default)]
    pub expert_eff_bit: f64,
    #[serde(default)]
    pub residual_rank: usize,
    /// Default intN code layout for the artifact (`"packed"` or `"byte"`).
    #[serde(default)]
    pub code_layout: Option<String>,
    /// Default intN group size for the artifact.
    #[serde(default)]
    pub expert_group: Option<usize>,
    pub tensors: BTreeMap<String, TensorMeta>,
    pub totals: BTreeMap<String, serde_json::Value>,
}

/// One memory-mapped safetensors shard.
pub struct Shard {
    map: Mmap,
    payload_start: usize,
    pub tensors: BTreeMap<String, TensorEntry>,
}

impl Shard {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let map = unsafe { Mmap::map(&file) }.map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if map.len() < 8 {
            return Err(Error::Header(format!("{}: too short", path.display())));
        }
        let hlen = u64::from_le_bytes(map[0..8].try_into().unwrap_or([0; 8])) as usize;
        if 8 + hlen > map.len() {
            return Err(Error::Header(format!("{}: header length {hlen} overflows", path.display())));
        }
        let header: serde_json::Value = serde_json::from_slice(&map[8..8 + hlen])
            .map_err(|e| Error::Header(format!("{}: {e}", path.display())))?;
        let obj = header
            .as_object()
            .ok_or_else(|| Error::Header("shard header is not an object".into()))?;
        let mut tensors = BTreeMap::new();
        for (name, value) in obj {
            if name == "__metadata__" {
                continue;
            }
            let entry: TensorEntry = serde_json::from_value(value.clone())
                .map_err(|e| Error::Header(format!("{name}: {e}")))?;
            tensors.insert(name.clone(), entry);
        }
        Ok(Self {
            map,
            payload_start: 8 + hlen,
            tensors,
        })
    }

    fn bytes(&self, name: &str, entry: &TensorEntry) -> Result<&[u8]> {
        let (a, b) = entry.data_offsets;
        let start = self.payload_start + a as usize;
        let end = self.payload_start + b as usize;
        if end > self.map.len() || start > end {
            return Err(Error::InvalidFormat(format!(
                "tensor `{name}` data offsets {a}..{b} out of range"
            )));
        }
        Ok(&self.map[start..end])
    }
}

/// A hybrid artifact: many shards, one tensor namespace.
pub struct HybridArtifact {
    pub dir: PathBuf,
    shards: BTreeMap<String, Shard>,
    weight_map: BTreeMap<String, String>,
    pub manifest: Manifest,
}

impl HybridArtifact {
    /// Open an artifact directory, decompressing shards into the cache as needed.
    pub fn open(dir: &Path) -> Result<Self> {
        let index_path = dir.join("model.safetensors.index.json");
        let index: serde_json::Value = serde_json::from_reader(
            File::open(&index_path).map_err(|source| Error::Io {
                path: index_path.clone(),
                source,
            })?,
        )
        .map_err(|e| Error::Header(format!("index: {e}")))?;
        let mut weight_map = BTreeMap::new();
        for (k, v) in index["weight_map"]
            .as_object()
            .ok_or_else(|| Error::Header("index has no weight_map".into()))?
        {
            weight_map.insert(
                k.clone(),
                v.as_str()
                    .ok_or_else(|| Error::Header(format!("weight_map[{k}] is not a string")))?
                    .to_string(),
            );
        }
        let manifest_path = dir.join("manifest.json");
        let manifest: Manifest = serde_json::from_reader(
            File::open(&manifest_path).map_err(|source| Error::Io {
                path: manifest_path.clone(),
                source,
            })?,
        )
        .map_err(|e| Error::Header(format!("manifest: {e}")))?;

        let dict_path = dir.join("zstd.dict");
        let dict = if dict_path.exists() {
            Some(std::fs::read(&dict_path).map_err(|source| Error::Io {
                path: dict_path.clone(),
                source,
            })?)
        } else {
            None
        };

        let mut files: Vec<String> = weight_map.values().cloned().collect();
        files.sort();
        files.dedup();
        let mut shards = BTreeMap::new();
        for file in files {
            let path = dir.join(&file);
            let decoded = if file.ends_with(".zst") {
                Self::ensure_decoded(dir, &path, dict.as_deref())?
            } else {
                path
            };
            shards.insert(file, Shard::open(&decoded)?);
        }
        Ok(Self {
            dir: dir.to_path_buf(),
            shards,
            weight_map,
            manifest,
        })
    }

    /// Decompress `path` into the cache once and return the cached file path.
    fn ensure_decoded(dir: &Path, path: &Path, dict: Option<&[u8]>) -> Result<PathBuf> {
        let cache_dir = std::env::var_os("GOCHI_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|| dir.join(".decoded"));
        std::fs::create_dir_all(&cache_dir).map_err(|source| Error::Io {
            path: cache_dir.clone(),
            source,
        })?;
        let stem = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| Error::Header("bad shard file name".into()))?
            .trim_end_matches(".zst")
            .to_string();
        let compressed_len = path.metadata().map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?.len();
        let out = cache_dir.join(format!("{stem}.{compressed_len}"));
        if out.exists() {
            return Ok(out);
        }
        let tmp = cache_dir.join(format!("{stem}.{compressed_len}.partial"));
        let reader = BufReader::with_capacity(
            8 << 20,
            File::open(path).map_err(|source| Error::Io {
                path: path.to_path_buf(),
                source,
            })?,
        );
        // `with_dictionary` (unlike `new`) adds no extra BufReader, so using it
        // for both branches keeps one concrete decoder type; an empty dictionary
        // is equivalent to no dictionary.
        let mut decoder = zstd::stream::read::Decoder::with_dictionary(reader, dict.unwrap_or(&[]))?;
        let mut writer = BufWriter::with_capacity(
            8 << 20,
            File::create(&tmp).map_err(|source| Error::Io {
                path: tmp.clone(),
                source,
            })?,
        );
        std::io::copy(&mut decoder, &mut writer)?;
        // Tail padding: the intN NEON kernel does one unaligned u32 load per
        // 8 codes, which can read up to 3 bytes past a tensor's end (masked
        // lanes never use them). Zero-fill keeps those loads inside the mmap.
        std::io::Write::write_all(&mut writer, &[0u8; 8])?;
        writer.flush()?;
        drop(writer);
        std::fs::rename(&tmp, &out).map_err(|source| Error::Io {
            path: out.clone(),
            source,
        })?;
        Ok(out)
    }

    /// Load the MTP (multi-token prediction) draft head.
    ///
    /// The compressor ships it as `mtp.safetensors.zst`, compressed with the
    /// SAME trained zstd dictionary as the shards, so `zstd.dict` next to it
    /// is required to decompress.  Returns the decompressed safetensors
    /// path; the caller reads the tensors from it.
    pub fn mtp_path(&self) -> Result<PathBuf> {
        let path = self.dir.join("mtp.safetensors.zst");
        if !path.is_file() {
            return Err(Error::MissingTensor("mtp.safetensors.zst".into()));
        }
        let dict_path = self.dir.join("zstd.dict");
        let dict = if dict_path.exists() {
            Some(std::fs::read(&dict_path).map_err(|source| Error::Io {
                path: dict_path.clone(),
                source,
            })?)
        } else {
            None
        };
        Self::ensure_decoded(&self.dir, &path, dict.as_deref())
    }

    /// True when `name` exists in any shard (or is a manifest source tensor whose
    /// pieces exist).
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
            || self.manifest.tensors.contains_key(name)
            || self.weight_map.keys().any(|k| k.starts_with(name) && k[name.len()..].starts_with('.'))
    }

    fn locate(&self, name: &str) -> Result<(&Shard, &TensorEntry)> {
        let file = self
            .weight_map
            .get(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        let shard = self
            .shards
            .get(file)
            .ok_or_else(|| Error::InvalidFormat(format!("shard `{file}` not loaded")))?;
        let entry = shard
            .tensors
            .get(name)
            .ok_or_else(|| Error::MissingTensor(name.to_string()))?;
        Ok((shard, entry))
    }

    /// Raw tensor bytes (zero-copy over the mmap).
    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        if self.weight_map.contains_key(name) {
            let (shard, entry) = self.locate(name)?;
            return shard.bytes(name, entry);
        }
        // A manifest source name `S`: pieces live at `S.weight`, `S.weight_scale`, ...
        // but callers pass e.g. `S.weight` already; try both.
        for piece in [name.to_string(), format!("{name}.weight")] {
            if self.weight_map.contains_key(&piece) {
                let (shard, entry) = self.locate(&piece)?;
                return shard.bytes(&piece, entry);
            }
        }
        // v4 stores NVFP4 pieces as `<source>.weight.weight` when the source name
        // already ends in `.weight`; try the doubled suffix too.
        for piece in [format!("{name}.weight"), name.trim_end_matches(".weight").to_string()] {
            if self.weight_map.contains_key(&piece) {
                let (shard, entry) = self.locate(&piece)?;
                return shard.bytes(&piece, entry);
            }
        }
        Err(Error::MissingTensor(name.to_string()))
    }

    /// Stored shape of a tensor (as written in the shard header).
    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        if self.weight_map.contains_key(name) {
            return Ok(self.locate(name)?.1.shape.clone());
        }
        for piece in [name.to_string(), format!("{name}.weight")] {
            if self.weight_map.contains_key(&piece) {
                return Ok(self.locate(&piece)?.1.shape.clone());
            }
        }
        let doubled = format!("{name}.weight");
        if self.weight_map.contains_key(&doubled) {
            return Ok(self.locate(&doubled)?.1.shape.clone());
        }
        Err(Error::MissingTensor(name.to_string()))
    }

    /// Stored dtype string (`BF16`, `I32`, `F8_E4M3`, ...).
    pub fn dtype(&self, name: &str) -> Result<String> {
        Ok(self.locate(name)?.1.dtype.clone())
    }

    /// Original (pre-quantization) shape of a source tensor, from the manifest.
    #[must_use]
    pub fn original_shape(&self, name: &str) -> Option<&[usize]> {
        self.manifest.tensors.get(name).map(|m| m.shape.as_slice())
    }

    /// Codec kind of a source tensor (`matrix2d`, `nvfp4_experts`, `verbatim`, ...).
    #[must_use]
    pub fn kind(&self, name: &str) -> Option<&str> {
        self.manifest.tensors.get(name).map(|m| m.kind.as_str())
    }

    /// All tensor names with the given suffix, sorted.
    #[must_use]
    pub fn keys_with_suffix(&self, suffix: &str) -> Vec<String> {
        self.weight_map
            .keys()
            .filter(|k| k.ends_with(suffix))
            .cloned()
            .collect()
    }

    /// Source tensor names recorded in the manifest (not the factor pieces).
    #[must_use]
    pub fn source_names(&self) -> Vec<String> {
        self.manifest.tensors.keys().cloned().collect()
    }

    /// Read a little-endian BF16 tensor as `Vec<bf16>`.
    pub fn bf16(&self, name: &str) -> Result<Vec<half::bf16>> {
        let raw = self.bytes(name)?;
        if raw.len() % 2 != 0 {
            return Err(Error::InvalidFormat(format!("{name}: odd BF16 byte length")));
        }
        Ok(raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::bf16::from_le_bytes(*b))
            .collect())
    }

    /// Read a little-endian F32 tensor as `Vec<f32>`.
    pub fn f32(&self, name: &str) -> Result<Vec<f32>> {
        let raw = self.bytes(name)?;
        if raw.len() % 4 != 0 {
            return Err(Error::InvalidFormat(format!("{name}: F32 byte length not multiple of 4")));
        }
        Ok(raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    /// Read an I64 tensor (e.g. `*_shape`) as `Vec<usize>`.
    pub fn i64_shape(&self, name: &str) -> Result<Vec<usize>> {
        let raw = self.bytes(name)?;
        Ok(raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u64::from_le_bytes(*b) as usize)
            .collect())
    }

    /// Total stored bytes across every tensor (the resident working set if all
    /// pages are touched).
    pub fn total_payload_bytes(&self) -> u64 {
        self.shards
            .values()
            .map(|s| {
                s.tensors
                    .values()
                    .map(|t| t.data_offsets.1 - t.data_offsets.0)
                    .sum::<u64>()
            })
            .sum()
    }
}

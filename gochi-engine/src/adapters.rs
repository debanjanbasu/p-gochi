//! Dynamic LoRA adapter registry for on-demand system-1 (jev) serving.
//!
//! The serve binary keeps the base model loaded once; adapters attach and
//! detach per request, routed by the `model` field:
//!
//! - `model: "inkling"`            -> base, no adapter
//! - `model: "inkling-jev"`        -> the system-1 adapter, attached on demand
//! - any adapter directory name    -> that adapter
//!
//! Adapters live in an `--adapter-dir` where each subdirectory holds one
//! `gochi-lora-v1` adapter (`adapter.json` + `adapter.safetensors`), as
//! emitted by the Kaggle LoRA kernel.
//!
//! Status: SKELETON — the registry and its API are fixed so `serve` can
//! route models; `Model::detach_adapter` lands with the model-path task.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};

/// One registered adapter: its name (route key) and directory.
#[derive(Debug, Clone)]
pub struct AdapterEntry {
    pub name: String,
    pub dir: PathBuf,
}

/// Disk-backed registry of adapters available for on-demand attach.
#[derive(Debug, Default)]
pub struct AdapterRegistry {
    entries: HashMap<String, AdapterEntry>,
}

impl AdapterRegistry {
    /// Scan `dir` for adapter subdirectories (those containing
    /// `adapter.json`). The directory name is the route key.
    pub fn scan(dir: &Path) -> Result<Self> {
        let mut entries = HashMap::new();
        let rd = std::fs::read_dir(dir)
            .map_err(|e| Error::InvalidFormat(format!("adapter dir {}: {e}", dir.display())))?;
        for item in rd {
            let item = item.map_err(|e| Error::InvalidFormat(format!("adapter dir: {e}")))?;
            let path = item.path();
            if path.is_dir() && path.join("adapter.json").is_file() {
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or_default()
                    .to_string();
                entries.insert(
                    name.clone(),
                    AdapterEntry {
                        name,
                        dir: path,
                    },
                );
            }
        }
        Ok(Self { entries })
    }

    /// Resolve a route key to an adapter. `"inkling"`-style bare base names
    /// (no adapter) return `Ok(None)`; unknown names error.
    pub fn resolve(&self, model: &str, base_names: &[&str]) -> Result<Option<&AdapterEntry>> {
        if base_names.contains(&model) {
            return Ok(None);
        }
        // `jev` is the canonical system-1 alias.
        let key = if model == "jev" { "jev" } else { model };
        self.entries
            .get(key)
            .map(Some)
            .ok_or_else(|| Error::InvalidFormat(format!("unknown model `{model}`")))
    }

    pub fn get(&self, name: &str) -> Option<&AdapterEntry> {
        self.entries.get(name)
    }

    pub fn names(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.entries.keys().map(String::as_str).collect();
        v.sort_unstable();
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_routes_base_and_adapter_names() {
        let reg = AdapterRegistry {
            entries: [(
                "jev".to_string(),
                AdapterEntry {
                    name: "jev".into(),
                    dir: PathBuf::from("/tmp/jev"),
                },
            )]
            .into_iter()
            .collect(),
        };
        assert!(reg.resolve("inkling", &["inkling"]).unwrap().is_none());
        assert!(reg.resolve("jev", &["inkling"]).unwrap().is_some());
        assert!(reg.resolve("nope", &["inkling"]).is_err());
    }
    #[test]
    fn scan_picks_adapter_dirs_only() {
        let root = std::env::temp_dir().join(format!(
            "gochi-adapter-scan-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let jev = root.join("jev");
        let other = root.join("other");
        let not_adapter = root.join("notes");
        std::fs::create_dir_all(&jev).unwrap();
        std::fs::create_dir_all(&other).unwrap();
        std::fs::create_dir_all(&not_adapter).unwrap();
        std::fs::write(jev.join("adapter.json"), "{}").unwrap();
        std::fs::write(other.join("adapter.json"), "{}").unwrap();
        std::fs::write(not_adapter.join("readme.txt"), "hi").unwrap();

        let reg = AdapterRegistry::scan(&root).unwrap();
        let mut names = reg.names();
        names.sort_unstable();
        assert_eq!(names, ["jev", "other"]);
        assert_eq!(reg.get("jev").unwrap().dir, jev);
        assert!(reg.get("notes").is_none());
        assert!(reg.resolve("jev", &["inkling"]).unwrap().is_some());
        assert!(reg.resolve("inkling", &["inkling"]).unwrap().is_none());
        assert!(reg.resolve("notes", &["inkling"]).is_err());

        std::fs::remove_dir_all(&root).unwrap();
    }
}

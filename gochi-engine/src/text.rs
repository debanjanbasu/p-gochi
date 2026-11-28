//! Tokenization via the artifact's own `tokenizer.json`.
//!
//! Using the HuggingFace `tokenizers` crate (rather than a hand-written BPE)
//! means the engine's token stream matches the reference implementation
//! exactly, including added/special tokens and the pre-tokenizer regex — a
//! mismatch here would silently degrade every generation.

use std::path::Path;

use tokenizers::Tokenizer;

use crate::error::{Error, Result};

/// The model tokenizer plus the special ids the driver needs.
pub struct Text {
    tokenizer: Tokenizer,
    pub eos_id: Option<u32>,
    pub pad_id: Option<u32>,
}

impl Text {
    /// Load `<artifact dir>/tokenizer.json` and read the eos/pad ids from
    /// `generation_config.json`/`config.json` when present.
    pub fn open(dir: &Path) -> Result<Self> {
        let path = dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&path).map_err(|e| {
            Error::InvalidFormat(format!("{}: {e}", path.display()))
        })?;
        let eos_id = read_special_id(dir, "eos_token_id");
        let pad_id = read_special_id(dir, "pad_token_id");
        Ok(Self {
            tokenizer,
            eos_id,
            pad_id,
        })
    }

    /// Encode text into token ids (no special tokens added; the chat template
    /// is the caller's business).
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| Error::Decode(format!("tokenize: {e}")))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Decode token ids back into text, skipping special tokens.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, true)
            .map_err(|e| Error::Decode(format!("detokenize: {e}")))
    }

    /// Decode a single newly generated token for streaming output.
    pub fn decode_one(&self, id: u32) -> Result<String> {
        self.decode(&[id])
    }

    /// Vocabulary size reported by the tokenizer.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }
}

/// Read an integer special-token id from the artifact configs.
fn read_special_id(dir: &Path, key: &str) -> Option<u32> {
    for file in ["generation_config.json", "config.json"] {
        let path = dir.join(file);
        if let Ok(text) = std::fs::read_to_string(&path) {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) {
                if let Some(v) = value.get(key).and_then(serde_json::Value::as_u64) {
                    return u32::try_from(v).ok();
                }
            }
        }
    }
    None
}

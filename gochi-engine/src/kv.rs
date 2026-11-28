//! GQA key/value cache for the text stack.
//!
//! Layout per layer: two contiguous `[max_tokens, kv_heads * head_dim]` f32
//! planes. A plane is allocated on first use and grows geometrically, so a
//! short prompt never pays for the maximum context.
//!
//! The cache is per *layer index*, not per *layer pass*: Inkling-2-Mini loops
//! its 12-layer core three times, and each pass attends to the tokens already
//! written by the previous pass. The pass driver decides when to advance
//! [`KvCache::len`]; this type only stores and serves the vectors.

/// One layer's K and V planes.
#[derive(Debug, Clone)]
pub struct LayerKv {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    /// Tokens currently stored.
    pub len: usize,
    capacity: usize,
    width: usize,
}

impl LayerKv {
    #[must_use]
    pub fn new(width: usize) -> Self {
        Self {
            k: Vec::new(),
            v: Vec::new(),
            len: 0,
            capacity: 0,
            width,
        }
    }

    fn reserve(&mut self, tokens: usize) {
        if tokens <= self.capacity {
            return;
        }
        let mut cap = self.capacity.max(256);
        while cap < tokens {
            cap *= 2;
        }
        self.k.resize(cap * self.width, 0.0);
        self.v.resize(cap * self.width, 0.0);
        self.capacity = cap;
    }

    /// Append one token's K and V vectors (each of length `width`).
    pub fn push(&mut self, k: &[f32], v: &[f32]) {
        debug_assert_eq!(k.len(), self.width);
        debug_assert_eq!(v.len(), self.width);
        self.reserve(self.len + 1);
        let off = self.len * self.width;
        self.k[off..off + self.width].copy_from_slice(k);
        self.v[off..off + self.width].copy_from_slice(v);
        self.len += 1;
    }

    /// K rows `[0, len)` as a flat slice.
    #[must_use]
    pub fn keys(&self) -> &[f32] {
        &self.k[..self.len * self.width]
    }

    /// V rows `[0, len)` as a flat slice.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.v[..self.len * self.width]
    }

    /// Drop the last `n` tokens (speculative-decoding rollback).
    pub fn truncate(&mut self, len: usize) {
        debug_assert!(len <= self.len);
        self.len = len;
    }

    /// Forget everything (new conversation).
    pub fn clear(&mut self) {
        self.len = 0;
    }
}

/// Whole-model cache: one [`LayerKv`] per text layer.
#[derive(Debug, Clone)]
pub struct KvCache {
    pub layers: Vec<LayerKv>,
}

impl KvCache {
    #[must_use]
    pub fn new(layers: usize, kv_heads: usize, head_dim: usize) -> Self {
        let width = kv_heads * head_dim;
        Self {
            layers: (0..layers).map(|_| LayerKv::new(width)).collect(),
        }
    }

    /// Tokens in the cache (all layers advance together).
    #[must_use]
    pub fn len(&self) -> usize {
        self.layers.first().map_or(0, |l| l.len)
    }

    /// True when no token is cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Roll every layer back to `len` tokens after rejecting drafted tokens.
    pub fn truncate(&mut self, len: usize) {
        for l in &mut self.layers {
            l.truncate(len);
        }
    }

    /// Total resident floats, for memory reporting.
    #[must_use]
    pub fn allocated_floats(&self) -> usize {
        self.layers.iter().map(|l| l.k.len() + l.v.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_serves_and_truncates() {
        let mut kv = LayerKv::new(4);
        kv.push(&[1.0, 2.0, 3.0, 4.0], &[5.0, 6.0, 7.0, 8.0]);
        kv.push(&[9.0, 10.0, 11.0, 12.0], &[13.0, 14.0, 15.0, 16.0]);
        assert_eq!(kv.len, 2);
        assert_eq!(kv.keys()[4], 9.0);
        assert_eq!(kv.values()[7], 16.0);
        kv.truncate(1);
        assert_eq!(kv.len, 1);
        assert_eq!(kv.keys().len(), 4);
    }

    #[test]
    fn grows_geometrically_beyond_initial_capacity() {
        let mut kv = LayerKv::new(8);
        for i in 0..600 {
            kv.push(&vec![i as f32; 8], &vec![0.0; 8]);
        }
        assert_eq!(kv.len, 600);
        assert_eq!(kv.keys()[599 * 8], 599.0);
    }

    #[test]
    fn model_cache_rolls_back_all_layers() {
        let mut cache = KvCache::new(3, 2, 2);
        for l in &mut cache.layers {
            l.push(&[1.0; 4], &[2.0; 4]);
            l.push(&[3.0; 4], &[4.0; 4]);
        }
        assert_eq!(cache.len(), 2);
        cache.truncate(1);
        assert_eq!(cache.len(), 1);
        assert!(cache.layers.iter().all(|l| l.len == 1));
    }
}

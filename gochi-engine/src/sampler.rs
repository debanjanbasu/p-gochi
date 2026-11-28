//! Logits sampling: greedy, temperature, top-k, top-p, and repetition penalty.
//!
//! No external RNG dependency: a small xorshift64* generator keeps the engine
//! reproducible across platforms (same seed, same token stream), which matters
//! for golden tests against the reference implementation.

/// Sampling controls for one generation run.
#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    /// `<= 0` selects greedy argmax (no randomness at all).
    pub temperature: f32,
    /// Keep only the k largest logits; `0` disables.
    pub top_k: usize,
    /// Nucleus threshold in `(0, 1]`; `1.0` disables.
    pub top_p: f32,
    /// `1.0` disables. Applied to tokens already present in the context.
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed: 0x5eed_1234,
        }
    }
}

/// Deterministic xorshift64* RNG.
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    #[must_use]
    pub fn new(seed: u64) -> Self {
        // Avoid the all-zero fixed point.
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }

    /// Next uniform `f32` in `[0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        // 24 random mantissa bits.
        ((v >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

/// Apply the repetition penalty in place over the whole vocabulary.
///
/// Follows the usual HF convention: divide positive logits by the penalty and
/// multiply negative ones, so the score always moves away from repetition.
pub fn apply_repetition_penalty(logits: &mut [f32], seen: &[bool], penalty: f32) {
    if (penalty - 1.0).abs() < f32::EPSILON {
        return;
    }
    for (i, l) in logits.iter_mut().enumerate() {
        if seen.get(i).copied().unwrap_or(false) {
            *l = if *l > 0.0 { *l / penalty } else { *l * penalty };
        }
    }
}

/// Sample one token from `logits`.
pub fn sample(logits: &[f32], cfg: &SamplingConfig, rng: &mut Rng) -> usize {
    if cfg.temperature <= 0.0 {
        return argmax(logits);
    }
    let scaled: Vec<f32> = logits.iter().map(|l| l / cfg.temperature).collect();
    let mut candidates: Vec<(usize, f32)> = if cfg.top_k > 0 && cfg.top_k < scaled.len() {
        let mut idx: Vec<usize> = (0..scaled.len()).collect();
        idx.select_nth_unstable_by(cfg.top_k, |a, b| {
            scaled[*b].partial_cmp(&scaled[*a]).unwrap_or(std::cmp::Ordering::Equal)
        });
        idx.truncate(cfg.top_k);
        idx.into_iter().map(|i| (i, scaled[i])).collect()
    } else {
        scaled.iter().copied().enumerate().collect()
    };
    candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let max = candidates[0].1;
    let mut probs: Vec<f32> = candidates.iter().map(|(_, l)| (l - max).exp()).collect();
    let total: f32 = probs.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return candidates[0].0;
    }
    for p in &mut probs {
        *p /= total;
    }
    if cfg.top_p < 1.0 {
        let mut cumulative = 0.0;
        let mut keep = candidates.len();
        for (i, p) in probs.iter().enumerate() {
            cumulative += *p;
            if cumulative >= cfg.top_p {
                keep = i + 1;
                break;
            }
        }
        candidates.truncate(keep);
        probs.truncate(keep);
        let renorm: f32 = probs.iter().sum();
        for p in &mut probs {
            *p /= renorm;
        }
    }
    let draw = rng.next_f32();
    let mut cumulative = 0.0;
    for ((id, _), p) in candidates.iter().zip(probs.iter()) {
        cumulative += *p;
        if draw < cumulative {
            return *id;
        }
    }
    candidates[0].0
}

/// Index of the largest logit (ties resolve to the lowest index).
#[must_use]
pub fn argmax(logits: &[f32]) -> usize {
    let mut best = 0;
    let mut best_v = f32::NEG_INFINITY;
    for (i, l) in logits.iter().enumerate() {
        if *l > best_v {
            best_v = *l;
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_is_argmax() {
        let logits = [0.1, 2.0, 1.5, -3.0];
        let cfg = SamplingConfig::default();
        let mut rng = Rng::new(1);
        assert_eq!(sample(&logits, &cfg, &mut rng), 1);
    }

    #[test]
    fn top_k_one_is_argmax_even_at_high_temperature() {
        let logits = [0.1, 2.0, 1.5, -3.0];
        let cfg = SamplingConfig {
            temperature: 5.0,
            top_k: 1,
            ..Default::default()
        };
        let mut rng = Rng::new(7);
        for _ in 0..8 {
            assert_eq!(sample(&logits, &cfg, &mut rng), 1);
        }
    }

    #[test]
    fn rng_is_deterministic_and_in_range() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            let x = a.next_f32();
            assert_eq!(x, b.next_f32());
            assert!((0.0..1.0).contains(&x));
        }
    }

    #[test]
    fn repetition_penalty_pushes_away_from_seen_tokens() {
        let mut logits = [1.0, -1.0, 0.5];
        apply_repetition_penalty(&mut logits, &[true, true, false], 2.0);
        assert!((logits[0] - 0.5).abs() < 1e-6);
        assert!((logits[1] + 2.0).abs() < 1e-6);
        assert!((logits[2] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn sampling_covers_only_allowed_tokens() {
        // With top_k = 2 only the two largest logits can ever be drawn.
        let logits = [0.0, 1.0, 2.0, 3.0];
        let cfg = SamplingConfig {
            temperature: 1.0,
            top_k: 2,
            top_p: 1.0,
            ..Default::default()
        };
        let mut rng = Rng::new(3);
        for _ in 0..64 {
            let t = sample(&logits, &cfg, &mut rng);
            assert!(t == 2 || t == 3, "drew {t}");
        }
    }
}

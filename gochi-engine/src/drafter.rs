//! MTP drafter for speculative decoding of Inkling-2-Mini.
//!
//! The published checkpoint ships `mtp.safetensors` — a multi-token
//! prediction head trained by Thinking Machines for this exact model. This
//! module wraps it as a semi-autoregressive block drafter, following the
//! nano-ai DSpark architecture:
//!
//! - The drafter attends to a bounded recent window (ring KV), not the full
//!   context — nano-ai measured full-context drafting as a net loss.
//! - Blocks are proposed in parallel rows and verified by the target model
//!   in one pass; rollback reuses the target's ring states (zero-cost).
//! - A hardware-aware confidence scheduler sets the block length from
//!   empirical per-depth acceptance rates, not a fitted estimate.
//! - An n-gram prompt-suffix drafter stands in front: zero cost when it
//!   hits, and it stands down when a degenerate cycle is detected.
//!
//! Status: SKELETON — types, scheduler, and the engine-facing trait are
//! fixed so the model path compiles; weight loading and the block forward
//! land in the drafter-weights task.

use crate::error::Result;

/// How many tokens one draft block proposes ahead of the target.
pub const DRAFT_DEPTH: usize = 4;

/// Ring KV size for the drafter (nano-ai: 2048 positions = 11 MiB).
pub const DRAFTER_RING: usize = 2048;

/// The drafter attends only to this many recent context positions.
pub const DRAFTER_WINDOW: usize = 1024;

/// One proposed block: tokens + per-depth confidence scores.
#[derive(Debug, Clone)]
pub struct DraftBlock {
    /// Proposed tokens, depth-major: `tokens[d]` continues after the target
    /// accepted depths `0..d`.
    pub tokens: Vec<u32>,
    /// Drafter confidence (top-prob margin) per depth, for the scheduler.
    pub scores: Vec<f32>,
}

/// Empirical per-depth acceptance ring, driving the block-length scheduler.
#[derive(Debug, Clone)]
pub struct AcceptanceHistory {
    /// `rings[d]` holds the last N accept/refuse outcomes at depth d.
    rings: [Vec<bool>; DRAFT_DEPTH],
    ring_cap: usize,
}

impl AcceptanceHistory {
    pub fn new(ring_cap: usize) -> Self {
        Self {
            rings: Default::default(),
            ring_cap,
        }
    }

    pub fn record(&mut self, depth: usize, accepted: bool) {
        let ring = &mut self.rings[depth.min(DRAFT_DEPTH - 1)];
        if ring.len() == self.ring_cap {
            ring.remove(0);
        }
        ring.push(accepted);
    }

    /// Empirical acceptance rate at `depth`; 0.0 with no evidence.
    pub fn rate(&self, depth: usize) -> f32 {
        let ring = &self.rings[depth.min(DRAFT_DEPTH - 1)];
        if ring.is_empty() {
            return 0.0;
        }
        ring.iter().filter(|a| **a).count() as f32 / ring.len() as f32
    }
}

/// Block-length scheduler: hardware-aware confidence prefix scheduling.
///
/// The block grows while the *empirical* acceptance rate at the next depth
/// is high enough to pay for its verify row; a depth-0 score margin below
/// `MIN_MARGIN` collapses the block to a single token (verify is then
/// nearly free).
pub struct BlockScheduler {
    history: AcceptanceHistory,
    /// Score margin under which the block collapses to depth 1.
    pub min_margin: f32,
    /// Empirical acceptance rate above which the next depth stays in.
    pub keep_threshold: f32,
}

impl BlockScheduler {
    pub fn new(history: AcceptanceHistory) -> Self {
        Self {
            history,
            min_margin: 0.5,
            keep_threshold: 0.35,
        }
    }

    /// How many tokens to draft this round.
    pub fn block_len(&self, first_score: f32) -> usize {
        if first_score < self.min_margin {
            return 1;
        }
        let mut len = 1;
        while len < DRAFT_DEPTH && self.history.rate(len) >= self.keep_threshold {
            len += 1;
        }
        len
    }

    pub fn history_mut(&mut self) -> &mut AcceptanceHistory {
        &mut self.history
    }

    pub fn history(&self) -> &AcceptanceHistory {
        &self.history
    }
}

/// N-gram prompt-suffix drafter: proposes the continuation that followed the
/// current suffix in the prompt itself. Zero cost, stands down on loops.
#[derive(Debug, Default)]
pub struct NGramDrafter {
    /// token -> the token that followed it, indexed by 2-gram key.
    table: std::collections::HashMap<(u32, u32), u32>,
    hits: usize,
    misses: usize,
    standing_down: bool,
}

impl NGramDrafter {
    /// Index the prompt once per request.
    pub fn index_prompt(&mut self, prompt: &[u32]) {
        self.table.clear();
        for w in prompt.windows(3) {
            self.table.insert((w[0], w[1]), w[2]);
        }
        self.standing_down = false;
    }

    /// One lookup; `None` when the 2-gram is unseen or standing down.
    pub fn propose(&mut self, last2: (u32, u32)) -> Option<u32> {
        if self.standing_down {
            return None;
        }
        match self.table.get(&last2) {
            Some(next) => {
                self.hits += 1;
                Some(*next)
            }
            None => {
                self.misses += 1;
                None
            }
        }
    }

    /// Stand down after a detected degenerate cycle so it cannot feed it.
    pub fn stand_down(&mut self) {
        self.standing_down = true;
    }

    pub fn hit_rate(&self) -> f32 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f32 / total as f32
        }
    }
}

/// The engine-facing drafter: wraps the MTP weights + scheduler + n-gram.
pub trait Draft: Send {
    /// Propose up to `block_len` tokens after `context_tail`.
    fn draft(&mut self, context_tail: &[u32], block_len: usize) -> Result<Option<DraftBlock>>;
    /// Record verify outcomes (per-depth accepted flags) after a round.
    fn record(&mut self, accepted: &[bool]);
}

/// Placeholder implementing the trait before the MTP weights load.
#[derive(Debug, Default)]
pub struct NGramOnly {
    pub ngram: NGramDrafter,
}

impl Draft for NGramOnly {
    fn draft(&mut self, _context_tail: &[u32], block_len: usize) -> Result<Option<DraftBlock>> {
        if block_len == 0 {
            return Ok(None);
        }
        // Single-token n-gram proposals only until MTP weights land.
        Ok(None)
    }

    fn record(&mut self, _accepted: &[bool]) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduler_collapses_on_low_margin() {
        let mut s = BlockScheduler::new(AcceptanceHistory::new(32));
        assert_eq!(s.block_len(0.2), 1);
        assert_eq!(s.block_len(0.9), 1); // no empirical evidence yet
    }

    #[test]
    fn scheduler_grows_on_empirical_acceptance() {
        let mut s = BlockScheduler::new(AcceptanceHistory::new(32));
        for _ in 0..8 {
            s.history_mut().record(1, true);
            s.history_mut().record(2, true);
        }
        assert_eq!(s.block_len(0.9), 3);
    }

    #[test]
    fn ngram_proposes_and_stands_down() {
        let mut n = NGramDrafter::default();
        n.index_prompt(&[1, 2, 3, 4, 5]);
        assert_eq!(n.propose((1, 2)), Some(3));
        n.stand_down();
        assert_eq!(n.propose((3, 4)), None);
    }
}

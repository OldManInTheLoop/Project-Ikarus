//! CPU-only, per-request proposals. Only the target model may confirm tokens.
//!
//! Store one instance per live request generation, never per physical slot.
//! Append the prompt and each confirmed token (including the pending anchor)
//! exactly once. A rejected draft or cancelled step must never be appended.
//! Drop on release. Rebuild from the confirmed prefix on a branch or rewind.
use std::collections::HashMap;

pub const MAX_TOKENS: usize = 262_144;
pub const MAX_DRAFTS: usize = 7;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidLimit,
    Position { expected: usize, actual: usize },
    ContextFull,
}

/// Four most recent exclusive end positions per exact key, newest first.
/// End zero is unused. Only positions with a known continuation are indexed.
#[derive(Default)]
struct Ring([u32; 4]);

pub struct Lookup {
    limit: usize,
    history: Vec<u32>,
    index: HashMap<[u32; 4], Ring>,
}

/// Diagnostics for minimum-match policies. Source is the exclusive end of
/// the earlier match and the first index of the proposed continuation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Proposal<'a> {
    pub source: usize,
    pub matched: usize,
    pub drafts: &'a [u32],
}

impl Lookup {
    pub fn new(max_tokens: usize) -> Result<Self, Error> {
        if !(1..=MAX_TOKENS).contains(&max_tokens) {
            return Err(Error::InvalidLimit);
        }
        Ok(Self {
            limit: max_tokens,
            history: Vec::new(),
            index: HashMap::new(),
        })
    }

    pub fn confirmed_len(&self) -> usize {
        self.history.len()
    }

    pub fn anchor(&self) -> Option<u32> {
        self.history.last().copied()
    }

    /// Check the entire range before changing anything. The caller supplies
    /// the absolute offset of the first confirmed token in this slice.
    pub fn append(&mut self, first: usize, confirmed: &[u32]) -> Result<(), Error> {
        let expected = self.confirmed_len();
        if first != expected {
            return Err(Error::Position {
                expected,
                actual: first,
            });
        }
        if confirmed.len() > self.limit - first {
            return Err(Error::ContextFull);
        }
        self.history.extend_from_slice(confirmed);
        for end in first.max(4)..self.confirmed_len() {
            let key: [u32; 4] = self.history[end - 4..end].try_into().unwrap();
            let ring = &mut self.index.entry(key).or_default().0;
            ring.rotate_right(1);
            ring[0] = end as u32;
        }
        Ok(())
    }

    /// Borrow drafts without the anchor. The caller limits the budget further
    /// for generation length, EOS policy, backpressure and shared verify rows.
    pub fn propose(&self, max_drafts: usize) -> &[u32] {
        self.proposal(max_drafts).map_or(&[], |p| p.drafts)
    }

    /// Match the CUDA-style reference replay: skip distances below four,
    /// compare up to 16 tokens, prefer the most recent equally long match
    /// unless it offers fewer than eight known continuation tokens.
    pub fn proposal(&self, max_drafts: usize) -> Option<Proposal<'_>> {
        let n = self.confirmed_len();
        let cap = max_drafts.min(MAX_DRAFTS).min(self.limit - n);
        if cap == 0 || n < 8 {
            return None;
        }
        let key: &[u32; 4] = self.history[n - 4..].try_into().unwrap();
        let mut best = None;
        for &pos in &self.index.get(key)?.0 {
            let end = pos as usize;
            if end == 0 || n - end < 4 {
                continue;
            }
            let mut matched = 4;
            while matched < 16
                && matched < end
                && self.history[end - 1 - matched] == self.history[n - 1 - matched]
            {
                matched += 1;
            }
            if best.is_none_or(|p: Proposal<'_>| {
                matched > p.matched || (matched == p.matched && n - p.source < 8)
            }) {
                best = Some(Proposal {
                    source: end,
                    matched,
                    drafts: &self.history[end..n.min(end + cap)],
                });
            }
        }
        best
    }
}

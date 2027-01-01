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
    cursor: Option<(usize, usize)>,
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
            cursor: None,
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

    /// Remember the source of a matched proposal so contiguous copies stay locked
    /// even when repeated 4-grams evict earlier entries from the 4-slot ring.
    pub fn set_cursor(&mut self, source: usize) {
        self.cursor = Some((source, self.confirmed_len()));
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
        let mut consider = |end: usize| {
            if end < 4 || end >= n || n - end < 4 {
                return;
            }
            if &self.history[end - 4..end] != key {
                return;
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
        };
        if let Some((prev_src, prev_n)) = self.cursor {
            if n > prev_n {
                consider(prev_src + (n - prev_n));
            }
        }
        if let Some(ring) = self.index.get(key) {
            for &pos in &ring.0 {
                consider(pos as usize);
            }
        }
        best
    }
}

#[cfg(test)]
mod cursor_tests {
    use super::*;

    #[test]
    fn cursor_stays_locked_across_evicted_repeated_blocks() {
        let mut l = Lookup::new(4096).unwrap();
        // 10 repeated blocks with identical 8-token header [100..108] and unique payload [1000 + i, 2000 + i].
        let mut prompt = Vec::new();
        for i in 0..10u32 {
            prompt.extend_from_slice(&[100, 101, 102, 103, 104, 105, 106, 107, 1000 + i, 2000 + i]);
        }
        l.append(0, &prompt).unwrap();
        // Start copying block 0: after matching unique [1000, 2000], lock cursor onto block 0 -> block 1.
        let base = l.confirmed_len();
        l.append(base, &[100, 101, 102, 103, 104, 105, 106, 107, 1000, 2000]).unwrap();
        let p0 = l.proposal(7).unwrap();
        assert_eq!(p0.source, 10);
        l.set_cursor(p0.source);
        // Advance through the repeated header of block 1 (evicted from 4-slot ring!): cursor must still propose 1001!
        let cur = l.confirmed_len();
        l.append(cur, &[100, 101, 102, 103, 104, 105, 106, 107]).unwrap();
        let p1 = l.proposal(7).unwrap();
        assert_eq!(p1.source, 18);
        assert_eq!(p1.drafts[0], 1001);
    }
}

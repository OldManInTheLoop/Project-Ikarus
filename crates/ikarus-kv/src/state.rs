//! Host backing store and transaction boundary shared by prefill, decode and verify.
use crate::{Error, GROUP_BYTES, Group, TOKEN_BYTES, Token};
use std::sync::atomic::{AtomicU64, Ordering};

pub const MAX_CONTEXT: usize = 262144;
pub const QSA_LAYERS: usize = 10;
pub const TOP_K: usize = 512;

fn layer_index(layer: usize) -> Result<usize, Error> {
    if layer >= 40 || layer % 4 != 3 {
        return Err(Error::InvalidLayer);
    }
    Ok(layer / 4)
}

// Never alias a retired slot, even after rollback, session replacement or pool sharing.
static SERIAL: AtomicU64 = AtomicU64::new(1);
fn serial() -> Result<u64, Error> {
    SERIAL
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
        .map_err(|_| Error::Budget)
}

#[derive(Default)]
struct History {
    data: Vec<Group>,
    ids: Vec<u64>,
    len: usize,
}

impl History {
    fn truncate(&mut self, n: usize) {
        // Partial blocks cannot expose discarded tokens and will get a fresh id on sealing.
        self.len = n;
        self.ids.truncate(n / 4);
        self.data.truncate(n.div_ceil(4));
        if !n.is_multiple_of(4) {
            self.data[n / 4].0[n % 4 * TOKEN_BYTES..].fill(0);
        }
    }

    fn push(&mut self, t: &Token) -> Result<(), Error> {
        let slot = self.len % 4;
        if slot == 0 {
            self.data.push(Group([0; GROUP_BYTES]));
        }
        if slot == 3 {
            self.ids.push(serial()?);
        }
        let offset = slot * TOKEN_BYTES;
        self.data[self.len / 4].0[offset..offset + TOKEN_BYTES].copy_from_slice(t.bytes());
        self.len += 1;
        Ok(())
    }
}

/// A single request owns its cache. S carries caller-owned recurrent/index state or a handle.
pub struct Sequence<S = ()> {
    streams: [History; QSA_LAYERS],
    visible: usize,
    limit: usize,
    state: S,
    generation: u64,
}

impl<S> Sequence<S> {
    /// Exact logical backing bytes including sealed-block identities. Excludes S and allocator.
    pub fn bytes_for(limit: usize) -> Result<usize, Error> {
        if !(1..=MAX_CONTEXT).contains(&limit) {
            return Err(Error::Budget);
        }
        Ok((limit.div_ceil(4) * GROUP_BYTES + (limit / 4) * 8) * QSA_LAYERS)
    }
    pub fn new(limit: usize, budget: usize, state: S) -> Result<Self, Error> {
        if Self::bytes_for(limit)? > budget {
            return Err(Error::Budget);
        }
        let mut streams: [History; QSA_LAYERS] = std::array::from_fn(|_| History::default());
        for h in &mut streams {
            h.data
                .try_reserve_exact(limit.div_ceil(4))
                .map_err(|_| Error::Budget)?;
            h.ids
                .try_reserve_exact(limit / 4)
                .map_err(|_| Error::Budget)?;
        }
        Ok(Self {
            streams,
            visible: 0,
            limit,
            state,
            generation: serial()?,
        })
    }
    pub fn visible(&self) -> usize {
        self.visible
    }
    pub fn state(&self) -> &S {
        &self.state
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Require the scheduler to present the intended generation and first position.
    pub fn begin(
        &mut self,
        generation: u64,
        start: usize,
        count: usize,
    ) -> Result<Batch<'_, S>, Error> {
        if self.generation != generation {
            return Err(Error::Stale);
        }
        if start != self.visible || count == 0 || count > self.limit - start {
            return Err(Error::Position);
        }
        // Drop is not guaranteed (e.g. mem::forget). A retry starts at the published prefix.
        for h in &mut self.streams {
            if h.len != self.visible {
                h.truncate(self.visible);
            }
        }
        Ok(Batch { seq: self, count })
    }
    pub fn select(&self, layer: usize, groups: &[u32]) -> Result<Selection<'_>, Error> {
        Selection::new(&self.streams[layer_index(layer)?], self.visible, groups)
    }
}

/// Layer-major prefill and token-major decode may use the same transaction.
pub struct Batch<'a, S> {
    seq: &'a mut Sequence<S>,
    count: usize,
}

impl<S> Batch<'_, S> {
    pub fn append(&mut self, layer: usize, pos: usize, t: &Token) -> Result<(), Error> {
        let h = &mut self.seq.streams[layer_index(layer)?];
        if pos != h.len || pos >= self.seq.visible + self.count {
            return Err(Error::Position);
        }
        h.push(t)
    }
    /// Inclusive query position. Later prefill rows are masked even when already written.
    pub fn select(&self, layer: usize, pos: usize, groups: &[u32]) -> Result<Selection<'_>, Error> {
        let h = &self.seq.streams[layer_index(layer)?];
        if pos < self.seq.visible || pos >= h.len {
            return Err(Error::Position);
        }
        Selection::new(h, pos + 1, groups)
    }
    /// Publish only a verified prefix, together with its matching auxiliary state.
    /// Drop the transaction to reject every token and retain the old state.
    pub fn commit(self, accepted: usize, state: S) -> Result<(), Error> {
        if accepted == 0 || accepted > self.count {
            return Err(Error::Position);
        }
        if self
            .seq
            .streams
            .iter()
            .any(|h| h.len != self.seq.visible + self.count)
        {
            return Err(Error::Incomplete);
        }
        self.seq.visible += accepted;
        self.seq.state = state;
        Ok(())
    }
}
impl<S> Drop for Batch<'_, S> {
    fn drop(&mut self) {
        for h in &mut self.seq.streams {
            h.truncate(self.seq.visible);
        }
    }
}

/// Frozen view in indexer order. The final slice contains only the visible tail.
pub struct Selection<'a> {
    history: &'a History,
    indices: [u32; TOP_K],
    n: usize,
    visible: usize,
}
impl<'a> Selection<'a> {
    fn new(history: &'a History, visible: usize, groups: &[u32]) -> Result<Self, Error> {
        let n = (visible / 4).min(TOP_K);
        if groups.len() != n {
            return Err(Error::InvalidSelection);
        }
        // Absolute IDs fit in 16 bits at 256K. Avoid per-query heap allocations.
        let mut seen = [0u64; MAX_CONTEXT / 4 / 64];
        let mut indices = [0; TOP_K];
        for (i, &id) in groups.iter().enumerate() {
            let g = id as usize;
            if g >= visible / 4 {
                return Err(Error::InvalidSelection);
            }
            let flag = 1u64 << (g % 64);
            if seen[g / 64] & flag != 0 {
                return Err(Error::InvalidSelection);
            }
            seen[g / 64] |= flag;
            indices[i] = id;
        }
        Ok(Self {
            history,
            indices,
            n,
            visible,
        })
    }
    pub fn groups(&self) -> impl Clone + ExactSizeIterator<Item = (u32, u64, &Group)> {
        self.indices[..self.n].iter().map(|&id| {
            let i = id as usize;
            (id, self.history.ids[i], &self.history.data[i])
        })
    }
    pub fn tail(&self) -> &[u8] {
        if self.visible.is_multiple_of(4) {
            return &[];
        }
        &self.history.data[self.visible / 4].0[..self.visible % 4 * TOKEN_BYTES]
    }
    /// Read just the incomplete group, without exposing future rows.
    pub fn tail_tokens(&self) -> impl ExactSizeIterator<Item = Token> + '_ {
        (0..self.visible % 4).map(|i| self.history.data[self.visible / 4].token(i).unwrap())
    }
    pub fn tail_position(&self) -> usize {
        self.visible / 4 * 4
    }
}

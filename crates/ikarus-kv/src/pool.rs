//! Bounded hot tier. Sealed groups are immutable and backed by Sequence in host RAM.
use crate::{Error, GROUP_BYTES, Group, Selection, TOP_K};
use std::collections::HashMap;

/// An upload must finish before returning. Failure may invalidate the destination.
/// Capacity is fixed for the lifetime of the pool. No external writes to its slots.
pub trait Store {
    fn capacity(&self) -> usize;
    /// A failed device synchronization invalidates even hits until the backend is replaced.
    fn ready(&self) -> bool {
        true
    }
    fn upload(&mut self, slot: usize, group: &Group) -> Result<(), Error>;
    /// Backends may enqueue these independent destinations asynchronously.
    /// Return only after completion. On failure the pool discards every destination.
    fn upload_batch(&mut self, entries: &[(usize, &Group)]) -> Result<(), Error> {
        for &(slot, group) in entries {
            self.upload(slot, group)?;
        }
        Ok(())
    }
}

/// Independent byte-for-byte CPU copy used to exercise actual eviction and refill.
pub struct Mirror(Vec<Group>);
impl Mirror {
    pub fn new(bytes: usize) -> Result<Self, Error> {
        let n = bytes / GROUP_BYTES;
        if n == 0 {
            return Err(Error::Budget);
        }
        let mut data = Vec::new();
        data.try_reserve_exact(n).map_err(|_| Error::Budget)?;
        data.resize(n, Group([0; GROUP_BYTES]));
        Ok(Self(data))
    }
    pub fn get(&self, slot: usize) -> &Group {
        &self.0[slot]
    }
}
impl Store for Mirror {
    fn capacity(&self) -> usize {
        self.0.len()
    }
    fn upload(&mut self, slot: usize, group: &Group) -> Result<(), Error> {
        self.0[slot].clone_from(group);
        Ok(())
    }
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stats {
    pub hits: u64,
    pub uploads: u64,
    pub evictions: u64,
    pub failures: u64,
}
impl Stats {
    pub fn bytes(&self) -> u128 {
        u128::from(self.uploads) * GROUP_BYTES as u128
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct Resident {
    pub group: u32,
    pub slot: usize,
}

/// One intrusive list node per slot. Index capacity is the circular list sentinel.
#[derive(Default, Clone, Copy)]
struct Node {
    id: u64,
    older: usize,
    newer: usize,
}

/// Single writer, shared across requests. Readers finish each tile before slot reuse.
pub struct Pool<D> {
    store: D,
    slots: HashMap<u64, usize>,
    nodes: Vec<Node>,
    free: Vec<usize>,
    stats: Stats,
}

impl<D: Store> Pool<D> {
    pub fn new(store: D) -> Result<Self, Error> {
        let n = store.capacity();
        if n == 0 {
            return Err(Error::Budget);
        }
        let mut slots = HashMap::new();
        slots.try_reserve(n).map_err(|_| Error::Budget)?;
        let mut free = Vec::new();
        free.try_reserve_exact(n).map_err(|_| Error::Budget)?;
        free.extend((0..n).rev());
        let mut nodes = Vec::new();
        nodes.try_reserve_exact(n + 1).map_err(|_| Error::Budget)?;
        nodes.resize(
            n + 1,
            Node {
                id: 0,
                older: n,
                newer: n,
            },
        );
        Ok(Self {
            store,
            slots,
            nodes,
            free,
            stats: Stats::default(),
        })
    }
    pub fn stats(&self) -> Stats {
        self.stats
    }

    fn unlink(&mut self, i: usize) {
        let Node { older, newer, .. } = self.nodes[i];
        self.nodes[older].newer = newer;
        self.nodes[newer].older = older;
    }
    fn newest(&mut self, i: usize, id: u64) {
        let end = self.nodes.len() - 1;
        let older = self.nodes[end].older;
        self.nodes[i] = Node {
            id,
            older,
            newer: end,
        };
        self.nodes[older].newer = i;
        self.nodes[end].older = i;
    }
    fn reserve(&mut self) -> usize {
        if let Some(i) = self.free.pop() {
            return i;
        }
        let i = self.nodes.last().unwrap().newer;
        self.unlink(i);
        self.slots.remove(&self.nodes[i].id);
        self.nodes[i].id = 0;
        self.stats.evictions += 1;
        i
    }

    /// Stream selected complete groups in query order. Keep online softmax across tiles.
    /// Process Selection::tail() once afterwards. The callback must wait for all readers.
    pub fn visit(
        &mut self,
        selection: &Selection<'_>,
        mut consume: impl FnMut(&D, &[Resident]) -> Result<(), Error>,
    ) -> Result<(), Error> {
        if !self.store.ready() {
            return Err(Error::Transfer);
        }
        let mut iter = selection.groups();
        let Some((_, _, first)) = iter.clone().next() else {
            return Ok(());
        };
        let mut pending = [(0, first); TOP_K];
        let mut out = [Resident::default(); TOP_K];
        while iter.len() > 0 {
            let count = iter.len().min(self.nodes.len() - 1);
            // Temporarily remove all hits from the victim list, protecting even the last hit.
            for (entry, (g, id, _)) in out[..count].iter_mut().zip(iter.clone()) {
                let slot = if let Some(&i) = self.slots.get(&id) {
                    self.unlink(i);
                    self.stats.hits += 1;
                    i
                } else {
                    usize::MAX
                };
                *entry = Resident { group: g, slot };
            }
            let mut misses = 0;
            for (entry, (_, _, group)) in out[..count].iter_mut().zip(iter.clone()) {
                if entry.slot == usize::MAX {
                    entry.slot = self.reserve();
                    pending[misses] = (entry.slot, group);
                    misses += 1;
                }
            }
            // Restore the list before any backend code can fail. Unpublished slots remain free.
            for (entry, (_, id, _)) in out[..count].iter().zip(iter.clone()) {
                if self.nodes[entry.slot].id == id {
                    self.newest(entry.slot, id);
                }
            }
            if misses == 0 {
                iter.nth(count - 1);
                consume(&self.store, &out[..count])?;
                continue;
            }
            self.free.extend(pending[..misses].iter().map(|e| e.0));
            {
                if let Err(e) = self.store.upload_batch(&pending[..misses]) {
                    self.stats.failures += 1;
                    return Err(e);
                }
                self.free.truncate(self.free.len() - misses);
                self.stats.uploads += misses as u64;
            }
            for (entry, (_, id, _)) in out[..count].iter().zip(iter.by_ref()) {
                if self.nodes[entry.slot].id == id {
                    self.unlink(entry.slot)
                } else {
                    self.slots.insert(id, entry.slot);
                }
                self.newest(entry.slot, id);
            }
            consume(&self.store, &out[..count])?;
        }
        Ok(())
    }
}

// A CPU reader for integration checks. Decode directly from the hot copy, not the host oracle.
impl Pool<Mirror> {
    pub fn visit_tokens(
        &mut self,
        selection: &Selection<'_>,
        mut consume: impl FnMut(usize, &crate::Token),
    ) -> Result<(), Error> {
        self.visit(selection, |store, tile| {
            for r in tile {
                for i in 0..4 {
                    let t = store
                        .get(r.slot)
                        .token(i)
                        .expect("four tokens per sealed group");
                    consume(r.group as usize * 4 + i, &t);
                }
            }
            Ok(())
        })?;
        for (i, t) in selection.tail_tokens().enumerate() {
            consume(selection.tail_position() + i, &t);
        }
        Ok(())
    }
}

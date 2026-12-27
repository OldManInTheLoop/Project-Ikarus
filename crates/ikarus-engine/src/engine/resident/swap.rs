//! Pinned, model-bound RAM snapshots. Transfers are fenced at step boundaries.
use super::*;
use ikarus_kv::snapshot::{Direction, Host, IndexLayout, LayerBytes, Plan};

pub(super) const INDEX_LAYOUT: IndexLayout = IndexLayout::F16Tiles;

pub(super) struct Pinned<'m> {
    pub(super) data: HostBuf,
    d: &'m Device,
    pub(super) quarantine: std::cell::Cell<bool>,
}
impl<'m> Pinned<'m> {
    pub(super) fn new(d: &'m Device, n: usize) -> Result<Self, E> {
        Ok(Self {
            data: d.alloc_host(n, 64)?,
            d,
            quarantine: false.into(),
        })
    }
}
impl Drop for Pinned<'_> {
    fn drop(&mut self) {
        if self.quarantine.get() {
            return;
        }
        unsafe {
            let _ = self.d.free(self.data.ptr.cast());
        }
    }
}
pub struct Snapshot<'m> {
    // Outer None means RAW. Inner None means MTP without a pending cell.
    pub(super) mtp: Option<Option<(usize, bool)>>,
    pub(super) layout: IndexLayout,
    pub(super) storage: Pinned<'m>,
    pub(super) pos: usize,
    pub(super) previous: Vec<u32>,
    pub(super) shift: i32,
    pub(super) model: &'m Model,
    pub(super) mode: Mode,
}
impl Snapshot<'_> {
    pub fn bytes(&self) -> usize {
        self.storage.data.size
    }
}

// Index keys are stored in 16-group tiles. The partial group is in index_tail.
pub(super) fn regions(st: &State<'_>, pos: usize) -> Result<Vec<(P, usize)>, E> {
    let sizes = LayerBytes::with_index(pos, INDEX_LAYOUT)?;
    let mut v: Vec<_> = st
        .gdn
        .iter()
        // GDN-Faltung, PLE-Faltung, Indexer-Rest: zusammenhängend, gleiche Bytefolge wie früher einzeln.
        .chain([&st.small])
        .map(|b| (b.ptr(), b.p.size))
        .collect();
    for (buffers, bytes) in [
        (&st.kv_tokens, sizes.tokens),
        (&st.kv_status, sizes.status),
        (&st.index_keys, sizes.index_keys),
    ] {
        if bytes > 0 {
            for b in buffers {
                assert!(bytes <= b.p.size);
                v.push((b.ptr(), bytes));
            }
        }
    }
    Ok(v)
}
impl<'m> Resident<'m> {
    fn snapshot_regions(&self, pos: usize) -> Result<Vec<(P, usize)>, E> {
        let e = &self.engine;
        if pos == 0 || pos > e.ctx_max { return Err("invalid snapshot position".into()); }
        let mut spans = regions(&e.st, pos)?;
        if let Some(t) = &e.mtp {
            spans.extend([
                (t.kv_tokens.ptr(), pos * KV_TOKEN),
                (t.kv_status.ptr(), pos * 4),
                (t.pend_r.ptr(), t.pend_r.p.size),
            ]);
        }
        Ok(spans)
    }
    pub fn snapshot_bytes(&self, pos: usize) -> Result<usize, E> {
        let e = &self.engine;
        if pos > e.ctx_max { return Err("snapshot exceeds context".into()); }
        // Estimate even for an image larger than the currently mapped slot.
        let sizes = LayerBytes::with_index(pos, INDEX_LAYOUT)?;
        let s = &e.st;
        Ok(s.gdn.iter().map(|b| b.p.size).sum::<usize>() + s.small.p.size
            + s.kv_tokens.len() * sizes.tokens + s.kv_status.len() * sizes.status
            + s.index_keys.len() * sizes.index_keys
            + e.mtp.as_ref().map_or(0, |t| sizes.tokens + sizes.status + t.pend_r.p.size))
    }
    fn transfer(
        &mut self,
        storage: &Pinned<'m>,
        plan: Plan<'_>,
        direction: Direction,
    ) -> Result<(), E> {
        let l = &self.engine.l;
        let host = Host {
            ptr: storage.data.ptr.cast(),
            bytes: storage.data.size,
            quarantine: &storage.quarantine,
        };
        let result = plan.transfer(
            direction,
            host,
            &mut self.quarantine,
            |dst, src, n| unsafe { l.copy(dst, src, n, None) },
            || l.sync(),
        );
        self.failed = self.quarantine;
        // A rejected restore may already have overwritten part of the old prefix.
        // A confirmed fence allows reuse only after reset or a complete restore.
        if direction == Direction::Restore && result.is_err() && !self.quarantine {
            self.engine.resume_at(0, &[], 0)?;
        }
        result?;
        Ok(())
    }
    pub fn save(&mut self, slot: usize, pos: usize, budget: usize) -> Result<Snapshot<'m>, E> {
        self.select(slot)?;
        let e = &self.engine;
        if e.verify_open() {
            return Err("offload during verify".into());
        }
        if e.pos != pos || pos == 0 {
            return Err("offload position mismatch".into());
        }
        let v = self.snapshot_regions(pos)?;
        let plan = Plan::new(&v, budget)?;
        let bytes = plan.bytes();
        let image = Snapshot {
            mtp: e.mtp.as_ref().map(|t| t.pend),
            layout: INDEX_LAYOUT,
            storage: Pinned::new(e.d, bytes)?,
            pos,
            previous: e.previous.clone(),
            shift: e.shift,
            model: e.m,
            mode: e.mode,
        };
        self.transfer(&image.storage, plan, Direction::Save)?;
        Ok(image)
    }
    /// Recurrent state only (GDN, convolutions, MTP cell). Positional KV stays in the slot.
    pub(super) fn state_regions(&self) -> Vec<(P, usize)> {
        let e = &self.engine;
        let mut v: Vec<_> = e.st.gdn.iter().chain([&e.st.small]).map(|b| (b.ptr(), b.p.size)).collect();
        if let Some(t) = &e.mtp {
            v.push((t.pend_r.ptr(), t.pend_r.p.size));
        }
        v
    }
    /// Turn mark: the state at the end of a prompt, before the reply. A client that sends the
    /// history back without the reply's thinking continues from here. `reuse` keeps the
    /// pinned allocation of the slot's previous mark.
    pub fn save_state(&mut self, slot: usize, pos: usize, reuse: Option<Snapshot<'m>>) -> Result<Snapshot<'m>, E> {
        self.select(slot)?;
        let e = &self.engine;
        if e.verify_open() || e.pos != pos || pos == 0 {
            return Err("turn mark position mismatch".into());
        }
        let v = self.state_regions();
        let bytes = v.iter().map(|r| r.1).sum::<usize>();
        let plan = Plan::new(&v, bytes)?;
        let storage = match reuse {
            Some(old) if old.bytes() == bytes && !old.storage.quarantine.get() => old.storage,
            _ => Pinned::new(e.d, bytes)?,
        };
        let image = Snapshot {
            mtp: e.mtp.as_ref().map(|t| t.pend),
            layout: INDEX_LAYOUT,
            storage,
            pos,
            previous: e.previous.clone(),
            shift: e.shift,
            model: e.m,
            mode: e.mode,
        };
        self.transfer(&image.storage, plan, Direction::Save)?;
        Ok(image)
    }
    /// The caller guarantees that the slot's KV below `mark.pos` is unchanged since the mark.
    pub fn load_state(&mut self, slot: usize, mark: &Snapshot<'m>) -> Result<(), E> {
        self.select(slot)?;
        let e = &self.engine;
        if e.mtp.is_some() != mark.mtp.is_some()
            || e.verify_open()
            || mark.storage.quarantine.get()
            || mark.layout != INDEX_LAYOUT
            || !std::ptr::eq(e.m, mark.model)
            || e.mode != mark.mode
            || mark.pos == 0
            || mark.pos > e.pos
        {
            return Err("incompatible turn mark".into());
        }
        let v = self.state_regions();
        if v.iter().map(|r| r.1).sum::<usize>() != mark.bytes() {
            return Err("turn mark size mismatch".into());
        }
        self.transfer(&mark.storage, Plan::new(&v, mark.bytes())?, Direction::Restore)?;
        self.engine.resume_at(mark.pos, &mark.previous, mark.shift)?;
        if let (Some(t), Some(pend)) = (&mut self.engine.mtp, mark.mtp) {
            t.pend = pend;
        }
        Ok(())
    }
    pub fn load(&mut self, slot: usize, image: &Snapshot<'m>) -> Result<(), E> {
        self.load_reserved(slot, image, 0)
    }
    /// The next chunk has already been budgeted. Keep its pages through the restore.
    pub fn load_reserved(&mut self, slot: usize, image: &Snapshot<'m>, end: usize) -> Result<(), E> {
        self.select(slot)?;
        let e = &mut self.engine;
        if e.mtp.is_some() != image.mtp.is_some() || e.verify_open() {
            return Err("restore with incompatible MTP or open verify".into());
        }
        if image.storage.quarantine.get()
            || image.layout != INDEX_LAYOUT
            || !std::ptr::eq(e.m, image.model)
            || e.mode != image.mode
            || image.pos > e.ctx_max
        {
            return Err("incompatible snapshot".into());
        }
        if self.snapshot_bytes(image.pos)? != image.bytes() { return Err("snapshot size mismatch".into()); }
        self.fit(image.pos.max(end), true)?;
        let v = self.snapshot_regions(image.pos)?;
        if v.iter().map(|r| r.1).sum::<usize>() != image.bytes() {
            return Err("snapshot shape mismatch".into());
        }
        self.transfer(
            &image.storage,
            Plan::new(&v, image.bytes())?,
            Direction::Restore,
        )?;
        self.engine.resume_at(image.pos, &image.previous, image.shift)?;
        if let (Some(t), Some(pend)) = (&mut self.engine.mtp, image.mtp) {
            t.pend = pend;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_snapshot_matches_resident_tiles() {
        for (pos, tiles) in [
            (3, 0),
            (4, 1),
            (67, 1),
            (68, 2),
            (261904, 4093),
            (262144, 4096),
        ] {
            let sizes = LayerBytes::with_index(pos, INDEX_LAYOUT).unwrap();
            assert_eq!(sizes.index_keys, tiles * 16 * INDEX_KEY_BYTES);
            assert_eq!(sizes.index_keys, tiles * 4096);
            assert_eq!(sizes.tokens, pos * KV_TOKEN);
            assert_eq!(sizes.status, pos * 4);
        }
    }
}

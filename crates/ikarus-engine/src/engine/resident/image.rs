//! Snapshots as files, and what the monitor shows of the KV. The adapter owns the files (`disk.rs`).
use super::*;
use super::swap::{INDEX_LAYOUT, Pinned, Snapshot};

impl Snapshot<'_> {
    pub fn data(&self) -> &[u8] { self.storage.data.as_slice() }
    /// What a file needs besides the data. `previous` follows from the tokens.
    pub fn meta(&self) -> Vec<u8> {
        let (kind, cell) = match self.mtp { None => (0u8, 0), Some(None) => (1, 0), Some(Some((p, false))) => (2, p as u64), Some(Some((p, true))) => (3, p as u64) };
        [&self.shift.to_le_bytes()[..], &[kind], &cell.to_le_bytes()].concat()
    }
}

impl<'m> Resident<'m> {
    /// Everything the byte order of a snapshot depends on. Whoever changes the regions or their meaning raises the first number.
    pub fn snapshot_layout(&self) -> Result<String, E> {
        let mark: usize = self.state_regions().iter().map(|r| r.1).sum();
        let fmt = std::str::from_utf8(&ikarus_kv::FORMAT).unwrap_or("?");
        Ok(format!("resident 2 fmt={fmt} h={} kv={KV_TOKEN} index={INDEX_KEY_BYTES} mode={} mtp={} full={} mark={mark}", self.engine.z.h, self.engine.mode as u8, self.engine.mtp.is_some(), self.snapshot_bytes(68)?))
    }
    /// Snapshot from a file, for the tokens `ids`. `fill` writes exactly `bytes` bytes.
    pub fn snapshot_from(&mut self, ids: &[u32], full: bool, meta: &[u8], bytes: usize, fill: &mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Result<Snapshot<'m>, E> {
        let (e, pos) = (&self.engine, ids.len());
        let want = if full { self.snapshot_bytes(pos)? } else { self.state_regions().iter().map(|r| r.1).sum() };
        if pos == 0 || pos > e.ctx_max || bytes != want || meta.len() != 13 { return Err("snapshot does not fit the model".into()); }
        let cell = u64::from_le_bytes(meta[5..].try_into()?) as usize;
        let mtp = match meta[4] { 0 => None, 1 => Some(None), k @ (2 | 3) if cell < pos => Some(Some((cell, k == 3))), _ => return Err("snapshot with invalid MTP state".into()) };
        if mtp.is_some() != e.mtp.is_some() { return Err("snapshot with another MTP mode".into()); }
        let mut storage = Pinned::new(e.d, bytes)?;
        fill(&mut storage.data.as_mut_slice()[..bytes])?;
        Ok(Snapshot { mtp, layout: INDEX_LAYOUT, storage, pos, previous: ids[pos.saturating_sub(3)..].to_vec(),
            shift: i32::from_le_bytes(meta[..4].try_into()?), model: e.m, mode: e.mode })
    }
    /// VRAM the KV of all slots holds right now.
    pub fn kv_vram(&self) -> usize {
        let of = |st: &State<'_>| st.kv_tokens.iter().chain(&st.kv_status).chain(&st.index_keys).map(|b| b.p.size).sum::<usize>();
        of(&self.engine.st) + self.engine.mtp.as_ref().map_or(0, |t| t.kv_tokens.p.size + t.kv_status.p.size)
            + self.parked.iter().flatten().map(|p| of(&p.st) + p.mtp.as_ref().map_or(0, |t| t.kv_tokens.p.size + t.kv_status.p.size)).sum::<usize>()
    }
    pub fn pack_images(&self, ids: &[u32]) -> Option<Vec<u8>> { crate::images::pack(self.engine.vision.as_ref().map(|v| &*v.images), ids) }
    pub fn adopt_images(&self, packed: &[u8], ids: &mut [u32]) -> bool { crate::images::adopt(self.engine.vision.as_ref().map(|v| &*v.images), packed, ids) }
}

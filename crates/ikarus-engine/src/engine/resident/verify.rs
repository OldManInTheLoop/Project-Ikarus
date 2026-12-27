//! Speculative verification per slot (stage 1: one slot at a time).
//!
//! Convention (#987/#991/#994): `ids = [anchor, drafts…]`, the anchor is the last confirmed token the model has not
//! computed yet (the next input). `accept(slot, n)` keeps the first n rows; the next anchor is the Top-1 of row n−1.
//! `abort(slot)` restores the state before `verify`. While a verify is open, no other slot may be selected.
use super::*;
use ikarus_prefill::xmx::top_rows;

/// Logits of one row, see `Resident::decode_best`.
pub enum Best { Top(Vec<(u32, f32)>), All(Vec<f32>) }

impl<'m> Resident<'m> {
    /// MTP (block 40) for every slot. Only before any slot has computed a token: each slot gets its own MTP-KV and
    /// open cell, swapped together with its state.
    pub fn mtp_enable(&mut self) -> Result<(), E> {
        if self.failed {
            return Err("quarantined resident".into());
        }
        if self.engine.pos != 0 || self.parked.iter().flatten().any(|p| p.pos != 0) {
            return Err("mtp_enable only before the first step of every slot".into());
        }
        self.engine.mtp_enable()?;
        let t = self.engine.mtp.as_ref().ok_or("mtp missing")?;
        let mut seqs = Vec::new();
        for p in &self.parked {
            seqs.push(match p {
                Some(_) => Some(t.seq_like()?),
                None => None,
            });
        }
        for (p, s) in self.parked.iter_mut().zip(seqs) {
            if let Some(p) = p {
                p.mtp = s;
            }
        }
        Ok(())
    }

    pub fn mtp_enabled(&self) -> bool {
        self.engine.mtp.is_some()
    }

    /// Run `f` on the selected slot in GEMV decode mode (verify requires it), restoring the mode afterwards.
    fn in_decode<T>(&mut self, slot: usize, f: impl FnOnce(&mut Engine<'m>, &mut PleUring<'m>) -> Result<T, E>) -> Result<T, E> {
        self.select(slot)?;
        let e = &mut *self.engine;
        let old = e.mode;
        e.mode = Mode::Decode;
        self.failed = true;
        let r = f(e, &mut self.ring);
        self.engine.mode = old;
        if r.is_ok() {
            self.failed = false;
        }
        r
    }

    /// Check `ids` (anchor plus up to seven drafts) on `slot` at confirmed position `pos`. Returns Top-1 (id, logit)
    /// of every row. Must be followed by `accept` or `abort` on the same slot.
    pub fn verify(&mut self, slot: usize, pos: usize, ids: &[u32]) -> Result<Vec<(u32, f32)>, E> {
        if self.failed
            || slot >= self.parked.len()
            || pos == 0
            || ids.is_empty()
            || ids.len() > VERIFY_MAX
            || pos + ids.len() > self.engine.ctx_max
            || ids.iter().any(|&i| i >= VOCAB)
        {
            return Err("invalid verify".into());
        }
        self.select(slot)?;
        if self.engine.pos != pos {
            return Err("verify position mismatch".into());
        }
        let top = self.in_decode(slot, |e, ring| e.verify(ring, ids))?;
        if top.len() != ids.len() || top.iter().any(|&(id, v)| id >= VOCAB || !v.is_finite()) {
            // State is restored by abort; the slot stays usable only if that succeeds.
            self.failed = true;
            self.engine.verify_abort()?;
            self.failed = false;
            return Err("invalid GPU top1 in verify".into());
        }
        Ok(top)
    }

    /// Logits of all rows of the open verify, single or group, in the order of the windows.
    pub fn verify_rows(&mut self, rows: usize) -> Result<&[f32], E> {
        let from = self.verify_logits(rows)?;
        self.all_logits(from, rows)
    }
    /// The `TOP` highest of them per row, falling. None: Only all of them will do, see `verify_rows`.
    pub fn verify_best(&mut self, rows: usize) -> Result<Option<&[Vec<(u32, f32)>]>, E> {
        let from = self.verify_logits(rows)?;
        Ok(self.top_logits(from, rows)?.then_some(&self.near))
    }
    /// A decode step like `decode_jobs`. Per job only the `TOP` highest logits, or all of them where that is not enough.
    pub fn decode_best(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Vec<Best>, E> {
        self.decode_top1(jobs)?;
        let n = jobs.len();
        let from = if n == 1 { self.engine.s.out_logits.ptr() } else { self.batch.as_ref().ok_or("missing batch")?.logits.ptr() };
        if self.top_logits(from, n)? { return Ok(std::mem::take(&mut self.near).into_iter().map(Best::Top).collect()); }
        Ok(self.all_logits(from, n)?.chunks(VOCAB as usize).map(|r| Best::All(r.to_vec())).collect())
    }
    fn verify_logits(&self, rows: usize) -> Result<P, E> {
        let open = self.group.rows();
        if rows == 0 || rows > VERIFY_MAX || (open != rows && !(open == 0 && self.engine.verify_open())) { return Err("no open verify".into()); }
        Ok(self.engine.s.out_logits.ptr())
    }
    /// Brings results of a finished step to the host. Nothing on the device writes them before the next step.
    fn fetch(&mut self, copy: impl FnOnce(&Engine<'m>, *mut c_void) -> Result<(), E>) -> Result<&swap::Pinned<'m>, E> {
        if self.quarantine { return Err("quarantined resident".into()); }
        if self.window.is_none() { self.window = Some(swap::Pinned::new(self.engine.d, VERIFY_MAX * VOCAB as usize * 4)?); }
        let to = self.window.as_ref().unwrap();
        if let Err(e) = copy(&self.engine, to.data.ptr as *mut c_void).and_then(|_| Ok(self.engine.l.sync()?)) {
            to.quarantine.set(true);
            self.quarantine = true;
            return Err(e);
        }
        Ok(to)
    }
    fn all_logits(&mut self, from: P, rows: usize) -> Result<&[f32], E> {
        let n = rows * VOCAB as usize;
        // SAFETY: Both buffers hold VERIFY_MAX rows.
        let to = self.fetch(|e, to| Ok(unsafe { e.l.copy(to, from, n * 4, None)? }))?;
        // SAFETY: 64-byte alignment, every bit pattern is an f32, and the copy is done.
        Ok(unsafe { std::slice::from_raw_parts(to.data.ptr as *const f32, n) })
    }
    /// Fills `near`. False: The highest alone will not do.
    fn top_logits(&mut self, from: P, rows: usize) -> Result<bool, E> {
        // SAFETY: `from` holds `rows` rows, `top_bytes` is far below the size of the window.
        let to = self.fetch(|e, to| Ok(unsafe { e.xmx.logits_top(&e.l, from, to, rows as u32, VOCAB)? }))?;
        let near = top_rows(to.data.as_slice(), rows, VOCAB as usize);
        self.near = near.unwrap_or_default();
        Ok(!self.near.is_empty())
    }

    /// Keep the first `n` rows (1 ≤ n ≤ rows) of the open verify on `slot`.
    pub fn accept(&mut self, slot: usize, n: usize) -> Result<(), E> {
        if self.active != slot || !self.engine.verify_open() {
            return Err("accept without open verify on this slot".into());
        }
        self.in_decode(slot, |e, _| e.accept(n))
    }

    /// Discard the open verify on `slot`: position, history and device state as before `verify`.
    pub fn abort(&mut self, slot: usize) -> Result<(), E> {
        if self.active != slot || !self.engine.verify_open() {
            return Err("abort without open verify on this slot".into());
        }
        self.in_decode(slot, |e, _| e.verify_abort())
    }

    /// `k` MTP drafts (1 ≤ k ≤ 7) after `anchor` on `slot` at confirmed position `pos`.
    pub fn draft(&mut self, slot: usize, pos: usize, anchor: u32, k: usize) -> Result<Vec<(u32, f32)>, E> {
        if self.failed || slot >= self.parked.len() || anchor >= VOCAB || self.engine.mtp.is_none() {
            return Err("invalid draft".into());
        }
        self.select(slot)?;
        if self.engine.pos != pos {
            return Err("draft position mismatch".into());
        }
        self.in_decode(slot, |e, _| e.draft(anchor, k))
    }

    /// Checks only: the open MTP cell of `slot`, to repeat a draft from the same state with `reopen_cell`.
    pub fn pending_cell(&mut self, slot: usize) -> Result<Option<(usize, bool)>, E> {
        self.select(slot)?;
        Ok(self.engine.mtp.as_ref().ok_or("mtp missing")?.pend)
    }
    /// Checks only. The draft leaves the row R of the cell untouched, so the cell can be computed again.
    pub fn reopen_cell(&mut self, slot: usize, pend: Option<(usize, bool)>) -> Result<(), E> {
        self.select(slot)?;
        self.engine.mtp.as_mut().ok_or("mtp missing")?.pend = pend;
        Ok(())
    }
    /// Checks only: digest of the MTP-KV up to and including the `k` cells of the last draft.
    pub fn draft_digest(&mut self, slot: usize, k: usize) -> Result<u64, E> {
        self.select(slot)?;
        let e = &*self.engine;
        let t = e.mtp.as_ref().ok_or("mtp missing")?;
        let cells = t.pend.ok_or("no cell")?.0 + k;
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for (p, n) in [(t.kv_tokens.ptr(), cells * KV_TOKEN), (t.kv_status.ptr(), cells * 4)] {
            let hb = host(e.d, n);
            unsafe { e.l.copy(hb.ptr as *mut c_void, p, n, None)? };
            e.l.sync()?;
            for w in hb.as_slice()[..n].chunks_exact(4) { h = (h ^ u32::from_le_bytes(w.try_into().unwrap()) as u64).wrapping_mul(0x100_0000_01b3); }
        }
        Ok(h)
    }

    /// Checks only: FNV digests of the confirmed device state of `slot` (main: GDN, small, KV/status/index keys up to
    /// the position, as in an offload image; mtp: MTP-KV of the written cells) and the confirmed position. Syncs.
    pub fn state_digest(&mut self, slot: usize) -> Result<(u64, u64, usize), E> {
        self.digest_regions(slot, false)
    }

    /// As state_digest, excluding unused index lanes and inactive index tail rows.
    pub fn confirmed_digest(&mut self, slot: usize) -> Result<(u64, u64, usize), E> {
        self.digest_regions(slot, true)
    }

    fn digest_regions(&mut self, slot: usize, active_only: bool) -> Result<(u64, u64, usize), E> {
        self.select(slot)?;
        if self.engine.verify_open() {
            return Err("digest with open verify".into());
        }
        let e = &*self.engine;
        let regs = super::swap::regions(&e.st, e.pos)?;
        let mut mregs = Vec::new();
        if let Some(t) = &e.mtp {
            let cells = match t.pend { Some((pp, _)) => pp, None => 0 };
            if cells > 0 {
                mregs.push((t.kv_tokens.ptr(), cells * KV_TOKEN));
                mregs.push((t.kv_status.ptr(), cells * 4));
            }
        }
        let digest = |regs: &[(P, usize)]| -> Result<u64, E> {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &(p, n) in regs {
                let hb = host(e.d, n);
                unsafe { e.l.copy(hb.ptr as *mut c_void, p, n, None)? };
                e.l.sync()?;
                if active_only && e.st.small.ptr() == p {
                    for (j,w) in hb.as_slice()[..n].chunks_exact(4).enumerate() {
                        if j < e.st.z.small_tail() || (j - e.st.z.small_tail()) % 384 / 128 < e.pos % 4 {
                            h = (h ^ u32::from_le_bytes(w.try_into().unwrap()) as u64).wrapping_mul(0x0100_0000_01b3);
                        }
                    }
                    continue;
                }
                if active_only && e.st.index_keys.iter().any(|k| k.ptr() == p) {
                    assert_eq!(n, (e.pos / 4).next_multiple_of(16) * 256);
                    for (j, w) in hb.as_slice()[..n].chunks_exact(2).enumerate() {
                        if j / 2048 * 16 + j % 16 < e.pos / 4 {
                            h = (h ^ u16::from_le_bytes([w[0],w[1]]) as u64).wrapping_mul(0x0100_0000_01b3);
                        }
                    }
                    continue;
                }
                for w in hb.as_slice()[..n].chunks(8) {
                    let mut b = [0u8; 8];
                    b[..w.len()].copy_from_slice(w);
                    h = (h ^ u64::from_le_bytes(b)).wrapping_mul(0x0100_0000_01b3);
                }
            }
            Ok(h)
        };
        Ok((digest(&regs)?, digest(&mregs)?, e.pos))
    }

    /// Checks only: digests by component (gdn, small, kv_tokens, kv_status, index_keys, mtp) to localise a mismatch.
    pub fn state_parts(&mut self, slot: usize) -> Result<Vec<(&'static str, u64)>, E> {
        self.select(slot)?;
        if self.engine.verify_open() {
            return Err("digest with open verify".into());
        }
        let e = &*self.engine;
        let regs = super::swap::regions(&e.st, e.pos)?;
        let names = ["gdn", "small", "kv_tokens", "kv_status", "index_keys"];
        let (gdn, qsa) = (e.z.gdn(), e.z.qsa());
        let group = |i: usize| if i < gdn { 0 } else if i == gdn { 1 } else { 2 + (i - gdn - 1) / qsa };
        let mut out: Vec<(&'static str, u64)> = Vec::new();
        for (i, &(p, n)) in regs.iter().enumerate() {
            let hb = host(e.d, n);
            unsafe { e.l.copy(hb.ptr as *mut c_void, p, n, None)? };
            e.l.sync()?;
            let name = names[group(i)];
            if out.last().is_none_or(|l| l.0 != name) {
                out.push((name, 0xcbf2_9ce4_8422_2325));
            }
            let h = &mut out.last_mut().unwrap().1;
            for w in hb.as_slice()[..n].chunks(8) {
                let mut b = [0u8; 8];
                b[..w.len()].copy_from_slice(w);
                *h = (*h ^ u64::from_le_bytes(b)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        // Index keys in complete 16-group tiles only: every group there is confirmed (< pos/4). The open tile can hold
        // keys of groups a rejected verify row completed; those are rewritten before any query reads them.
        let full = (e.pos / 4) / 16 * 16 * 128 * 2;
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        if full > 0 {
            for b in &e.st.index_keys {
                let hb = host(e.d, full);
                unsafe { e.l.copy(hb.ptr as *mut c_void, b.ptr(), full, None)? };
                e.l.sync()?;
                for w in hb.as_slice()[..full].chunks(8) {
                    let mut x = [0u8; 8];
                    x[..w.len()].copy_from_slice(w);
                    h = (h ^ u64::from_le_bytes(x)).wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
        out.push(("index_full_tiles", h));
        // small split: GDN convolutions, PLE convolution, active and inactive index-tail rows (pos % 4 rows are live).
        let hb = host(e.d, e.st.z.small() * 4);
        unsafe { e.l.copy(hb.ptr as *mut c_void, e.st.small.ptr(), e.st.z.small() * 4, None)? };
        e.l.sync()?;
        let f = hb.as_slice();
        let fnv = |r: &[std::ops::Range<usize>]| {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for x in r {
                for &b in &f[x.start * 4..x.end * 4] {
                    h = (h ^ b as u64).wrapping_mul(0x0100_0000_01b3);
                }
            }
            h
        };
        let live = e.pos % 4;
        let tail = |i: usize, a: usize, b: usize| e.st.z.small_tail() + i * 384 + a * 128..e.st.z.small_tail() + i * 384 + b * 128;
        out.push(("small_gdn_conv", fnv(&[0..e.st.z.small_ple()])));
        out.push(("small_ple_conv", fnv(&[e.st.z.small_ple()..e.st.z.small_tail()])));
        out.push(("small_tail_live", fnv(&(0..10).map(|i| tail(i, 0, live)).collect::<Vec<_>>())));
        out.push(("small_tail_unused", fnv(&(0..10).map(|i| tail(i, live, 3)).collect::<Vec<_>>())));
        Ok(out)
    }

    /// Confirmed position of `slot` (for checks).
    pub fn slot_pos(&self, slot: usize) -> Option<usize> {
        if slot == self.active {
            Some(self.engine.pos)
        } else {
            self.parked.get(slot)?.as_ref().map(|p| p.pos)
        }
    }
}

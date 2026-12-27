//! One independent decode token per row. No sequence axis across requests.
use super::{swap::Pinned, *};
const LOG: usize = VOCAB as usize;
pub(super) struct Workspace<'m> {
    back: Pinned<'m>,
    pub(super) logits: Buf<'m>,
}
fn row(p: P, i: usize, stride: usize) -> P {
    p.wrapping_byte_add(i * stride * 4)
}
fn workspace_bytes(cap: usize, z: Shape) -> (usize, usize) {
    (cap * (LOG + z.h as usize + z.qsa()) * 4, cap * LOG * 4)
}

impl Engine<'_> {
    /// Additional host and device buffer payload after the first sequence
    /// (including optional MTP) is allocated. Include the lazy batch workspace.
    pub fn extra_resident_bytes(&self, slots: usize) -> (usize, usize) {
        if slots <= 1 { return (0, 0); }
        let s = &self.st;
        let mtp = self.mtp.as_ref().map(|m| [&m.kv_tokens, &m.kv_status, &m.pend_r]);
        let state = s.gdn.iter().chain([&s.small]).chain(&s.kv_tokens)
            .chain(&s.kv_status).chain(&s.index_keys).chain(mtp.into_iter().flatten())
            // Each virtual region has its own last page, including tiny status tables.
            .map(|b| b.vm.as_ref().map_or(b.p.size, |vm| vm.mapped())).sum::<usize>();
        let (host, logits) = workspace_bytes(slots, self.z);
        (host, logits.saturating_add(state.saturating_mul(slots - 1)).saturating_add(self.group_bytes(slots)))
    }
}

impl<'m> Resident<'m> {
    /// Allocate before publishing the HTTP port when checking startup budgets.
    pub fn prepare_batch(&mut self) -> Result<(), E> {
        if self.batch.is_none() && self.parked.len() > 1 {
            let cap = self.parked.len();
            let d = self.engine.d;
            let (host, device) = workspace_bytes(cap, self.engine.z);
            self.batch = Some(Workspace {
                back: Pinned::new(d, host)?,
                logits: Buf::try_new(d, device)?,
            });
        }
        Ok(())
    }

    /// Materialize extra sequences before the final startup budget check.
    pub fn prepare_slots(&mut self) -> Result<(), E> {
        if self.active != 0 || self.engine.pos != 0 || self.engine.verify_open()
            || self.parked.iter().flatten().any(|p| p.pos != 0) {
            return Err("slot preparation requires fresh resident".into());
        }
        self.prepare_batch()?;
        if self.mtp_enabled() && self.group_max() > 1 { self.prepare_group(self.group_max())?; }
        let zero = |b: &Buf| unsafe { self.engine.l.zero(b.p.ptr, b.p.size) };
        if let Some(w) = &self.batch { zero(&w.logits)?; }
        for parked in self.parked.iter().flatten() {
            let s = &parked.st;
            for b in s.gdn.iter().chain([&s.small]).chain(&s.kv_tokens)
                .chain(&s.kv_status).chain(&s.index_keys) { zero(b)?; }
            if let Some(t) = &parked.mtp {
                for b in [&t.kv_tokens, &t.kv_status, &t.pend_r] { zero(b)?; }
            }
        }
        self.engine.l.sync()?;
        Ok(())
    }

    /// (physical slot, confirmed position, next input token)
    pub fn decode_batch(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Vec<Output>, E> {
        let n = jobs.len();
        if self.failed
            || n < 2
            || n > self.parked.len()
            || n > self.engine.rows_max
            || self.engine.probe.is_some()
            || self.engine.profile.is_some()
            || self.engine.verify_open()
        {
            return Err("invalid batch or debug mode".into());
        }
        let mut seen = 0u32;
        for &(slot, pos, id) in jobs {
            if slot >= self.parked.len()
                || pos == 0
                || pos >= self.engine.ctx_max
                || id >= VOCAB
                || seen & (1 << slot) != 0
            {
                return Err("invalid decode item".into());
            }
            seen |= 1 << slot;
            self.select(slot)?;
            if self.engine.pos != pos {
                return Err("invalid decode position".into());
            }
            self.engine.fit_kv(pos + 1, false)?;
        }
        self.prepare_batch()?;
        // One SSD read batch; every row uses only its own preceding tokens.
        let mut hashes = vec![0u32; n * self.engine.m.ple_hash.n_heads()];
        for (i, &(slot, _, id)) in jobs.iter().enumerate() {
            self.select(slot)?;
            let e = &mut *self.engine;
            let tail: Vec<_> = ple_tail(&e.previous).iter().map(|&id| Some(e.text_id(id))).collect();
            let heads = e.m.ple_hash.n_heads();
            e.m.ple_hash
                .rows(id, &tail, &mut hashes[i * heads..(i + 1) * heads]);
            e.s.ids.as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&id.to_le_bytes());
        }
        let e = &mut *self.engine;
        let width = e.z.h as usize;
        ple_read(e.m, &mut self.ring, &hashes, e.s.ple_host[0].as_mut_slice())?;
        // Flash-Next: Einbettungen aus dem RAM, Zeile j = Auftrag j. MTP liest sie nach dem Schritt noch einmal.
        let ids: Vec<u32> = jobs.iter().map(|j| j.2).collect();
        e.unpack_rows(&ids)?;
        // In-order list. No CPU waits between slots or layers.
        self.engine.proj.independent = true;
        let result = self.enqueue(jobs);
        self.engine.proj.independent = false;
        self.failed = true;
        if let Err(err) = self.engine.l.sync() {
            self.quarantine = true;
            return Err(format!("decode_batch sync(n={n}): {err}").into());
        }
        result?;
        let bytes = self.batch.as_ref().unwrap().back.data.as_slice();
        let status = (LOG + width) * n * 4;
        if bytes[status..status + n * 4 * self.engine.z.qsa()].iter().any(|&x| x != 0) {
            return Err("invalid batch KV".into());
        }
        let read = |off: usize, len: usize| {
            bytes[off * 4..(off + len) * 4]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        // The compact transfer stores two contiguous arrays, IDs then values.
        let outputs = if self.engine.greedy {
            self.batch_top = (0..n)
                .map(|i| {
                    let word = |j: usize| bytes[4 * j..4 * j + 4].try_into().unwrap();
                    (u32::from_le_bytes(word(i)), f32::from_le_bytes(word(n + i)))
                })
                .collect();
            Vec::new()
        } else {
            (0..n)
                .map(|i| Output {
                    logits: read(i * LOG, LOG),
                    hidden: read(n * LOG + i * width, width),
                })
                .collect()
        };
        self.failed = false;
        if self.engine.mtp.is_some() {
            // MTP-Zellen der Batch-Slots in eigener Command-List nachführen (nach `self.failed = false`,
            // damit `self.select(slot)` sauber durchläuft und Hauptmodell-/MTP-KV nicht dieselbe
            // Single-Execbuf-VRAM-Residency teilen).
            self.feed_cells(jobs)?;
            self.failed = true;
            if let Err(err) = self.engine.l.sync() {
                self.quarantine = true;
                return Err(format!("mtp_feed_rows sync(n={n}): {err}").into());
            }
            self.failed = false;
        }
        for &(slot, _, id) in jobs {
            self.select(slot)?;
            let e = &mut *self.engine;
            e.pos += 1;
            e.previous.push(id);
            let excess = e.previous.len().saturating_sub(3);
            e.previous.drain(..excess);
        }
        Ok(outputs)
    }
    /// Zellen des Entwurfskopfs nach einem gemeinsamen Schritt, Zeile j gehört zu Auftrag j. Jede offene Zelle bekommt ihr Token,
    /// dann wartet der neue Zustand des Slots auf das nächste. Meist ist bei allen eine offen, dann rechnen sie zusammen.
    fn feed_cells(&mut self, jobs: &[(usize, usize, u32)]) -> Result<(), E> {
        let (hc, wide, (ids, unit)) = (self.engine.s.hc.ptr(), self.engine.z.s() as usize, self.engine.mtp_ids());
        let rin = self.engine.mtp.as_ref().unwrap().rin.ptr();
        let mut cells = Vec::with_capacity(jobs.len());
        for (j, &(slot, ..)) in jobs.iter().enumerate() {
            self.select(slot)?;
            let e = &*self.engine;
            let t = e.mtp.as_ref().unwrap();
            let Some((at, false)) = t.pend else { break };
            unsafe { e.l.copy(row(rin, j, wide) as *mut c_void, t.pend_r.ptr(), wide * 4, None)? };
            cells.push(MtpCell { tok: t.kv_tokens.ptr(), stat: t.kv_status.ptr(), first: at as u32, rope: e.rope_at(at as u32) });
        }
        if cells.len() == jobs.len() {
            let e = &mut *self.engine;
            // Vier HC-Ströme je Zeile: `eh_proj` sieht bis zu 32 Zeilen, bitgleich nur mit unabhängigem Gitter und ohne XMX.
            let saved = (std::mem::replace(&mut e.mode, Mode::Decode), std::mem::replace(&mut e.proj.independent, true), std::mem::replace(&mut e.xmx_from, u32::MAX));
            let r = e.mtp_core_inner(rin, ids, jobs.len() as u32, 0, None, Some((&cells, 0)));
            (e.mode, e.proj.independent, e.xmx_from) = saved;
            r?;
        }
        for (j, &(slot, pos, _)) in jobs.iter().enumerate() {
            self.select(slot)?;
            let e = &mut *self.engine;
            let t = e.mtp.as_mut().unwrap();
            if cells.len() == jobs.len() { t.pend = None; }
            e.mtp_feed_rows(row(hc, j, wide), ids.wrapping_byte_add(j * unit), 1, pos)?;
        }
        Ok(())
    }
    fn enqueue(&mut self, jobs: &[(usize, usize, u32)]) -> Result<(), E> {
        let n = jobs.len();
        let r = n as u32;
        let e = &mut *self.engine;
        let m = e.m;
        let z = e.z;
        let (width, nq, end) = (z.h as usize, z.qsa(), z.layers - 1);
        let hc = e.s.hc.ptr();
        e.launches = 0;
        e.embed_rows(hc, r)?;
        unsafe {
            e.l.copy(e.s.pe.p.ptr, e.s.ple_host[0].ptr as P, n * width * 4, None)?
        }
        let gtab = self.gdn_table(jobs)?;
        let qtab_pre = self.qsa_table(jobs)?;
        let qsa_max_stride = jobs
            .iter()
            .filter(|j| (j.1 + 1) / 4 > 512)
            .map(|j| (((j.1 + 1) / 4) as u32).next_multiple_of(16))
            .max();
        let (mut gd, mut qs) = (0, 0);
        for (i, ly) in m.catalog.layers.iter().take(z.layers).enumerate() {
            if i == 1 {
                self.ple_batch(jobs)?;
            }
            self.engine.mix(&ly.hc_attn, hc, r, i > 1)?;
            match &ly.mixer {
                Mixer::Gdn(_) => {
                    self.gdn_batch(i, gd, jobs, gtab)?;
                    gd += 1;
                }
                Mixer::Qsa(_) => {
                    // Projektionen einmal für alle Zeilen, slotgebundene Teile je Slot, Ausgang wieder gemeinsam (#494).
                    self.engine.qsa_proj(i, qs, r, true, true)?;
                    if qtab_pre {
                        self.engine.qsa_slots_batch_all(i, qs, n, qsa_max_stride)?;
                    } else if self.engine.qsa_slots_ok(jobs.iter().map(|j| j.1), n) {
                        // Stufe 3 (#515/#517): Indexer-Scores und Attention aller Slots in je einem Start.
                        let mut sl = Vec::with_capacity(n);
                        for (j, &(slot, pos, _)) in jobs.iter().enumerate() {
                            self.select(slot)?;
                            self.engine.qsa_slot_prep(i, qs, pos as u32, 1, j, &mut sl)?;
                        }
                        self.engine.qsa_slots_finish(qs, &sl)?;
                    } else {
                        for (j, &(slot, pos, _)) in jobs.iter().enumerate() {
                            self.select(slot)?;
                            let s = Span::one(&self.engine.st, j, pos, self.engine.shift);
                            self.engine.qsa_span(i, qs, &s, false)?;
                        }
                    }
                    self.engine.qsa_out(i, r)?;
                    qs += 1;
                }
            }
            let e = &mut *self.engine;
            let norm = if i == end {
                None
            } else {
                Some(e.w(&ly.hc_ffn.norm))
            };
            e.hc_update(hc, r, Some(false), norm)?;
            e.mix(&ly.hc_ffn, hc, r, i != end)?;
            let combined = e.moe(i, r)?;
            let next = match i {
                0 => None,
                _ if i == end => Some(e.w(&m.catalog.output_hc_norm)),
                _ => Some(e.w(&m.catalog.layers[i + 1].hc_attn.norm)),
            };
            e.hc_update(hc, r, Some(!combined), next)?;
        }
        let ws = self.batch.as_ref().unwrap();
        let back = ws.back.data.ptr.cast::<c_void>();
        let lg = ws.logits.ptr();
        let e = &mut *self.engine;
        let c = &m.catalog;
        let (xn, p, lo, inj, g, hidden) = (
            e.s.xn.ptr(),
            e.s.p.ptr(),
            e.s.lo.ptr(),
            e.s.inj.ptr(),
            e.s.g.ptr(),
            e.s.x.ptr(),
        );
        e.mm(&c.output_hc_down, xn, p, r)?;
        e.glue.hc_pre(&e.l, p, lo, inj, r, z.rank, z.rank)?;
        e.mm(&c.output_hc_up, lo, g, r)?;
        e.glue.hc_mix(&e.l, xn, g, hidden, r, z.h)?;
        e.output(hidden, lg, r)?;
        unsafe {
            // p is free after the output HC projection. Keep KV status offsets fixed.
            if e.greedy {
                e.xmx
                    .argmax_f32(&e.l, lg, p, p.wrapping_byte_add(n * 4), r, VOCAB)?;
                e.l.copy(back, p, n * 8, None)?;
            } else {
                e.l.copy(back, lg, n * LOG * 4, None)?;
                e.l.copy(
                    back.wrapping_byte_add(n * LOG * 4),
                    hidden,
                    n * width * 4,
                    None,
                )?;
            }
        }
        if qtab_pre {
            // 1 Gather-Start + 1 zusammenhängende Kopie statt n * 10 (80) serieller 4-Byte-Kopien!
            let e = &*self.engine;
            e.glue.gather_kv_status(&e.l, e.s.qtab.ptr(), lo, r)?;
            let dst = back.wrapping_byte_add(n * (LOG + width) * 4);
            unsafe { e.l.copy(dst, lo, n * nq * 4, None)? };
        } else {
            for (j, &(slot, pos, _)) in jobs.iter().enumerate() {
                self.select(slot)?;
                let e = &*self.engine;
                for (k, b) in e.st.kv_status.iter().enumerate() {
                    let dst = back.wrapping_byte_add((n * (LOG + width) + j * nq + k) * 4);
                    unsafe { e.l.copy(dst, b.ptr().wrapping_byte_add(pos * 4), 4, None)? }
                }
            }
        }
        Ok(())
    }
    fn ple_batch(&mut self, jobs: &[(usize, usize, u32)]) -> Result<(), E> {
        let e = &mut *self.engine;
        let pw = e.m.catalog.layers[1].ple.as_ref().unwrap();
        let r = jobs.len() as u32;
        let (h, wide) = (e.z.h, e.z.s());
        let s = &e.s;
        let (hc, pe, pk, pv, pq, gated, pn) = (
            s.hc.ptr(),
            s.pe.ptr(),
            s.pk.ptr(),
            s.pv.ptr(),
            s.pq.ptr(),
            s.gated.ptr(),
            s.pn.ptr(),
        );
        e.mm(&pw.key, pe, pk, r)?;
        e.mm(&pw.value, pe, pv, r)?;
        e.glue
            .rmsnorm(&e.l, pk, e.w(&pw.norm_key), pk, r, 4, h, wide, h, h)?;
        e.glue
            .rmsnorm(&e.l, hc, e.w(&pw.norm_query), pq, r, 4, h, wide, h, h)?;
        e.glue.ple_gate(&e.l, pk, pq, pv, gated, r, h)?;
        e.glue
            .rmsnorm(&e.l, gated, e.w(&pw.norm_conv), pn, r, 4, h, wide, h, h)?;
        for (j, &(slot, _, _)) in jobs.iter().enumerate() {
            self.select(slot)?;
            let e = &*self.engine;
            e.glue.conv4_silu(
                &e.l,
                3,
                row(pn, j, wide as usize),
                wide,
                e.st.ple_conv(),
                e.w(&pw.conv1d),
                pw.conv1d.ty == Ty::BF16,
                row(hc, j, wide as usize),
                wide,
                row(gated, j, wide as usize),
                true,
                wide,
                1,
            )?;
        }
        Ok(())
    }
    /// Zeigertabellen für GDN über alle Slots (#553-3): Faltungs- und GDN-Zustand je Schicht und Slot, eine Kopie
    /// je Schritt. `false` mit `IKARUS_GDN_SLOTS=0` (Weg je Slot).
    fn gdn_table(&mut self, jobs: &[(usize, usize, u32)]) -> Result<bool, E> {
        if jobs.len() > 64 || std::env::var("IKARUS_GDN_SLOTS").is_ok_and(|v| v == "0") {
            return Ok(false);
        }
        for (j, &(slot, _, _)) in jobs.iter().enumerate() {
            self.select(slot)?;
            let e = &mut *self.engine;
            for i in 0..e.z.gdn() {
                let (conv, gdn) = (e.st.gdn_conv(i) as u64, e.st.gdn[i].ptr() as u64);
                let h = e.s.gtab_h.as_mut_slice();
                let (a, b) = ((i * 64 + j) * 8, ((e.z.gdn() + i) * 64 + j) * 8);
                h[a..a + 8].copy_from_slice(&conv.to_le_bytes());
                h[b..b + 8].copy_from_slice(&gdn.to_le_bytes());
            }
        }
        let e = &*self.engine;
        // SAFETY: Host-Tabelle bleibt bis zum Sync am Schrittende unverändert.
        unsafe { e.l.copy(e.s.gtab.ptr() as *mut c_void, e.s.gtab_h.ptr as P, GTAB, None)? };
        Ok(true)
    }
    /// Zeigertabellen für alle 10 QSA-Schichten in einer einzigen 30-KiB-Kopie zu Schrittbeginn.
    /// Ermöglicht 0-ULP gebatchte QSA-Prep + KV-Status-Gather (`IKARUS_QSA_BATCH_PREP=0` zum Abschalten).
    fn qsa_table(&mut self, jobs: &[(usize, usize, u32)]) -> Result<bool, E> {
        let n = jobs.len();
        if n > 64
            || std::env::var("IKARUS_QSA_BATCH_PREP").is_ok_and(|v| v == "0")
            || !self.engine.qsa_slots_ok(jobs.iter().map(|j| j.1), n)
            || !self.engine.indexer.topk_batch_ok()
        {
            return Ok(false);
        }
        for (j, &(slot, pos, _)) in jobs.iter().enumerate() {
            self.select(slot)?;
            let e = &mut *self.engine;
            let use_idx = (pos + 1) / 4 > 512;
            // Hier rechnen nur Texttoken, der Anfang der Vierergruppe kann aber noch im Bild liegen.
            let rope = (pos as u32).wrapping_add_signed(e.shift);
            let back = pos % 4;
            let start = match &e.vision {
                Some(v) if back > 0 => v.images.positions(&e.previous, pos, &[], e.shift)?.0.map_or([rope - back as u32; 3], |t| t[3 - back]),
                _ => [rope - back as u32; 3],
            };
            let h = e.s.qtab_h.as_mut_slice();
            for qs in 0..e.z.qsa() {
                let off = qs * QTAB;
                let tok = e.st.kv_tokens[qs].ptr() as u64;
                let stat = e.st.kv_status[qs].ptr() as u64;
                let ikeys = e.st.index_keys[qs].ptr() as u64;
                let keys = if use_idx { ikeys } else { 0u64 };
                let itail = e.st.index_tail(qs) as u64;
                h[off + j * 8..off + j * 8 + 8].copy_from_slice(&tok.to_le_bytes());
                h[off + 512 + j * 8..off + 512 + j * 8 + 8].copy_from_slice(&stat.to_le_bytes());
                h[off + 1024 + j * 8..off + 1024 + j * 8 + 8].copy_from_slice(&keys.to_le_bytes());
                h[off + 1536 + j * 4..off + 1536 + j * 4 + 4].copy_from_slice(&(pos as u32).to_le_bytes());
                h[off + 1792 + j * 4..off + 1792 + j * 4 + 4].copy_from_slice(&rope.to_le_bytes());
                for (i, p) in start.iter().enumerate() { h[off + 3072 + j * 12 + i * 4..][..4].copy_from_slice(&p.to_le_bytes()); }
                h[off + 2048 + j * 8..off + 2048 + j * 8 + 8].copy_from_slice(&ikeys.to_le_bytes());
                h[off + 2560 + j * 8..off + 2560 + j * 8 + 8].copy_from_slice(&itail.to_le_bytes());
            }
        }
        let e = &*self.engine;
        // SAFETY: Host-Tabelle bleibt bis zum Sync am Schrittende unverändert.
        unsafe { e.l.copy(e.s.qtab.ptr() as *mut c_void, e.s.qtab_h.ptr as P, e.z.qsa() * QTAB, None)? };
        Ok(true)
    }
    fn gdn_batch(
        &mut self,
        layer: usize,
        index: usize,
        jobs: &[(usize, usize, u32)],
        gtab: bool,
    ) -> Result<(), E> {
        let e = &mut *self.engine;
        let Mixer::Gdn(gw) = &e.m.catalog.layers[layer].mixer else {
            unreachable!()
        };
        let s = &e.s;
        let z = e.z;
        let (conv, packed_w, inner) = (z.conv(), z.packed(), z.inner());
        let r = jobs.len() as u32;
        let (x, qkvz, ab, packed, o, o2, y) = (
            s.x.ptr(),
            s.qkvz.ptr(),
            s.ab.ptr(),
            s.packed.ptr(),
            s.o.ptr(),
            s.o2.ptr(),
            s.y.ptr(),
        );
        e.mm(&gw.qkv_gate, x, qkvz, r)?;
        let (gate, gate_row) = e.gate_rows(gw, x, qkvz, r)?;
        e.mm(&gw.beta_alpha, x, ab, r)?;
        if gtab {
            let states = e.s.gtab.ptr().wrapping_byte_add(index * 64 * 8);
            e.glue.conv4_silu_batch(&e.l, qkvz, z.qkvz(), states, e.w(&gw.conv1d), gw.conv1d.ty == Ty::BF16, packed, packed_w, conv, r)?;
        }
        for (j, &(slot, _, _)) in jobs.iter().enumerate().filter(|_| !gtab) {
            self.select(slot)?;
            let e = &*self.engine;
            e.glue.conv4_silu(
                &e.l,
                1,
                row(qkvz, j, z.qkvz() as usize),
                z.qkvz(),
                e.st.gdn_conv(index),
                e.w(&gw.conv1d),
                gw.conv1d.ty == Ty::BF16,
                row(packed, j, packed_w as usize),
                packed_w,
                std::ptr::null(),
                false,
                conv,
                1,
            )?;
        }
        let e = &*self.engine;
        e.glue
            .gdn_prep(&e.l, packed, ab, e.w(&gw.a), e.w(&gw.dt_bias), r)?;
        if gtab {
            let e = &mut *self.engine;
            let st = e.s.gtab.ptr().wrapping_byte_add((z.gdn() + index) * 64 * 8);
            // SAFETY: Zustände je Slot disjunkt, Tabelle bis zum Sync gültig; je Zeile bitgleich zu gdn(rows = 1).
            unsafe { e.xmx.gdn_decode_step1_batch(&e.l, r, st, st, packed, o)? };
        }
        for (j, &(slot, _, _)) in jobs.iter().enumerate().filter(|_| !gtab) {
            self.select(slot)?;
            let e = &mut *self.engine;
            unsafe {
                e.xmx.gdn(
                    &e.l,
                    e.mode == Mode::Fast,
                    1,
                    e.st.gdn[index].ptr(),
                    row(packed, j, packed_w as usize),
                    row(o, j, inner as usize),
                )?
            }
        }
        let e = &mut *self.engine;
        e.glue.norm_gate(
            &e.l,
            o,
            e.w(&gw.norm),
            gate,
            o2,
            r,
            z.v,
            128,
            inner,
            gate_row,
        )?;
        e.mm(&gw.out, o2, y, r)
    }
}

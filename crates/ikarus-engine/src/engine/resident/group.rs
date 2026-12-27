//! Gemeinsamer Prüfschritt über mehrere Slots: je Slot ein Fenster `[Anker, Entwürfe…]` beliebiger Länge, zusammen
//! höchstens `VERIFY_MAX` Zeilen. Projektionen, HC, Experten und Kopf rechnen alle Zeilen in einem Start, Rekurrenz,
//! Faltung und KV bleiben je Slot. Vorlage: `verify_group` (codex/joint-verify 5fa9623), dort B1/B4/B8 exakt bis acht Zeilen.
//! Indexer und Attention laufen über die Zeigertabellen des Slot-Stapels, eine Tabellenzeile je Eingabezeile.
use super::*;

/// Höchstens so viele Slots. Jeder über den ersten hinaus kostet einen zweiten GDN-Zustand (rund 62 MiB).
/// Bei acht Slots bleibt in `VERIFY_MAX` Zeilen kein Platz für einen Entwurf.
pub const GROUP_MAX: usize = VERIFY_MAX - 1;

struct Shadow<'m> { gdn: Vec<Buf<'m>>, snap: Buf<'m> }
struct Span { slot: usize, pos: usize, ids: Vec<u32>, base: usize }
impl Span {
    fn n(&self) -> u32 { self.ids.len() as u32 }
    fn at(&self, p: P, width: u32) -> P { p.wrapping_byte_add(self.base * width as usize * 4) }
}
#[derive(Default)]
pub(super) struct Group<'m> {
    /// Für die Fenster ab dem zweiten; das erste nimmt die Puffer von `Verify`.
    shadows: Vec<Shadow<'m>>,
    open: Vec<Span>,
}

impl Engine<'_> {
    /// Gerätespeicher der zusätzlichen GDN-Zustände bei `slots` Slots.
    pub(super) fn group_bytes(&self, slots: usize) -> usize {
        if self.mtp.is_none() { return 0; }
        (slots.min(GROUP_MAX) - 1) * (self.st.gdn.iter().map(|b| b.p.size).sum::<usize>() + self.st.small.p.size)
    }
}

impl Group<'_> {
    /// Rows of the open windows, 0 without a group.
    pub(super) fn rows(&self) -> usize { self.open.iter().map(|s| s.ids.len()).sum() }
}

impl<'m> Resident<'m> {
    /// So viele Slots prüft ein Schritt höchstens gemeinsam (0: gar nicht).
    pub fn group_max(&self) -> usize {
        let e = &*self.engine;
        if self.parked.len() < 2 || e.rows_max < VERIFY_MAX || e.probe.is_some() || e.profile.is_some() || e.verify_logits { 0 }
        else { self.parked.len().min(GROUP_MAX) }
    }

    pub(super) fn prepare_group(&mut self, n: usize) -> Result<(), E> {
        self.engine.ensure_verify();
        while self.group.shadows.len() + 1 < n {
            let st = &self.engine.st;
            let s = Shadow { gdn: st.gdn.iter().map(Buf::try_like).collect::<Result<_, _>>()?, snap: st.small.try_like()? };
            self.group.shadows.push(s);
        }
        Ok(())
    }

    /// Entwürfe mehrerer Slots, je Auftrag (Slot, bestätigte Position, Anker, Anzahl ≥ 1), zusammen höchstens `VERIFY_MAX`.
    /// Je Tiefe rechnet Block 40 alle noch aktiven Slots in einem Durchgang; Ergebnis und MTP-KV wie `draft` je Slot.
    /// `None`: nur einzeln möglich, es ist nichts geschehen.
    #[allow(clippy::type_complexity)]
    pub fn draft_group(&mut self, jobs: &[(usize, usize, u32, usize)]) -> Result<Option<Vec<Vec<(u32, f32)>>>, E> {
        if self.failed || self.engine.mtp.is_none() || self.engine.verify_open() { return Err("group draft on a busy resident".into()); }
        let total: usize = jobs.iter().map(|j| j.3).sum();
        if jobs.len() < 2 || jobs.len() > self.group_max() || total > VERIFY_MAX { return Ok(None); }
        let mut seen = 0u32;
        for &(slot, pos, anchor, k) in jobs {
            if slot >= self.parked.len() || seen & (1 << slot) != 0 || k == 0 || anchor >= VOCAB || self.slot_pos(slot) != Some(pos) || pos + k > self.engine.ctx_max {
                return Err("invalid group draft".into());
            }
            seen |= 1 << slot;
            self.select(slot)?;
            let e = &*self.engine;
            // Ohne offene Zelle meldet `draft` den Fehler, vor `att_split_from` und mit Bildpositionen rechnet es einzeln.
            if !matches!(e.mtp.as_ref().unwrap().pend, Some((p, false)) if p + 1 == pos && p >= e.att_split_from) || e.rope_from.is_some() { return Ok(None); }
        }
        let r = self.group_draft(jobs);
        if r.is_err() {
            self.failed = true;
            if self.engine.l.sync().is_err() { self.quarantine = true; }
        }
        r.map(Some)
    }

    fn group_draft(&mut self, jobs: &[(usize, usize, u32, usize)]) -> Result<Vec<Vec<(u32, f32)>>, E> {
        // Tiefste zuerst: Die aktiven Zeilen jeder Tiefe liegen dann vorn, Zeile i bleibt derselbe Slot.
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        order.sort_by_key(|&j| std::cmp::Reverse(jobs[j].3));
        for &j in &order {
            self.select(jobs[j].0)?;
            self.engine.fit_kv(jobs[j].1 - 1 + jobs[j].3, false)?;
        }
        if self.engine.z.flash || self.engine.mtp_stop { return self.group_draft_host(jobs, &order); }
        let row = S as usize * 4;
        self.engine.mtp.as_mut().unwrap().ids_slot ^= 1;
        let mut cells = Vec::with_capacity(jobs.len());
        for (i, &j) in order.iter().enumerate() {
            let (slot, pos, anchor, _) = jobs[j];
            self.select(slot)?;
            let e = &mut *self.engine;
            let rope = e.rope_at(pos as u32 - 1);
            let t = e.mtp.as_mut().unwrap();
            t.ids[t.ids_slot].as_mut_slice()[i * 4..i * 4 + 4].copy_from_slice(&anchor.to_le_bytes());
            unsafe { e.l.copy(t.rin.ptr().wrapping_byte_add(i * row) as *mut c_void, t.pend_r.ptr(), row, None)? };
            cells.push(MtpCell { tok: t.kv_tokens.ptr(), stat: t.kv_status.ptr(), first: pos as u32 - 1, rope });
            t.pend = Some((pos - 1, true));
        }
        let e = &mut *self.engine;
        let t = e.mtp.as_ref().unwrap();
        let (mut src, mut ids, rm, drafts, back) = (t.rin.ptr(), t.ids[t.ids_slot].ptr as P, t.rm.ptr(), t.drafts.ptr(), t.back.ptr as *mut c_void);
        let saved = (e.mode, e.proj.independent);
        // Vier HC-Ströme je Zeile: `eh_proj` sieht mehr als acht Zeilen, bitgleich nur mit unabhängigem Gitter.
        (e.mode, e.proj.independent) = (Mode::Decode, true);
        let (mut base, mut starts, mut r) = (0, Vec::new(), Ok(()));
        for depth in 0..jobs[order[0]].3 {
            cells.truncate(order.iter().take_while(|&&j| jobs[j].3 > depth).count());
            r = e.mtp_core_inner(src, ids, cells.len() as u32, 0, Some(base), Some((&cells, depth)));
            if r.is_err() { break; }
            (src, ids) = (rm, drafts.wrapping_byte_add(base * 4));
            starts.push(base);
            base += cells.len();
            for c in &mut cells { c.first += 1; c.rope.0 = c.rope.0.wrapping_add(1); }
        }
        (e.mode, e.proj.independent) = saved;
        r?;
        unsafe { e.l.copy(back, drafts, 128, None)? };
        e.l.sync()?;
        let b = e.mtp.as_ref().unwrap().back.as_slice();
        let w = |i: usize| <[u8; 4]>::try_from(&b[4 * i..4 * i + 4]).unwrap();
        let mut out = vec![Vec::new(); jobs.len()];
        for (i, &j) in order.iter().enumerate() {
            out[j] = starts[..jobs[j].3].iter().map(|s| (u32::from_le_bytes(w(s + i)), f32::from_le_bytes(w(8 + s + i)))).collect();
        }
        if out.iter().flatten().any(|&(id, v)| id >= VOCAB || !v.is_finite()) { return Err("invalid group draft result".into()); }
        Ok(out)
    }

    /// `draft_host` für mehrere Slots: Der Host liest jede Tiefe zurück. Wer unsicher
    /// wird oder genug hat, scheidet aus; die letzte Zeile rückt dann mit ihrem R an seine Stelle.
    fn group_draft_host(&mut self, jobs: &[(usize, usize, u32, usize)], order: &[usize]) -> Result<Vec<Vec<(u32, f32)>>, E> {
        let row = self.engine.z.s() as usize * 4;
        // Je Zeile: Auftrag, nächstes Token, Zelle.
        let mut live = Vec::with_capacity(jobs.len());
        for (i, &j) in order.iter().enumerate() {
            let (slot, pos, anchor, _) = jobs[j];
            self.select(slot)?;
            let e = &mut *self.engine;
            let rope = e.rope_at(pos as u32 - 1);
            let t = e.mtp.as_mut().unwrap();
            unsafe { e.l.copy(t.rin.ptr().wrapping_byte_add(i * row) as *mut c_void, t.pend_r.ptr(), row, None)? };
            t.pend = Some((pos - 1, true));
            live.push((j, anchor, MtpCell { tok: t.kv_tokens.ptr(), stat: t.kv_status.ptr(), first: pos as u32 - 1, rope }));
        }
        let e = &mut *self.engine;
        let min_p = if e.mtp_skip_softmax { f32::NEG_INFINITY } else { e.mtp_min_p };
        let t = e.mtp.as_mut().unwrap();
        t.ids_slot ^= 1;
        let (ids_d, rin, rm, drafts, back) = (t.ids[t.ids_slot].ptr as P, t.rin.ptr(), t.rm.ptr(), t.drafts.ptr(), t.back.ptr as *mut c_void);
        let saved = (e.mode, e.proj.independent);
        // Qwen4 wie in `group_draft`: `eh_proj` sieht vier Ströme je Zeile, bitgleich nur mit unabhängigem Gitter.
        if e.z.flash { e.proj.independent = false; } else { (e.mode, e.proj.independent) = (Mode::Decode, true); }
        let (mut out, mut src, mut r) = (vec![Vec::new(); jobs.len()], rin, Ok(()));
        for depth in 0.. {
            if live.is_empty() { break; }
            r = (|| {
                let ids: Vec<u32> = live.iter().map(|l| l.1).collect();
                e.draft_input(&ids)?;
                let cells: Vec<MtpCell> = live.iter().map(|l| l.2).collect();
                e.mtp_core_inner(src, ids_d, live.len() as u32, 0, Some(0), Some((&cells, 0)))?;
                unsafe { e.l.copy(back, drafts, 128, None)? };
                e.l.sync()?;
                src = rm;
                let b = e.mtp.as_ref().unwrap().back.as_slice();
                let w = |i: usize| <[u8; 4]>::try_from(&b[4 * i..4 * i + 4]).unwrap();
                let got: Vec<_> = (0..live.len()).map(|i| (u32::from_le_bytes(w(i)), f32::from_le_bytes(w(8 + i)), f32::from_le_bytes(w(24 + i)))).collect();
                for i in (0..live.len()).rev() {
                    let (id, v, p) = got[i];
                    if id >= VOCAB || !v.is_finite() { return Err(E::from("invalid group draft result")); }
                    let (l, sure) = (&mut live[i], p >= min_p);
                    if sure { out[l.0].push((id, v)); }
                    if sure && depth + 1 < jobs[l.0].3 {
                        l.1 = id;
                        l.2.first += 1;
                        l.2.rope.0 = l.2.rope.0.wrapping_add(1);
                        continue;
                    }
                    let end = live.len() - 1;
                    if i < end { unsafe { e.l.copy(rm.wrapping_byte_add(i * row) as *mut c_void, rm.wrapping_byte_add(end * row), row, None)? }; }
                    live.swap_remove(i);
                }
                Ok(())
            })();
            if r.is_err() { break; }
        }
        (e.mode, e.proj.independent) = saved;
        r?;
        Ok(out)
    }

    /// Top-1 (ID, Logit) jeder Zeile, je Fenster (Slot, bestätigte Position, Anker und Entwürfe). `None`: Diese Fenster
    /// rechnet nur `verify` einzeln, es ist nichts geschehen. Danach muss `accept_group` folgen, bis dahin ist alles andere gesperrt.
    #[allow(clippy::type_complexity)]
    pub fn verify_group(&mut self, jobs: &[(usize, usize, &[u32])]) -> Result<Option<Vec<Vec<(u32, f32)>>>, E> {
        if self.failed || self.engine.verify_open() { return Err("group verify on a busy resident".into()); }
        let rows: usize = jobs.iter().map(|j| j.2.len()).sum();
        if jobs.len() < 2 || jobs.len() > self.group_max() || rows > VERIFY_MAX { return Ok(None); }
        let (mut spans, mut base, mut seen) = (Vec::with_capacity(jobs.len()), 0, 0u32);
        for &(slot, pos, ids) in jobs {
            if slot >= self.parked.len() || seen & (1 << slot) != 0 || pos == 0 || self.slot_pos(slot) != Some(pos)
                || ids.is_empty() || pos + ids.len() > self.engine.ctx_max || ids.iter().any(|&id| id >= VOCAB)
            {
                return Err("invalid group window".into());
            }
            seen |= 1 << slot;
            self.select(slot)?;
            let e = &*self.engine;
            // Reicht die laufende Vierergruppe in ein Bild, braucht ihre Position die Tabelle des Einzelschritts.
            if let Some(v) = &e.vision && v.images.positions(&e.previous, pos, ids, e.shift)?.0.is_some() { return Ok(None); }
            spans.push(Span { slot, pos, ids: ids.to_vec(), base });
            base += ids.len();
        }
        let saved = self.engine.mode;
        self.engine.mode = Mode::Decode;
        let split = self.engine.qsa_slots_ok(spans.iter().map(|s| s.pos), rows) && self.engine.indexer.topk_batch_ok();
        let r = if split { self.group_step(&spans, rows).map(Some) } else { Ok(None) };
        self.engine.mode = saved;
        if r.is_err() && self.engine.l.sync().is_err() { self.quarantine = true; }
        if !matches!(r, Ok(None)) { self.failed = true; }
        self.group.open = spans;
        let Some(top) = r? else { self.group.open.clear(); return Ok(None) };
        Ok(Some(self.group.open.iter().map(|s| top[s.base..s.base + s.ids.len()].to_vec()).collect()))
    }

    fn group_step(&mut self, spans: &[Span], rows: usize) -> Result<Vec<(u32, f32)>, E> {
        self.prepare_group(spans.len())?;
        for s in spans {
            self.select(s.slot)?;
            self.engine.fit_kv(s.pos + s.ids.len(), false)?;
        }
        for s in spans {
            for (c, id) in self.engine.s.ids.as_mut_slice()[s.base * 4..].chunks_exact_mut(4).zip(&s.ids) { c.copy_from_slice(&id.to_le_bytes()); }
        }
        self.group_enqueue(spans, rows)?;
        self.engine.l.sync()?;
        let b = self.engine.s.back.as_slice();
        if b[STATUS..STATUS + rows * 4 * self.engine.z.qsa()].iter().any(|&x| x != 0) { return Err("group KV status".into()); }
        let w = |i: usize| <[u8; 4]>::try_from(&b[4 * i..4 * i + 4]).unwrap();
        let top: Vec<_> = (0..rows).map(|i| (u32::from_le_bytes(w(i)), f32::from_le_bytes(w(rows + i)))).collect();
        if top.iter().any(|&(id, v)| id >= VOCAB || !v.is_finite()) { return Err("invalid GPU top1 in group".into()); }
        Ok(top)
    }

    /// Eine SSD-Anfrage für alle Zeilen. Jede Zeile sieht nur die Token davor aus ihrem eigenen Slot.
    fn group_ple(&mut self, spans: &[Span], rows: usize) -> Result<(), E> {
        let heads = self.engine.m.ple_hash.n_heads();
        let mut hashes = vec![0u32; rows * heads];
        for s in spans {
            self.select(s.slot)?;
            let e = &*self.engine;
            let mut seen: Vec<_> = ple_tail(&e.previous).iter().map(|&id| Some(e.text_id(id))).collect();
            for (k, &id) in s.ids.iter().enumerate() {
                let at = (s.base + k) * heads;
                e.m.ple_hash.rows(id, &seen, &mut hashes[at..at + heads]);
                seen.push(Some(id));
            }
        }
        let e = &mut *self.engine;
        let (h, wide) = (e.z.h, e.z.s());
        ple_read(e.m, &mut self.ring, &hashes, e.s.ple_host[0].as_mut_slice())?;
        unsafe { e.l.copy(e.s.pe.p.ptr, e.s.ple_host[0].ptr as P, rows * h as usize * 4, None)? };
        let pw = e.m.catalog.layers[1].ple.as_ref().unwrap();
        let (s, r) = (&e.s, rows as u32);
        let (hc, pe, pk, pv, pq, gated, pn) = (s.hc.ptr(), s.pe.ptr(), s.pk.ptr(), s.pv.ptr(), s.pq.ptr(), s.gated.ptr(), e.vf.as_ref().unwrap().pn.ptr());
        e.mm(&pw.key, pe, pk, r)?;
        e.mm(&pw.value, pe, pv, r)?;
        e.glue.rmsnorm(&e.l, pk, e.w(&pw.norm_key), pk, r, 4, h, wide, h, h)?;
        e.glue.rmsnorm(&e.l, hc, e.w(&pw.norm_query), pq, r, 4, h, wide, h, h)?;
        e.glue.ple_gate(&e.l, pk, pq, pv, gated, r, h)?;
        e.glue.rmsnorm(&e.l, gated, e.w(&pw.norm_conv), pn, r, 4, h, wide, h, h)?;
        for s in spans {
            self.select(s.slot)?;
            let e = &*self.engine;
            e.glue.conv4_silu(&e.l, 3, s.at(pn, wide), wide, e.st.ple_conv(), e.w(&pw.conv1d), pw.conv1d.ty == Ty::BF16, s.at(hc, wide), wide,
                s.at(gated, wide), true, wide, s.n())?;
        }
        Ok(())
    }

    fn group_enqueue(&mut self, spans: &[Span], rows: usize) -> Result<(), E> {
        let r = rows as u32;
        for (j, s) in spans.iter().enumerate() {
            self.select(s.slot)?;
            let e = &*self.engine;
            let snap = if j == 0 { &e.vf.as_ref().unwrap().snap } else { &self.group.shadows[j - 1].snap };
            unsafe { e.l.copy(snap.p.ptr, e.st.small.ptr(), e.z.small() * 4, None)? };
        }
        let e = &mut *self.engine;
        let (m, hc, z) = (e.m, e.s.hc.ptr(), e.z);
        let last = z.layers - 1;
        e.launches = 0;
        let ids: Vec<u32> = spans.iter().flat_map(|s| s.ids.iter().copied()).collect();
        e.unpack_rows(&ids)?;
        e.embed_rows(hc, r)?;
        let (mut gd, mut qs) = (0, 0);
        for (i, ly) in m.catalog.layers.iter().take(z.layers).enumerate() {
            // Die SSD liest, während Schicht 0 rechnet.
            if i == 1 { self.group_ple(spans, rows)?; }
            self.engine.mix(&ly.hc_attn, hc, r, i > 1)?;
            match &ly.mixer {
                Mixer::Gdn(gw) => {
                    let e = &mut *self.engine;
                    let v = e.vf.as_ref().unwrap();
                    let (x, q, ab, p, o, o2, y) = (e.s.x.ptr(), v.qkvz[gd].ptr(), e.s.ab.ptr(), v.packed[gd].ptr(), e.s.o.ptr(), e.s.o2.ptr(), e.s.y.ptr());
                    e.mm(&gw.qkv_gate, x, q, r)?;
                    let (gate, gate_row) = e.gate_rows(gw, x, q, r)?;
                    e.mm(&gw.beta_alpha, x, ab, r)?;
                    for (j, s) in spans.iter().enumerate() {
                        self.select(s.slot)?;
                        let e = &mut *self.engine;
                        let next = if j == 0 { &e.vf.as_ref().unwrap().alt_gdn[gd] } else { &self.group.shadows[j - 1].gdn[gd] }.ptr();
                        // SAFETY: Zustände je Slot getrennt, der alte bleibt bis accept_group unverändert.
                        unsafe {
                            e.xmx.gdn_decode_prep(&e.l, s.at(q, z.qkvz()), e.st.gdn_conv(gd), e.w(&gw.conv1d), gw.conv1d.ty == Ty::BF16, s.at(ab, 2 * z.v),
                                e.w(&gw.a), e.w(&gw.dt_bias), s.at(p, z.packed()), s.n())?;
                            e.xmx.gdn_io(&e.l, s.n(), e.st.gdn[gd].ptr(), next, s.at(p, z.packed()), s.at(o, z.inner()))?;
                        }
                    }
                    let e = &mut *self.engine;
                    e.glue.norm_gate(&e.l, o, e.w(&gw.norm), gate, o2, r, z.v, 128, z.inner(), gate_row)?;
                    e.mm(&gw.out, o2, y, r)?;
                    gd += 1;
                }
                Mixer::Qsa(_) => {
                    self.engine.qsa_proj(i, qs, r, true, true)?;
                    let e = &*self.engine;
                    unsafe { e.l.copy(e.vf.as_ref().unwrap().iraw[qs].p.ptr, e.s.iraw.ptr(), rows * 128 * 4, None)? };
                    let mut sl = Vec::with_capacity(rows);
                    for s in spans {
                        self.select(s.slot)?;
                        self.engine.qsa_slot_prep(i, qs, s.pos as u32, s.n(), s.base, &mut sl)?;
                    }
                    self.engine.qsa_slots_finish(qs, &sl)?;
                    self.engine.qsa_out(i, r)?;
                    qs += 1;
                }
            }
            let e = &mut *self.engine;
            let end = i == last;
            e.hc_update(hc, r, Some(false), if end { None } else { Some(e.w(&ly.hc_ffn.norm)) })?;
            e.mix(&ly.hc_ffn, hc, r, !end)?;
            let combined = e.moe(i, r)?;
            let next = match i {
                0 => None,
                _ if i == last => Some(e.w(&m.catalog.output_hc_norm)),
                _ => Some(e.w(&m.catalog.layers[i + 1].hc_attn.norm)),
            };
            e.hc_update(hc, r, Some(!combined), next)?;
        }
        let e = &mut *self.engine;
        let (c, s) = (&m.catalog, &e.s);
        let (xn, p, lo, inj, g, hid, lg) = (s.xn.ptr(), s.p.ptr(), s.lo.ptr(), s.inj.ptr(), s.g.ptr(), s.hidden.ptr(), s.out_logits.ptr());
        e.mm(&c.output_hc_down, xn, p, r)?;
        e.glue.hc_pre(&e.l, p, lo, inj, r, z.rank, z.rank)?;
        e.mm(&c.output_hc_up, lo, g, r)?;
        e.glue.hc_mix(&e.l, xn, g, hid, r, z.h)?;
        e.output(hid, lg, r)?;
        let back = e.s.back.ptr as *mut c_void;
        unsafe {
            e.xmx.argmax_f32(&e.l, lg, p, p.wrapping_byte_add(rows * 4), r, VOCAB)?;
            e.l.copy(back, p, rows * 8, None)?;
            e.glue.gather_kv_status(&e.l, e.s.qtab.ptr(), lo, r)?;
            e.l.copy(back.wrapping_byte_add(STATUS), lo, rows * z.qsa() * 4, None)?;
        }
        Ok(())
    }

    /// Behält je Fenster die ersten `keep` Zeilen (mindestens eine), in der Reihenfolge von `verify_group`.
    pub fn accept_group(&mut self, keep: &[usize]) -> Result<(), E> {
        let spans = std::mem::take(&mut self.group.open);
        if spans.is_empty() || self.quarantine || keep.len() != spans.len() || keep.iter().zip(&spans).any(|(&n, s)| n == 0 || n > s.ids.len()) {
            return Err("invalid group acceptance".into());
        }
        self.failed = false;
        let mut r = self.group_accept(&spans, keep);
        // Die Token-IDs der Entwurfszellen liegen im Host-Puffer, den der nächste Schritt überschreibt.
        if let Err(e) = self.engine.l.sync() { self.quarantine = true; r = Err(e.into()); }
        self.failed = r.is_err();
        r
    }

    fn group_accept(&mut self, spans: &[Span], keep: &[usize]) -> Result<(), E> {
        for (j, (s, &n)) in spans.iter().zip(keep).enumerate() {
            self.select(s.slot)?;
            let e = &mut *self.engine;
            let v = e.vf.as_mut().unwrap();
            if n == s.ids.len() {
                std::mem::swap(&mut e.st.gdn, if j == 0 { &mut v.alt_gdn } else { &mut self.group.shadows[j - 1].gdn });
            } else {
                // Wie `accept_rows`: kleine Zustände zurück, dann die ersten n Zeilen mit denselben Kerneln fortschreiben.
                let (r, snap) = (n as u32, if j == 0 { &v.snap } else { &self.group.shadows[j - 1].snap });
                unsafe { e.l.copy(e.st.small.p.ptr, snap.ptr(), e.z.small() * 4, None)? };
                let z = e.z;
                for i in 0..z.gdn() {
                    let g = e.st.gdn[i].ptr();
                    unsafe { e.xmx.gdn_io(&e.l, r, g, g, s.at(v.packed[i].ptr(), z.packed()), v.out.ptr())? };
                    e.glue.conv_state(&e.l, 1, s.at(v.qkvz[i].ptr(), z.qkvz()), z.qkvz(), e.st.gdn_conv(i), z.conv(), r)?;
                }
                for i in 0..z.qsa() { e.glue.index_tail(&e.l, s.at(v.iraw[i].ptr(), 128), e.st.index_tail(i), s.pos as u32, r)?; }
                e.glue.conv_state(&e.l, 3, s.at(v.pn.ptr(), z.s()), z.s(), e.st.ple_conv(), z.s(), r)?;
            }
            if e.mtp.is_some() {
                let (all, unit) = e.mtp_ids();
                let (hc, ids) = (s.at(e.s.hc.ptr(), e.z.s()), all.wrapping_byte_add(s.base * unit));
                e.mtp_feed_rows(hc, ids, n, s.pos)?;
            }
            e.pos = s.pos + n;
            e.previous.extend_from_slice(&s.ids[..n]);
            let old = e.previous.len().saturating_sub(3);
            e.previous.drain(..old);
        }
        Ok(())
    }
}
/// Byte des KV-Status im Rückgabepuffer, hinter den Top-1 aller Zeilen.
const STATUS: usize = 4096;

//! Ein Durchgang: Abschnitte mehrerer Folgen laufen gemeinsam durch alle Schichten.
//!
//! Zeilenweise Kernel rechnen über alle Zeilen auf einmal. Nur was am Zustand einer Folge hängt (Faltung, GDN, KV, Attention),
//! läuft je Abschnitt (`Span`). Zwischen zwei Schichten lebt alles in `Run` und im Arbeitsspeicher der Bahn. Ein langer Durchgang
//! kann dort anhalten, damit die anderen Folgen weiter antworten. Ein Decode- oder Prüfschritt ist ein Durchgang mit einem Abschnitt.
use super::*;

/// So viele Zeilen hat der Arbeitsspeicher für Decode und Prüfschritte.
pub(super) const DECODE_ROWS: usize = 64;
/// So viele Zeilen nimmt ein kurzer Durchgang höchstens auf.
pub const SHORT: usize = 512;
/// Bytes je Zeile mit Logits in `Scratch::back`: Logits, verborgener Zustand.
fn head_bytes(z: Shape) -> usize { (VOCAB + z.h) as usize * 4 }
/// Größe von `Scratch::back`: bis zu `VERIFY_MAX` Köpfe, dann der KV-Status aller Zeilen und Schichten.
pub(super) fn back_bytes(z: Shape, rows: usize) -> usize { VERIFY_MAX * head_bytes(z) + z.qsa() * rows * 4 }

/// Zeiger auf den Zustand einer Folge. Auch wachsender KV behält seine Adresse.
pub(super) struct Seq { z: Shape, small: P, gdn: Vec<P>, pub(super) tokens: Vec<P>, pub(super) status: Vec<P>, keys: Vec<P> }
impl Seq {
    pub(super) fn new(st: &State) -> Self {
        let all = |v: &[Buf]| v.iter().map(Buf::ptr).collect();
        Seq { z: st.z, small: st.small.ptr(), gdn: all(&st.gdn), tokens: all(&st.kv_tokens), status: all(&st.kv_status), keys: all(&st.index_keys) }
    }
    pub(super) fn gdn(&self, i: usize) -> (P, P) { (self.gdn[i], self.z.gdn_conv(self.small, i)) }
    pub(super) fn ple(&self) -> P { self.z.ple_conv(self.small) }
    pub(super) fn index(&self, i: usize) -> (P, P) { (self.keys[i], self.z.index_tail(self.small, i)) }
}

/// Abschnitt einer Folge in einem Durchgang: `rows` Zeilen ab Zeile `row`, die erste steht an Position `first`.
pub(super) struct Span {
    pub(super) st: Seq, pub(super) row: usize, pub(super) rows: u32, pub(super) first: u32,
    /// Abstand von Position zu Zelle vor und nach dem Abschnitt. `table`: Positionen je Zeile, wenn ein Bild in Reichweite ist.
    shift: i32, shift_after: i32, table: P,
    /// Token und die zwei davor.
    ids: Vec<u32>, tail: Vec<u32>,
    /// Bildzeilen: (Zeile im Abschnitt, Anzahl, Werte, erste Zeile darin).
    images: Vec<(usize, usize, crate::images::Rows, usize)>,
    /// Logits der letzten Zeile gesucht. `feed`: So viele letzte Zeilen liest der Entwurfskopf später noch.
    last: bool, feed: u32,
}
impl Span {
    /// Eine Textzeile einer Folge im gemeinsamen Decode-Schritt.
    pub(super) fn one(st: &State, row: usize, pos: usize, shift: i32) -> Self {
        Span { st: Seq::new(st), row, rows: 1, first: pos as u32, shift, shift_after: shift, table: std::ptr::null(), ids: Vec::new(), tail: Vec::new(), images: Vec::new(), last: false, feed: 0 }
    }
    /// `p` ist ein Feld mit `width` Werten zu 4 Byte je Zeile des Durchgangs.
    pub(super) fn at(&self, p: P, width: u32) -> P { p.wrapping_byte_add(self.row * width as usize * 4) }
    pub(super) fn rope(&self) -> (u32, P) { (self.first.wrapping_add_signed(self.shift), self.table) }
    /// Ab 512 Gruppen wählt der Indexer aus, darunter liest die Attention alle.
    pub(super) fn indexed(&self) -> bool { (self.first + self.rows) / 4 > 512 }
    fn end(&self) -> usize { self.row + self.rows as usize }
}

/// Stand eines Durchgangs zwischen zwei Schichten.
pub(super) struct Run {
    spans: Vec<Span>, rows: u32,
    layer: usize, gdn: usize, qsa: usize,
    /// hc ist für den nächsten Mix schon normiert (xn, inv aus dem vorigen HC-Schritt).
    normed: bool, hc_fmt: u8,
    /// Zeilen eines Prompts, kein Decode- oder Prüfschritt.
    prompt: bool,
    /// PLE-Zeilen: laufendes Lesen und je Abschnitt (Puffer, Zeile darin). Danach die Token, die bald folgen: (die zwei davor, Token).
    read: Option<PleRead>, from: Vec<(usize, usize)>, next: Vec<(Vec<u32>, Vec<u32>)>,
    start: std::time::Instant,
}
impl Run {
    fn heads(&self) -> usize { self.spans.iter().filter(|s| s.last).count() }
    /// Erste Zeile, die der Entwurfskopf braucht.
    fn feed_from(&self) -> Option<usize> { self.spans.iter().filter(|s| s.feed > 0).map(|s| s.end() - s.feed as usize).min() }
}

/// PLE-Zeilen einer Bahn: eigener Lesering und was schon für den nächsten Durchgang gelesen wird.
pub(super) struct Ple<'m> { ahead: Option<Ahead>, ring: Box<PleUring<'m>> }
struct Ahead { read: PleRead, buf: usize, parts: Vec<(Vec<u32>, Vec<u32>)> }
impl<'m> Ple<'m> {
    pub(super) fn new(m: &'m Model) -> Result<Self, E> { Ok(Ple { ahead: None, ring: Box::new(PleUring::new(&m.ple, 256)?) }) }
}
/// Laufendes Lesen in einem eigenen Thread. Wer es verwirft, wartet auf das Ende.
struct PleRead(Option<std::thread::JoinHandle<Result<f64, String>>>);
impl PleRead {
    /// Dauer des Lesens in Sekunden.
    fn wait(mut self) -> Result<f64, E> { Ok(self.0.take().unwrap().join().map_err(|_| "PLE: Lesethread abgestürzt")??) }
}
impl Drop for PleRead {
    fn drop(&mut self) { if let Some(h) = self.0.take() { let _ = h.join(); } }
}

impl<'m> Engine<'m> {
    /// Abschnitt der gewählten Folge ab Zeile `row`. `nth`: Nummer im Durchgang, `after`: so viele Token folgen sicher noch.
    pub(super) fn span(&mut self, nth: usize, row: usize, ids: &[u32], last: bool, after: usize) -> Result<Span, E> {
        let (first, rows) = (self.pos, ids.len());
        if first + rows > self.ctx_max { return Err(format!("Kontext {} > {}", first + rows, self.ctx_max).into()); }
        self.fit_kv(first + rows, false)?;
        let plain: Vec<u32> = ids.iter().map(|&id| self.text_id(id)).collect();
        for (c, id) in self.s.ids.as_mut_slice().as_chunks_mut::<4>().0[row..].iter_mut().zip(plain) { *c = id.to_le_bytes(); }
        let (mut table, mut shift_after, mut images) = (std::ptr::null(), self.shift, Vec::new());
        if let Some(v) = &self.vision {
            images = v.images.runs(ids)?;
            let (t, shift) = v.images.positions(&self.previous, first, ids, self.shift)?;
            shift_after = shift;
            if let Some(t) = t {
                // Drei Zellen davor gehören dazu.
                let (at, b) = ((row + 3 * nth) * 12, t.as_flattened());
                for (o, v) in self.s.rope_h.as_mut_slice()[at..].as_chunks_mut::<4>().0.iter_mut().zip(b) { *o = v.to_le_bytes(); }
                unsafe { self.l.copy(self.s.rope.p.ptr.wrapping_byte_add(at), self.s.rope_h.ptr.wrapping_add(at) as P, b.len() * 4, None)? };
                table = self.s.rope.ptr().wrapping_byte_add(at + 36);
            }
        }
        let reach = if self.mtp.is_none() { 0 } else if last { MTP_REACH } else { MTP_REACH.saturating_sub(after) };
        Ok(Span { st: Seq::new(&self.st), row, rows: rows as u32, first: first as u32, shift: self.shift, shift_after, table,
            ids: ids.to_vec(), tail: ple_tail(&self.previous).to_vec(), images, last, feed: reach.min(rows) as u32 })
    }

    /// Beginnt den Durchgang mit der Einbettung.
    fn run(&mut self, spans: Vec<Span>, next: Vec<(Vec<u32>, Vec<u32>)>) -> Result<Run, E> {
        let start = std::time::Instant::now();
        let rows = spans.last().ok_or("leerer Durchgang")?.end() as u32;
        if spans.iter().filter(|s| s.last).count() > VERIFY_MAX { return Err("zu viele Köpfe in einem Durchgang".into()); }
        (self.launches, self.hc_fmt_live) = (0, 0);
        if self.profile.is_some() { self.l.sync()?; self.mark = Some(start); }
        // Lange Textabschnitte teilen cos/sin aller Schichten.
        self.s.rope_shared = rows as usize > DECODE_ROWS && self.rope_tab_an && spans.iter().all(|s| s.table.is_null());
        if self.s.rope_shared { for s in &spans { self.glue.rope_tab(&self.l, s.at(self.s.rope_tab.ptr(), 128), s.rows, s.rope().0)?; } }
        self.embed(&spans, rows)?;
        let hc_fmt = if self.hc_fmt != 0 && self.hc_up_mix && self.packed8(rows) && self.mode == Mode::Fast && rows >= ikarus_prefill::FAST_PROFILE_FROM && self.probe.is_none() { self.hc_fmt } else { 0 };
        Ok(Run { spans, rows, layer: 0, gdn: 0, qsa: 0, normed: false, hc_fmt, prompt: false, read: None, from: Vec::new(), next, start })
    }
    fn embed(&mut self, spans: &[Span], rows: u32) -> Result<(), E> {
        let (h, sw, hc) = (self.z.h as usize, self.z.s() as usize, self.s.hc.ptr());
        let images = || spans.iter().flat_map(|s| s.images.iter().map(|(at, n, v, from)| (s.row + at, *n, &v[from * h..(from + n) * h])));
        if self.pool.is_some() {
            self.unpack_spans(spans, 0)?;
            let p = self.pool.as_mut().unwrap();
            for (at, _, v) in images() { put_rows(&mut p.embd.as_mut_slice()[at * h * 4..], v); }
            return self.embed_rows(hc, rows);
        }
        self.embed_rows(hc, rows)?;
        for (at, n, values) in images() {
            let b = self.vision.as_mut().unwrap().rows.get_or_insert_with(|| host(self.d, self.rows_max * h * 4));
            put_rows(&mut b.as_mut_slice()[at * h * 4..], values);
            self.glue.embed_f32(&self.l, (b.ptr as P).wrapping_byte_add(at * h * 4), hc.wrapping_byte_add(at * sw * 4), n as u32, self.z.h)?;
        }
        Ok(())
    }
    /// Flash-Next: Einbettungen der Zeilen ab `from` aus dem RAM an ihre Stelle im Host-Puffer.
    fn unpack_spans(&mut self, spans: &[Span], from: usize) -> Result<(), E> {
        let ids: Vec<u32> = spans.iter().flat_map(|s| &s.ids).skip(from).map(|&id| self.text_id(id)).collect();
        let (Some(p), Some(o)) = (&mut self.pool, &self.m.offload) else { return Ok(()) };
        unpack_embedding(&self.m.catalog.token_embd, &o.embd, &ids, &mut p.embd.as_mut_slice()[from * self.z.h as usize * 4..])
    }

    /// Rechnet die nächste Schicht. `true`: Es war die letzte.
    fn layer(&mut self, run: &mut Run) -> Result<bool, E> {
        // Mit hoch gesetztem IKARUS_FLASH_XMX rechnen Prüfungen auch Prompts über die Zeilenkernel.
        self.wide = run.prompt && if self.z.flash { self.xmx_from <= FUSE_ROWS } else { self.mode == Mode::Fast };
        self.xmx.wide = self.wide;
        let r = self.layer_as_set(run);
        (self.wide, self.xmx.wide) = (false, false);
        r
    }
    fn layer_as_set(&mut self, run: &mut Run) -> Result<bool, E> {
        let (m, z, i, r) = (self.m, self.z, run.layer, run.rows);
        let (hc, end, verify) = (self.s.hc.ptr(), z.layers - 1, self.verify_open());
        // Strom in FP16 oder BF16 (`hc_fmt`).
        let small = self.s.xn.ptr();
        if i == 1 {
            self.ple(r, &run.spans)?;
            run.normed = false;
            match run.hc_fmt {
                2 => self.glue.f32_to_f16(&self.l, hc, small, r * z.s())?,
                1 => self.glue.f32_to_bf16(&self.l, hc, small, r * z.s())?,
                _ => {}
            }
            self.hc_fmt_live = run.hc_fmt;
        }
        let ly = &m.catalog.layers[i];
        let now = if self.hc_fmt_live != 0 { small } else { hc };
        // Braucht niemand den Zustand nach der letzten Schicht, genügen dort KV und Index.
        let idle = i == end && run.heads() == 0 && run.feed_from().is_none() && !verify;
        self.mix_skip_x = self.w8_all == 1 || self.w8_all == 2;
        self.mix_vor_mischer = true;
        self.mix(&ly.hc_attn, now, r, run.normed)?;
        self.mix_skip_x = false;
        self.mix_vor_mischer = false;
        match &ly.mixer {
            Mixer::Gdn(_) => { self.gdn(i, run.gdn, r, &run.spans)?; run.gdn += 1; }
            Mixer::Qsa(_) => { self.qsa(i, run.qsa, r, &run.spans, idle && self.probe.is_none())?; run.qsa += 1; }
        }
        run.layer += 1;
        if self.probe.is_some() { let y = self.s.y.ptr(); self.probe(i, "mischer_y", y, (r * z.h) as usize * 4)?; }
        if idle { self.hc_fmt_live = 0; return Ok(true); }
        if i == end {
            self.hc_update(now, r, Some(false), None)?;
            match std::mem::take(&mut self.hc_fmt_live) {
                2 => self.glue.f16_to_f32(&self.l, small, hc, r * z.s())?,
                1 => self.glue.bf16_to_f32(&self.l, small, hc, r * z.s())?,
                _ => {}
            }
            let row = |p: P, i: usize| p.wrapping_byte_add(i * z.s() as usize * 4);
            if verify || r == 1 { (self.wide, self.xmx.wide) = (false, false); self.tail(hc, r)?; } else {
                // Die Zeilen mit Logits laufen für sich, bitgleich zum Weg ohne Entwurfskopf (#1038).
                let head = self.s.head.ptr();
                for (k, s) in run.spans.iter().filter(|s| s.last).enumerate() { unsafe { self.l.copy(row(head, k) as *mut c_void, row(hc, s.end() - 1), z.s() as usize * 4, None)? }; }
                if let Some(from) = run.feed_from() { self.tail(row(hc, from), r - from as u32)?; }
                // Höchstens acht Zeilen: Zeilenkernel wie im Decode, ihr Ergebnis hängt nicht von der Zeilenzahl ab.
                (self.wide, self.xmx.wide) = (false, false);
                if run.heads() > 0 { self.tail(head, run.heads() as u32)?; }
            }
            if self.probe.is_some() { self.probe(i, "hc", hc, (r * z.s()) as usize * 4)?; }
            return Ok(true);
        }
        // Rechnet der nächste Mix nur mit dem schon normierten Strom, bleibt hc hier ungeschrieben: Der Schritt nach der
        // FFN holt y · 2σ(inj/4) aus den kleinen Puffern nach (134 MB weniger je Abschnitt und Schicht, bitgleich).
        let mix_ohne_hc = self.z.flash && self.packed(r) || (self.hc_mix_i8 || self.hc_mix_f16) && self.packed8(r) && self.fused_up_mix(&ly.hc_ffn, r);
        let defer = mix_ohne_hc && self.hc_fmt_live == 0 && !self.split_hc(r)
            && !self.moe_atomic_y && self.probe.is_none() && !verify;
        self.hc_defer = defer.then_some(false);
        let done = self.hc_update(now, r, Some(false), Some(self.w(&ly.hc_ffn.norm)));
        self.hc_defer = None;
        done?;
        if defer { let s = &mut self.s; std::mem::swap(&mut s.inj, &mut s.inj0); }
        self.mix(&ly.hc_ffn, now, r, true)?;
        let combined = self.moe(i, r)?;
        // Combine und Scatter, dazu die Norm des nächsten Mix. Vor Schicht 1 ändert die PLE hc noch.
        let next = (i > 0).then(|| self.w(&m.catalog.layers[i + 1].hc_attn.norm));
        self.hc_defer = defer.then_some(true);
        let done = self.hc_update(now, r, Some(!combined), next);
        self.hc_defer = None;
        done?;
        run.normed = next.is_some();
        if self.probe.is_some() { self.probe(i, "hc", hc, (r * z.s()) as usize * 4)?; }
        Ok(false)
    }
    /// Experten der letzten Schicht für die Zeilen ab `hc`. Normiert liegen sie danach vorn in xn.
    fn tail(&mut self, hc: P, rows: u32) -> Result<(), E> {
        let (m, end) = (self.m, self.z.layers - 1);
        self.mix(&m.catalog.layers[end].hc_ffn, hc, rows, false)?;
        let combined = self.moe(end, rows)?;
        self.hc_update(hc, rows, Some(!combined), Some(self.w(&m.catalog.output_hc_norm)))
    }

    /// Logits der ersten `rows` Zeilen von xn nach `out_logits`, verborgener Zustand nach `hidden`.
    fn logits(&mut self, rows: u32) -> Result<(), E> {
        let (cat, z, s) = (&self.m.catalog, self.z, &self.s);
        let (xn, p, lo, inj, g, hid, lg) = (s.xn.ptr(), s.p.ptr(), s.lo.ptr(), s.inj.ptr(), s.g.ptr(), s.hidden.ptr(), s.out_logits.ptr());
        self.mm(&cat.output_hc_down, xn, p, rows)?;
        self.glue.hc_pre(&self.l, p, lo, inj, rows, z.rank, z.rank)?;
        self.mm(&cat.output_hc_up, lo, g, rows)?;
        self.glue.hc_mix(&self.l, xn, g, hid, rows, z.h)?;
        self.output(hid, lg, rows)
    }
    /// Ausgabekopf, mit Sprachfilter falls geladen. Einzelschritt, Batch und Prüfschritte wählen so aus denselben Werten.
    pub(super) fn output(&mut self, hid: P, lg: P, rows: u32) -> Result<(), E> {
        self.mm(&self.m.catalog.output, hid, lg, rows)?;
        let Some(t) = &self.lang else { return Ok(()) };
        self.launches += 2;
        self.glue.lang_fix(&self.l, t, hid, lg, rows)
    }
    /// Köpfe des Durchgangs, anzuhängen vor `leave`.
    pub(super) fn heads(&mut self, run: &Run) -> Result<(), E> {
        // Neben einem angehaltenen Durchgang hat der Decode den Host-Puffer der Einbettungen benutzt.
        if run.rows as usize > DECODE_ROWS && let Some(from) = run.feed_from() { self.unpack_spans(&run.spans, from)?; }
        let (n, h) = (run.heads(), self.z.h as usize * 4);
        if n == 0 { return Ok(()); }
        self.logits(n as u32)?;
        let (back, lg, hid, p) = (self.s.back.ptr as *mut c_void, self.s.out_logits.ptr(), self.s.hidden.ptr(), self.s.p.ptr());
        let one = VOCAB as usize * 4;
        if self.greedy {
            // argmax auf dem Gerät nach p (nach hc_pre frei), 8 B an den Anfang von back.
            if n != 1 { return Err("greedy: nur eine Folge".into()); }
            unsafe { self.xmx.argmax_f32(&self.l, lg, p, p.wrapping_byte_add(4), 1, VOCAB)? };
            self.launches += 2;
        }
        for k in 0..n {
            let to = back.wrapping_byte_add(k * head_bytes(self.z));
            unsafe {
                if self.greedy { self.l.copy(to, p, 8, None)?; } else { self.l.copy(to, lg.wrapping_byte_add(k * one), one, None)?; }
                self.l.copy(to.wrapping_byte_add(one), hid.wrapping_byte_add(k * h), h, None)?;
            }
        }
        Ok(())
    }
    /// Abschluss von Abschnitt `i`, dessen Folge gewählt ist: Zellen des Entwurfskopfs, KV-Status, neue Position.
    pub(super) fn leave(&mut self, run: &Run, i: usize) -> Result<(), E> {
        let (s, z) = (&run.spans[i], self.z);
        let (first, rows, feed) = (s.first as usize, s.rows as usize, s.feed as usize);
        // Der Prüfschritt trägt seine Zellen erst bei der Annahme ein.
        if self.mtp.is_some() && !self.verify_open() {
            if feed < rows { self.mtp_skip(first, rows - feed)?; }
            if feed > 0 {
                let at = s.end() - feed;
                let (ids, unit) = self.mtp_ids();
                self.rope_from = (!s.table.is_null()).then_some((s.first, s.table));
                let done = self.mtp_feed_rows(self.s.hc.ptr().wrapping_byte_add(at * z.s() as usize * 4), ids.wrapping_byte_add(at * unit), feed, first + rows - feed);
                self.rope_from = None;
                done?;
            }
        }
        let at = VERIFY_MAX * head_bytes(z) + s.row * z.qsa() * 4;
        for (k, &p) in s.st.status.iter().enumerate() {
            let dst = (self.s.back.ptr as *mut c_void).wrapping_byte_add(at + k * rows * 4);
            unsafe { self.l.copy(dst, p.wrapping_byte_add(first * 4), rows * 4, None)? };
        }
        self.shift = s.shift_after;
        self.pos += rows;
        self.previous.extend_from_slice(&s.ids);
        let keep = self.previous.len().saturating_sub(3);
        self.previous.drain(..keep);
        Ok(())
    }
    /// Wartet und liest die Ergebnisse, je Abschnitt eines.
    pub(super) fn results(&mut self, run: &Run) -> Result<Vec<Option<Output>>, E> {
        self.host_s = run.start.elapsed().as_secs_f64();
        let wait = std::time::Instant::now();
        self.finish()?;
        self.wait_s = wait.elapsed().as_secs_f64();
        self.tick("zwischen")?;
        let (b, at) = (self.s.back.as_slice(), VERIFY_MAX * head_bytes(self.z));
        // KV-Status (codex-kv): nicht null heißt ungültig, vor der Veröffentlichung abweisen.
        if b[at..at + self.z.qsa() * run.rows as usize * 4].iter().any(|&v| v != 0) { return Err("KV-Packen meldet ungültige Werte".into()); }
        let floats = |b: &[u8]| b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect::<Vec<_>>();
        let mut heads = b.chunks(head_bytes(self.z));
        let one = VOCAB as usize * 4;
        let mut top1 = None;
        let out = run.spans.iter().map(|s| s.last.then(|| {
            let b = heads.next().unwrap();
            if self.greedy { top1 = Some((u32::from_le_bytes(b[..4].try_into().unwrap()), f32::from_le_bytes(b[4..8].try_into().unwrap()))); }
            Output { logits: if self.greedy { Vec::new() } else { floats(&b[..one]) }, hidden: floats(&b[one..]) }
        })).collect();
        if top1.is_some() { self.top1 = top1; }
        self.total_s = run.start.elapsed().as_secs_f64();
        Ok(out)
    }

    /// Ein Abschnitt Prompt-Tokens (forward.rs `step` für einen Block). `last`: Logits ausgeben.
    pub fn step(&mut self, ring: &mut PleUring, ids: &[u32], last: bool) -> Result<Option<Output>, E> { self.step_next(ring, ids, None, last) }

    /// Wie `step`; `next`: Token des folgenden Abschnitts. Deren PLE-Zeilen liest ein Thread, während das Gerät diesen Abschnitt rechnet.
    pub fn step_next(&mut self, ring: &mut PleUring, ids: &[u32], next: Option<&[u32]>, last: bool) -> Result<Option<Output>, E> {
        if ids.is_empty() || ids.len() > self.rows_max { return Err("Zeilen".into()); }
        if ids.len() <= self.s.rows { return self.step_few(ring, ids, next.map_or(0, <[u32]>::len), last); }
        let long = ids.len() > self.lanes[0].rows;
        self.enter(long, Some(ids.len()))?;
        let out = self.step_many(ids, next.unwrap_or_default(), last);
        // Auch nach einem Fehler: Der geliehene Platz geht zurück.
        let back = self.exit(long, true);
        let out = out?;
        back?;
        Ok(out)
    }
    fn step_many(&mut self, ids: &[u32], next: &[u32], last: bool) -> Result<Option<Output>, E> {
        let span = self.span(0, 0, ids, last, next.len())?;
        let mut run = self.start(vec![span], &[next])?;
        while !self.advance(&mut run)? {}
        self.heads(&run)?;
        self.leave(&run, 0)?;
        Ok(self.results(&run)?.pop().unwrap())
    }
    /// Decode- oder Prüfschritt im kleinen Arbeitsspeicher.
    fn step_few(&mut self, ring: &mut PleUring, ids: &[u32], after: usize, last: bool) -> Result<Option<Output>, E> {
        let span = self.span(0, 0, ids, last, after)?;
        let verify = self.verify_open();
        let parts = [self.ple_ids(&span.tail, ids)];
        // Prüfschritt: Gebraucht werden die Zeilen erst in Schicht 1. Schicht 0 rechnet, während die SSD liest. Einen Lesefehler
        // danach nimmt `verify` zurück, denn der Zustand ist gesichert. Ein normaler Schritt liest vorher, ein Fehler ändert nichts.
        let beside = verify && self.ple_neben && !self.replay && self.profile.is_none() && self.pool.is_none();
        if !beside { self.ple_now(ring, &parts)?; }
        // Erst jetzt auf die Aufzeichnungsliste wechseln: Ein Lesefehler lässt die Engine unverändert.
        if self.replay && self.profile.is_none() && self.pool.is_none() {
            std::mem::swap(&mut self.l, &mut self.rec);
            self.l.reset()?;
            self.replaying = true;
        }
        let mut run = self.run(vec![span], Vec::new())?;
        let mut done = self.layer(&mut run)?;
        if beside { self.ple_now(ring, &parts)?; }
        unsafe { self.l.copy(self.s.pe.p.ptr, self.s.ple_host[0].ptr as P, ids.len() * self.z.h as usize * 4, None)? };
        while !done { done = self.layer(&mut run)?; }
        if verify { return self.checked(&run).map(|()| None); }
        self.heads(&run)?;
        self.leave(&run, 0)?;
        Ok(self.results(&run)?.pop().unwrap())
    }
    fn ple_now(&mut self, ring: &mut PleUring, parts: &[PlePart]) -> Result<(), E> {
        let t = std::time::Instant::now();
        if self.ple_fails() { return Err("PLE: simulierter Lesefehler".into()); }
        ple_fill(self.m, ring, parts, self.s.ple_host[0].as_mut_slice())?;
        self.ple_s = t.elapsed().as_secs_f64();
        if let Some(p) = &mut self.profile { *p.entry("ple_lesen (Host, vor Start)").or_default() += self.ple_s; }
        Ok(())
    }
    /// Nur für Tests: Soll dieser Lesevorgang scheitern?
    fn ple_fails(&mut self) -> bool {
        let fail = self.ple_fail_after == Some(0);
        self.ple_fail_after = self.ple_fail_after.and_then(|k| k.checked_sub(1));
        fail
    }
    /// Ende eines Prüfschritts: Top-1 aller Zeilen, auf Wunsch alle Logits, und R nach der letzten Schicht für den Entwurfskopf.
    fn checked(&mut self, run: &Run) -> Result<(), E> {
        let (r, z) = (run.rows, self.z);
        let rows = r as usize;
        self.logits(r)?;
        let (lg, p, back) = (self.s.out_logits.ptr(), self.s.p.ptr(), self.s.back.ptr as *mut c_void);
        unsafe { self.xmx.argmax_f32(&self.l, lg, p, p.wrapping_byte_add(rows * 4), r, VOCAB)? };
        self.launches += 2;
        unsafe { self.l.copy(back, p, rows * 8, None)? };
        if self.verify_logits {
            let n = rows * VOCAB as usize * 4;
            let v = self.vf.as_mut().unwrap();
            if v.vlog.as_ref().is_none_or(|h| h.size < n) { v.vlog = Some(host(self.d, VERIFY_MAX * VOCAB as usize * 4)); }
            let dst = v.vlog.as_ref().unwrap().ptr as *mut c_void;
            unsafe { self.l.copy(dst, lg, n, None)? };
        }
        if let Some(t) = &self.mtp { unsafe { self.l.copy(t.vr.ptr() as *mut c_void, self.s.hc.ptr(), rows * z.s() as usize * 4, None)? }; }
        self.leave(run, 0)?;
        self.results(run)?;
        let b = self.s.back.as_slice().as_chunks::<4>().0;
        let top = (0..rows).map(|i| (u32::from_le_bytes(b[i]), f32::from_le_bytes(b[rows + i]))).collect();
        let v = self.vf.as_mut().unwrap();
        v.logits = if self.verify_logits { v.vlog.as_ref().unwrap().as_slice()[..rows * VOCAB as usize * 4].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect() } else { Vec::new() };
        v.top = top;
        Ok(())
    }

    /// Beginnt einen Durchgang in der offenen Bahn. `next`: was je Abschnitt als Nächstes folgt.
    pub(super) fn start(&mut self, spans: Vec<Span>, next: &[&[u32]]) -> Result<Run, E> {
        let room = self.s.ple_host[0].size / (self.z.h as usize * 4);
        let mut left = room;
        let next = spans.iter().zip(next).filter_map(|(s, n)| {
            let n = &n[..n.len().min(left)];
            left -= n.len();
            let mut tail = s.tail.clone();
            tail.extend_from_slice(&s.ids);
            (!n.is_empty()).then(|| (ple_tail(&tail).to_vec(), n.to_vec()))
        }).collect();
        // Der vorige Durchgang hat vielleicht schon gelesen. Ein Fehler dabei zählt nicht, dann wird noch einmal gelesen.
        let ahead = self.s.ple.as_mut().and_then(|p| p.ahead.take()).and_then(|a| match a.read.wait() {
            Ok(_) => Some((a.buf, a.parts)),
            Err(_) => { self.ple_prefetch_errors += 1; None }
        });
        let other = ahead.as_ref().map_or(0, |a| a.0 ^ 1);
        let (mut from, mut miss, mut at) = (Vec::new(), Vec::new(), 0);
        for s in &spans {
            let mut row = 0;
            let hit = ahead.as_ref().and_then(|(buf, parts)| parts.iter().find_map(|(tail, ids)| {
                let here = row;
                row += ids.len();
                (*tail == s.tail && ids.starts_with(&s.ids)).then_some((*buf, here))
            }));
            from.push(hit.unwrap_or_else(|| {
                miss.push((s.tail.clone(), s.ids.clone()));
                at += s.ids.len();
                (other, at - s.ids.len())
            }));
        }
        self.ple_s = 0.0;
        let read = if miss.is_empty() { None } else { Some(self.ple_beside(other, &miss)?) };
        let mut run = self.run(spans, next)?;
        (run.read, run.from, run.prompt) = (read, from, true);
        Ok(run)
    }
    /// Die nächste Schicht. Vor Schicht 1 kommen die PLE-Zeilen auf die Karte, und das Lesen für den nächsten Durchgang beginnt.
    /// Nach einem Lesefehler gelten die Folgen nicht mehr.
    pub(super) fn advance(&mut self, run: &mut Run) -> Result<bool, E> {
        if run.layer == 1 {
            if let Some(r) = run.read.take() { self.ple_s = r.wait()?; }
            let one = self.z.h as usize * 4;
            for (s, &(buf, at)) in run.spans.iter().zip(&run.from) {
                unsafe { self.l.copy(s.at(self.s.pe.ptr(), self.z.h) as *mut c_void, (self.s.ple_host[buf].ptr as P).wrapping_byte_add(at * one), s.rows as usize * one, None)? };
            }
            if !run.next.is_empty() {
                let mut buf = run.from[0].0 ^ 1;
                if run.from.iter().any(|f| f.0 == buf) { self.l.sync()?; buf = 0; }
                let parts = std::mem::take(&mut run.next);
                let read = self.ple_beside(buf, &parts)?;
                self.s.ple.as_mut().unwrap().ahead = Some(Ahead { read, buf, parts });
            }
        }
        self.layer(run)
    }
    /// Liest die PLE-Zeilen von `parts` hintereinander in den Puffer `buf` der offenen Bahn, während die Karte rechnet.
    fn ple_beside(&mut self, buf: usize, parts: &[(Vec<u32>, Vec<u32>)]) -> Result<PleRead, E> {
        let fail = self.ple_fails();
        let parts: Vec<PlePart> = parts.iter().map(|(tail, ids)| self.ple_ids(tail, ids)).collect();
        let dst = self.s.ple_host[buf].as_mut_slice();
        let ring: *mut PleUring = &mut *self.s.ple.as_mut().ok_or("Bahn ohne Lesering")?.ring;
        // SAFETY: Ring und Puffer gehören der Bahn und behalten ihre Adresse. Beide benutzt erst wieder, wer auf `PleRead` gewartet hat.
        let (m, ring, dst) = (self.m, unsafe { &mut *ring }, unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr(), dst.len()) });
        let work = move || {
            let t = std::time::Instant::now();
            if fail { return Err("PLE: simulierter Lesefehler".into()); }
            ple_fill(m, ring, &parts, dst).map_err(|e| e.to_string())?;
            Ok(t.elapsed().as_secs_f64())
        };
        Ok(PleRead(Some(unsafe { std::thread::Builder::new().spawn_unchecked(work)? })))
    }

    /// Schaltet auf den Arbeitsspeicher der Bahn um. `rows`: Ein neuer Durchgang mit so vielen Zeilen beginnt. Reicht der Speicher
    /// der Bahn dafür nicht, leiht sie sich das Ende des Expertenpools.
    pub(super) fn enter(&mut self, long: bool, rows: Option<usize>) -> Result<(), E> {
        let lane = usize::from(long);
        if let Some(rows) = rows.filter(|&r| r > self.lanes[lane].rows) {
            self.l.sync()?;
            let p = self.pool.as_mut().ok_or("Zeilen")?;
            let need = Self::loan(self.d, self.z, rows, self.ctx_max, None).1;
            let at = p.slots.lend(p.mem.p.size, need, rows >= experts::STAGE_ROWS && p.copy.is_some())?;
            let mut s = Self::loan(self.d, self.z, rows, self.ctx_max, Some((&p.mem, at))).0;
            s.swap_lasting(&mut self.lanes[lane]);
            self.own = Some(std::mem::replace(&mut self.lanes[lane], s));
        }
        self.switch(lane);
        Ok(())
    }
    /// Zurück zum kleinen Arbeitsspeicher. `done`: Der Durchgang ist zu Ende, eine Leihe geht zurück.
    pub(super) fn exit(&mut self, long: bool, done: bool) -> Result<(), E> {
        let lane = usize::from(long);
        let r = self.l.sync();
        self.switch(lane);
        if done && long && let Some(mut own) = self.own.take() {
            // Erst alles auslaufen lassen, was noch in den Pool schreibt.
            let p = self.pool.as_mut().unwrap();
            let c = p.copy.as_ref().map_or(Ok(()), |c| c.0.sync());
            own.swap_lasting(&mut self.lanes[lane]);
            self.lanes[lane] = own;
            p.slots.unlend();
            c?;
        }
        Ok(r?)
    }
    fn switch(&mut self, lane: usize) {
        std::mem::swap(&mut self.s, &mut self.lanes[lane]);
        // Was gepackt vorliegt, gehört zum anderen Arbeitsspeicher. Über eine Schicht hinaus lebt davon nichts.
        (self.x16_rows, self.x8_rows, self.x_f16_rows, self.x_fehlt) = (0, 0, 0, false);
    }
    /// Ein langer Durchgang hat sich Platz im Expertenpool geliehen.
    pub(super) fn lent(&self) -> bool { self.own.is_some() }

    /// Rechnet den Durchgang bis zur letzten Schicht, höchstens bis `until`. `false`: angehalten, die Karte ist fertig.
    pub(super) fn drive(&mut self, run: &mut Run, until: Option<std::time::Instant>) -> Result<bool, E> {
        loop {
            if self.advance(run)? { return Ok(true); }
            if let Some(t) = until {
                self.l.sync()?;
                if std::time::Instant::now() >= t { return Ok(false); }
            }
        }
    }
    /// Arbeitsspeicher für `rows` Zeilen ab Byte `at` eines Puffers und seine Größe; ohne Puffer nur ausgemessen.
    pub(super) fn loan(d: &'m Device, z: Shape, rows: usize, ctx_max: usize, mem: Option<(&Buf<'m>, usize)>) -> (Scratch<'m>, usize) {
        let used = std::cell::Cell::new(0);
        let s = Scratch::new(d, z, rows.next_multiple_of(64), 0, ctx_max, &|n| {
            let at = used.replace((used.get() + n).next_multiple_of(4096));
            mem.map_or_else(|| Buf::nowhere(d, n), |(m, from)| m.view(from + at, n))
        });
        (s, used.get())
    }
}

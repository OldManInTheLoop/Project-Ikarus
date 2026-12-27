//! Prefill mehrerer Folgen in einem Durchgang (`engine::pass`), je eine Bahn für kurze und lange.
use super::*;
use pass::Run;

/// Ein Stück einer Folge für `Resident::prefill`. `next`: was danach folgt, nur zum Vorauslesen.
#[derive(Clone, Copy)]
pub struct Part<'a> { pub slot: usize, pub start: usize, pub ids: &'a [u32], pub last: bool, pub next: &'a [u32] }

impl<'m> Resident<'m> {
    /// Abschnitte mehrerer Folgen in einem Durchgang. `None`: Nach `until` hat er zwischen zwei Schichten angehalten und geht mit
    /// denselben Abschnitten weiter. Bis dahin dürfen die anderen Folgen alles, diese nichts. Ein kurzer Durchgang bis `SHORT` Zeilen
    /// läuft auch, während ein langer wartet.
    pub fn prefill(&mut self, long: bool, parts: &[Part], until: Option<std::time::Instant>) -> Result<Option<Vec<Option<Output>>>, E> {
        let lane = usize::from(long);
        if let Some(rows) = self.done.take_if(|_| long) { return Ok(Some(rows)); }
        let slots: Vec<usize> = parts.iter().map(|p| p.slot).collect();
        if self.failed || self.engine.verify_open() { return Err("Durchgang bei offenem Prüfschritt oder nach einem Fehler".into()); }
        let r = match self.open[lane].take() {
            Some(run) if run.0 == slots => self.engine.enter(long, None).and_then(|()| self.go(long, run, until)),
            Some(_) => Err("ein anderer Durchgang ist offen".into()),
            None => self.begin(long, slots, parts).and_then(|run| self.go(long, run, until)),
        };
        self.failed |= r.is_err();
        r
    }
    fn begin(&mut self, long: bool, slots: Vec<usize>, parts: &[Part]) -> Result<(Vec<usize>, Run), E> {
        let rows: usize = parts.iter().map(|p| p.ids.len()).sum();
        if rows == 0 || rows > if long { self.engine.rows_max } else { SHORT } || slots.iter().enumerate().any(|(i, s)| slots[..i].contains(s))
            || parts.iter().any(|p| p.ids.is_empty() || !self.engine.accepts(p.ids) || !self.engine.accepts(p.next)) {
            return Err(format!("Durchgang mit {rows} Zeilen").into());
        }
        for p in parts {
            if !self.encode_images(p.ids)? { return Err(BAD_IMAGE.into()); }
            self.select(p.slot)?;
            self.fit(p.start + p.ids.len(), p.start == 0)?;
            if p.start == 0 { self.engine.reset()?; }
            if self.engine.pos != p.start { return Err("resident position mismatch".into()); }
        }
        self.engine.enter(long, Some(rows))?;
        let (mut spans, mut row) = (Vec::new(), 0);
        for (i, p) in parts.iter().enumerate() {
            self.select(p.slot)?;
            spans.push(self.engine.span(i, row, p.ids, p.last, p.next.len())?);
            row += p.ids.len();
        }
        let next: Vec<&[u32]> = parts.iter().map(|p| if p.last { &[][..] } else { p.next }).collect();
        Ok((slots, self.engine.start(spans, &next)?))
    }
    /// Rechnet den Durchgang der offenen Bahn weiter und verlässt sie.
    fn go(&mut self, long: bool, (slots, mut run): (Vec<usize>, Run), until: Option<std::time::Instant>) -> Result<Option<Vec<Option<Output>>>, E> {
        if !self.engine.drive(&mut run, until)? {
            self.engine.exit(long, false)?;
            self.open[usize::from(long)] = Some((slots, run));
            return Ok(None);
        }
        self.engine.heads(&run)?;
        for (i, &slot) in slots.iter().enumerate() {
            self.select(slot)?;
            self.engine.leave(&run, i)?;
        }
        let out = self.engine.results(&run)?;
        self.engine.exit(long, true)?;
        Ok(Some(out))
    }
    /// Rechnet einen langen Durchgang zu Ende, der sich Platz im Expertenpool geliehen hat. `prefill` liefert sein Ergebnis beim nächsten Aufruf.
    pub(super) fn settle(&mut self) -> Result<(), E> {
        if !self.engine.lent() { return Ok(()); }
        let run = self.open[1].take().ok_or("Leihe ohne Durchgang")?;
        let r = self.engine.enter(true, None).and_then(|()| self.go(true, run, None));
        self.failed |= r.is_err();
        self.done = r?;
        Ok(())
    }
    /// `fit_kv` der gewählten Folge. Fehlt der Platz nur wegen einer Leihe, endet die zuerst.
    pub(super) fn fit(&mut self, need: usize, replace: bool) -> Result<(), E> {
        match self.engine.fit_kv(need, replace) {
            Err(e) if e.is::<grow::NoRoom>() && self.engine.lent() => {
                let slot = self.active;
                self.settle()?;
                self.select(slot)?;
                self.engine.fit_kv(need, replace)
            }
            r => r,
        }
    }
}

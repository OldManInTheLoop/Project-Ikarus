//! VRAM-Pool für Experten aus der RAM-Arena (`ikarus_loader::offload`), wenn nicht alle auf die Karte passen.
//!
//! Vorbild XeStrata: Jede Schicht hat eigene Plätze in ihrer Größe, verdrängt wird der Experte mit der geringsten abklingenden
//! Nutzung. Gleich große Plätze je Schicht: kein Verschnitt. Nach `share` gilt das über alle Schichten hinweg: Eine Schicht, die viele
//! verschiedene Experten braucht, nimmt sich Plätze von den anderen. Bei Nano sinken die Kopien damit um ein Drittel.
//! Die Plätze liegen streifenweise, Platz s aller Schichten hintereinander: Wer sich das Ende des Pools leiht (Bilder, lange
//! Abschnitte), nimmt damit jeder Schicht gleich viele.
//! Kurze Abschnitte (`place`): Kopien hängen an derselben In-Order-Liste wie die Kernel. Ein Platz wird darum erst
//! überschrieben, wenn alle vorher angehängten Leser fertig sind.
//! Lange Abschnitte (`plan`), Vorbild Basalt: Die Copy-Engine lädt voraus, während gerechnet wird. Je Gruppe gibt es ein
//! Ereignis „geladen“ und eines „gerechnet“; `Batch::after` nennt den letzten Leser der überschriebenen Plätze.
use super::*;
use ikarus_loader::offload::{Arena, UNIT};
use ikarus_prefill::row_experts::{OVERREAD, RowExperts};

use super::profile::{Profile, Seen};

const NONE: u32 = u32::MAX;
/// Mindestens so viele Plätze nehmen durchlaufende Experten je Start auf.
const WINDOW: usize = 32;
/// Stückgröße des Poolspeichers. Nur ganze Stücke gehen an wachsenden KV.
const POOL_PART: usize = 32 << 20;
/// Höchstens so viele Experten je Kopiergruppe. Zwei Gruppen passen in das Fenster, damit eine lädt, während die andere rechnet.
const GROUP: usize = 32;
/// Ab so vielen Zeilen braucht ein Abschnitt fast alle Experten, und der Vorladepuffer lädt die nächste Schicht.
pub(super) const STAGE_ROWS: usize = 4096;

/// Gewicht des Profils gegen die abklingende Nutzung eines Experten, den jeder Schritt braucht. In der Rechnung zählt nur die Größenordnung.
const LONG: f32 = 0.2;
/// So viele Schritte ohne Treffer gelten als schon gezählt: Ein junges Profil wiegt wenig.
const YOUNG: f32 = 200.0;
/// Ab so vielen Schritten halbiert das Profil seine Zähler, damit Neues noch durchkommt.
const OLD: f32 = 200_000.0;

/// `seen`: Zähler des Profils, `worth`: Wert je gezähltem Schritt, 0 ohne Profil.
/// `slot_of`: Nummer in `Slots::places`. `held`: Plätze, die der Schicht gehören.
struct Layer { bytes: usize, slot_of: Vec<u32>, held: usize, heat: Vec<f32>, stamp: Vec<u32>, now: u32, seen: Seen, worth: f32 }
impl Layer {
    /// Nutzung des Experten `o`, auf jetzt abgeklungen, dazu sein Wert im Profil. Leere Plätze sind am kältesten.
    fn heat(&self, o: u32, decay: f32) -> f32 {
        if o == NONE { return -1.0; }
        let o = o as usize;
        self.heat[o] * decay.powi((self.now - self.stamp[o]) as i32) + self.seen.of[o] * self.worth
    }
}
/// Ein Platz im Pool: Versatz, Schicht, Experte.
#[derive(Clone, Copy)]
struct Place { at: usize, layer: usize, owner: u32 }
/// So viele Opfer sucht `coldest` auf einmal.
const COLD: usize = 64;

/// Zählung seit dem Start: gebrauchte Experten (je Abschnitt einmal), davon nicht im VRAM, kopierte Bytes. `cpu`: So viele der fehlenden rechnete die CPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolStats { pub used: u64, pub missed: u64, pub bytes: u64, pub cpu: u64 }

/// Vorladepuffer hinter den Plätzen, von allen Schichten nacheinander benutzt: Lange Abschnitte brauchen fast alle Experten
/// jeder Schicht. Die fehlenden der nächsten Schicht lädt die Copy-Engine deshalb schon, während deren Attention rechnet.
#[derive(Default)]
struct Stage { base: usize, size: usize, holds: Option<(usize, Vec<u32>)> }

/// Reine Platzverwaltung, ohne Gerät prüfbar.
pub(super) struct Slots {
    layers: Vec<Layer>,
    /// Nach Versatz geordnet.
    places: Vec<Place>, stride: usize,
    /// Plätze dürfen die Schicht wechseln. Dazu vorgemerkte Opfer, das kälteste hinten: (Platz, Experte, letzte Nutzung).
    shared: bool, cold: Vec<(usize, u32, u32)>,
    /** Benutzbare Plätze je Schicht, weniger während einer Leihe. */ cap: usize, /** Profil mitzählen. */ learn: bool, /** Datei dazu. */ pub(super) profile: Option<Profile>, /** Zeilen einer Kachel in `plan`. */ pub(super) tile: usize, decay: f32, stage: Stage, pub(super) stats: PoolStats,
}

impl Slots {
    /// Verteilt `room` Bytes gleichmäßig nach Anteil: jede Schicht hält denselben Bruchteil ihrer Experten.
    pub(super) fn new(sizes: &[usize], experts: usize, top: usize, room: usize) -> Result<(Self, usize), E> {
        let stride: usize = sizes.iter().sum();
        let n = (room / stride.max(1)).min(experts);
        if n < 2 * top { return Err(format!("Expertenpool: {n} Plätze je Schicht, mindestens {}", 2 * top).into()); }
        let layers = sizes.iter().map(|&bytes| Layer { bytes, slot_of: vec![NONE; experts], held: 0, heat: vec![0.0; experts], stamp: vec![0; experts], now: 0, seen: Seen { bytes: bytes as u32, runs: 0.0, of: vec![0.0; experts] }, worth: 0.0 }).collect();
        if n * stride / UNIT > u32::MAX as usize { return Err("Expertenpool: Adressraum".into()); }
        let mut s = Slots { layers, places: Vec::new(), stride, shared: false, cold: Vec::new(), cap: n, learn: false, profile: None, tile: TILE_ROWS, decay: 0.98, stage: Stage::default(), stats: PoolStats::default() };
        s.extend(n);
        Ok((s, n * stride))
    }
    /// Kürzt oder ergänzt auf `n` Plätze je Schicht, neue sind leer.
    fn extend(&mut self, n: usize) {
        self.places.truncate(n * self.layers.len());
        for s in self.per_layer()..n {
            let mut at = s * self.stride;
            for (layer, l) in self.layers.iter().enumerate() { self.places.push(Place { at, layer, owner: NONE }); at += l.bytes; }
        }
        for l in &mut self.layers { l.held = 0; }
        for p in &self.places { self.layers[p.layer].held += 1; }
        self.cold.clear();
        // Beim Kürzen kann eine Schicht mehr verlieren, als lange Abschnitte vertragen. Sie bekommt die kältesten Plätze der anderen.
        let least = self.least();
        if self.layers.iter().all(|l| l.held >= least) { return; }
        let mut cold: Vec<(f32, usize)> = self.places.iter().enumerate().map(|(i, &p)| (self.heat_at(p), i)).collect();
        cold.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut cold = cold.into_iter().map(|c| c.1);
        for layer in 0..self.layers.len() {
            while self.layers[layer].held < least {
                let Some(i) = cold.next() else { return };
                if self.layers[self.places[i].layer].held > least { self.hand(i, layer); }
            }
        }
    }
    /// Ab jetzt dürfen Plätze die Schicht wechseln. Das geht nur, wenn alle gleich groß sind. Der Aufrufer ruft `place` je Schicht und Schritt
    /// einmal, und der vorige Schritt ist dann fertig: Geschützt sind nur Experten aus dem jeweils letzten Schritt einer Schicht.
    pub(super) fn share(&mut self) {
        self.shared = self.layers.iter().all(|l| l.bytes == self.layers[0].bytes);
        // In der Simulation fehlen so am wenigsten, je Schicht getrennt ist 0,98 besser.
        if self.shared { self.decay = 0.95; }
    }
    /// So viele Plätze behält jede Schicht: genug für `plan`.
    fn least(&self) -> usize { self.per_layer().min(2 * WINDOW) }
    fn heat_at(&self, p: Place) -> f32 { self.layers[p.layer].heat(p.owner, self.decay) }
    fn usable(&self) -> usize { self.cap * self.layers.len() }

    /// Verleiht die letzten `need` von `size` Bytes des Pools bis `unlend` und liefert ihren Anfang. Mit `stage` liegt davor
    /// noch ein Vorladepuffer für die Experten einer Schicht, die nicht in die restlichen Plätze passen.
    pub(super) fn lend(&mut self, size: usize, need: usize, stage: bool) -> Result<usize, E> {
        let (experts, least) = (self.layers[0].slot_of.len(), 2 * WINDOW);
        let (stride, one) = (self.stride, self.layers.iter().map(|l| l.bytes).max().unwrap());
        let at = size.checked_sub(need).ok_or("Expertenpool: zu klein für diesen Abschnitt")? & !4095;
        let ahead = if stage { (experts - (at / stride).min(experts)) * one } else { 0 };
        let base = at.saturating_sub(ahead) & !(UNIT - 1);
        let cap = (base / stride).min(self.per_layer());
        if cap < least { return Err(format!("Expertenpool: für diesen Abschnitt bleiben {cap} Plätze je Schicht, mindestens {least}").into()); }
        self.vacate(base);
        (self.cap, self.stage) = (cap, Stage { base, size: ahead.min(at - base), holds: None });
        self.cold.clear();
        Ok(at)
    }
    pub(super) fn unlend(&mut self) { (self.cap, self.stage) = (self.per_layer(), Stage::default()); }

    /// Belegt den Vorladepuffer mit den heißesten fehlenden Experten von `layer`: (Experte, Versatz im Pool).
    pub(super) fn stage(&mut self, layer: usize) -> Vec<(usize, usize)> {
        let l = &self.layers[layer];
        let mut v: Vec<(f32, u32)> = (0..l.slot_of.len()).filter(|&e| l.slot_of[e] == NONE).map(|e| (l.heat(e as u32, self.decay), e as u32)).collect();
        v.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        v.truncate(self.stage.size / l.bytes);
        let out: Vec<_> = v.iter().enumerate().map(|(i, &(_, e))| (e as usize, self.stage.base + i * l.bytes)).collect();
        self.stats.bytes += (out.len() * l.bytes) as u64;
        self.stage.holds = Some((layer, v.into_iter().map(|v| v.1).collect()));
        out
    }

    /// Ändert die Plätze je Schicht. Beim Verkleinern ziehen heiße Experten aus den wegfallenden Plätzen in kältere um:
    /// (von, nach, Bytes), zu kopieren, bevor der Speicher dahinter geht. Nicht während einer Leihe.
    pub(super) fn resize(&mut self, n: usize) -> Vec<(usize, usize, usize)> {
        let (mut moves, end, all) = (Vec::new(), n * self.layers.len(), self.places.len());
        // Getrennte Plätze: Jede Schicht ordnet nur ihre eigenen.
        let groups: Vec<Option<usize>> = if self.shared { vec![None] } else { (0..self.layers.len()).map(Some).collect() };
        for g in groups.into_iter().filter(|_| end < all) {
            let ours = |i: &usize| g.is_none_or(|g| self.places[*i].layer == g);
            let mut go: Vec<(f32, usize)> = (end..all).filter(ours).filter(|&i| self.places[i].owner != NONE).map(|i| (self.heat_at(self.places[i]), i)).collect();
            let mut cold: Vec<(f32, usize)> = (0..end).filter(ours).map(|i| (self.heat_at(self.places[i]), i)).collect();
            go.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            cold.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for (from, to) in go.iter().zip(&cold).take_while(|(g, c)| g.0 > c.0).map(|(g, c)| (g.1, c.1)) {
                self.clear(to);
                let Place { at, layer, owner } = self.places[from];
                self.places[from].owner = NONE;
                (self.places[to].layer, self.places[to].owner, self.layers[layer].slot_of[owner as usize]) = (layer, owner, to as u32);
                moves.push((at, self.places[to].at, self.layers[layer].bytes));
            }
        }
        for i in end..all { self.clear(i); }
        self.extend(n);
        self.unlend();
        moves
    }
    /// Der Platz `i` ist leer.
    fn clear(&mut self, i: usize) {
        let p = &mut self.places[i];
        if p.owner != NONE { self.layers[p.layer].slot_of[p.owner as usize] = NONE; }
        p.owner = NONE;
    }
    /// Der Platz `i` ist leer und gehört ab jetzt zu `layer`.
    fn hand(&mut self, i: usize, layer: usize) {
        self.clear(i);
        self.layers[self.places[i].layer].held -= 1;
        self.layers[layer].held += 1;
        self.places[i].layer = layer;
    }
    pub(super) fn stride(&self) -> usize { self.stride }

    pub(super) fn has_stage(&self) -> bool { self.stage.size > 0 }
    /// Schicht, deren Experten im Vorladepuffer liegen und noch niemand gelesen hat.
    pub(super) fn staged(&self) -> Option<usize> { self.stage.holds.as_ref().map(|h| h.0) }

    pub(super) fn per_layer(&self) -> usize { self.places.len() / self.layers.len() }
    /// Experten aller Schichten, die gerade im VRAM liegen.
    pub(super) fn loaded(&self) -> usize { self.places.iter().filter(|p| p.owner != NONE).count() }
    /// Anzahl MoE-Schichten im Pool (für Monitor-Anzeige der Experten im VRAM).
    pub(super) fn layer_count(&self) -> usize { self.layers.len() }

    /// So viele führende Zeilen von `ids` passen gemeinsam in die Plätze der Schicht (mindestens eine).
    pub(super) fn fit(&self, layer: usize, ids: &[u32], top: usize) -> usize {
        let n = self.cap;
        let mut seen = vec![false; self.layers[layer].slot_of.len()];
        let mut distinct = 0;
        for (r, row) in ids.chunks(top).enumerate() {
            for &e in row { if !std::mem::replace(&mut seen[e as usize], true) { distinct += 1; } }
            if distinct > n { return r.max(1); }
        }
        ids.len() / top
    }

    /// Legt alle `ids` in Plätze, schreibt je Eintrag den Platz (Einheit `UNIT`) nach `route` und meldet fehlende über
    /// `load(Experte, Versatz im Pool, Bytes)`. Die Zahl verschiedener IDs darf die Plätze nicht übersteigen (`fit`).
    #[cfg(test)]
    pub(super) fn place(&mut self, layer: usize, ids: &[u32], route: &mut [u32], load: impl FnMut(usize, usize, usize) -> Result<(), E>) -> Result<(), E> {
        self.place_but(layer, ids, route, |_| 0, load)
    }
    /// Wie `place`, aber von n Fehlenden bekommen die `cpu(n)` am wenigsten genutzten keinen Platz, sondern `NONE` in `route`.
    pub(super) fn place_but(&mut self, layer: usize, ids: &[u32], route: &mut [u32], cpu: impl Fn(usize) -> usize, mut load: impl FnMut(usize, usize, usize) -> Result<(), E>) -> Result<(), E> {
        // Hier kommt jeder Decode-Schritt jedes Modells vorbei: einmal je Schritt das Profil sichern, wenn es Zeit ist.
        if layer == 0 && self.profile.as_ref().is_some_and(Profile::due) { self.save(); }
        let l = &mut self.layers[layer];
        l.now += 1;
        if self.learn {
            if l.seen.runs >= OLD { l.seen.runs /= 2.0; for v in &mut l.seen.of { *v /= 2.0; } }
            l.seen.runs += 1.0;
            l.worth = LONG / (1.0 - self.decay) / (l.seen.runs + YOUNG);
        }
        let mut missing = Vec::new();
        for &e in ids {
            let e = e as usize;
            if e >= l.slot_of.len() { return Err(format!("Router: Experte {e}").into()); }
            if l.stamp[e] != l.now {
                l.heat[e] = l.heat[e] * self.decay.powi((l.now - l.stamp[e]) as i32) + 1.0;
                l.stamp[e] = l.now;
                if self.learn { l.seen.of[e] += 1.0; }
                self.stats.used += 1;
                if l.slot_of[e] == NONE { missing.push(e); }
            }
        }
        let away = cpu(missing.len()).min(missing.len());
        if away > 0 {
            missing.sort_by(|&a, &b| l.heat(b as u32, self.decay).total_cmp(&l.heat(a as u32, self.decay)));
            missing.truncate(missing.len() - away);
            (self.stats.missed, self.stats.cpu) = (self.stats.missed + away as u64, self.stats.cpu + away as u64);
        }
        if !missing.is_empty() {
            for (e, i) in missing.iter().copied().zip(self.victims(layer, missing.len())?) {
                self.clear(i);
                // Erst nach dem Anhängen der Kopie eintragen: Nach einem Fehler gilt der Platz als leer.
                let (at, bytes) = (self.places[i].at, self.layers[layer].bytes);
                load(e, at, bytes)?;
                (self.places[i].owner, self.layers[layer].slot_of[e]) = (e as u32, i as u32);
                self.stats.missed += 1;
                self.stats.bytes += bytes as u64;
            }
        }
        let l = &self.layers[layer];
        for (&e, o) in ids.iter().zip(route) { *o = match l.slot_of[e as usize] { NONE => NONE, s => (self.places[s as usize].at / UNIT) as u32 }; }
        Ok(())
    }
    /// `k` Plätze für neue Experten von `layer`: freie zuerst, dann die kältesten; nie ein Experte dieses Abschnitts.
    fn victims(&mut self, layer: usize, k: usize) -> Result<Vec<usize>, E> {
        const FEW: &str = "Expertenpool: zu viele verschiedene Experten";
        if !self.shared {
            let l = &self.layers[layer];
            // Getrennte Plätze liegen reihum, siehe `extend`. Nur die eigenen ansehen: Die Karte wartet hier.
            let mut free: Vec<(f32, usize)> = self.places[..self.usable()].iter().enumerate().skip(layer).step_by(self.layers.len()).filter(|(_, p)| p.owner == NONE || l.stamp[p.owner as usize] != l.now)
                .map(|(i, p)| (l.heat(p.owner, self.decay), i)).collect();
            if free.len() < k { return Err(FEW.into()); }
            if k < free.len() { free.select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0)); }
            return Ok(free[..k].iter().map(|f| f.1).collect());
        }
        let least = self.least();
        let mut out = Vec::with_capacity(k);
        let mut tries = 0;
        while out.len() < k {
            let Some((i, owner, stamp)) = self.cold.pop() else {
                // Die kältesten Plätze können alle Schichten gehören, die nichts mehr abgeben dürfen. Dann einmal alle Plätze ansehen.
                match tries { 0 => self.coldest(k.max(COLD) + 2 * WINDOW), 1 => self.coldest(usize::MAX), _ => return Err(FEW.into()) }
                tries += 1;
                continue;
            };
            let p = self.places[i];
            let l = &self.layers[p.layer];
            // Seit dem Vormerken gebraucht, neu belegt oder schon gewählt: bleibt. `held` lässt jeder Schicht genug für lange Abschnitte.
            if out.contains(&i) || p.owner != owner || owner != NONE && (l.stamp[owner as usize] != stamp || stamp == l.now) || p.layer != layer && l.held <= least { continue; }
            self.hand(i, layer);
            out.push(i);
        }
        Ok(out)
    }
    /// Merkt die `n` kältesten Plätze aller Schichten vor, ohne die Experten aus dem letzten Schritt ihrer Schicht.
    fn coldest(&mut self, n: usize) {
        // Potenzen der Abklingrate: Hier laufen alle Plätze durch, während die Karte wartet.
        let mut fade = [0f32; 1024];
        let mut v = 1.0;
        for f in &mut fade { *f = v; v *= self.decay; }
        let mut all: Vec<(f32, usize, u32, u32)> = self.places[..self.usable()].iter().enumerate().filter_map(|(i, p)| {
            if p.owner == NONE { return Some((-1.0, i, NONE, 0)); }
            let (l, o) = (&self.layers[p.layer], p.owner as usize);
            let age = (l.now - l.stamp[o]) as usize;
            (age > 0).then(|| (l.heat[o] * fade[age.min(1023)] + l.seen.of[o] * l.worth, i, p.owner, l.stamp[o]))
        }).collect();
        if n < all.len() { all.select_nth_unstable_by(n, |a, b| a.0.total_cmp(&b.0)); all.truncate(n); }
        all.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
        self.cold.clear();
        self.cold.extend(all.iter().map(|a| (a.1, a.2, a.3)));
    }
}

/// Ein Start der XMX-Expertenkernel: erst die Kopien, dann die Kacheln (Aufbau in `flash_experts.cl`).
/// `after`: Nummer des Starts, der fertig sein muss, bevor die Kopien ihre Plätze überschreiben. Alle früheren
/// Abschnitte sind beim Planen schon fertig, denn die Router-IDs liegen auf dem Host.
/// `staged`: liest aus dem Vorladepuffer.
#[derive(Default)]
pub(super) struct Batch { pub(super) staged: bool, pub(super) after: Option<usize>, pub(super) load: Vec<(usize, usize)>, pub(super) tiles: Vec<[u32; 4]>, pub(super) slot: Vec<u32> }

const TILE_ROWS: usize = ikarus_prefill::flash_gemm::TILE_ROWS;

impl Slots {
    /// Plan für einen langen Abschnitt. Jeder fehlende Experte wird genau einmal kopiert, auch wenn der Abschnitt mehr
    /// Experten braucht, als Plätze da sind: Zuerst rechnen die vorhandenen, voran jene in
    /// den kältesten Plätzen; durch diese laufen dann die fehlenden in Gruppen, die heißesten zuletzt. Wer heißer ist als ein vorhandener, bleibt danach im Pool.
    /// Was im Vorladepuffer liegt, rechnet von dort; die heißen davon zieht der Aufrufer nach allen Starts um: zweites
    /// Ergebnis (von, nach, Bytes).
    /// `max_blocks`: 8er-Blöcke je Start (Größe des Eingabepuffers).
    pub(super) fn plan(&mut self, layer: usize, ids: &[u32], top: usize, max_blocks: usize) -> Result<(Vec<Batch>, Vec<(usize, usize, usize)>), E> {
        let holds = self.stage.holds.take().filter(|h| h.0 == layer).map_or(Vec::new(), |h| h.1);
        let (stage, usable, tile) = (self.stage.base, self.usable(), self.tile);
        let l = &mut self.layers[layer];
        let (experts, rows) = (l.slot_of.len(), ids.len() / top);
        let mut start = vec![0usize; experts + 1];
        for &e in ids {
            if e as usize >= experts { return Err(format!("Router: Experte {e}").into()); }
            start[e as usize + 1] += 1;
        }
        for e in 0..experts { start[e + 1] += start[e]; }
        let (mut at, mut order) = (start.clone(), vec![0u32; ids.len()]);
        for (i, &e) in ids.iter().enumerate() { order[at[e as usize]] = i as u32; at[e as usize] += 1; }
        // Nutzung so, als wären die Zeilen einzeln gekommen, mit gleichmäßig verteilten Treffern.
        l.now += rows as u32;
        let gain = (1.0 - self.decay.powi(rows as i32)) / (1.0 - self.decay) / rows as f32;
        let (mut held, mut missing) = (Vec::new(), Vec::new());
        for e in 0..experts {
            let n = start[e + 1] - start[e];
            if n == 0 { continue; }
            l.heat[e] = l.heat[e] * self.decay.powi((l.now - l.stamp[e]) as i32) + n as f32 * gain;
            l.stamp[e] = l.now;
            self.stats.used += 1;
            if l.slot_of[e] == NONE { missing.push(e); } else { held.push(e); }
        }
        if self.shared && missing.len() <= self.spare(layer) { return Ok((self.plan_shared(layer, &start, &order, held, missing, max_blocks)?, Vec::new())); }
        let l = &mut self.layers[layer];
        let mut out: Vec<Batch> = Vec::new();
        let places = &mut self.places;
        let unit = |places: &[Place], s: u32| (places[s as usize].at / UNIT) as u32;
        let add = |b: &mut Batch, e: usize, place: u32| for c in order[start[e]..start[e + 1]].chunks(tile) {
            b.tiles.push([place, (b.slot.len() / 8) as u32, c.len() as u32, 0]);
            b.slot.extend_from_slice(c);
            b.slot.resize(b.slot.len().next_multiple_of(8), NONE);
        };
        let blocks = |e: usize| order[start[e]..start[e + 1]].chunks(tile).map(|c| c.len().div_ceil(8)).sum::<usize>();
        let heat = |e: usize| l.heat(e as u32, self.decay);
        missing.sort_unstable_by(|&a, &b| heat(a).total_cmp(&heat(b)).then(a.cmp(&b)));
        let mut cold: Vec<(f32, u32)> = places[..usable].iter().enumerate().filter(|(_, p)| p.layer == layer).map(|(s, p)| (l.heat(p.owner, self.decay), s as u32)).collect();
        cold.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        // Aus dem Vorladepuffer: Die heißesten bekommen die kältesten Plätze, ein Fenster bleibt für die übrigen frei.
        let mut place = vec![NONE; experts];
        for (i, &e) in holds.iter().enumerate() { place[e as usize] = i as u32; }
        let (staged, rest): (Vec<usize>, Vec<usize>) = missing.into_iter().partition(|&e| place[e] != NONE);
        let missing = rest;
        let free = cold.len() - if missing.is_empty() { 0 } else { WINDOW.min(cold.len()) };
        let moved = staged.iter().rev().zip(&cold[..free]).take_while(|(e, c)| heat(**e) > c.0).count();
        let later = cold.split_off(moved);
        let moves: Vec<(usize, u32)> = staged.iter().rev().copied().zip(cold.iter().map(|c| c.1)).collect();
        let cold = later;
        let better = missing.iter().rev().zip(&cold).take_while(|(e, c)| heat(**e) > c.0).count();
        let window = better.max(WINDOW).min(missing.len()).min(cold.len());
        // Vorhandene in Plätzen des Fensters zuerst und für sich: Danach darf dort geladen werden.
        let mut early = vec![false; places.len()];
        for &(_, s) in &cold[..window] { early[s as usize] = true; }
        held.sort_by_key(|&e| !early[l.slot_of[e] as usize]);
        let split = held.iter().take_while(|&&e| early[l.slot_of[e] as usize]).count();
        let mut reader: Vec<Option<usize>> = vec![None; places.len()];
        for part in [&held[..split], &held[split..]] {
            let mut b = Batch::default();
            for &e in part {
                if blocks(e) > max_blocks { return Err("Expertenplan: Abschnitt zu lang".into()); }
                if b.slot.len() / 8 + blocks(e) > max_blocks { out.push(std::mem::take(&mut b)); }
                add(&mut b, e, unit(places, l.slot_of[e]));
                reader[l.slot_of[e] as usize] = Some(out.len());
            }
            if !b.tiles.is_empty() { out.push(b); }
        }
        let mut b = Batch { staged: true, ..Batch::default() };
        for &e in &staged {
            if blocks(e) > max_blocks { return Err("Expertenplan: Abschnitt zu lang".into()); }
            if b.slot.len() / 8 + blocks(e) > max_blocks { out.push(std::mem::replace(&mut b, Batch { staged: true, ..Batch::default() })); }
            add(&mut b, e, ((stage + place[e] as usize * l.bytes) / UNIT) as u32);
            self.stats.missed += 1;
        }
        if !b.tiles.is_empty() { out.push(b); }
        let mut promote = Vec::new();
        for (e, s) in moves {
            let old = std::mem::replace(&mut places[s as usize].owner, e as u32);
            if old != NONE { l.slot_of[old as usize] = NONE; }
            l.slot_of[e] = s;
            promote.push((stage + place[e] as usize * l.bytes, places[s as usize].at, l.bytes));
        }
        if missing.is_empty() { return Ok((out, promote)); }
        let group = (window / 2).clamp(1, GROUP);
        let mut i = missing.len();
        // Gruppen von hinten bilden, damit die letzte Gruppe voll ist und die heißesten enthält.
        let mut groups = Vec::new();
        while i > 0 {
            let (mut n, mut size) = (0, 0);
            while n < group && n < i {
                let s = blocks(missing[i - 1 - n]);
                if s > max_blocks { return Err("Expertenplan: Abschnitt zu lang".into()); }
                if size + s > max_blocks { break; }
                (n, size) = (n + 1, size + s);
            }
            groups.push(i - n..i);
            i -= n;
        }
        for g in groups.into_iter().rev() {
            let mut b = Batch::default();
            // Platz nach Rang: Die `window` heißesten bekommen verschiedene Plätze und überleben alle Gruppen.
            for i in g.rev() {
                let (e, s) = (missing[i], cold[(missing.len() - 1 - i) % window].1);
                let old = std::mem::replace(&mut places[s as usize].owner, e as u32);
                if old != NONE { l.slot_of[old as usize] = NONE; }
                l.slot_of[e] = s;
                b.after = b.after.max(reader[s as usize]);
                reader[s as usize] = Some(out.len());
                self.stats.missed += 1;
                self.stats.bytes += l.bytes as u64;
                b.load.push((e, places[s as usize].at));
                add(&mut b, e, unit(places, s));
            }
            out.push(b);
        }
        Ok((out, promote))
    }

    /// So viele Plätze kann `layer` gerade neu belegen: eigene, die der laufende Abschnitt nicht braucht, und was andere entbehren.
    fn spare(&self, layer: usize) -> usize {
        let (now, least, mut held) = (self.layers[layer].now, self.least(), vec![0; self.layers.len()]);
        for p in &self.places[..self.usable()] { held[p.layer] += usize::from(p.layer != layer || p.owner == NONE || self.layers[layer].stamp[p.owner as usize] != now); }
        held.iter().enumerate().map(|(i, &h)| if i == layer { h } else { h.min(self.layers[i].held.saturating_sub(least)) }).sum()
    }
    /// `plan` für gemeinsame Plätze, wenn sie für alle Fehlenden reichen: Fehlende nehmen sich die kältesten aller Schichten. Kein Kernel liest sie noch, denn die anderen
    /// Schichten sind fertig und die Vorhandenen dieser Schicht ausgenommen. So lädt die Copy-Engine sofort los, noch während der Mixer
    /// rechnet, und jede Gruppe wartet nur auf ihre eigenen Kopien.
    fn plan_shared(&mut self, layer: usize, start: &[usize], order: &[u32], held: Vec<usize>, mut missing: Vec<usize>, max_blocks: usize) -> Result<Vec<Batch>, E> {
        let (now, tile, least) = (self.layers[layer].now, self.tile, self.least());
        // Die mit den meisten Zeilen zuerst: Während sie rechnen, laden die übrigen.
        missing.sort_unstable_by_key(|&e| (start[e] as isize - start[e + 1] as isize, e));
        let mut free: Vec<(f32, usize)> = self.places[..self.usable()].iter().enumerate()
            .filter(|(_, p)| p.layer != layer || p.owner == NONE || self.layers[layer].stamp[p.owner as usize] != now)
            .map(|(i, &p)| (self.heat_at(p), i)).collect();
        // Etwas Vorrat für Schichten, die nichts mehr abgeben dürfen.
        let most = (missing.len() + 2 * least).min(free.len());
        if most > 0 && most < free.len() { free.select_nth_unstable_by(most - 1, |a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))); }
        free[..most].sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut free = free.into_iter().map(|f| f.1);
        let mut out: Vec<Batch> = Vec::new();
        for (list, load, group) in [(held, false, usize::MAX), (missing, true, GROUP)] {
            let (mut b, mut n) = (Batch::default(), 0);
            for e in list {
                let rows = &order[start[e]..start[e + 1]];
                let blocks: usize = rows.chunks(tile).map(|c| c.len().div_ceil(8)).sum();
                if blocks > max_blocks { return Err("Expertenplan: Abschnitt zu lang".into()); }
                if n == group || b.slot.len() / 8 + blocks > max_blocks { out.push(std::mem::take(&mut b)); n = 0; }
                if load {
                    let i = free.by_ref().find(|&i| self.places[i].layer == layer || self.layers[self.places[i].layer].held > least).ok_or("Expertenpool: zu viele verschiedene Experten")?;
                    self.hand(i, layer);
                    (self.places[i].owner, self.layers[layer].slot_of[e]) = (e as u32, i as u32);
                    self.stats.missed += 1;
                    self.stats.bytes += self.layers[layer].bytes as u64;
                    b.load.push((e, self.places[i].at));
                }
                let place = (self.places[self.layers[layer].slot_of[e] as usize].at / UNIT) as u32;
                for c in rows.chunks(tile) {
                    b.tiles.push([place, (b.slot.len() / 8) as u32, c.len() as u32, 0]);
                    b.slot.extend_from_slice(c);
                    b.slot.resize(b.slot.len().next_multiple_of(8), NONE);
                }
                n += 1;
            }
            if !b.tiles.is_empty() { out.push(b); }
        }
        self.cold.clear();
        Ok(out)
    }

    /// Zähler des Profils übernehmen (`None`: von vorn) und ab jetzt mitzählen. Erst nach `share`.
    pub(super) fn learn(&mut self, seen: Option<Vec<Seen>>) {
        self.learn = true;
        for (l, s) in self.layers.iter_mut().zip(seen.into_iter().flatten()) { l.worth = LONG / (1.0 - self.decay) / (s.runs + YOUNG); l.seen = s; }
    }
    fn save(&mut self) {
        let seen = self.seen();
        if let Some(p) = &mut self.profile { p.save(&seen); }
    }
    pub(super) fn seen(&self) -> Vec<Seen> { self.layers.iter().map(|l| l.seen.clone()).collect() }
    /// Belegt den leeren Pool mit den wertvollsten Experten des Profils: (Schicht, Experte, Versatz). Die besten liegen vorn, denn verliehen wird das Ende.
    pub(super) fn fill(&mut self) -> Vec<(usize, usize, usize)> {
        if self.loaded() > 0 { return Vec::new(); }
        let mut best: Vec<Vec<(f32, usize)>> = self.layers.iter().map(|l| {
            let mut v: Vec<_> = (0..l.slot_of.len()).filter(|&e| l.seen.of[e] > 0.0).map(|e| (l.heat(e as u32, self.decay), e)).collect();
            v.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            v
        }).collect();
        let (n, least) = (self.usable(), self.least());
        if self.shared && best.iter().all(|b| b.len() >= least) {
            // Jede Schicht bekommt ihre besten `least`, den Rest die besten aller Schichten.
            let mut rest: Vec<(f32, usize, usize)> = best.iter().enumerate().flat_map(|(l, b)| b[least..].iter().map(move |&(h, e)| (h, l, e))).collect();
            rest.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
            rest.truncate(n - least * self.layers.len());
            let mut all: Vec<_> = best.iter().enumerate().flat_map(|(l, b)| b[..least].iter().map(move |&(h, e)| (h, l, e))).chain(rest).collect();
            all.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then((a.1, a.2).cmp(&(b.1, b.2))));
            for (i, &(_, layer, e)) in all.iter().enumerate() { self.hand(i, layer); self.places[i].owner = e as u32; }
        } else {
            for b in &mut best { b.reverse(); }
            for p in &mut self.places[..n] { if let Some((_, e)) = best[p.layer].pop() { p.owner = e as u32; } }
        }
        let mut out = Vec::new();
        for (i, p) in self.places.iter().enumerate().filter(|(_, p)| p.owner != NONE) {
            self.layers[p.layer].slot_of[p.owner as usize] = i as u32;
            self.stats.bytes += self.layers[p.layer].bytes as u64;
            out.push((p.layer, p.owner as usize, p.at));
        }
        self.cold.clear();
        out
    }

    /// Räumt alle Plätze, die hinter `at` reichen: Den Speicher überschreibt gleich jemand anders.
    pub(super) fn vacate(&mut self, at: usize) {
        for i in 0..self.places.len() {
            let p = self.places[i];
            if p.at + self.layers[p.layer].bytes > at { self.clear(i); }
        }
    }

    /// Nach einem Fehler beim Anhängen: Der Inhalt der Plätze dieser Schicht ist unbekannt.
    pub(super) fn forget(&mut self, layer: usize) {
        for i in 0..self.places.len() { if self.places[i].layer == layer { self.clear(i); } }
    }
}

pub(super) struct Pool<'m> {
    pub(super) arena: &'m Arena,
    pub(super) mem: Buf<'m>,
    pub(super) slots: Slots,
    /// Grenzen für die Plätze je Schicht: Darunter gibt der Pool nichts mehr an wachsenden KV ab.
    pub(super) least: usize, pub(super) most: usize,
    /// Kernel für wenige Zeilen.
    pub(super) rows: RowExperts<'m>,
    /// Router-IDs vom Gerät und Plätze für das Gerät, je [Zeilen][top].
    pub(super) ids: HostBuf, pub(super) route: HostBuf,
    /// Kacheln und Zeilenlisten der XMX-Expertenkernel: Host und Gerät.
    pub(super) tiles_h: HostBuf, pub(super) tiles: Buf<'m>, pub(super) slot_h: HostBuf, pub(super) slot: Buf<'m>,
    /// Liste auf der Copy-Engine und je Start zwei Ereignisse (geladen, gerechnet). `None`: Kopien auf der Rechenliste.
    pub(super) copy: Option<(CmdList, Vec<[ikarus_l0::Event; 2]>, ikarus_l0::EventPool)>,
    /// Decode: Router-IDs beim Host, fehlende Experten geladen. Die Ereignisse gehören zum Vorrat in `copy`.
    pub(super) ready: Option<[ikarus_l0::Event; 2]>,
    /// Vorladepuffer, abwechselnd je Schicht: frei zum Überschreiben, geladen.
    pub(super) stage_ev: [Option<[ikarus_l0::Event; 2]>; 2],
    /// Decode: Router, Shared Expert und Experten nebeneinander. Dazu die Plätze der nachgeladenen Experten auf dem Gerät.
    pub(super) beside: Option<Beside>, pub(super) late: Buf<'m>,
    /// Fehlende Experten auf der CPU (Flash Next). Nano hat eigene.
    pub(super) cpu: Option<super::workers::Workers>,
    /// Embedding-Zeilen des Schritts, entpackt.
    pub(super) embd: HostBuf,
    /// Aufgezeichnete Router-IDs (Schicht, IDs), nur für Auswertungen.
    pub(super) log: Option<Vec<(usize, Vec<u32>)>>,
}

impl<'m> Pool<'m> {
    pub(super) fn new(d: &'m Device, arena: &'m Arena, z: &Shape, rows: usize, room: usize) -> Result<Self, E> {
        let sizes: Vec<usize> = (0..z.layers).map(|i| arena.shape(i).bytes).collect();
        let (slots, bytes) = Slots::new(&sizes, z.experts as usize, z.top as usize, room)?;
        let n = rows * z.top as usize * 4;
        // Kleinste Kachel aller Modelle, höchstens eine Restkachel je Experte, aufgefüllt auf 8 Zeilen.
        let (nt, ns) = ((z.experts as usize + n / 4 / ikarus_prefill::nano::TILE_ROWS) * 16, n + z.experts as usize * 7 * 4);
        // IKARUS_FLASH_COPY=0: Kopien und Kernel nacheinander, zum Vergleich.
        let mut ready = None;
        let mut stage_ev: [Option<[ikarus_l0::Event; 2]>; 2] = [None, None];
        let copy = match d.copy_group() {
            Some(g) if std::env::var("IKARUS_FLASH_COPY").map_or(true, |v| v != "0") => {
                // Jeder Start rechnet mindestens einen Experten, mehr als `experts` Starts gibt es nicht.
                let p = d.event_pool(2 * z.experts + 6)?;
                ready = Some([p.event(2 * z.experts)?, p.event(2 * z.experts + 1)?]);
                stage_ev = [(); 2].map(|_| None);
                for (i, v) in stage_ev.iter_mut().enumerate() { let at = 2 * (z.experts + 1 + i as u32); *v = Some([p.event(at)?, p.event(at + 1)?]); }
                let ev = (0..z.experts).map(|i| Ok([p.event(2 * i)?, p.event(2 * i + 1)?])).collect::<Result<_, E>>()?;
                Some((d.immediate_list(g, 0)?, ev, p))
            }
            _ => None,
        };
        Ok(Pool { cpu: None, beside: if copy.is_some() && std::env::var("IKARUS_NEBENEINANDER").map_or(true, |v| v != "0") { Some(Beside::new(d)?) } else { None }, late: Buf::try_new(d, 4 * z.top as usize * 4)?, copy, ready, stage_ev, rows: RowExperts::load(d, &ikarus_decode::pack_iq_tables_le())?, arena, mem: Buf::parts(d, bytes + OVERREAD, POOL_PART)?, least: slots.per_layer(), most: slots.per_layer(), slots, ids: host(d, n), route: host(d, 2 * n), tiles_h: host(d, nt), tiles: Buf::try_new(d, nt)?, slot_h: host(d, ns), slot: Buf::try_new(d, ns)?, embd: host(d, rows * z.h as usize * 4), log: None })
    }

    /// Liest das Expertenprofil und füllt den leeren Pool damit. Am Ende des Aufbaus, wenn die Größe feststeht.
    pub(super) fn learn(&mut self) -> Result<(), E> {
        let Some(path) = Profile::from_env() else { return Ok(()) };
        let (file, seen) = Profile::open(path, &self.slots.seen());
        self.slots.profile = file;
        self.slots.learn(seen);
        let t = std::time::Instant::now();
        let load = self.slots.fill();
        if load.is_empty() { return Ok(()); }
        let Some((c, ..)) = &self.copy else { self.slots.vacate(0); return Ok(()) };
        // In Stücken, damit die Liste nicht beliebig lang wird.
        for part in load.chunks(512) {
            for &(layer, e, at) in part { unsafe { c.copy(self.mem.ptr().wrapping_byte_add(at) as *mut c_void, self.arena.expert(layer, e), self.arena.shape(layer).bytes, None)? }; }
            c.sync()?;
        }
        println!("Expertenprofil: {} Experten in {:.1} s geladen", load.len(), t.elapsed().as_secs_f64());
        Ok(())
    }

    /// Ändert die Plätze je Schicht samt Speicher. Vorher wartet der Host auf beide Listen.
    pub(super) fn resize(&mut self, l: &CmdList, n: usize) -> Result<(), E> {
        let (old, size) = (self.slots.per_layer(), n * self.slots.stride() + OVERREAD);
        if n == old { return Ok(()); }
        l.sync()?;
        if let Some((c, ..)) = &self.copy { c.sync()?; }
        if n > old { self.mem.grow(size, POOL_PART)?; }
        let mem = self.mem.ptr();
        for (from, to, bytes) in self.slots.resize(n) {
            unsafe { l.copy(mem.wrapping_byte_add(to) as *mut c_void, mem.wrapping_byte_add(from), bytes, None)? };
        }
        l.sync()?;
        // SAFETY: Beide Listen sind leer, und die Platzverwaltung kennt nur noch die ersten n Plätze.
        if n < old { unsafe { self.mem.shrink(size)? }; }
        Ok(())
    }

    /// Lädt fehlende Experten für die Zeilen `from..to` über `l` nach und schreibt ihre Plätze nach `route`. Ohne `l` laufen die
    /// Kopien auf der Copy-Engine, die CPU darf Experten übernehmen (`NONE` in beiden Hälften), und dort stehen nur die schon vorhandenen und eine halbe Pufferlänge dahinter die geladenen, der Rest ist `NONE`.
    /// Liefert, ob etwas fehlte.
    pub(super) fn place(&mut self, l: Option<&CmdList>, layer: usize, top: usize, from: usize, to: usize) -> Result<bool, E> {
        let ids = &self.ids.as_slice().as_chunks::<4>().0[from * top..to * top];
        let ids: Vec<u32> = ids.iter().map(|b| u32::from_le_bytes(*b)).collect();
        let mut out = vec![0; ids.len()];
        let (arena, mem) = (self.arena, self.mem.ptr());
        let split = l.is_none();
        let l = l.or(self.copy.as_ref().map(|c| &c.0)).ok_or("keine Copy-Engine")?;
        let mut loaded = Vec::new();
        let cpu = self.cpu.as_ref().filter(|c| split && to - from <= c.rows());
        let with = cpu.is_some();
        self.slots.place_but(layer, &ids, &mut out, |n| cpu.map_or(0, |c| c.away(n)), |e, at, bytes| {
            loaded.push((at / UNIT) as u32);
            unsafe { l.copy(mem.wrapping_byte_add(at) as *mut c_void, arena.expert(layer, e), bytes, None)? };
            Ok(())
        })?;
        if with { self.cpu.as_mut().unwrap().assign(&ids, &out); }
        let route = self.route.as_mut_slice().as_chunks_mut::<4>().0;
        let half = route.len() / 2;
        for (i, &v) in out.iter().enumerate() {
            let late = split && loaded.contains(&v);
            route[from * top + i] = if late { NONE } else { v }.to_le_bytes();
            route[half + from * top + i] = if late { v } else { NONE }.to_le_bytes();
        }
        Ok(!loaded.is_empty())
    }

    /// Wie `place` für alle Zeilen, aber zuerst hängt `first(fehlt etwas, Copy-Engine)` seine Befehle an: Hinter den Experten müsste
    /// eine kleine Kopie auf den Bus warten.
    pub(super) fn place_after<T>(&mut self, layer: usize, top: usize, rows: usize, first: impl FnOnce(bool, &CmdList, *const u8, usize) -> Result<T, E>) -> Result<(T, bool), E> {
        let ids: Vec<u32> = self.ids.as_slice().as_chunks::<4>().0[..rows * top].iter().map(|b| u32::from_le_bytes(*b)).collect();
        let (mut out, mut load) = (vec![0; ids.len()], Vec::new());
        let cpu = &self.cpu;
        self.slots.place_but(layer, &ids, &mut out, |n| cpu.as_ref().map_or(0, |c| c.away(n)), |e, at, bytes| { load.push((e, at, bytes)); Ok(()) })?;
        if let Some(c) = &mut self.cpu { c.assign(&ids, &out); }
        let half = self.route.size / 2;
        let route = self.route.as_mut_slice().as_chunks_mut::<4>().0;
        for (i, &v) in out.iter().enumerate() {
            let late = load.iter().any(|l| (l.1 / UNIT) as u32 == v);
            route[i] = if late { NONE } else { v }.to_le_bytes();
            route[half / 4 + i] = if late { v } else { NONE }.to_le_bytes();
        }
        let run = || {
            let c = &self.copy.as_ref().ok_or("keine Copy-Engine")?.0;
            let t = first(!load.is_empty(), c, self.route.ptr, half)?;
            let mem = self.mem.ptr();
            for &(e, at, bytes) in &load { unsafe { c.copy(mem.wrapping_byte_add(at) as *mut c_void, self.arena.expert(layer, e), bytes, None)? }; }
            Ok((t, !load.is_empty()))
        };
        let r = run();
        // Was nicht geladen ist, darf nicht als vorhanden gelten.
        if r.is_err() { self.slots.forget(layer); }
        r
    }
}

impl Drop for Slots {
    fn drop(&mut self) {
        self.save();
        if let Some(p) = &mut self.profile { p.wait(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Der Pool muss nach jeder Belegung für jede Route den richtigen Experten halten, auch bei Verdrängung.
    #[test]
    fn routes_always_hit_their_expert() {
        let (experts, top) = (64usize, 4usize);
        let (mut p, bytes) = Slots::new(&[128, 192], experts, top, (128 + 192) * 9).unwrap();
        assert_eq!((p.per_layer(), bytes), (9, 9 * 320));
        let mut mem = vec![usize::MAX; bytes / UNIT];
        let mut seed = 5u64;
        for step in 0..4000 {
            let layer = step % 2;
            let ids: Vec<u32> = (0..3 * top).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 40) % 64) as u32 }).collect();
            let rows = p.fit(layer, &ids, top);
            assert!((1..=3).contains(&rows));
            let ids = &ids[..rows * top];
            let mut r = vec![0; ids.len()];
            p.place(layer, ids, &mut r, |e, at, b| { mem[at / UNIT..(at + b) / UNIT].fill(layer * 1000 + e); Ok(()) }).unwrap();
            for (&e, &s) in ids.iter().zip(&r) { assert_eq!(mem[s as usize], layer * 1000 + e as usize); }
        }
        assert!(p.stats.missed > 0 && p.stats.missed < p.stats.used);
    }

    /// Das Profil lernt nur im Decode, füllt nach einem Neustart den Pool richtig und lässt dann weniger fehlen.
    #[test]
    fn profile_fills_the_pool_and_saves_misses() {
        for shared in [false, true] {
            let (experts, top, layers, n) = (256usize, 4usize, 3usize, 100usize);
            let new = || { let mut p = Slots::new(&[128; 3], experts, top, 384 * n).unwrap().0; if shared { p.share(); } p };
            let run = |p: &mut Slots, mem: &mut Vec<usize>, steps: usize, mut seed: u64| {
                for step in 0..steps {
                    let layer = step % layers;
                    // Jede Schicht hat eigene Lieblinge.
                    let ids: Vec<u32> = (0..2 * top).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); let u = (seed >> 40) as f64 / (1u64 << 24) as f64; ((u.powi(6) * 256.0) as u32 * 37 + layer as u32) % 256 }).collect();
                    let mut r = vec![0; ids.len()];
                    p.place(layer, &ids, &mut r, |e, at, b| { mem[at / UNIT..(at + b) / UNIT].fill(layer * 1000 + e); Ok(()) }).unwrap();
                    for (&e, &s) in ids.iter().zip(&r) { assert_eq!(mem[s as usize], layer * 1000 + e as usize); }
                }
            };
            let empty = vec![usize::MAX; 384 * n / UNIT];
            let mut a = new();
            a.learn(None);
            assert!(a.fill().is_empty());
            run(&mut a, &mut empty.clone(), 6000, 5);
            let long: Vec<u32> = (0..800).map(|i| i % 256).collect();
            let before = a.seen();
            a.plan(0, &long, top, 200).unwrap();
            assert_eq!(a.seen(), before);
            assert!(before.iter().all(|s| s.runs == 2000.0));
            let (mut cold, mut warm) = (new(), new());
            run(&mut cold, &mut empty.clone(), 300, 11);
            warm.learn(Some(before));
            let mut mem = empty.clone();
            let load = warm.fill();
            assert_eq!(load.len(), 3 * n);
            for &(l, e, at) in &load { assert_eq!(mem[at / UNIT], usize::MAX); mem[at / UNIT..(at + 128) / UNIT].fill(l * 1000 + e); }
            assert_eq!(warm.layers.iter().map(|l| l.held).sum::<usize>(), warm.places.len());
            assert!(warm.layers.iter().all(|l| l.held >= 2 * WINDOW));
            run(&mut warm, &mut mem, 300, 11);
            // Ein festes, perfektes Profil käme hier auf rund 350 Fehlende, der leere Start auf rund 590.
            assert!(warm.stats.missed * 10 < cold.stats.missed * 8, "{shared} {:?} {:?}", warm.stats, cold.stats);
        }
    }

    /// Einige Schichten brauchen dauernd wenige Experten und stehen auf ihrer Untergrenze. Ihre kalten Plätze sind dann die kältesten
    /// überhaupt, aber gesperrt: Die Wahl muss bei den anderen Schichten weitersuchen.
    #[test]
    fn finds_places_behind_layers_at_their_floor() {
        let (experts, top, layers) = (512usize, 10usize, 29usize);
        for (few, m) in [(3, 20), (5, 30), (12, 20)] {
            let mut p = Slots::new(&vec![UNIT; layers], experts, top, UNIT * layers * 251).unwrap().0;
            p.share();
            let mut mem = vec![usize::MAX; layers * 251];
            for t in 0..1000 {
                for layer in 0..layers {
                    let ids: Vec<u32> = (0..top).map(|i| (if layer < few { (t * 7 + i * 5) % m } else { (t * top + i + layer * 37) % experts }) as u32).collect();
                    let mut r = vec![0; top];
                    p.place(layer, &ids, &mut r, |e, at, _| { mem[at / UNIT] = layer * 1000 + e; Ok(()) }).unwrap_or_else(|e| panic!("{few} Schichten mit {m}, Schritt {t}, Schicht {layer}: {e}"));
                    for (&e, &s) in ids.iter().zip(&r) { assert_eq!(mem[s as usize], layer * 1000 + e as usize); }
                }
            }
            assert_eq!(p.layers.iter().map(|l| l.held).sum::<usize>(), p.places.len());
            assert!(p.layers.iter().all(|l| l.held >= 2 * WINDOW));
        }
    }

    /// Das Profil kommt im laufenden Betrieb auf die Platte, einmal je Frist und Schritt, und noch einmal am Ende.
    #[test]
    fn profile_is_saved_while_running_and_at_the_end() {
        let dir = std::env::temp_dir().join(format!("ikarus-sichern-{}", std::process::id()));
        let path = dir.join("a.experts");
        let mut s = Slots::new(&[128; 2], 64, 4, 256 * 16).unwrap().0;
        s.profile = Profile::open(path.clone(), &s.seen()).0;
        s.learn(None);
        let step = |s: &mut Slots, layer| {
            s.place_but(layer, &[1, 2, 3, 4], &mut [0; 4], |_| 0, |_, _, _| Ok(())).unwrap();
            s.profile.as_mut().unwrap().wait();
        };
        let runs = |like: &Slots| Profile::open(path.clone(), &like.seen()).1.map(|v| v.iter().map(|s| s.runs).collect::<Vec<_>>());
        for layer in [0, 1] { step(&mut s, layer); }
        assert_eq!(runs(&s), None);
        s.profile.as_mut().unwrap().make_due();
        step(&mut s, 1);
        assert_eq!(runs(&s), None);
        step(&mut s, 0);
        assert_eq!(runs(&s), Some(vec![1.0, 2.0]));
        step(&mut s, 0);
        assert_eq!(runs(&s), Some(vec![1.0, 2.0]));
        drop(s);
        assert_eq!(runs(&Slots::new(&[128; 2], 64, 4, 256 * 16).unwrap().0), Some(vec![3.0, 2.0]));
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Karte und CPU zusammen rechnen jede Stelle genau einmal, und jede mit ihrem Experten.
    #[test]
    fn card_and_cpu_share_every_place_once() {
        let (top, n) = (10, 512);
        let (mut p, bytes) = Slots::new(&[2 * UNIT; 2], n, top, 2 * 2 * UNIT * 160).unwrap();
        let mut mem = vec![usize::MAX; bytes / UNIT];
        let (mut seed, mut cpu) = (9u64, 0);
        for step in 0..3000 {
            let (layer, rows) = (step % 2, 1 + step / 2 % 11);
            // Je Zeile verschiedene Experten, vorn gehäuft: So brauchen mehrere Zeilen denselben.
            let mut ids: Vec<u32> = Vec::new();
            for _ in 0..rows {
                let from = ids.len();
                while ids.len() < from + top {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let e = ((seed >> 40) % n as u64 * ((seed >> 20) % n as u64) / n as u64) as u32;
                    if !ids[from..].contains(&e) { ids.push(e); }
                }
            }
            if p.fit(layer, &ids, top) < rows { continue; }
            let mut r = vec![0; ids.len()];
            p.place_but(layer, &ids, &mut r, |n| n.saturating_sub(step % 5).min(n / 2), |e, at, b| { mem[at / UNIT..(at + b) / UNIT].fill(layer * 1000 + e); Ok(()) }).unwrap();
            let mut done = vec![0; ids.len()];
            for (i, &s) in r.iter().enumerate().filter(|x| *x.1 != NONE) { assert_eq!(mem[s as usize], layer * 1000 + ids[i] as usize); done[i] += 1; }
            for (e, who) in super::super::workers::left(&ids, &r) { for i in who { assert_eq!(ids[i as usize] as usize, e); done[i as usize] += 1; cpu += 1; } }
            assert!(done.iter().all(|d| *d == 1));
        }
        assert!(cpu > 1000);
    }

    /// Gemeinsame Plätze: Die Schicht mit vielen verschiedenen Experten bekommt mehr davon, keine verliert alle, und kein Experte aus dem
    /// letzten Schritt einer Schicht wird überschrieben. Auch nach Verkleinern, Vergrößern und langen Abschnitten.
    /// Was die CPU rechnet, belegt keinen Platz und verdrängt nichts. Es sind die am wenigsten genutzten.
    #[test]
    fn some_experts_stay_away() {
        let mut p = Slots::new(&[256; 2], 64, 4, 2 * 256 * 16).unwrap().0;
        p.share();
        let mut r = [0; 4];
        for _ in 0..3 { p.place_but(0, &[1, 2, 3, 4], &mut r, |n| n, |_, _, _| panic!("Kopie")).unwrap(); }
        assert!(r == [NONE; 4] && p.stats == PoolStats { used: 12, missed: 12, bytes: 0, cpu: 12 });
        let mut got = Vec::new();
        p.place_but(0, &[9, 2, 8, 4], &mut r, |n| n - 2, |e, _, _| { got.push(e); Ok(()) }).unwrap();
        assert!(got == [2, 4] && r[0] == NONE && r[2] == NONE && r[1] != NONE && r[3] != NONE && r[1] != r[3]);
        let held = r[1];
        p.place_but(0, &[2, 9], &mut r[..2], |n| n, |_, _, _| panic!("Kopie")).unwrap();
        assert!(r[0] == held && r[1] == NONE);
    }

    #[test]
    fn shared_places_follow_the_need() {
        let (experts, top, n) = (256usize, 4usize, 100usize);
        let run = |shared: bool| {
            let (mut p, bytes) = Slots::new(&[128; 3], experts, top, 384 * n).unwrap();
            if shared { p.share(); }
            let (mut mem, mut seed, mut last) = (vec![usize::MAX; bytes / UNIT], 7u64, vec![Vec::new(); 3]);
            let mut draw = |span: usize| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((seed >> 40) as usize % span) as u32 };
            for step in 0..9000 {
                let layer = step % 3;
                let span = [240, 80, 20][layer];
                if step % 3000 == 2999 || step % 500 == 499 {
                    let want = if step % 1000 == 499 { 90 } else { experts };
                    let ids: Vec<u32> = (0..200 * top).map(|_| draw(want)).collect();
                    // Was auf niemanden wartet, darf sofort laden, und danach muss noch jede Kachel stimmen. Hier brauchen Abschnitte
                    // mal mehr, mal weniger Experten, als gemeinsame Plätze frei sind.
                    let plan = p.plan(layer, &ids, top, 200).unwrap().0;
                    for b in plan.iter().filter(|b| b.after.is_none()) { for &(e, at) in &b.load { mem[at / UNIT..(at + 128) / UNIT].fill(layer * 1000 + e); } }
                    for b in plan {
                        for &(e, at) in &b.load { mem[at / UNIT..(at + 128) / UNIT].fill(layer * 1000 + e); }
                        for t in &b.tiles { assert_eq!(mem[t[0] as usize], layer * 1000 + ids[b.slot[t[1] as usize * 8] as usize] as usize); }
                    }
                    last[layer].clear();
                    let m = if step < 3000 { 70 } else { n };
                    for (from, to, b) in p.resize(m) { mem.copy_within(from / UNIT..(from + b) / UNIT, to / UNIT); }
                    mem[m * 384 / UNIT..].fill(usize::MAX);
                    for v in &mut last { v.clear(); }
                    continue;
                }
                let ids: Vec<u32> = (0..2 * top).map(|_| draw(span)).collect();
                let mut r = vec![0; ids.len()];
                p.place(layer, &ids, &mut r, |e, at, b| { mem[at / UNIT..(at + b) / UNIT].fill(layer * 1000 + e); Ok(()) }).unwrap();
                last[layer] = ids.iter().zip(&r).map(|(&e, &s)| (e as usize, s as usize)).collect();
                for (l, v) in last.iter().enumerate() { for &(e, s) in v { assert_eq!(mem[s], l * 1000 + e); } }
                assert_eq!(p.layers.iter().map(|l| l.held).sum::<usize>(), p.places.len());
                assert!(p.layers.iter().all(|l| l.held >= 2 * WINDOW));
            }
            (p.stats.missed, p.layers.iter().map(|l| l.held).collect::<Vec<_>>())
        };
        let (alone, together) = (run(false), run(true));
        assert!(together.0 * 10 < alone.0 * 9 && together.1[0] > together.1[2], "{alone:?} {together:?}");
        // Verschieden große Experten tauschen nicht.
        let mut p = Slots::new(&[128, 192], experts, top, 320 * n).unwrap().0;
        p.share();
        assert!(!p.shared);
    }

    /// Verkleinern und Vergrößern lassen jeden verbliebenen Experten an seinem Platz auffindbar und behalten die heißesten.
    #[test]
    fn resize_keeps_the_hottest() {
        let (experts, top) = (64usize, 4usize);
        let (mut p, bytes) = Slots::new(&[128, 192], experts, top, 320 * 40).unwrap();
        let (mut mem, mut seed) = (vec![usize::MAX; bytes / UNIT], 3u64);
        for step in 0..3000 {
            let layer = step % 2;
            let ids: Vec<u32> = (0..top).map(|_| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); let u = (seed >> 40) as f64 / (1u64 << 24) as f64; (u * u * 64.0) as u32 }).collect();
            let mut r = vec![0; top];
            p.place(layer, &ids, &mut r, |e, at, b| { mem[at / UNIT..(at + b) / UNIT].fill(layer * 1000 + e); Ok(()) }).unwrap();
            for (&e, &s) in ids.iter().zip(&r) { assert_eq!(mem[s as usize], layer * 1000 + e as usize); }
            if step % 100 == 99 {
                let n = [40, 25, 12, 30][step / 100 % 4];
                let hot = |l: &Layer, d: f32| { let mut v: Vec<(f32, usize)> = (0..experts).filter(|&e| l.slot_of[e] != NONE).map(|e| (l.heat[e] * d.powi((l.now - l.stamp[e]) as i32), e)).collect(); v.sort_by(|a, b| b.0.total_cmp(&a.0)); v };
                let before: Vec<_> = p.layers.iter().map(|l| hot(l, p.decay)).collect();
                for (from, to, b) in p.resize(n) { assert!(to + b <= n * 320); mem.copy_within(from / UNIT..(from + b) / UNIT, to / UNIT); }
                mem[n * 320 / UNIT..].fill(usize::MAX);
                assert_eq!((p.per_layer(), p.cap), (n, n));
                for (i, l) in p.layers.iter().enumerate() {
                    let held: Vec<usize> = (0..experts).filter(|&e| l.slot_of[e] != NONE).collect();
                    assert_eq!(held.len(), before[i].len().min(n));
                    assert!(before[i].iter().take(n).all(|h| l.heat[h.1] == 0.0 || held.contains(&h.1) || before[i][n.min(before[i].len()) - 1].0 >= h.0));
                    for e in held { let s = l.slot_of[e] as usize; assert_eq!((p.places[s].owner as usize, p.places[s].layer), (e, i)); assert_eq!(mem[p.places[s].at / UNIT], i * 1000 + e); }
                }
            }
        }
    }

    /// Der Plan rechnet jede Zeile genau einmal mit dem richtigen Experten und kopiert keinen zweimal.
    #[test]
    fn plan_covers_every_row_with_its_expert() {
        let (experts, top, bytes) = (200usize, 4usize, 128usize);
        let (mut p, size) = Slots::new(&[bytes], experts, top, bytes * 60).unwrap();
        let (mut mem, mut seed) = (vec![usize::MAX; size / UNIT], 9u64);
        let mut overlap = 0;
        for step in 0..60 {
            let rows = [1usize, 40, 700, 300][step % 4];
            let ids: Vec<u32> = (0..rows).flat_map(|_| {
                let mut r: Vec<u32> = Vec::new();
                while r.len() < top {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let u = (seed >> 33) as f64 / (1u64 << 31) as f64;
                    let e = (u * u * experts as f64) as u32; // kleine Nummern häufiger
                    if !r.contains(&e) { r.push(e); }
                }
                r
            }).collect();
            let before = p.stats.missed;
            let (mut seen, mut loaded) = (vec![0; ids.len()], std::collections::BTreeSet::new());
            let (plan, promote) = p.plan(0, &ids, top, 100).unwrap();
            assert!(promote.is_empty());
            // Die Kopien laufen gleichzeitig mit den Kerneln: Kein Start nach `after` und vor dem eigenen liest ihre Plätze.
            for (k, b) in plan.iter().enumerate() {
                assert!(b.after.is_none_or(|a| a < k));
                for (j, r) in plan.iter().enumerate().take(k).skip(b.after.map_or(0, |a| a + 1)) {
                    for &(_, o) in &b.load {
                        assert!(r.tiles.iter().all(|t| t[0] as usize != o / UNIT) && r.load.iter().all(|l| l.1 != o), "Start {k} überschreibt einen Platz von Start {j}");
                    }
                }
                overlap += (!b.load.is_empty() && b.after.is_none_or(|a| a + 1 < k)) as usize;
            }
            assert!(plan.len() <= experts);
            for b in plan {
                assert!(b.slot.len().is_multiple_of(8) && b.slot.len() / 8 <= 100);
                let mut at = std::collections::BTreeSet::new();
                for &(e, o) in &b.load { assert!(loaded.insert(e) && at.insert(o)); mem[o / UNIT..(o + bytes) / UNIT].fill(e); }
                for t in &b.tiles {
                    assert!((1..=TILE_ROWS as u32).contains(&t[2]));
                    let s = &b.slot[t[1] as usize * 8..][..(t[2] as usize).next_multiple_of(8)];
                    for (r, &i) in s.iter().enumerate() {
                        if r >= t[2] as usize { assert_eq!(i, NONE); continue; }
                        assert_eq!(mem[t[0] as usize], ids[i as usize] as usize);
                        seen[i as usize] += 1;
                    }
                }
            }
            assert!(seen.iter().all(|&n| n == 1));
            assert_eq!(p.stats.missed - before, loaded.len() as u64);
            // Die heißesten Experten sind danach im Pool.
            let l = &p.layers[0];
            let mut by: Vec<usize> = (0..experts).filter(|&e| l.stamp[e] == l.now).collect();
            by.sort_by(|&a, &b| l.heat[b].total_cmp(&l.heat[a]));
            for &e in by.iter().take(60 - WINDOW) { assert_ne!(l.slot_of[e], NONE, "Schritt {step}, Experte {e}"); }
            // Die Verwaltung stimmt mit dem Speicher überein, auch für den Decode danach.
            let mut r = vec![0; top];
            p.place(0, &ids[..top], &mut r, |e, o, b| { mem[o / UNIT..(o + b) / UNIT].fill(e); Ok(()) }).unwrap();
            for (&e, &s) in ids.iter().zip(&r) { assert_eq!(mem[s as usize], e as usize); }
        }
        assert!(overlap > 60, "nur {overlap} Kopiergruppen laufen neben einem Start");
    }

    /// Mit Vorladepuffer: jede Zeile einmal mit dem richtigen Experten, auch wenn er zu klein ist oder die Schicht wechselt.
    #[test]
    fn staged_plan_covers_every_row() {
        let (experts, top, sizes) = (200usize, 4usize, [128usize, 192]);
        for room in [320 * 140, 320 * 160, 320 * 190] {
            let (mut p, size) = Slots::new(&sizes, experts, top, room).unwrap();
            let full = p.per_layer();
            assert!(p.lend(size, size / 2 + 320 * 40, true).is_err() && p.lend(size, size + 1, false).is_err());
            assert!(p.cap == full && !p.has_stage());
            let (mut mem, mut seed, mut used) = (vec![usize::MAX; size / UNIT], 3u64, 0);
            for step in 0..60 {
                let layer = step % 2;
                let bytes = sizes[layer];
                // Leihen beginnen und enden zwischen den Schritten, der Entleiher überschreibt seinen Teil.
                if step % 6 == 0 {
                    let at = p.lend(size, 320 * 10 + step * 7, true).unwrap();
                    assert!(p.has_stage() && p.cap < full && p.stage.base + p.stage.size <= at && p.cap * 320 <= p.stage.base);
                    mem[at / UNIT..].fill(usize::MAX);
                }
                if step % 6 == 5 { p.unlend(); assert_eq!(p.cap, full); }
                // Mal vorgeladen, mal nicht, mal für die falsche Schicht.
                if step % 5 != 0 && p.has_stage() {
                    let of = if step % 7 == 0 { 1 - layer } else { layer };
                    let v = p.stage(of);
                    let mut at = std::collections::BTreeSet::new();
                    for (e, o) in v { assert!(at.insert(o)); mem[o / UNIT..(o + sizes[of]) / UNIT].fill(of * 1000 + e); }
                }
                let rows = [900usize, 40, 300][step % 3];
                let ids: Vec<u32> = (0..rows).flat_map(|_| {
                    let mut r: Vec<u32> = Vec::new();
                    while r.len() < top {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let u = (seed >> 33) as f64 / (1u64 << 31) as f64;
                        let e = (u * u * experts as f64) as u32;
                        if !r.contains(&e) { r.push(e); }
                    }
                    r
                }).collect();
                let mut seen = vec![0; ids.len()];
                let (plan, promote) = p.plan(layer, &ids, top, 100).unwrap();
                assert!(p.staged().is_none());
                for b in &plan {
                    for &(e, o) in &b.load { mem[o / UNIT..(o + bytes) / UNIT].fill(layer * 1000 + e); }
                    for t in &b.tiles {
                        used += b.staged as usize;
                        assert_eq!(b.staged, p.has_stage() && t[0] as usize * UNIT >= p.stage.base);
                        for &i in b.slot[t[1] as usize * 8..][..t[2] as usize].iter() {
                            assert_eq!(mem[t[0] as usize], layer * 1000 + ids[i as usize] as usize);
                            seen[i as usize] += 1;
                        }
                    }
                }
                assert!(seen.iter().all(|&n| n == 1));
                for (from, to, n) in promote { mem.copy_within(from / UNIT..(from + n) / UNIT, to / UNIT); }
                // Verwaltung und Speicher stimmen überein, kein Platz doppelt.
                let l = &p.layers[layer];
                for (s, &Place { at, owner: o, .. }) in p.places.iter().enumerate().filter(|(_, p)| p.layer == layer) {
                    if o == NONE { continue; }
                    assert_eq!(l.slot_of[o as usize], s as u32);
                    assert_eq!(mem[at / UNIT], layer * 1000 + o as usize);
                }
                assert_eq!(l.slot_of.iter().filter(|&&s| s != NONE).count(), p.places.iter().filter(|p| p.layer == layer && p.owner != NONE).count());
            }
            assert!(used > 100, "nur {used} Kacheln aus dem Vorladepuffer");
        }
    }

    #[test]
    fn hot_experts_stay_and_failed_copies_leave_the_slot_empty() {
        let (mut p, _) = Slots::new(&[64], 32, 2, 64 * 4).unwrap();
        let mut r = [0; 2];
        for i in 0..40u32 { p.place(0, &[7, 8 + i % 20], &mut r, |e, _, _| { assert!(e != 7 || i == 0); Ok(()) }).unwrap(); }
        assert!(p.place(0, &[1, 2], &mut r, |_, _, _| Err("Kopie".into())).is_err());
        let mut n = 0;
        p.place(0, &[1, 2], &mut r, |_, _, _| { n += 1; Ok(()) }).unwrap();
        assert_eq!(n, 2, "nicht geladene Experten gelten nicht als vorhanden");
        assert!(p.place(0, &[40, 1], &mut r, |_, _, _| Ok(())).is_err());
    }
}

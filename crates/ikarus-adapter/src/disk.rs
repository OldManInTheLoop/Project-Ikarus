//! Ruhende Gespräche auf der SSD. Was lange ruht, zieht samt Tokenfolge und Marke vom RAM in eine
//! Datei und gibt seinen Slot frei. Beim geordneten Beenden folgen alle übrigen, so überstehen Gespräche einen Neustart.
//! Passt ein Gespräch zu einer neuen Anfrage, kommt es als ruhendes Gespräch in einen freien Slot zurück, und die Zulassung
//! geht ihren gewohnten Weg. Die Datei bleibt, bis eine neuere Fassung fertig ist, damit ein Absturz höchstens das Neue kostet
//! (Entscheid operator, 25.12.2026). Geschrieben wird in kleinen Stücken und nur, wenn der Server nichts zu rechnen hat.
//!
//! Die Dateien enthalten den Gesprächstext als Tokenfolge, unverschlüsselt. Ordner und Dateien liest nur der eigene Benutzer.
//! Aufbau: Kennung, Länge und Prüfsumme des Kopfes, Kopf, Zustand, Zustand der Marke, Prüfsumme der Zustände.
use super::*;
use std::{fs, io::{Read, Write}, path::{Path, PathBuf}, time::{Duration, SystemTime}};

/// So viel geht am Stück auf die SSD, danach kommt eine wartende Anfrage zum Zug. Vielfaches von 32.
const SLICE: usize = 16 << 20;
/// Ab so vielen Token mehr lohnt sich das Holen.
const GAIN: usize = 1024;
/// Mindestlänge fürs SSD-Parken, wenn keine höhere Schwelle vorgegeben ist.
const FLOOR: usize = 4096;
const MAGIC: &[u8; 8] = b"IKARKV01";

pub struct DiskOptions {
    pub dir: PathBuf,
    /// So viele Bytes darf der Ordner halten, die ältesten Dateien weichen zuerst.
    pub limit: u64,
    /// Ältere Dateien werden gelöscht.
    pub age: Duration,
    /// So lange ruht ein Gespräch im RAM, bevor es auf die SSD geht. `None`: erst beim Beenden.
    pub after: Option<Duration>,
    /// Mindestlänge in Token, ab der ein Gespräch auf die SSD geht (Standard: 16K).
    pub min_tokens: usize,
    /// Modell und Dateien, zu denen die Gespräche gehören.
    pub tag: String,
}
/// Noch im RAM, aber schon auf dem Weg in die Datei.
struct Held<I> { image: I, mark: Option<I>, bytes: usize, file: Option<Writing> }
struct Writing { file: fs::File, tmp: PathBuf, path: PathBuf, at: usize, sum: Sum, began: Instant }
/// `taken`: Das Gespräch wurde zurückgeholt und läuft anderswo weiter, die Datei ist seine letzte Fassung. `asked`: in dieser Runde.
struct Entry<I> { ids: Vec<u32>, salt: Option<CacheSalt>, mark: Option<usize>, bytes: usize, held: Option<Held<I>>, path: Option<PathBuf>, taken: bool, asked: bool }
impl<I> Entry<I> {
    /// `ids` ist eine neuere Fassung dieses Gesprächs. Manche Clients lassen Teile der letzten Antwort weg, dann zählt der Stand davor.
    fn outdated(&self, ids: &[u32], salt: Option<CacheSalt>) -> bool {
        self.salt == salt && (ids.starts_with(&self.ids) || self.taken && self.mark.is_some_and(|m| ids.starts_with(&self.ids[..m])))
    }
}

pub(super) struct Disk<I> {
    opt: Option<DiskOptions>,
    /// Sperre auf dem Ordner, solange dieser Prozess lebt.
    _lock: Option<fs::File>,
    entries: Vec<Entry<I>>,
    /// Diese Zulassung wartet auf ein Gespräch von der SSD.
    want: Option<usize>,
    /// Bis zur nächsten Runde nichts holen: kein freier Slot oder zu wenig RAM.
    paused: bool,
    /// Ein Schreibfehler. Danach bleibt alles im RAM.
    off: bool,
    since: Vec<Option<Timestamp>>,
    parked: Option<((usize, usize), Timestamp)>,
    serial: u64,
    pub(super) out: usize,
    pub(super) back: usize,
}
impl<I> Disk<I> {
    pub(super) fn new(slots: usize) -> Self {
        Self { opt: None, _lock: None, entries: vec![], want: None, paused: false, off: false, since: vec![None; slots], parked: None, serial: 0, out: 0, back: 0 }
    }
    /// Mindestlänge fürs SSD-Parken (nie unter `FLOOR`).
    pub(super) fn floor(&self) -> usize {
        self.opt.as_ref().map_or(FLOOR, |o| o.min_tokens.max(FLOOR))
    }
    pub(super) fn begin(&mut self) {
        (self.paused, self.want) = (false, None);
        self.entries.iter_mut().for_each(|e| e.asked = false);
    }
    /// Merkt ein Gespräch vor, das deutlich weiter reicht als `found` Token.
    pub(super) fn wish(&mut self, prompt: &[u32], salt: Option<CacheSalt>, found: usize) -> bool {
        if self.paused { return false; }
        if self.want.is_some() { return true; }
        let reach = |e: &Entry<I>| {
            if e.salt != salt || e.asked { return 0; }
            let n = e.ids.len();
            if n < prompt.len() && prompt.starts_with(&e.ids) { return n; }
            e.mark.filter(|&m| m < prompt.len() && prompt.starts_with(&e.ids[..m])).unwrap_or(0)
        };
        let best = self.entries.iter().map(reach).enumerate().max_by_key(|e| e.1);
        self.want = best.filter(|e| e.1 >= found + GAIN).map(|e| e.0);
        self.want.is_some()
    }
    fn forget(&mut self, path: &Path) { self.entries.retain(|e| e.path.as_deref() != Some(path)); }
    /// Gespräche auf der SSD und solche auf dem Weg dorthin: Token, Bytes, noch im RAM, ältere Fassung eines Gesprächs aus `slots`.
    pub(super) fn list<'a>(&'a self, slots: &'a [Slot]) -> impl Iterator<Item = (usize, usize, bool, bool)> + 'a {
        self.entries.iter().map(|e| (e.ids.len(), e.bytes, e.path.is_none(), e.taken && slots.iter().any(|s| e.outdated(&s.ids, s.salt))))
    }
}

/// Prüfsumme über Stücke, die bis auf das letzte Vielfache von 32 Bytes sind. Erkennt Schäden, keine Fälschungen.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Sum([u64; 4]);
impl Sum {
    fn new() -> Self { Self([1, 2, 3, 4]) }
    fn add(&mut self, bytes: &[u8]) {
        let mix = |h: u64, v: u64| (h ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29);
        let mut one = |b: &[u8]| for (h, w) in self.0.iter_mut().zip(b.chunks_exact(8)) { *h = mix(*h, u64::from_le_bytes(w.try_into().unwrap())); };
        let blocks = bytes.chunks_exact(32);
        let rest = blocks.remainder();
        blocks.for_each(&mut one);
        if !rest.is_empty() {
            let mut last = [0; 32];
            last[..rest.len()].copy_from_slice(rest);
            one(&last);
        }
        self.0[0] = mix(self.0[0], bytes.len() as u64);
    }
    fn end(&self) -> u64 { self.0.iter().fold(7, |h: u64, &v| (h ^ v).wrapping_mul(0xff51_afd7_ed55_8ccd).rotate_left(31)) }
}
fn sum(bytes: &[u8]) -> u64 { let mut s = Sum::new(); s.add(bytes); s.end() }

/// Warum eine Datei nicht zu lesen war. Nur eine beschädigte wird gelöscht, sonst kann es beim nächsten Start gehen.
struct Bad { why: String, damaged: bool }
impl Bad {
    fn damaged(why: &str) -> Self { Self { why: why.into(), damaged: true } }
    fn report(&self, path: &Path) {
        eprintln!("KV disk {} {}: {}", path.display(), if self.damaged { "beschädigt, gelöscht" } else { "nicht gelesen, bleibt liegen" }, self.why);
        if self.damaged { drop_file(path); }
    }
}
impl From<String> for Bad { fn from(why: String) -> Self { Self { why, damaged: false } } }
impl From<std::io::Error> for Bad { fn from(e: std::io::Error) -> Self { Self { damaged: e.kind() == std::io::ErrorKind::UnexpectedEof, why: e.to_string() } } }

/// Kopf einer Datei.
#[derive(Clone, Debug, PartialEq, Default)]
struct Head { tag: String, salt: Option<u64>, ids: Vec<u32>, mark: Option<usize>, pictures: Vec<u8>, metas: [Vec<u8>; 2], sizes: [u64; 2] }
impl Head {
    fn pack(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let mut part = |b: &[u8]| { out.extend((b.len() as u64).to_le_bytes()); out.extend(b); };
        part(self.tag.as_bytes());
        part(&self.salt.map_or(vec![], |s| s.to_le_bytes().to_vec()));
        part(&self.ids.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<_>>());
        part(&self.mark.map_or(vec![], |m| (m as u64).to_le_bytes().to_vec()));
        part(&self.pictures);
        self.metas.iter().for_each(|m| part(m));
        self.sizes.iter().for_each(|s| part(&s.to_le_bytes()));
        out
    }
    fn parse(mut b: &[u8]) -> Option<Self> {
        let mut part = || -> Option<&[u8]> {
            let (n, rest) = b.split_at_checked(8)?;
            let (p, rest) = rest.split_at_checked(usize::try_from(u64::from_le_bytes(n.try_into().ok()?)).ok()?)?;
            b = rest;
            Some(p)
        };
        let word = |p: &[u8]| -> Option<u64> { Some(u64::from_le_bytes(p.try_into().ok()?)) };
        let maybe = |p: &[u8]| if p.is_empty() { Some(None) } else { word(p).map(Some) };
        let h = Self {
            tag: String::from_utf8(part()?.to_vec()).ok()?,
            salt: maybe(part()?)?,
            ids: part()?.chunks(4).map(|c| Some(u32::from_le_bytes(c.try_into().ok()?))).collect::<Option<_>>()?,
            mark: maybe(part()?)?.map(|m| m as usize),
            pictures: part()?.to_vec(),
            metas: [part()?.to_vec(), part()?.to_vec()],
            sizes: [word(part()?)?, word(part()?)?],
        };
        (h.mark.is_none_or(|m| m > 0 && m <= h.ids.len()) && h.mark.is_some() == (h.sizes[1] > 0) && !h.ids.is_empty()).then_some(h)
    }
    /// Liest den Kopf. Die Datei steht danach am Anfang der Zustände.
    fn read(file: &mut fs::File) -> Result<Self, Bad> {
        let mut pre = [0; 24];
        file.read_exact(&mut pre)?;
        let word = |at: usize| u64::from_le_bytes(pre[at..at + 8].try_into().unwrap());
        let (n, size) = (word(8), file.metadata()?.len());
        if &pre[..8] != MAGIC || n > size.min(1 << 30) { return Err(Bad::damaged("keine Gesprächsdatei")); }
        let mut b = vec![0; n as usize];
        file.read_exact(&mut b)?;
        if sum(&b) != word(16) { return Err(Bad::damaged("Prüfsumme des Kopfes")); }
        let h = Self::parse(&b).ok_or_else(|| Bad::damaged("Kopf nicht lesbar"))?;
        if h.sizes.iter().try_fold(24 + n + 8, |a, &s| a.checked_add(s)) != Some(size) { return Err(Bad::damaged("Datei unvollständig")); }
        Ok(h)
    }
}
fn text(e: std::io::Error) -> String { e.to_string() }
fn drop_file(path: &Path) { if let Err(e) = fs::remove_file(path) && e.kind() != std::io::ErrorKind::NotFound { eprintln!("KV disk {}: {e}", path.display()); } }
/// Eigene Dateien im Ordner mit Größe und Zeit, die älteste zuerst. Andere Dateien bleiben unberührt.
fn files(dir: &Path, ending: &str) -> Vec<(SystemTime, u64, PathBuf)> {
    let mut v: Vec<_> = fs::read_dir(dir).into_iter().flatten().flatten().filter_map(|f| {
        let name = f.file_name().into_string().ok()?;
        let m = f.metadata().ok()?;
        (name.starts_with("ikarus-") && name.ends_with(ending) && m.is_file()).then(|| Some((m.modified().ok()?, m.len(), f.path())))?
    }).collect();
    v.sort();
    v
}
fn create(path: &Path) -> std::io::Result<fs::File> {
    let mut o = fs::OpenOptions::new();
    o.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut o, 0o600);
    o.open(path)
}

impl<G: Graph> Adapter<G> {
    /// Nach `with_rest`. Liest das Verzeichnis der Gespräche, die zu Modell und Engine passen.
    pub fn with_disk(mut self, mut opt: DiskOptions) -> Result<Self, String> {
        let Some(layout) = self.exec.graph.layout().filter(|_| self.kv.rest.enabled) else { return Err("KV auf der SSD: von diesem Modell nicht unterstützt".into()) };
        opt.tag = format!("{}\n{layout}", opt.tag);
        let mut o = fs::DirBuilder::new();
        o.recursive(true);
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut o, 0o700);
        if let Err(e) = o.create(&opt.dir) {
            eprintln!("KV disk aus, Gespräche bleiben im RAM. Ordner {}: {e}", opt.dir.display());
            return Ok(self);
        }
        // Ein zweiter Prozess würde sonst die angefangenen Dateien des ersten löschen.
        let lock = fs::File::open(&opt.dir).map_err(fs::TryLockError::Error).and_then(|d| d.try_lock().map(|_| d));
        self.kv.disk._lock = match lock {
            Ok(d) => Some(d),
            Err(e) => {
                let why = match e { fs::TryLockError::WouldBlock => "gehört gerade einem anderen Ikarus".into(), fs::TryLockError::Error(e) => format!("lässt sich nicht sperren: {e}") };
                eprintln!("KV disk aus, Gespräche bleiben im RAM. Ordner {} {why}", opt.dir.display());
                return Ok(self);
            }
        };
        for (_, _, tmp) in files(&opt.dir, ".tmp") { drop_file(&tmp); }
        self.kv.disk.opt = Some(opt);
        self.tidy(0);
        let (mut bytes, mut other) = (0, 0);
        let opt = self.kv.disk.opt.as_ref().unwrap();
        for (_, size, path) in files(&opt.dir, ".kv") {
            let head = fs::File::open(&path).map_err(Bad::from).and_then(|mut f| Head::read(&mut f));
            match head {
                Ok(mut h) if h.tag == opt.tag && h.ids.len() < self.kv.context => {
                    if !self.exec.graph.adopt_images(&h.pictures, &mut h.ids) { other += 1; continue; }
                    bytes += size;
                    self.kv.disk.entries.push(Entry { ids: h.ids, salt: h.salt.map(CacheSalt), mark: h.mark, bytes: size as usize, held: None, path: Some(path), taken: false, asked: false });
                }
                Ok(_) => other += 1,
                Err(e) => e.report(&path),
            }
        }
        eprintln!("KV disk {}: {} Gespräche, {} MB, {other} für ein anderes Modell oder einen anderen Bau", opt.dir.display(), self.kv.disk.entries.len(), bytes / 1_000_000);
        Ok(self)
    }
    /// Löscht, was zu alt ist, und danach das Älteste, bis `need` weitere Bytes in den Ordner passen.
    fn tidy(&mut self, need: u64) {
        let Some(opt) = &self.kv.disk.opt else { return };
        let list = files(&opt.dir, ".kv");
        let mut total: u64 = list.iter().map(|f| f.1).sum();
        let mut gone = vec![];
        for (time, bytes, path) in list {
            if total + need <= opt.limit && time.elapsed().is_ok_and(|a| a < opt.age) { continue; }
            // Eine Uhr, die zurückgestellt wurde, ist kein Grund zum Löschen.
            if total + need <= opt.limit && time.elapsed().is_err() { continue; }
            total -= bytes;
            drop_file(&path);
            gone.push(path);
        }
        for path in gone { self.kv.disk.forget(&path); }
    }
    /// Übernimmt ein ausgelagertes Gespräch. `Err`: Es bleibt, wo es war.
    fn keep_on_disk(&mut self, ids: Vec<u32>, salt: Option<CacheSalt>, image: I<G>, mark: Option<Mark<I<G>>>) -> Result<(), (Vec<u32>, I<G>, Option<Mark<I<G>>>)> {
        let fits = |a: &Self| {
            let opt = a.kv.disk.opt.as_ref().filter(|_| !a.kv.disk.off)?;
            a.exec.graph.pack_images(&ids)?;
            let mut bytes = a.exec.graph.export(&image)?.1.len();
            if let Some(m) = &mark { bytes += a.exec.graph.export(&m.image)?.1.len(); }
            (bytes as u64 + (64 << 10) + 4 * ids.len() as u64 <= opt.limit).then_some(bytes)
        };
        let Some(bytes) = fits(self) else { return Err((ids, image, mark)) };
        let end = mark.as_ref().map(|m| m.ids.len());
        // Seit dem Zurückholen ist nichts dazugekommen: Die Datei gilt noch.
        if let Some(e) = self.kv.disk.entries.iter_mut().find(|e| e.path.is_some() && e.salt == salt && e.mark == end && e.ids == ids) {
            e.taken = false;
            return Ok(());
        }
        // Ein kürzerer Stand desselben Gesprächs im RAM ist überholt. Dateien weichen erst, wenn die neue fertig ist.
        self.kv.disk.entries.retain(|e| {
            let old = e.path.is_none() && e.outdated(&ids, salt);
            if old && let Some(w) = e.held.as_ref().and_then(|h| h.file.as_ref()) { drop_file(&w.tmp); }
            !old
        });
        let mark = mark.map(|m| m.image);
        self.kv.disk.entries.push(Entry { ids, salt, mark: end, bytes, path: None, held: Some(Held { image, mark, bytes, file: None }), taken: false, asked: false });
        Ok(())
    }
    /// Löscht die Dateien, die Eintrag `i` ablöst.
    fn drop_outdated(&mut self, i: usize) {
        let new = &self.kv.disk.entries[i];
        let old: Vec<PathBuf> = self.kv.disk.entries.iter().enumerate().filter(|(k, e)| *k != i && e.outdated(&new.ids, new.salt)).filter_map(|(_, e)| e.path.clone()).collect();
        for path in old { drop_file(&path); self.kv.disk.forget(&path); }
    }
    /// Gibt den Slot eines Gesprächs frei, das im RAM ruht.
    fn retire(&mut self, i: usize) -> bool {
        let k = &mut self.kv;
        let Some((image, bytes, n)) = k.rest.away[i].take() else { return false };
        let s = &mut k.slots[i];
        let mark = k.marks[i].take_if(|m| m.used == s.used && s.ids.starts_with(&m.ids));
        let (ids, salt) = (std::mem::take(&mut s.ids), s.salt);
        match self.keep_on_disk(ids, salt, image, mark) {
            Ok(()) => { self.kv.slots[i].shared_head = false; true }
            Err((ids, image, mark)) => {
                self.kv.slots[i].ids = ids;
                self.kv.rest.away[i] = Some((image, bytes, n));
                if mark.is_some() { self.kv.marks[i] = mark; }
                false
            }
        }
    }
    /// Schickt weiter, was lange genug im RAM ruht. Liefert die Zeit bis zum nächsten Mal.
    pub(super) fn retire_idle(&mut self, now: Timestamp) -> Option<Timestamp> {
        let after = self.kv.disk.opt.as_ref().filter(|_| !self.kv.disk.off)?.after?.as_nanos() as Timestamp;
        let floor = self.kv.disk.floor();
        let mut next: Option<Timestamp> = None;
        for i in 0..self.kv.slots.len() {
            if self.kv.rest.away[i].is_none() || self.kv.slots[i].lease.is_some() || self.kv.slots[i].ids.len() <= floor { self.kv.disk.since[i] = None; continue; }
            let since = *self.kv.disk.since[i].get_or_insert(now);
            let mut left = after.saturating_sub(now.saturating_sub(since));
            if left == 0 {
                if self.retire(i) { self.kv.disk.since[i] = None; continue; }
                (self.kv.disk.since[i], left) = (Some(now), after.max(1));
            }
            next = Some(next.map_or(left, |n| n.min(left)));
        }
        // Verdrängte Gespräche haben keinen Slot mehr. Ihre Zeit läuft, sobald sich an ihnen nichts mehr ändert.
        let moved = (self.kv.park.saves, self.kv.park.loads);
        if !self.kv.park.has_parked() { self.kv.disk.parked = None; return next; }
        let since = match self.kv.disk.parked { Some((m, t)) if m == moved => t, _ => { self.kv.disk.parked = Some((moved, now)); now } };
        let mut left = after.saturating_sub(now.saturating_sub(since));
        if left == 0 { self.retire_parked(); (self.kv.disk.parked, left) = (Some((moved, now)), after.max(1)); }
        Some(next.map_or(left, |n| n.min(left)))
    }
    fn retire_parked(&mut self) {
        let floor = self.kv.disk.floor();
        for (ids, salt, bytes, image) in self.kv.park.take_parked() {
            if ids.len() <= FLOOR { continue; }
            if ids.len() <= floor { self.kv.park.put_parked(ids, salt, bytes, image); continue; }
            if let Err((ids, image, _)) = self.keep_on_disk(ids, salt, image, None) { self.kv.park.put_parked(ids, salt, bytes, image); }
        }
    }
    /// Es liegt noch etwas im RAM, das auf die SSD soll.
    pub fn storing(&self) -> bool { !self.kv.disk.off && self.kv.disk.entries.iter().any(|e| e.held.is_some()) }
    /// Schreibt das nächste Stück. Nur aufrufen, wenn der Server sonst nichts zu tun hat.
    pub fn store_some(&mut self) {
        let Some(i) = self.kv.disk.entries.iter().position(|e| e.held.is_some()).filter(|_| !self.kv.disk.off) else { return };
        if let Err(e) = self.store_part(i) {
            eprintln!("KV disk aus, Gespräche bleiben im RAM: {e}");
            self.kv.disk.off = true;
            for h in self.kv.disk.entries.iter_mut().filter_map(|e| e.held.as_mut()) { if let Some(w) = h.file.take() { drop_file(&w.tmp); } }
        }
    }
    fn store_part(&mut self, i: usize) -> Result<(), String> {
        let e = &self.kv.disk.entries[i];
        let h = e.held.as_ref().ok_or("nichts zu schreiben")?;
        if h.file.is_none() {
            let g = &self.exec.graph;
            let (meta, data) = g.export(&h.image).ok_or("Abbild")?;
            let (mark_meta, mark) = match &h.mark { Some(m) => { let (m, d) = g.export(m).ok_or("Marke")?; (m, d.len()) } None => (vec![], 0) };
            let opt = self.kv.disk.opt.as_ref().ok_or("aus")?;
            let head = Head { tag: opt.tag.clone(), salt: e.salt.map(|s| s.0), ids: e.ids.clone(), mark: e.mark, pictures: g.pack_images(&e.ids).ok_or("Bilder")?,
                metas: [meta, mark_meta], sizes: [data.len() as u64, mark as u64] }.pack();
            let size = 24 + head.len() + h.bytes + 8;
            let name = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |t| t.as_nanos());
            self.kv.disk.serial += 1;
            let stem = opt.dir.join(format!("ikarus-{name}-{}", self.kv.disk.serial));
            let (tmp, path) = (stem.with_extension("tmp"), stem.with_extension("kv"));
            let (before, limit) = (self.kv.disk.entries.len(), opt.limit);
            // Reicht der Platz nicht für beide Fassungen, weicht die alte vor fremden Gesprächen.
            if files(&opt.dir, ".kv").iter().map(|f| f.1).sum::<u64>() + size as u64 > limit { self.drop_outdated(i); }
            self.tidy(size as u64);
            // Beim Aufräumen sind Einträge vor diesem weggefallen: beim nächsten Aufruf neu suchen.
            if self.kv.disk.entries.len() != before { return Ok(()); }
            let mut file = create(&tmp).map_err(text)?;
            let began = Instant::now();
            let done = file.write_all(MAGIC).and_then(|_| file.write_all(&(head.len() as u64).to_le_bytes())).and_then(|_| file.write_all(&sum(&head).to_le_bytes())).and_then(|_| file.write_all(&head));
            if let Err(e) = done { drop_file(&tmp); return Err(text(e)); }
            self.kv.disk.entries[i].held.as_mut().unwrap().file = Some(Writing { file, tmp, path, at: 0, sum: Sum::new(), began });
            return Ok(());
        }
        let graph = &self.exec.graph;
        let e = &mut self.kv.disk.entries[i];
        let Held { image, mark, bytes, file } = e.held.as_mut().unwrap();
        let w = file.as_mut().unwrap();
        let data = graph.export(image).ok_or("Abbild")?.1;
        let (at, all): (usize, std::borrow::Cow<[u8]>) = if w.at < data.len() { (w.at, data) } else { (w.at - data.len(), match mark { Some(m) => graph.export(m).ok_or("Marke")?.1, None => Default::default() }) };
        let part = &all[at..all.len().min(at + SLICE)];
        w.file.write_all(part).map_err(text)?;
        w.sum.add(part);
        w.at += part.len();
        if w.at < *bytes { return w.file.sync_data().map_err(text); }
        w.file.write_all(&w.sum.end().to_le_bytes()).and_then(|_| w.file.sync_all()).map_err(text)?;
        fs::rename(&w.tmp, &w.path).map_err(text)?;
        if let Some(d) = w.path.parent() { fs::File::open(d).and_then(|d| d.sync_all()).map_err(text)?; }
        eprintln!("KV disk out pos={} bytes={bytes} us={}", e.ids.len(), w.began.elapsed().as_micros());
        e.path = Some(w.path.clone());
        e.held = None;
        self.kv.disk.out += 1;
        self.drop_outdated(i);
        Ok(())
    }
    /// Beim Beenden: legt alle Gespräche ab, das zuletzt benutzte zuerst. Was in `limit` nicht mehr fertig wird, geht verloren.
    pub fn store_all(&mut self, limit: Duration) {
        if self.kv.disk.opt.is_none() || self.kv.disk.off || self.exec.failure.is_some() { return; }
        let end = Instant::now() + limit;
        let before = self.kv.disk.out;
        let floor = self.kv.disk.floor();
        let mut slots: Vec<_> = (0..self.kv.slots.len()).filter(|&i| self.kv.slots[i].lease.is_none() && self.kv.slots[i].ids.len() > floor && !self.in_pass(i)).collect();
        slots.sort_unstable_by_key(|&i| std::cmp::Reverse(self.kv.slots[i].used));
        let flush = |a: &mut Self| { while a.storing() && Instant::now() < end { a.store_some(); } };
        flush(self);
        for i in slots {
            if Instant::now() >= end { break; }
            if self.kv.rest.away[i].is_none() {
                let n = self.kv.slots[i].ids.len();
                let budget = available_ram().unwrap_or(0).saturating_sub(capacity::margin());
                match self.exec.graph.save(i, n, budget) {
                    Ok((image, bytes)) => self.kv.rest.away[i] = Some((image, bytes, n)),
                    Err(e) => { eprintln!("KV disk skipped slot={i} pos={n}: {e}"); if self.exec.graph.intact() { continue; } break; }
                }
            }
            self.retire(i);
            flush(self);
        }
        self.retire_parked();
        flush(self);
        for w in self.kv.disk.entries.iter_mut().filter_map(|e| e.held.as_mut()?.file.take()) { drop_file(&w.tmp); }
        let lost = self.kv.disk.entries.iter().filter(|e| e.held.is_some()).count();
        eprintln!("KV disk: {} Gespräche beim Beenden abgelegt, {lost} nicht", self.kv.disk.out - before);
    }
    /// Holt das vorgemerkte Gespräch als ruhendes in einen freien Slot. Danach fragt die Zulassung noch einmal.
    pub(super) fn recall(&mut self) -> Result<(), String> {
        let Some(at) = self.kv.disk.want.take() else { return Ok(()) };
        let floor = self.kv.disk.floor();
        let free = (0..self.kv.slots.len()).filter(|&i| self.kv.slots[i].lease.is_none() && !self.in_pass(i))
            .min_by_key(|&i| (self.kv.slots[i].ids.len() > floor, self.kv.slots[i].used));
        let budget = available_ram().unwrap_or(0).saturating_sub(capacity::margin());
        let (Some(slot), true) = (free, self.kv.disk.entries[at].held.is_some() || self.kv.disk.entries[at].bytes <= budget) else {
            self.kv.disk.paused = true;
            return Ok(());
        };
        let e = match &mut self.kv.disk.entries[at] {
            e if e.held.is_none() => {
                (e.taken, e.asked) = (true, true);
                Entry { ids: e.ids.clone(), salt: e.salt, mark: e.mark, bytes: e.bytes, held: None, path: e.path.clone(), taken: true, asked: true }
            }
            _ => self.kv.disk.entries.remove(at),
        };
        let t = Instant::now();
        let from = if e.path.is_some() { "ssd" } else { "ram" };
        let (image, mark) = match (e.held, &e.path) {
            (Some(h), _) => {
                if let Some(w) = h.file { drop_file(&w.tmp); }
                (h.image, h.mark)
            }
            (None, Some(path)) => {
                match self.read_images(path, &e.ids) {
                    Ok(v) => v,
                    Err(err) => { err.report(path); self.kv.disk.forget(path); return Ok(()); }
                }
            }
            _ => return Ok(()),
        };
        // Der Eintrag zählt Marke und Kopf mit, der Slot nur den Zustand.
        let bytes = self.exec.graph.park_bytes(e.ids.len()).ok_or("Größe des Abbilds")?;
        let k = &mut self.kv;
        if !k.slots[slot].ids.is_empty() && k.park.enabled() {
            k.park.replace(slot, &mut k.slots[slot], None, k.rest.away[slot].take());
            k.park.flush(&mut self.exec.graph)?;
        }
        self.exec.graph.trim_idle(slot)?;
        let k = &mut self.kv;
        let (n, used) = (e.ids.len(), k.next().map_err(|_| "Zähler")?);
        k.marks[slot] = mark.zip(e.mark).map(|(image, m)| Mark { ids: e.ids[..m].to_vec(), used, image });
        k.want[slot] = None;
        k.rest.away[slot] = Some((image, bytes, n));
        k.slots[slot] = Slot { ids: e.ids, salt: e.salt, used, ..Default::default() };
        k.disk.back += 1;
        eprintln!("KV disk in slot={slot} pos={n} bytes={bytes} from={from} us={}", t.elapsed().as_micros());
        Ok(())
    }
    fn read_images(&mut self, path: &Path, ids: &[u32]) -> Result<(I<G>, Option<I<G>>), Bad> {
        let mut file = fs::File::open(path)?;
        let h = Head::read(&mut file)?;
        if h.ids.len() != ids.len() { return Err(Bad::damaged("Datei gehört zu einem anderen Gespräch")); }
        let mut check = Sum::new();
        let mut fill = |to: &mut [u8]| to.chunks_mut(SLICE).try_for_each(|c| { file.read_exact(c).map_err(text)?; check.add(c); Ok(()) });
        let image = self.exec.graph.import(ids, true, &h.metas[0], h.sizes[0] as usize, &mut fill)?;
        let mark = h.mark.map(|m| self.exec.graph.import(&ids[..m], false, &h.metas[1], h.sizes[1] as usize, &mut fill)).transpose()?;
        let mut end = [0; 8];
        file.read_exact(&mut end)?;
        if u64::from_le_bytes(end) != check.end() { return Err(Bad::damaged("Prüfsumme")); }
        Ok((image, mark))
    }
}
type I<G> = <G as Graph>::Snapshot;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn head_survives_and_damage_is_found() {
        let h = Head { tag: "m\nl".into(), salt: Some(3), ids: vec![5, 6, 7], mark: Some(2), pictures: vec![1; 44], metas: [vec![9; 13], vec![]], sizes: [100, 7] };
        let b = h.pack();
        assert_eq!(Head::parse(&b), Some(h.clone()));
        assert_eq!(Head::parse(&Head { salt: None, mark: None, sizes: [1, 0], ..h.clone() }.pack()).unwrap().mark, None);
        assert!((0..b.len()).all(|n| Head::parse(&b[..n]).is_none()));
        assert!(Head::parse(&Head { mark: Some(4), ..h }.pack()).is_none());
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
        for i in 0..1000 {
            let mut d = data.clone();
            d[i] ^= 1;
            assert_ne!(sum(&d), sum(&data));
        }
        assert_ne!(sum(&[0; 5]), sum(&[0; 6]));
    }
}

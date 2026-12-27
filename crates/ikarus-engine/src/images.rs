//! Bilder in der Tokenfolge. Jede Bildzeile hat eine eigene Kennung: Bild und Platz im Bild. Damit unterscheiden
//! Präfix-Cache, geparkte Gespräche und Marken Bilder ohne eigene Regeln, und die Engine liest Einbettung und Position
//! (M-RoPE) aus der Kennung ab. Gleicher Inhalt behält für die Laufzeit des Prozesses dieselbe Kennung.
//! Vorlage für Positionen und das Einspeisen über den normalen Prompt-Weg: Basalt `qwen4exp/serve/vision.cpp`.
use ikarus_prefill::vit::Patches;
use std::{collections::HashMap, sync::{Arc, Mutex, Weak}};

const FLAG: u32 = 1 << 31;
const BITS: u32 = 14;
/// So viele Zeilen hat ein Bild höchstens, wie im Original (`longest_edge`: 16 777 216 Pixel).
pub const MAX_ROWS: usize = 1 << BITS;
/// Meldung, wenn der Kodierer für ein Bild ungültige Werte liefert.
pub const BAD_IMAGE: &str = "Bild: Kodierer liefert ungültige Werte";
/// Fertige Bildzeilen, die der Host aufhebt.
const KEEP_BYTES: usize = 512 << 20;
/// Was so viele Aufrufe von `missing` zurückliegt, darf weichen. Alles Neuere kann der offene Durchgang noch brauchen: bis zu acht
/// Prompts, je bis zu zwei Aufrufe. Dafür darf der Vorrat größer werden, bis das nächste neue Bild fertig ist.
const RECENT: u64 = 16;
/// Nummer, Prüfsumme, Zeilen, Spalten.
const PACKED: usize = 4 + 32 + 4 + 4;

pub fn is_image(id: u32) -> bool { id & FLAG != 0 }
fn split(id: u32) -> (usize, u32) { (((id & !FLAG) >> BITS) as usize, id & (MAX_ROWS as u32 - 1)) }

pub(crate) type Rows = Arc<Vec<f32>>;
struct Entry { rows: u32, cols: u32, source: Weak<Patches>, done: Option<Rows>, used: u64, call: u64 }
#[derive(Default)]
struct Inner { by_key: HashMap<[u8; 32], u32>, list: Vec<Entry>, clock: u64, calls: u64 }

#[derive(Default)]
pub struct Images(Mutex<Inner>);

/// Hält die Bilddaten, solange die Anfrage läuft.
#[derive(Clone)]
pub struct Image { number: u32, source: Arc<Patches> }
impl std::fmt::Debug for Image { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "Image({}, {} Zeilen)", self.number, self.len()) } }
impl Image {
    pub fn len(&self) -> usize { self.source.tokens() }
    pub fn is_empty(&self) -> bool { self.len() == 0 }
    /// Bildzeilen nebeneinander.
    pub fn cols(&self) -> usize { self.source.cols / 2 }
    /// Aufbereitete Pixel im RAM.
    pub fn bytes(&self) -> usize { self.source.px.len() }
    pub fn ids(&self) -> impl Iterator<Item = u32> + use<> { let base = FLAG | self.number << BITS; (0..self.len() as u32).map(move |i| base | i) }
}

/// Zeile, Spalte, Tag: t, h, w.
pub type Position = [u32; 3];

/// `Images::pack` und `Images::adopt`, wenn es vielleicht kein Verzeichnis gibt. Dann gehen nur Texte.
pub fn pack(images: Option<&Images>, ids: &[u32]) -> Option<Vec<u8>> {
    if !ids.iter().any(|&id| is_image(id)) { return Some(Vec::new()); }
    images?.pack(ids)
}
pub fn adopt(images: Option<&Images>, packed: &[u8], ids: &mut [u32]) -> bool {
    if packed.is_empty() { return !ids.iter().any(|&id| is_image(id)); }
    images.is_some_and(|i| i.adopt(packed, ids))
}

impl Images {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> { self.0.lock().unwrap_or_else(|e| e.into_inner()) }

    /// `key`: Prüfsumme über alles, was die Bildzeilen bestimmt (Pixel und Maße).
    pub fn add(&self, key: [u8; 32], source: Patches) -> Result<Image, String> {
        let n = source.tokens();
        if n == 0 || n > MAX_ROWS || source.rows % 2 != 0 || source.cols % 2 != 0 { return Err(format!("Bild: {} x {} Patches", source.rows, source.cols)); }
        let source = Arc::new(source);
        let mut s = self.lock();
        // Ein übernommenes Bild mit anderen Maßen stammt aus einer anderen Aufbereitung und zählt als anderes Bild.
        let known = s.by_key.get(&key).copied().filter(|&n| { let e = &s.list[n as usize]; (e.rows as usize, e.cols as usize) == (source.rows as usize / 2, source.cols as usize / 2) });
        if let Some(number) = known {
            let e = &mut s.list[number as usize];
            // Läuft schon eine Anfrage mit diesem Bild, teilen sich beide die Daten.
            let source = e.source.upgrade().unwrap_or(source);
            e.source = Arc::downgrade(&source);
            return Ok(Image { number, source });
        }
        let number = s.list.len() as u32;
        // Die letzte Nummer bleibt frei, u32::MAX ist anderswo „keins“.
        if number >= (FLAG >> BITS) - 1 { return Err("zu viele verschiedene Bilder seit dem Start".into()); }
        s.by_key.insert(key, number);
        s.list.push(Entry { rows: source.rows as u32 / 2, cols: source.cols as u32 / 2, source: Arc::downgrade(&source), done: None, used: 0, call: 0 });
        Ok(Image { number, source })
    }

    /// Die Bilder aus `ids` zum Ablegen auf der SSD: je Bild Nummer, Prüfsumme und Maße. `None`: ein Bild ist unbekannt.
    pub fn pack(&self, ids: &[u32]) -> Option<Vec<u8>> {
        let mut numbers: Vec<u32> = ids.iter().filter(|&&id| is_image(id)).map(|&id| split(id).0 as u32).collect();
        numbers.sort_unstable();
        numbers.dedup();
        let s = self.lock();
        let mut out = Vec::new();
        for n in numbers {
            let (key, e) = (s.by_key.iter().find(|e| *e.1 == n)?.0, s.list.get(n as usize)?);
            out.extend(n.to_le_bytes());
            out.extend(key);
            out.extend(e.rows.to_le_bytes());
            out.extend(e.cols.to_le_bytes());
        }
        Some(out)
    }
    /// Gegenstück nach einem Neustart: meldet die Bilder an und setzt in `ids` ihre neuen Nummern ein.
    /// Schickt der Client ein Bild wieder mit, bekommt es über die Prüfsumme dieselbe Nummer. `false`: passt nicht zusammen.
    pub fn adopt(&self, packed: &[u8], ids: &mut [u32]) -> bool {
        if !packed.len().is_multiple_of(PACKED) { return false; }
        let mut new = HashMap::new();
        let mut s = self.lock();
        for p in packed.chunks_exact(PACKED) {
            let word = |at: usize| u32::from_le_bytes(p[at..at + 4].try_into().unwrap());
            let (old, key, rows, cols) = (word(0), <[u8; 32]>::try_from(&p[4..36]).unwrap(), word(36), word(40));
            if rows == 0 || cols == 0 || rows as usize > MAX_ROWS || cols as usize > MAX_ROWS || rows as usize * cols as usize > MAX_ROWS { return false; }
            let number = match s.by_key.get(&key) {
                Some(&n) if (s.list[n as usize].rows, s.list[n as usize].cols) == (rows, cols) => n,
                Some(_) => return false,
                None => {
                    let n = s.list.len() as u32;
                    if n >= (FLAG >> BITS) - 1 { return false; }
                    s.by_key.insert(key, n);
                    s.list.push(Entry { rows, cols, source: Weak::new(), done: None, used: 0, call: 0 });
                    n
                }
            };
            new.insert(old, (number, rows * cols));
        }
        for id in ids.iter_mut().filter(|id| is_image(**id)) {
            let (n, i) = split(*id);
            let Some(&(number, rows)) = new.get(&(n as u32)) else { return false };
            if i >= rows { return false; }
            *id = FLAG | number << BITS | i;
        }
        true
    }

    /// Ob die Engine diese Zeile kennt.
    pub fn known(&self, id: u32) -> bool {
        let (n, i) = split(id);
        is_image(id) && self.lock().list.get(n).is_some_and(|e| i < e.rows * e.cols)
    }

    /// Nummern der Bilder in `ids`, zu denen noch keine fertigen Zeilen vorliegen, mit ihren Daten.
    /// `None`: Die Daten eines Bildes sind weg, weil seine Anfrage schon abgebrochen ist. Das trifft nur diese Anfrage.
    pub(crate) fn missing(&self, ids: &[u32]) -> Result<Option<Vec<(u32, Arc<Patches>)>>, String> {
        let mut s = self.lock();
        s.calls += 1;
        let call = s.calls;
        let mut out: Vec<(u32, Arc<Patches>)> = Vec::new();
        for &id in ids.iter().filter(|&&id| is_image(id)) {
            let n = split(id).0;
            if out.iter().any(|o| o.0 as usize == n) { continue; }
            let e = s.list.get_mut(n).ok_or("unbekanntes Bild")?;
            // Auch fertige Bilder merken, sonst verdrängt ein neues sie, bevor `runs` sie liest.
            e.call = call;
            if e.done.is_none() {
                let Some(source) = e.source.upgrade() else { return Ok(None) };
                out.push((n as u32, source));
            }
        }
        Ok(Some(out))
    }

    pub(crate) fn finish(&self, number: u32, rows: Vec<f32>) {
        let mut s = self.lock();
        s.clock += 1;
        let (now, calls) = (s.clock, s.calls);
        let e = &mut s.list[number as usize];
        (e.done, e.used) = (Some(Arc::new(rows)), now);
        let size = |e: &Entry| e.done.as_ref().map_or(0, |d| d.len() * 4);
        while s.list.iter().map(size).sum::<usize>() > KEEP_BYTES {
            let Some(old) = s.list.iter_mut().filter(|e| e.done.is_some() && e.used != now && e.call + RECENT <= calls).min_by_key(|e| e.used) else { break };
            old.done = None;
        }
    }

    /// Zusammenhängende Bildstücke in `ids`: (Versatz in `ids`, Zahl, fertige Zeilen des Bildes, erste Zeile daraus).
    pub(crate) fn runs(&self, ids: &[u32]) -> Result<Vec<(usize, usize, Rows, usize)>, String> {
        let mut s = self.lock();
        s.clock += 1;
        let now = s.clock;
        let (mut out, mut at) = (Vec::new(), 0);
        while at < ids.len() {
            if !is_image(ids[at]) { at += 1; continue; }
            let (n, i) = split(ids[at]);
            let len = ids[at..].iter().enumerate().take_while(|&(j, &id)| is_image(id) && split(id) == (n, i + j as u32)).count();
            let e = s.list.get_mut(n).ok_or("unbekanntes Bild")?;
            e.used = now;
            out.push((at, len, e.done.clone().ok_or("Bild nicht kodiert")?, i as usize));
            at += len;
        }
        Ok(out)
    }

    /// Trägt die Bildzeilen aus `ids` in die Einbettungen `out` [ids][dim] ein.
    pub(crate) fn embed(&self, ids: &[u32], dim: usize, out: &mut [f32]) -> Result<(), String> {
        for (at, n, rows, first) in self.runs(ids)? { out[at * dim..][..n * dim].copy_from_slice(&rows[first * dim..][..n * dim]); }
        Ok(())
    }

    /// Positionen der letzten bis zu drei Zellen vor `first` und der Zellen `first..first + ids.len()`, dazu die Verschiebung danach.
    /// `shift`: Text an Zelle c steht auf Position c + shift. Ohne Bild in Reichweite gibt es keine Tabelle.
    /// Die Tabelle beginnt bei Zelle `first - 3`; Plätze vor dem Anfang der Folge sind null.
    pub(crate) fn positions(&self, tail: &[u32], first: usize, ids: &[u32], shift: i32) -> Result<(Option<Vec<Position>>, i32), String> {
        let tail = &tail[tail.len().saturating_sub(3)..];
        if !tail.iter().chain(ids).any(|&id| is_image(id)) { return Ok((None, shift)); }
        let s = self.lock();
        // (Position, Verschiebung vor und nach der Zelle): Ein Bild rückt mit seiner letzten Zeile vor.
        let cell = |c: usize, id: u32, shift: i32, back: bool| -> Result<(Position, i32), String> {
            if !is_image(id) { let p = (c as i32 + shift) as u32; return Ok(([p; 3], shift)); }
            let (n, i) = split(id);
            let e = s.list.get(n).ok_or("unbekanntes Bild")?;
            if i >= e.rows * e.cols { return Err("Bildzeile".into()); }
            let step = if i + 1 == e.rows * e.cols { e.rows.max(e.cols) as i32 - (e.rows * e.cols) as i32 } else { 0 };
            let (before, after) = if back { (shift - step, shift - step) } else { (shift, shift + step) };
            let p = (c as i32 - i as i32 + before) as u32;
            Ok(([p, p + i / e.cols, p + i % e.cols], after))
        };
        let mut out = vec![[0; 3]; 3 + ids.len()];
        let mut sh = shift;
        for (j, &id) in tail.iter().rev().enumerate() { (out[2 - j], sh) = cell(first - 1 - j, id, sh, true)?; }
        sh = shift;
        for (j, &id) in ids.iter().enumerate() { (out[3 + j], sh) = cell(first + j, id, sh, false)?; }
        Ok((Some(out), sh))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn image(s: &Images, key: u8, h: usize, w: usize) -> Image { s.add([key; 32], Patches { rows: h * 2, cols: w * 2, px: vec![] }).unwrap() }

    /// Wie `get_rope_index` im Original: Text zählt weiter, ein Bild belegt max(h, w) Positionen.
    fn reference(parts: &[Result<usize, (usize, usize)>]) -> (Vec<Position>, i32) {
        let (mut out, mut next) = (Vec::new(), 0u32);
        for p in parts {
            match *p {
                Ok(n) => { out.extend((0..n as u32).map(|i| [next + i; 3])); next += n as u32; }
                Err((h, w)) => { for y in 0..h as u32 { for x in 0..w as u32 { out.push([next, next + y, next + x]); } } next += h.max(w) as u32; }
            }
        }
        let n = out.len() as i32;
        (out, next as i32 - n)
    }

    #[test]
    fn positions_match_the_original_for_every_split() {
        let s = Images::default();
        let (a, b, c) = (image(&s, 1, 3, 5), image(&s, 2, 4, 2), image(&s, 3, 1, 1));
        let mut ids: Vec<u32> = (0..6).collect();
        for (i, gap) in [(&a, 1), (&b, 0), (&c, 2), (&a, 9)] { ids.extend(i.ids()); ids.extend(0..gap); }
        let (want, end) = reference(&[Ok(6), Err((3, 5)), Ok(1), Err((4, 2)), Ok(0), Err((1, 1)), Ok(2), Err((3, 5)), Ok(9)]);
        assert_eq!(want.len(), ids.len());
        for step in 1..ids.len() {
            let (mut shift, mut at) = (0, 0);
            while at < ids.len() {
                let part = &ids[at..(at + step).min(ids.len())];
                let (table, next) = s.positions(&ids[..at], at, part, shift).unwrap();
                match table {
                    Some(t) => {
                        assert_eq!(&t[3..], &want[at..at + part.len()]);
                        for j in 1..=3.min(at) { assert_eq!(t[3 - j], want[at - j], "Zelle {} vor {at}", at - j); }
                    }
                    None => for j in 0..part.len() { assert_eq!([((at + j) as u32).wrapping_add(shift as u32); 3], want[at + j]); }
                }
                (shift, at) = (next, at + part.len());
            }
            assert_eq!(shift, end);
        }
    }

    #[test]
    fn same_content_same_ids_and_data_live_with_the_request() {
        let s = Images::default();
        let a = image(&s, 1, 2, 2);
        let ids: Vec<u32> = a.ids().collect();
        assert_eq!(ids, image(&s, 1, 2, 2).ids().collect::<Vec<_>>());
        assert_ne!(ids[0], image(&s, 2, 2, 2).ids().next().unwrap());
        assert!(ids.iter().all(|&i| is_image(i) && s.known(i)) && !s.known(ids[3] + 1) && !s.known(7));
        assert_eq!(s.missing(&ids).unwrap().unwrap().len(), 1);
        s.finish(0, vec![1.0; 8]);
        assert!(s.missing(&ids).unwrap().unwrap().is_empty());
        let r = s.runs(&[5, ids[2], ids[3], ids[0], 6]).unwrap();
        assert_eq!(r.iter().map(|r| (r.0, r.1, r.3)).collect::<Vec<_>>(), [(1, 2, 2), (3, 1, 0)]);
        let mut e = vec![0.0; 10];
        s.embed(&[5, ids[2], ids[3], ids[0], 6], 2, &mut e).unwrap();
        assert_eq!(e, [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]);
        let b = image(&s, 3, 1, 1);
        let id = b.ids().next().unwrap();
        drop(b);
        // The request is gone, and its data with it: not an engine error.
        assert!(s.missing(&[id]).unwrap().is_none());
        assert!(s.missing(&[FLAG | 99 << BITS]).is_err());
    }

    /// A full store must not drop a picture that the open pass still reads.
    #[test]
    fn a_full_store_keeps_what_the_pass_needs() {
        const DIM: usize = 3072;
        let s = Images::default();
        let mut n = 0u32;
        let mut new = || { n += 1; let mut key = [0; 32]; key[..4].copy_from_slice(&n.to_le_bytes()); s.add(key, Patches { rows: 40, cols: 92, px: vec![] }).unwrap() };
        let first = |i: &Image| i.ids().next().unwrap();
        let encode = |ids: &[u32]| for (k, p) in s.missing(ids).unwrap().unwrap() { s.finish(k, vec![0.0; p.tokens() * DIM]); };
        let kept = || s.lock().list.iter().filter_map(|e| e.done.as_ref()).map(|d| d.len() * 4).sum::<usize>();
        for between in 30..60 {
            let old: Vec<Image> = (0..3).map(|_| new()).collect();
            encode(&old.iter().map(first).collect::<Vec<_>>());
            for _ in 0..between { let i = new(); encode(&[first(&i)]); s.runs(&[first(&i)]).unwrap(); }
            assert!(kept() <= KEEP_BYTES);
            // Eight prompts in one pass: old pictures and a new one each. Then the pass reads them all.
            let more: Vec<Image> = (0..8).map(|_| new()).collect();
            let prompts: Vec<Vec<u32>> = more.iter().map(|m| old.iter().chain([m]).map(first).collect()).collect();
            for p in &prompts { encode(p); }
            for p in &prompts { s.runs(p).unwrap(); }
        }
    }

    #[test]
    fn pictures_keep_their_place_after_a_restart() {
        let patches = |rows, cols| Patches { rows, cols, px: vec![0; 4] };
        let (a, b) = (Images::default(), Images::default());
        a.add([1; 32], patches(4, 6)).unwrap();
        let old = a.add([2; 32], patches(4, 8)).unwrap();
        let mut ids: Vec<u32> = [5, 6].into_iter().chain(old.ids()).chain([7]).collect();
        let packed = pack(Some(&a), &ids).unwrap();
        assert!(!adopt(None, &packed, &mut ids.clone()) && !b.adopt(&packed[1..], &mut ids.clone()));
        assert!(adopt(Some(&b), &packed, &mut ids));
        let new = b.add([2; 32], patches(4, 8)).unwrap();
        assert_eq!(ids, [5, 6].into_iter().chain(new.ids()).chain([7]).collect::<Vec<_>>());
        assert_ne!(old.ids().next(), new.ids().next());
        // Same picture, prepared to another size.
        assert_ne!(b.add([2; 32], patches(2, 8)).unwrap().ids().next(), new.ids().next());
        assert_eq!((pack(None, &[1, 2]), pack(None, &ids)), (Some(vec![]), None));
    }
}

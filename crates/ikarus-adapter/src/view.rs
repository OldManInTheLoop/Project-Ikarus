//! Wo die Gespräche gerade liegen, für den Monitor. Nur Zahlen, keine Texte.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place { Vram, Ram, Ssd }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Talk {
    pub place: Place,
    /// `None`: hat gerade keinen Slot.
    pub slot: Option<usize>,
    /// Eine Anfrage rechnet daran.
    pub active: bool,
    pub tokens: usize,
    pub bytes: usize,
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KvView {
    /// Bytes, die der KV aller Slots im VRAM belegt, auch vorgehaltener Platz.
    pub vram: usize,
    /// Gespräche, gemeinsame Anfänge und Marken im RAM.
    pub ram: usize,
    pub ssd: usize,
    /// Gemeinsame Anfänge im RAM.
    pub heads: usize,
    pub talks: Vec<Talk>,
}
impl<G: Graph> Adapter<G> {
    pub fn kv_view(&self) -> KvView {
        let (k, g) = (&self.kv, &self.exec.graph);
        let mut v = KvView { vram: g.kv_vram(), ..Default::default() };
        for (i, s) in k.slots.iter().enumerate().filter(|(_, s)| !s.ids.is_empty()) {
            let paused = k.pressure.queue.iter().find(|p| Some(p.lease) == s.lease).and_then(|p| p.image.as_ref()).map(|p| p.1);
            let away = k.rest.away[i].as_ref().map(|a| a.1).or(paused);
            let bytes = away.or_else(|| g.park_bytes(s.ids.len())).unwrap_or(0);
            v.talks.push(Talk { place: if away.is_some() { Place::Ram } else { Place::Vram }, slot: Some(i), active: s.lease.is_some(), tokens: s.ids.len(), bytes });
        }
        let [parked, heads] = k.park.sizes();
        v.talks.extend(parked.into_iter().map(|(tokens, bytes)| Talk { place: Place::Ram, slot: None, active: false, tokens, bytes }));
        let mut copies = 0;
        for (tokens, bytes, held, copy) in k.disk.list(&k.slots) {
            if copy { copies += bytes; continue; }
            v.talks.push(Talk { place: if held { Place::Ram } else { Place::Ssd }, slot: None, active: false, tokens, bytes });
        }
        let sum = |p| v.talks.iter().filter(|t| t.place == p).map(|t| t.bytes).sum::<usize>();
        let marks: usize = k.marks.iter().flatten().filter_map(|m| g.export(&m.image)).map(|e| e.1.len()).sum();
        (v.ram, v.ssd) = (sum(Place::Ram) + heads.iter().map(|h| h.1).sum::<usize>() + marks, sum(Place::Ssd) + copies);
        v.heads = heads.len();
        v
    }
}

//! CPU oracle for selecting complete QSA groups. Input scores come from the indexer.
use crate::{Error, MAX_TOKENS};
use std::cmp::Ordering;

pub const GROUP: usize = 4;
pub const TOP: usize = 512;

#[derive(Clone, Copy, Default)]
struct Entry {
    id: u32,
    score: f32,
}

fn best_first(a: &Entry, b: &Entry) -> Ordering {
    // Both signs of zero tie. NaNs and infinities are rejected before ranking.
    b.score.partial_cmp(&a.score).unwrap().then(a.id.cmp(&b.id))
}

/// One reusable buffer per worker. No matrix of prompt-length squared scores.
pub struct Selector {
    work: [Entry; TOP * 2],
    ids: [u32; TOP],
}

impl Default for Selector {
    fn default() -> Self {
        Self {
            work: [Entry::default(); TOP * 2],
            ids: [0; TOP],
        }
    }
}

impl Selector {
    /// Position is inclusive. A future group cannot reach the scoring callback.
    /// The KV reader appends the incomplete group, so it is absent from this slice.
    pub fn select(
        &mut self,
        position: usize,
        mut score: impl FnMut(u32) -> f32,
    ) -> Result<&[u32], Error> {
        if position >= MAX_TOKENS {
            return Err(Error::BadPosition);
        }
        let count = (position + 1) / GROUP;
        if count <= TOP {
            // All groups participate, including the one just completed.
            for (i, id) in self.ids[..count].iter_mut().enumerate() {
                *id = i as u32;
            }
            return Ok(&self.ids[..count]);
        }
        let mut used = 0;
        for id in 0..count as u32 {
            let value = score(id);
            if !value.is_finite() {
                return Err(Error::NonFinite);
            }
            self.work[used] = Entry { id, score: value };
            used += 1;
            if used == self.work.len() {
                self.work.select_nth_unstable_by(TOP, best_first);
                used = TOP;
            }
        }
        if used > TOP {
            self.work[..used].select_nth_unstable_by(TOP, best_first);
        }
        for (out, entry) in self.ids.iter_mut().zip(&self.work[..TOP]) {
            *out = entry.id;
        }
        // Deterministic chronological consumption independent of tile boundaries.
        self.ids.sort_unstable();
        Ok(&self.ids)
    }

    /// Neon-3 (R6): Slice-Variante mit identischem Längen- und Endlichkeitsvertrag wie `ikarus_decode::select_causal_groups`.
    /// Lehnt `position >= MAX_TOKENS` (`BadPosition`), zu kurze Scores bei `count > TOP` (`Shape`) und
    /// nicht-endliche Scores (`NonFinite`) ab.
    pub fn select_slice(&mut self, position: usize, group_scores: &[f32]) -> Result<&[u32], Error> {
        if position >= MAX_TOKENS {
            return Err(Error::BadPosition);
        }
        let count = (position + 1) / GROUP;
        if count > TOP && group_scores.len() < count {
            return Err(Error::Shape);
        }
        self.select(position, |id| group_scores[id as usize])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Neon-3 (R6): Prüft select_slice & select auf fehlende Scores, NaN/±Inf, 512/513-Grenze,
    // Grenzpositionen MAX_TOKENS und Gleichstände (-0.0 vs +0.0) über B1/B8-Zeilen.
    #[test]
    fn r6_selector_length_finiteness_boundaries_and_ties() {
        let mut sel = Selector::default();
        // Fehlende Scores bei 513 Gruppen (pos=2051) -> Error::Shape (kein Panic, kein Kürzen).
        assert_eq!(sel.select_slice(2051, &[1.0]), Err(Error::Shape));
        assert_eq!(sel.select_slice(2051, &vec![1.0; 512]), Err(Error::Shape));
        // 512 Gruppen (pos <= 2050) brauchen keine Scores.
        for pos in [0usize, 2, 3, 2047, 2048, 2050] {
            let expected = (pos + 1) / GROUP;
            let ids = sel.select_slice(pos, &[]).unwrap();
            assert_eq!(ids.len(), expected);
            assert!(ids.iter().copied().eq(0..expected as u32));
        }
        // NaN, +Inf, -Inf bei 513 Gruppen -> Error::NonFinite.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut sc = vec![1.0_f32; 513];
            sc[0] = bad;
            assert_eq!(sel.select_slice(2051, &sc), Err(Error::NonFinite));
            let mut sc_last = vec![1.0_f32; 513];
            sc_last[512] = bad;
            assert_eq!(sel.select_slice(2051, &sc_last), Err(Error::NonFinite));
        }
        // Grenzposition MAX_TOKENS -> BadPosition; MAX_TOKENS - 1 gültig.
        assert_eq!(sel.select_slice(MAX_TOKENS, &[]), Err(Error::BadPosition));
        let max_sc = vec![0.0_f32; MAX_TOKENS / GROUP];
        let ids_max = sel.select_slice(MAX_TOKENS - 1, &max_sc).unwrap();
        assert_eq!(ids_max.len(), TOP);
        assert!(ids_max.iter().copied().eq(0..TOP as u32));
        // -0.0 vs +0.0 Gleichstand -> kleinere ID gewinnt.
        let mut ties = vec![-0.0_f32; 513];
        ties[512] = 0.0;
        let ids_tie = sel.select_slice(2052, &ties).unwrap();
        assert!(ids_tie.iter().copied().eq(0..TOP as u32));
    }
}

//! Mistral 5 Nano am Adapter. Bis zu acht Folgen rechnen gemeinsam.
use super::*;
use verify::Costs;
use ikarus_engine::engine::nano::{Nano, Snapshot, WINDOW};

fn text(e: Box<dyn std::error::Error>) -> String { e.to_string() }
fn ids(v: Vec<(u32, f32)>) -> Vec<u32> { v.into_iter().map(|r| r.0).collect() }

/// Eine Zeile je Folge, bestes Folgetoken. Danach `accept_group`.
fn together(n: &mut Nano, jobs: &[(usize, usize, u32)]) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let ids: Vec<[u32; 1]> = jobs.iter().map(|j| [j.2]).collect();
    let view: Vec<_> = jobs.iter().zip(&ids).map(|(j, id)| (j.0, j.1, &id[..])).collect();
    Ok(n.verify_group(&view)?.into_iter().map(|w| w[0].0).collect())
}

impl<'m> Graph for Nano<'m> {
    type Snapshot = Snapshot<'m>;
    fn shape(&self) -> (usize, usize, usize) { Nano::shape(self) }
    /// Liefert Live-Zahlen zu Experten im VRAM und CPU-Workern für den Monitor.
    fn stats(&self) -> GraphStats {
        let (experts_in_vram, experts_total, expert_layers, expert_pool_bytes, experts_offloaded) =
            self.expert_vram_info();
        let ps = self.pool_stats();
        let (experts_loaded, experts_all) = self.experts_overall();
        GraphStats {
            experts_in_vram,
            experts_total,
            expert_layers,
            expert_pool_bytes,
            experts_offloaded,
            pool_used: ps.used,
            pool_missed: ps.missed,
            pool_copied_bytes: ps.bytes,
            pool_cpu: ps.cpu,
            cpu_workers: self.cpu_workers(),
            experts_loaded,
            experts_all,
            ple: None,
        }
    }
    fn step(&mut self, slot: usize, start: usize, ids: &[u32], last: bool) -> Result<Option<Row>, String> {
        Nano::step(self, slot, start, ids, last).map(|r| r.map(|logits| Row { logits, hidden: Vec::new() })).map_err(text)
    }
    fn alignment(&self) -> usize { 64 }
    fn short_rows(&self) -> usize { ikarus_engine::engine::nano::SHORT }
    fn prefill(&mut self, lane: Lane, jobs: &[Job], until: Instant) -> Result<Option<Vec<Option<Row>>>, String> {
        let jobs: Vec<_> = jobs.iter().map(|j| (j.slot, j.start, j.ids, j.last)).collect();
        let row = |logits| Row { logits, hidden: Vec::new() };
        Nano::prefill(self, lane == Lane::Long, &jobs, Some(until)).map(|done| done.map(|v| v.into_iter().map(|r| r.map(row)).collect())).map_err(text)
    }
    fn greedy_decode(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Option<Vec<u32>>, String> {
        let top = together(self, jobs).map_err(text)?;
        self.accept_group(&vec![1; jobs.len()]).map_err(text)?;
        Ok(Some(top))
    }
    fn decode(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Vec<Row>, String> {
        together(self, jobs).map_err(text)?;
        let all = self.verify_rows(jobs.len()).map_err(text)?;
        let rows = all.chunks(all.len() / jobs.len()).map(|r| Row { logits: r.to_vec(), hidden: Vec::new() }).collect();
        self.accept_group(&vec![1; jobs.len()]).map_err(text)?;
        Ok(rows)
    }
    fn decode_near(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Option<Vec<Near>>, String> {
        together(self, jobs).map_err(text)?;
        let rows = match self.verify_best(jobs.len()) {
            Some(b) => b.iter().cloned().map(Near::Best).collect(),
            None => {
                let all = self.verify_rows(jobs.len()).map_err(text)?;
                all.chunks(all.len() / jobs.len()).map(|r| Near::Full(Row { logits: r.to_vec(), hidden: Vec::new() })).collect()
            }
        };
        self.accept_group(&vec![1; jobs.len()]).map_err(text)?;
        Ok(Some(rows))
    }
    fn verifier(&mut self) -> Option<&mut dyn VerifyGraph> { Some(self) }
    fn ensure_room(&mut self, slot: usize, end: usize) -> Result<bool, String> { self.ensure(slot, end).map_err(text) }
    fn needs_experts_room(&mut self, slot: usize, end: usize) -> Result<bool, String> { self.lacks(slot, end).map(|v| v > 0).map_err(text) }
    fn trim_idle(&mut self, slot: usize) -> Result<bool, String> { Nano::trim_idle(self, slot).map_err(text) }
    fn park_bytes(&self, pos: usize) -> Option<usize> { Some(self.snapshot_bytes(pos)) }
    fn encode_images(&mut self, ids: &[u32]) -> Result<bool, String> { Nano::encode_images(self, ids).map_err(|e| e.to_string()) }
    fn intact(&self) -> bool { self.healthy() }
    fn kv_vram(&self) -> usize { Nano::kv_vram(self) }
    fn layout(&self) -> Option<String> { Some(self.snapshot_layout()) }
    fn export<'a>(&self, image: &'a Self::Snapshot) -> Option<(Vec<u8>, std::borrow::Cow<'a, [u8]>)> { Some((vec![], image.data().into())) }
    fn import(&mut self, ids: &[u32], full: bool, _: &[u8], bytes: usize, fill: &mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Result<Self::Snapshot, String> {
        self.snapshot_from(ids.len(), full, bytes, fill).map_err(text)
    }
    fn pack_images(&self, ids: &[u32]) -> Option<Vec<u8>> { Nano::pack_images(self, ids) }
    fn adopt_images(&mut self, packed: &[u8], ids: &mut [u32]) -> bool { Nano::adopt_images(self, packed, ids) }
    fn save(&mut self, slot: usize, pos: usize, budget: usize) -> Result<(Self::Snapshot, usize), String> {
        let image = Nano::save(self, slot, pos, true, budget, None).map_err(text)?;
        let bytes = image.bytes();
        Ok((image, bytes))
    }
    fn load(&mut self, slot: usize, image: &Self::Snapshot) -> Result<(), String> { Nano::load(self, slot, image).map_err(text) }
    fn mark(&mut self, slot: usize, pos: usize, reuse: Option<Self::Snapshot>) -> Result<Option<Self::Snapshot>, String> {
        Nano::save(self, slot, pos, false, usize::MAX, reuse).map(Some).map_err(text)
    }
    fn rewind(&mut self, slot: usize, mark: &Self::Snapshot) -> Result<(), String> { Nano::load(self, slot, mark).map_err(text) }
}
/// Höchste MTP-Entwurfstiefe von Nano; LookupChain darf darüber hinaus bis `WINDOW` (8 Zeilen) auffüllen.
const DRAFT_MAX: usize = 3;

impl VerifyGraph for Nano<'_> {
    fn next_noise(&mut self, slot: usize, noise: Option<ikarus_sampler::Noise>) { Nano::next_noise(self, slot, noise); }
    fn draft_ids(&mut self, slot: usize, pos: usize, anchor: u32, count: usize) -> Result<Vec<u32>, String> { self.draft(slot, pos, anchor, count.min(DRAFT_MAX)).map(ids).map_err(text) }
    fn winners(&mut self, slot: usize, pos: usize, window: &[u32]) -> Result<Vec<u32>, String> { self.verify(slot, pos, window).map(ids).map_err(text) }
    fn logits(&mut self, rows: usize) -> Result<std::borrow::Cow<'_, [f32]>, String> { self.verify_rows(rows).map(Into::into).map_err(text) }
    fn best(&mut self, rows: usize) -> Option<&[Vec<(u32, f32)>]> { self.verify_best(rows) }
    // One slot on port 8000, 23.12.2026: single step 11.0 ms, others card time of the verify pass plus 1 ms per draft pass and 0.3 ms host. Live times take over.
    fn round_costs(&self) -> Option<&'static [f64]> { Some(&[11.0, 14.3, 17.5, 21.5]) }
    fn keep_rows(&mut self, slot: usize, rows: usize) -> Result<(), String> { self.accept(slot, rows).map_err(text) }
    fn discard_rows(&mut self, slot: usize) -> Result<(), String> { self.accept(slot, 0).map_err(text) }
    fn draft_group(&mut self, jobs: &[(usize, usize, u32, usize)]) -> Result<Option<Vec<Vec<u32>>>, String> {
        let cut: Vec<_> = jobs.iter().map(|&(s, pos, id, n)| (s, pos, id, n.min(DRAFT_MAX))).collect();
        Nano::draft_group(self, &cut).map(|v| Some(v.into_iter().map(ids).collect())).map_err(text)
    }
    fn group_max(&self) -> usize { ikarus_engine::engine::resident::GROUP_MAX }
    fn group_costs(&self) -> Option<Costs> {
        // Port 8000, 23.12.2026: card time of the verify pass by rows (IKARUS_SPANNEN, 3, 6 and 7 rows interpolated), plus about 1.5 ms for the host and per draft pass. From five slots: nano_check gruppe, 24.12.2026.
        Some([[0.0; 9], [0.0; 9],
            [0.0, 0.0, 15.5, 20.0, 24.5, 28.0, 32.5, 36.5, 40.5],
            [0.0, 0.0, 0.0, 19.5, 24.5, 28.0, 32.5, 36.5, 40.5],
            [0.0, 0.0, 0.0, 0.0, 23.5, 27.5, 32.0, 36.0, 40.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 25.8, 30.1, 32.8, 37.4],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.9, 36.0, 39.9],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 35.8, 41.1]])
    }
    fn winners_group(&mut self, jobs: &[(usize, usize, &[u32])]) -> Result<Option<Vec<Vec<u32>>>, String> { self.verify_group(jobs).map(|v| Some(v.into_iter().map(ids).collect())).map_err(text) }
    fn max_window(&self) -> usize { WINDOW }
    fn keep_group(&mut self, keep: &[usize]) -> Result<(), String> { self.accept_group(keep).map_err(text) }
}

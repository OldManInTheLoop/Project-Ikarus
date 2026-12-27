//! Real Level Zero graph. One adapter per model and numerical configuration.
use super::*;
pub use ikarus_engine::engine::resident::Resident;
use ikarus_engine::engine::{SHORT, resident::{Best, Part}};
use verify::Costs;
fn row(o: ikarus_engine::engine::Output) -> Row { Row { logits: o.logits, hidden: o.hidden } }
impl<'m> Graph for Resident<'m> {
    fn ensure_room(&mut self, slot: usize, end: usize) -> Result<bool, String> {
        Resident::ensure_room(self, slot, end).map_err(|e| e.to_string())
    }
    fn needs_experts_room(&mut self, slot: usize, end: usize) -> Result<bool, String> {
        Resident::needs_experts_room(self, slot, end).map_err(|e| e.to_string())
    }
    fn trim_idle(&mut self, slot: usize) -> Result<bool, String> {
        Resident::trim_idle(self, slot).map_err(|e| e.to_string())
    }
    fn load_reserved(&mut self, slot: usize, image: &Self::Snapshot, end: usize) -> Result<(), String> {
        Resident::load_reserved(self, slot, image, end).map_err(|e| e.to_string())
    }
    fn verifier(&mut self) -> Option<&mut dyn VerifyGraph> {
        Some(self)
    }
    type Snapshot = ikarus_engine::engine::resident::Snapshot<'m>;
    fn park_bytes(&self, pos: usize) -> Option<usize> {
        self.snapshot_bytes(pos).ok()
    }
    fn encode_images(&mut self, ids: &[u32]) -> Result<bool, String> { Resident::encode_images(self, ids).map_err(|e| e.to_string()) }
    fn intact(&self) -> bool { self.healthy() }
    fn kv_vram(&self) -> usize { Resident::kv_vram(self) }
    fn layout(&self) -> Option<String> { self.snapshot_layout().ok() }
    fn export<'a>(&self, image: &'a Self::Snapshot) -> Option<(Vec<u8>, std::borrow::Cow<'a, [u8]>)> { Some((image.meta(), image.data().into())) }
    fn import(&mut self, ids: &[u32], full: bool, meta: &[u8], bytes: usize, fill: &mut dyn FnMut(&mut [u8]) -> Result<(), String>) -> Result<Self::Snapshot, String> {
        self.snapshot_from(ids, full, meta, bytes, fill).map_err(|e| e.to_string())
    }
    fn pack_images(&self, ids: &[u32]) -> Option<Vec<u8>> { Resident::pack_images(self, ids) }
    fn adopt_images(&mut self, packed: &[u8], ids: &mut [u32]) -> bool { Resident::adopt_images(self, packed, ids) }
    fn save(
        &mut self,
        slot: usize,
        pos: usize,
        budget: usize,
    ) -> Result<(Self::Snapshot, usize), String> {
        let image = Resident::save(self, slot, pos, budget).map_err(|e| e.to_string())?;
        let bytes = image.bytes();
        Ok((image, bytes))
    }
    fn mark(&mut self, slot: usize, pos: usize, reuse: Option<Self::Snapshot>) -> Result<Option<Self::Snapshot>, String> {
        self.save_state(slot, pos, reuse).map(Some).map_err(|e| e.to_string())
    }
    fn rewind(&mut self, slot: usize, mark: &Self::Snapshot) -> Result<(), String> {
        self.load_state(slot, mark).map_err(|e| e.to_string())
    }
    fn load(&mut self, slot: usize, image: &Self::Snapshot) -> Result<(), String> {
        Resident::load(self, slot, image).map_err(|e| e.to_string())
    }
    fn greedy_decode(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Option<Vec<u32>>, String> {
        self.decode_top1(jobs)
            .map(|v| Some(v.into_iter().map(|(id, _)| id).collect()))
            .map_err(|e| e.to_string())
    }
    fn decode(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Vec<Row>, String> {
        self.decode_jobs(jobs)
            .map(|rows| rows.into_iter().map(row).collect())
            .map_err(|err| err.to_string())
    }
    fn decode_near(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Option<Vec<Near>>, String> {
        let near = |b| match b { Best::Top(v) => Near::Best(v), Best::All(logits) => Near::Full(Row { logits, hidden: Vec::new() }) };
        self.decode_best(jobs).map(|v| Some(v.into_iter().map(near).collect())).map_err(|e| e.to_string())
    }
    fn shape(&self) -> (usize, usize, usize) {
        Resident::shape(self)
    }
    /// Liefert Live-Zahlen zu Experten im VRAM und CPU-Workern für den Monitor.
    fn stats(&self) -> GraphStats {
        let (experts_in_vram, experts_total, expert_layers, expert_pool_bytes, experts_offloaded) =
            self.expert_vram_info();
        let ps = self.pool_stats().unwrap_or_default();
        let (experts_loaded, experts_all) = self.experts_overall();
        let r = self.ple_reads();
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
            ple: Some([r.calls, r.rows, r.bytes, r.ns]),
        }
    }
    // GDN and the packed kernels work in tiles, up to 64 rows. Whole ones keep a prompt independent of its cuts.
    fn alignment(&self) -> usize { 64 }
    fn short_rows(&self) -> usize { SHORT.min(Graph::shape(self).2) }
    fn prefill(&mut self, lane: Lane, jobs: &[Job], until: Instant) -> Result<Option<Vec<Option<Row>>>, String> {
        let parts: Vec<Part> = jobs.iter().map(|j| Part { slot: j.slot, start: j.start, ids: j.ids, last: j.last, next: j.next }).collect();
        Resident::prefill(self, lane == Lane::Long, &parts, Some(until))
            .map(|r| r.map(|v| v.into_iter().map(|o| o.map(row)).collect()))
            .map_err(|e| e.to_string())
    }
    fn step(&mut self, slot: usize, start: usize, ids: &[u32], last: bool) -> Result<Option<Row>, String> {
        self.run(slot, start, ids, last, None).map(|r| r.map(row)).map_err(|e| e.to_string())
    }
}

// Stufe 1 keeps one device transaction open at a time.
impl VerifyGraph for Resident<'_> {
    fn draft_ids(
        &mut self,
        slot: usize,
        pos: usize,
        anchor: u32,
        count: usize,
    ) -> Result<Vec<u32>, String> {
        self.draft(slot, pos, anchor, count)
            .map(|rows| rows.into_iter().map(|r| r.0).collect())
            .map_err(|e| e.to_string())
    }
    fn winners(&mut self, slot: usize, pos: usize, ids: &[u32]) -> Result<Vec<u32>, String> {
        self.verify(slot, pos, ids)
            .map(|rows| rows.into_iter().map(|r| r.0).collect())
            .map_err(|e| e.to_string())
    }
    fn logits(&mut self, rows: usize) -> Result<std::borrow::Cow<'_, [f32]>, String> { self.verify_rows(rows).map(Into::into).map_err(|e| e.to_string()) }
    // After an error the graph is locked, and `logits` reports it.
    fn best(&mut self, rows: usize) -> Option<&[Vec<(u32, f32)>]> { self.verify_best(rows).ok().flatten() }
    fn keep_rows(&mut self, slot: usize, rows: usize) -> Result<(), String> {
        self.accept(slot, rows).map_err(|e| e.to_string())
    }
    fn discard_rows(&mut self, slot: usize) -> Result<(), String> {
        self.abort(slot).map_err(|e| e.to_string())
    }
    fn draft_group(&mut self, jobs: &[(usize, usize, u32, usize)]) -> Result<Option<Vec<Vec<u32>>>, String> {
        Resident::draft_group(self, jobs)
            .map(|r| r.map(|v| v.into_iter().map(|w| w.into_iter().map(|x| x.0).collect()).collect()))
            .map_err(|e| e.to_string())
    }
    fn group_max(&self) -> usize { Resident::group_max(self) }
    fn group_costs(&self) -> Option<Costs> {
        // Flash-Next with experts in RAM (verify_group_check, 23.12.2026, from five slots 24.12.2026), plus 1 ms per draft.
        self.offloaded().then_some([[0.0; 9], [0.0; 9],
            [0.0, 0.0, 18.4, 22.5, 26.6, 34.0, 39.0, 42.0, 46.0],
            [0.0, 0.0, 0.0, 21.5, 27.4, 35.0, 40.8, 44.0, 48.0],
            [0.0, 0.0, 0.0, 0.0, 27.7, 40.0, 45.0, 48.0, 53.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 31.5, 37.5, 42.0, 47.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 36.5, 43.0, 48.5],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 41.5, 47.8]])
    }
    fn winners_group(&mut self, jobs: &[(usize, usize, &[u32])]) -> Result<Option<Vec<Vec<u32>>>, String> {
        self.verify_group(jobs)
            .map(|r| r.map(|v| v.into_iter().map(|w| w.into_iter().map(|x| x.0).collect()).collect()))
            .map_err(|e| e.to_string())
    }
    fn keep_group(&mut self, keep: &[usize]) -> Result<(), String> { self.accept_group(keep).map_err(|e| e.to_string()) }
}

//! One prefill pass carries parts of several prompts and pauses between the layers of the graph,
//! so that the running requests keep decoding.
use super::*;
use std::time::Duration;

/// Time for a pass per decode round, as a multiple of that round.
pub(super) const SHARE: u32 = 2;
/// The same while nobody decodes. Then only new requests are waiting for the pause.
pub(super) const ALONE: Duration = Duration::from_millis(100);

/// One prompt part of a prefill pass.
#[derive(Clone, Copy, Debug)]
pub struct Job<'a> {
    pub slot: usize,
    pub start: usize,
    pub ids: &'a [u32],
    /// The part ends its prompt, so its last row needs logits.
    pub last: bool,
    /// What follows in the same prompt, at most one more pass. Only a hint for reading ahead.
    pub next: &'a [u32],
}

pub(super) struct Pass {
    plan: StepPlan,
    /// Slot per item. None: this item failed before the pass began.
    slots: Vec<Option<usize>>,
    spent: Duration,
}

impl Pass {
    fn jobs(&self, chunk: usize) -> Vec<Job<'_>> {
        self.plan.items.iter().zip(&self.slots).filter_map(|(item, slot)| {
            let StepKind::Prefill { tokens, start, count, emit_logits } = &item.kind else { return None };
            let (ids, rest) = tokens[*start..].split_at(*count as usize);
            Some(Job { slot: (*slot)?, start: *start, ids, last: *emit_logits, next: &rest[..rest.len().min(chunk)] })
        }).collect()
    }
}

impl<G: Graph> Adapter<G> {
    pub(super) fn in_pass(&self, slot: usize) -> bool { self.passes.iter().flatten().any(|p| p.slots.contains(&Some(slot))) }
    /// Computes until `time` is over or a pass is complete: on the short one if there is any work for it, else on the long one.
    /// A pass begins only now, so that it takes along everything that has arrived.
    pub(super) fn prefill(&mut self, s: &mut Scheduler, clock: &dyn Clock, time: Duration) -> Result<Option<StepId>, SchedulerError> {
        for (n, lane) in [Lane::Short, Lane::Long].into_iter().enumerate() {
            let pass = match self.passes[n].take() {
                Some(pass) => pass,
                None => {
                    let Some(plan) = s.plan_lane(lane, &mut self.kv, clock.now())? else { continue };
                    let step = plan.step_id;
                    if !self.make_plan_fit(s, &plan, clock)? { return Ok(Some(step)); }
                    match self.begin(plan) {
                        Ok(pass) => pass,
                        Err(e) => { self.fault(s, step, e, "prefill failed", clock)?; return Ok(Some(step)); }
                    }
                }
            };
            let step = pass.plan.step_id;
            self.passes[n] = self.advance(s, clock, lane, pass, time)?;
            return Ok(Some(step));
        }
        Ok(None)
    }

    /// A share of time for `pass`. Returns it if it is not complete.
    fn advance(&mut self, s: &mut Scheduler, clock: &dyn Clock, lane: Lane, mut pass: Pass, time: Duration) -> Result<Option<Pass>, SchedulerError> {
        let step = pass.plan.step_id;
        let now = Instant::now();
        let jobs = pass.jobs(self.exec.caps.max_prefill_tokens_per_step);
        let rows = if jobs.is_empty() { Ok(Some(Vec::new())) } else { self.exec.graph.prefill(lane, &jobs, now + time) };
        let wrong = matches!(&rows, Ok(Some(v)) if v.len() != jobs.len() || v.iter().zip(&jobs).any(|(r, j)| r.is_some() != j.last));
        pass.spent += now.elapsed();
        let rows = match rows {
            Ok(None) => return Ok(Some(pass)),
            Ok(Some(rows)) if !wrong => rows,
            Ok(_) => { self.fault(s, step, "unexpected logits".into(), "invalid graph output", clock)?; return Ok(None); }
            Err(e) => { self.fault(s, step, e, "prefill failed", clock)?; return Ok(None); }
        };
        let mut rows = rows.into_iter();
        let items = pass.plan.items.iter().zip(&pass.slots).map(|(item, slot)| {
            let result = match (&item.kind, slot) {
                (StepKind::Prefill { count, .. }, Some(_)) => ItemResult::PrefillDone {
                    tokens_processed: *count,
                    logits: rows.next().flatten().map(|row| self.exec.keep(step, item, Selection::Full(row))),
                },
                _ => ItemResult::Failed { error: ItemError::Compute("Bild lässt sich nicht kodieren"), kv_state: KvState::Clean },
            };
            ItemOutcome { item_id: item.item_id, result }
        }).collect();
        self.finish(s, step, Ok(StepOutcome { step_id: step, items, compute_ns: pass.spent.as_nanos() as u64 }), clock)?;
        // The pass may have ended where the state is worth keeping for other requests.
        for (item, slot) in pass.plan.items.iter().zip(&pass.slots) {
            let (StepKind::Prefill { tokens, .. }, &Some(i)) = (&item.kind, slot) else { continue };
            let slot = &self.kv.slots[i];
            if slot.lease == Some(item.kv.lease) && let Err(e) = self.kv.park.keep_head(&mut self.exec.graph, i, tokens, slot) {
                self.exec.failure = Some(e);
                return Err(SchedulerError::EngineFaulted);
            }
        }
        Ok(None)
    }

    /// Checks every reservation, then encodes the images. After that the slots belong to the pass.
    fn begin(&mut self, plan: StepPlan) -> Result<Pass, String> {
        let mut slots = Vec::with_capacity(plan.items.len());
        for item in &plan.items {
            let k = item.kv;
            let i = self.kv.index(k.lease).map_err(|_| "stale prefill lease")?;
            let s = &self.kv.slots[i];
            let (StepKind::Prefill { tokens, start, count, .. }, Some(r)) = (&item.kind, s.reservation) else { return Err("invalid prefill plan".into()) };
            if (k.lease.request, k.start, k.len) != (item.request_id, r.start, r.len) || (*start, *count as usize) != (k.start, k.len)
                || s.staged.is_some() || !tokens.starts_with(&s.ids) || slots.contains(&Some(i)) {
                return Err("invalid prefill plan".into());
            }
            slots.push(Some(i));
        }
        for (item, slot) in plan.items.iter().zip(&mut slots) {
            let StepKind::Prefill { tokens, start, count, .. } = &item.kind else { unreachable!() };
            let ids = &tokens[*start..*start + *count as usize];
            if self.exec.graph.encode_images(ids)? {
                self.kv.slots[slot.unwrap()].staged = Some(ids.to_vec());
            } else {
                *slot = None;
            }
        }
        Ok(Pass { plan, slots, spent: Duration::ZERO })
    }
}

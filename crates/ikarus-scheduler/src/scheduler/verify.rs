//! Only the committed prefix is visible to the request state machine.
use super::*;
use crate::ports::StopReason;

/// Bound to one planned item. Only target winners can create this value.
pub struct Verified {
    step: StepId,
    item: ItemId,
    reservation: KvReservation,
    tested: usize,
    output: Vec<SampleResult>,
}
impl Verified {
    pub fn keep(&self) -> usize {
        self.output.len()
    }
}

impl Scheduler {
    /// One row consumes one input and produces at most one output event.
    /// Leave room for the terminal event even on a full match.
    pub fn verify_budget(&self, item: &StepItem) -> Option<usize> {
        let flight = self.in_flight.iter().find(|f| f.reservations.contains_key(&item.item_id))?;
        let req = self.requests.get(&item.request_id)?;
        let r = flight.reservations.get(&item.item_id)?;
        let StepKind::Decode { token, position } = item.kind else {
            return None;
        };
        if flight.planned_prefill_tokens != 0
            || req.in_step != Some(flight.step_id)
            || !matches!(req.phase, RequestPhase::Decode { .. })
            || req.lease != Some(r.lease)
            || item.kv.lease != r.lease
            || req.generated.last() != Some(&token)
            || position != r.start
            || r.len != 1
            || item.kv.start != position
            || item.kv.len != 1
        {
            return None;
        }
        Some(
            (req.max_new_tokens - req.generated.len())
                .min(self.limits.max_context_tokens - position)
                .min(
                    self.cfg
                        .max_pending_events_per_request
                        .saturating_sub(req.pending.len() + 1),
                )
                .min(8),
        )
    }

    /// What `build_sample_batch` hands to the sampler, for the rows of a verify window: prompt, output so far, parameters, seed.
    pub fn sampling_state(&self, id: RequestId) -> Option<(&[TokenId], &[TokenId], &SamplingSpec, u64)> {
        self.requests.get(&id).map(|r| (&r.prompt[..], &r.generated[..], r.sampling.as_ref(), r.seed))
    }

    /// Stop at the first mismatch, including its correction. A stop sequence
    /// can straddle the previous tick and any number of matching drafts.
    pub fn check_winners(&self, item: &StepItem, drafts: &[u32], top: &[u32]) -> Option<Verified> {
        if top.len() != drafts.len() + 1 || top.len() > self.verify_budget(item)? {
            return None;
        }
        let req = self.requests.get(&item.request_id)?;
        let flight = self.in_flight.iter().find(|f| f.reservations.contains_key(&item.item_id))?;
        let mut output = Vec::with_capacity(top.len());
        for (i, &token) in top.iter().enumerate() {
            let reason = if req.stop.eos_tokens.contains(&token) {
                Some(StopReason::Eos)
            } else if req.stop.stop_sequences.iter().any(|seq| {
                !seq.is_empty()
                    && seq.len() <= req.generated.len() + i + 1
                    && seq.iter().rev().eq(top[..=i]
                        .iter()
                        .rev()
                        .chain(req.generated.iter().rev())
                        .take(seq.len()))
            }) {
                Some(StopReason::StopSequence)
            } else {
                None
            };
            let stop = reason.is_some();
            let disposition = reason.map_or(TokenDisposition::Continue, |reason| {
                TokenDisposition::Stop {
                    reason,
                    emit: false,
                }
            });
            output.push(SampleResult::Token {
                token,
                logprob: None,
                disposition,
            });
            if stop || drafts.get(i) != Some(&token) {
                break;
            }
        }
        Some(Verified {
            step: flight.step_id,
            item: item.item_id,
            reservation: flight.reservations[&item.item_id],
            tested: top.len(),
            output,
        })
    }

    /// Synchronous resident execution only. Check every row before publishing
    /// any events. Fail closed if a slot or reservation moved during verify.
    pub fn commit_verified(
        &mut self,
        rows: Vec<Verified>,
        compute_ns: u64,
        kv: &mut dyn KvPort,
        now: Timestamp,
    ) -> Result<(), SchedulerError> {
        let f = self.land(rows.first().map_or(0, |r| r.step))?;
        if rows.len() != f.order.len()
            || rows.iter().zip(&f.order).any(|(row, id)| {
                row.step != f.step_id
                    || row.item != *id
                    || f.reservations.get(id) != Some(&row.reservation)
                    || self
                        .cancelling_reason(row.reservation.lease.request)
                        .is_some()
            })
        {
            return self.protocol_fault(f, kv, now, "stale verified batch");
        }
        for row in &rows {
            if kv.commit_verified(row.reservation, row.keep()).is_err() {
                return self.protocol_fault(f, kv, now, "verified KV commit failed");
            }
        }
        let tested = rows.iter().map(|r| r.tested).sum();
        let kept = rows.iter().map(Verified::keep).sum();
        for row in rows {
            let id = row.reservation.lease.request;
            if let Some(req) = self.requests.get_mut(&id) {
                req.decode_steps += 1;
                req.in_step = None;
            }
            for result in row.output {
                self.apply_sampled_token(id, result, kv, now);
            }
        }
        self.steps_committed += 1;
        self.push_observation(Observation::Step(StepObservation {
                step_id: f.step_id,
                item_count: f.order.len(),
                request_ids: f.requests,
                prefill_tokens: 0,
                resumed_prefill_tokens: 0,
                decode_tokens: kept,
                verify_rows: tested,
                compute_ns,
                sample_ns: 0,
                at: now,
            }));
        Ok(())
    }
}

//! Scheduler integration check, one generated token per request. Pending changes
//! stay private until the scheduler acknowledges the reservation.
use super::*;
use ikarus_scheduler::*;
use std::{cell::RefCell, collections::HashMap, time::Instant};
#[derive(Clone, Default)]
struct Snapshot {
    state: State,
    kv: Kv,
    tail: Option<(u32, [u32; 3])>,
}
struct Slot {
    limit: usize,
    live: Snapshot,
    reserved: Option<KvReservation>,
    pending: Option<Snapshot>,
}
#[derive(Default)]
struct Store {
    next: u64,
    slots: HashMap<KvLease, Slot>,
    outputs: HashMap<u64, forward::FinalRow>,
    chunks: usize,
}
struct Port<'a>(&'a RefCell<Store>);
impl KvPort for Port<'_> {
    fn capacity(&self) -> KvCapacity {
        let used: usize = self.0.borrow().slots.values().map(|s| s.limit).sum();
        KvCapacity {
            total_tokens: 4096,
            free_tokens: 4096 - used,
        }
    }
    fn lookup_prefix(&mut self, _: &[u32], _: Option<CacheSalt>) -> Result<PrefixMatch, KvError> {
        Ok(PrefixMatch { cached_tokens: 0 })
    }
    fn admit(
        &mut self,
        request: RequestId,
        prompt_len: usize,
        _: &PrefixMatch,
    ) -> Result<KvLease, KvError> {
        if prompt_len > self.capacity().free_tokens {
            return Err(KvError::WouldBlock);
        }
        let mut s = self.0.borrow_mut();
        s.next += 1;
        let lease = KvLease {
            token: s.next,
            request,
        };
        s.slots.insert(
            lease,
            Slot {
                limit: prompt_len,
                live: Snapshot::default(),
                reserved: None,
                pending: None,
            },
        );
        Ok(lease)
    }
    fn reserve(
        &mut self,
        lease: &KvLease,
        range: std::ops::Range<usize>,
    ) -> Result<KvReservation, KvError> {
        let mut s = self.0.borrow_mut();
        s.next += 1;
        let r = KvReservation {
            token: s.next,
            lease: *lease,
            start: range.start,
            len: range.len(),
        };
        let slot = s.slots.get_mut(lease).ok_or(KvError::Invalid)?;
        if range.is_empty()
            || range.end > slot.limit
            || slot.live.state.visible != range.start
            || slot.reserved.is_some()
        {
            return Err(KvError::Invalid);
        }
        slot.reserved = Some(r);
        Ok(r)
    }
    fn commit(&mut self, r: KvReservation) -> Result<(), KvError> {
        let mut s = self.0.borrow_mut();
        let slot = s.slots.get_mut(&r.lease).ok_or(KvError::Invalid)?;
        if slot.reserved != Some(r) {
            return Err(KvError::Invalid);
        }
        let state = slot.pending.take().ok_or(KvError::Corrupt)?;
        if state.state.visible != r.start + r.len {
            return Err(KvError::Corrupt);
        }
        slot.live = state;
        if let Some((eos, expected)) = slot.live.tail {
            let next = &slot.live.state;
            use ikarus_decode::contract::{SeqGen, SlotRollbackState};
            let cursor = r.start + r.len;
            let generation = r.lease.token;
            let h = next.handoff(generation, cursor, eos).unwrap();
            assert!(
                next.handoff(generation.wrapping_add(1), cursor, eos)
                    .is_err()
            );
            assert!(next.handoff(generation, cursor - 1, eos).is_err());
            let seq = SeqGen {
                seq_id: r.lease.request,
                generation: h.generation,
            };
            let slot =
                SlotRollbackState::from_prefill_handoff(seq, h.confirmed_pos, 0, h.ple_prev_tokens);
            assert_eq!(slot.confirmed_pos as usize, cursor);
            assert_eq!(slot.ple_prev_tokens, expected);
            println!(
                "handoff request={} cursor={cursor} previous={:?}",
                seq.seq_id, slot.ple_prev_tokens
            );
        }

        slot.reserved = None;
        s.chunks += 1;
        Ok(())
    }
    fn abort(&mut self, r: KvReservation) -> Result<(), KvError> {
        let mut s = self.0.borrow_mut();
        let slot = s.slots.get_mut(&r.lease).ok_or(KvError::Invalid)?;
        if slot.reserved != Some(r) {
            return Err(KvError::Invalid);
        }
        slot.pending = None;
        slot.reserved = None;
        Ok(())
    }
    fn release(&mut self, l: KvLease) {
        assert!(self.0.borrow_mut().slots.remove(&l).is_some());
    }
}
struct Executor<'a, 't>(&'a RefCell<Store>, &'a Model<'t>);
impl StepExecutor for Executor<'_, '_> {
    fn caps(&self) -> EngineCaps {
        let mut caps = EngineCaps::default();
        caps.prefill_constraints.max_tokens = 3;
        caps
    }
    fn execute(&mut self, plan: &StepPlan) -> Result<StepOutcome, ExecuteError> {
        let now = Instant::now();
        let mut s = self.0.borrow_mut();
        let mut items = vec![];
        for item in &plan.items {
            let StepKind::Prefill {
                tokens,
                start,
                count,
                emit_logits,
            } = &item.kind
            else {
                return Err(ExecuteError::backend("prefill only"));
            };
            let slot = s.slots.get_mut(&item.kv.lease).unwrap();
            let r = slot.reserved.unwrap();
            assert_eq!(
                (r.start, r.len, r.lease.request),
                (*start, *count as usize, item.request_id)
            );
            assert_eq!((item.kv.start, item.kv.len), (r.start, r.len));
            let prompt = Prompt::new(r.lease.token, 0, tokens, 1, 262144).unwrap();
            let block = prompt.block(*start, r.len).unwrap().unwrap();
            assert_eq!(block.logits_row().is_some(), *emit_logits);
            let mut snapshot = slot.live.clone();
            let (next, row) =
                forward::step(self.1, &mut snapshot.kv, block, snapshot.state).unwrap();
            snapshot.tail = emit_logits.then(|| {
                let eos = self.1.hash.eos;
                let mut expected = [eos; 3];
                let n = tokens.len().min(3);
                expected[3 - n..].copy_from_slice(&tokens[tokens.len() - n..]);
                (eos, expected)
            });
            snapshot.state = next;
            slot.pending = Some(snapshot);
            let logits = row.map(|output| {
                assert!(s.outputs.insert(r.token, output).is_none());
                LogitsHandle(r.token)
            });
            items.push(ItemOutcome {
                item_id: item.item_id,
                result: ItemResult::PrefillDone {
                    tokens_processed: *count,
                    logits,
                },
            });
        }
        Ok(StepOutcome {
            step_id: plan.step_id,
            items,
            compute_ns: now.elapsed().as_nanos() as u64,
        })
    }
    fn release_logits(&mut self, h: LogitsHandle) {
        assert!(self.0.borrow_mut().outputs.remove(&h.0).is_some());
    }
}
struct Pick<'a>(&'a RefCell<Store>, &'a Langfix);
impl SamplerPort for Pick<'_> {
    fn sample(&mut self, batch: &SampleBatch) -> Result<SampleOutcome, SampleError> {
        let now = Instant::now();
        let store = self.0.borrow();
        let mut items = vec![];
        for item in &batch.items {
            let row = &store.outputs[&item.logits.0];
            let tf = LangfixTransform::new(self.1, &row.hidden).unwrap();
            let result = ikarus_sampler::sample(
                &row.logits,
                &item.params,
                &item.history.prompt,
                item.seed,
                item.generated_index,
                Some(&tf),
            )
            .unwrap();
            items.push(SampleResultEntry {
                item_id: item.item_id,
                result: Ok(SampleResult::Token {
                    token: result.token,
                    logprob: result.logprob,
                    disposition: TokenDisposition::Continue,
                }),
            });
        }
        Ok(SampleOutcome {
            step_id: batch.step_id,
            items,
            sample_ns: now.elapsed().as_nanos() as u64,
        })
    }
}
pub fn check(model: &Model, fix: &Langfix) {
    let store = RefCell::new(Store::default());
    let mut kv = Port(&store);
    let mut exec = Executor(&store, model);
    let mut pick = Pick(&store, fix);
    let cfg = SchedulerConfig {
        max_prefill_tokens_per_step: 6,
        ..Default::default()
    };
    let caps = exec.caps();
    let mut scheduler = Scheduler::new(cfg, ModelLimits::default(), caps).unwrap();
    let mut expected = HashMap::new();
    for (client, tokens, answer) in [
        (1, vec![16, 10, 16, 28], 17),
        (2, vec![760, 6511, 314, 9338, 369], 11751),
    ] {
        let mut req = NewRequest::new(client, tokens, 1);
        req.sampling.temperature = 0.;
        expected.insert(scheduler.submit(req, 1).unwrap(), answer);
    }
    let mut steps = 0;
    for time in 2..12 {
        scheduler.admit_ready(&mut kv, time).unwrap();
        if scheduler
            .run_step(&mut kv, &mut exec, &mut pick, time)
            .unwrap()
            .is_none()
        {
            break;
        }
        steps += 1;
        for event in scheduler.drain_events() {
            if let RequestEvent::Token {
                request_id, token, ..
            } = event
            {
                assert_eq!(expected.remove(&request_id), Some(token));
                println!("request={request_id} token={token}");
            }
        }
    }
    assert!(expected.is_empty());
    let s = store.borrow();
    assert!(s.slots.is_empty() && s.outputs.is_empty());
    println!(
        "steps={steps} chunks={} leases={} logits={}",
        s.chunks,
        s.slots.len(),
        s.outputs.len()
    );
    assert_eq!((steps, s.chunks), (2, 4));
}

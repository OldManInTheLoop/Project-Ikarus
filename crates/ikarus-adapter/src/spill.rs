//! Active snapshots keep their lease, history, sampling and verification policy.
//! The graph is idle at both transfer boundaries. Never preempt a submitted plan.
use super::*;
use std::{collections::VecDeque, time::Duration};

pub(super) struct Paused<I> {
    pub lease: KvLease,
    end: usize,
    pub image: Option<(I, usize)>,
    blocked: Option<Timestamp>,
}
pub(super) struct Pressure<I> {
    pub enabled: bool,
    pub queue: VecDeque<Paused<I>>,
}
impl<I> Default for Pressure<I> {
    fn default() -> Self {
        Self {
            enabled: false,
            queue: VecDeque::new(),
        }
    }
}
impl<G: Graph> Adapter<G> {
    pub fn with_pressure_spill(mut self) -> Self {
        self.kv.pressure.enabled = true;
        self
    }

    pub(super) fn reclaim_idle(&mut self, slot: usize, end: usize) -> Result<bool, String> {
        // Coldest unused lease first. Never trim an admitted owner.
        let mut idle: Vec<_> = self
            .kv
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.lease.is_none())
            .map(|(i, s)| (s.used, i))
            .collect();
        idle.sort_unstable();
        for (_, i) in idle {
            let kept = i != slot && self.send_to_rest(i)?;
            let s = &mut self.kv.slots[i];
            if kept || s.lease.is_none() && self.kv.rest.away[i].is_none() && self.exec.graph.trim_idle(i)? {
                if !kept {
                    s.ids.clear();
                    s.shared_head = false;
                    eprintln!("KV reclaim idle={i}");
                }
                if self.exec.graph.ensure_room(slot, end)? {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    pub(super) fn defer_pressure(
        &mut self,
        l: KvLease,
        end: usize,
        s: &mut Scheduler,
        clock: &dyn Clock,
    ) -> Result<(), SchedulerError> {
        let i = self
            .kv
            .index(l)
            .map_err(|_| SchedulerError::EngineFaulted)?;
        let pos = self.kv.slots[i].ids.len();
        if self
            .reclaim_idle(i, end)
            .map_err(|e| self.pressure_fault(e))?
        {
            return Ok(());
        }
        // At the mapping floor a snapshot cannot release any pages. Keep the
        // live state in place and defer just the blocked request in that case.
        // With no peer, a round trip cannot give this request more room.
        let peer = self
            .kv
            .slots
            .iter()
            .any(|v| v.lease.is_some_and(|x| x != l));
        let image = if pos > 4096 && peer {
            let sum: usize = self
                .kv
                .pressure
                .queue
                .iter()
                .filter_map(|p| p.image.as_ref().map(|x| x.1))
                .sum();
            let budget = available_ram()
                .unwrap_or(0)
                .saturating_sub(crate::capacity::margin())
                .min((8usize << 30).saturating_sub(sum));
            if self.exec.graph.park_bytes(pos).is_none_or(|n| n > budget) {
                return s.reject_restore_capacity(l, &mut self.kv, clock.now());
            }
            let t = Instant::now();
            let saved = match self.exec.graph.save(i, pos, budget) {
                Err(e) if self.exec.graph.intact() => {
                    eprintln!("KV spill skipped slot={i} pos={pos}: {e}");
                    return s.reject_restore_capacity(l, &mut self.kv, clock.now());
                }
                r => r.map_err(|e| self.pressure_fault(e))?,
            };
            if !self
                .exec
                .graph
                .trim_idle(i)
                .map_err(|e| self.pressure_fault(e))?
            {
                return Err(self.pressure_fault("KV spill released no pages".into()));
            }
            eprintln!(
                "KV spill slot={i} pos={pos} end={end} bytes={} us={}",
                saved.1,
                t.elapsed().as_micros()
            );
            Some(saved)
        } else {
            eprintln!("KV defer slot={i} pos={pos} end={end}");
            None
        };
        self.kv.pressure.queue.push_back(Paused {
            lease: l,
            end,
            image,
            blocked: None,
        });
        Ok(())
    }

    fn pressure_fault(&mut self, e: String) -> SchedulerError {
        self.exec.failure = Some(e);
        SchedulerError::EngineFaulted
    }

    /// Restore every fitting lease before assembling a new batch. A large
    /// image must not prevent a smaller one from making progress.
    pub(super) fn resume_ready(&mut self) -> Result<(), SchedulerError> {
        let mut j = 0;
        while j < self.kv.pressure.queue.len() {
            let p = &self.kv.pressure.queue[j];
            let (l, end) = (p.lease, p.end);
            let i = self
                .kv
                .index(l)
                .map_err(|_| SchedulerError::EngineFaulted)?;
            if !self
                .exec
                .graph
                .ensure_room(i, end)
                .map_err(|e| self.pressure_fault(e))?
            {
                j += 1;
                continue;
            }
            let paused = self.kv.pressure.queue.remove(j).unwrap();
            if let Some((image, bytes)) = paused.image {
                let t = Instant::now();
                self.exec
                    .graph
                    .load_reserved(i, &image, end)
                    .map_err(|e| self.pressure_fault(e))?;
                eprintln!(
                    "KV resume slot={i} end={end} bytes={bytes} us={}",
                    t.elapsed().as_micros()
                );
            }
            for rest in &mut self.kv.pressure.queue {
                rest.blocked = None;
            }
        }
        Ok(())
    }

    pub(super) fn resume_pressure(
        &mut self,
        s: &mut Scheduler,
        clock: &dyn Clock,
    ) -> Result<(), SchedulerError> {
        let front = self.kv.pressure.queue.front().unwrap();
        let (l, end) = (front.lease, front.end);
        let i = self
            .kv
            .index(l)
            .map_err(|_| SchedulerError::EngineFaulted)?;
        // Only evict idle prefixes if no runnable peer remains.
        self.reclaim_idle(i, end)
            .map_err(|e| self.pressure_fault(e))?;
        let count = self.kv.pressure.queue.len();
        self.resume_ready()?;
        if self.kv.pressure.queue.len() != count {
            return Ok(());
        }
        let now = clock.now();
        let since = *self
            .kv
            .pressure
            .queue
            .front_mut()
            .unwrap()
            .blocked
            .get_or_insert(now);
        if now.saturating_sub(since) >= 3_000_000_000 {
            eprintln!("KV spill timeout slot={i}");
            return s.reject_restore_capacity(l, &mut self.kv, now);
        }
        std::thread::sleep(Duration::from_millis(10));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::pressure_fixture;
    #[test]
    fn later_small_snapshot_can_resume_before_large_front() {
        let (mut a, mut s) = pressure_fixture(2);
        a.exec.graph.threshold(8192);
        for t in 1..20 {
            a.tick(&mut s, &VirtualClock::new(t)).unwrap();
            if a.kv.pressure.queue.len() == 2 {
                break;
            }
        }
        assert_eq!(a.kv.pressure.queue.len(), 2);
        let first = a.kv.pressure.queue[0].lease;
        a.kv.pressure.queue[0].end = 12289;
        a.exec.graph.threshold(12288);
        a.resume_ready().unwrap();
        assert_eq!(a.kv.pressure.queue.len(), 1);
        assert_eq!(a.kv.pressure.queue[0].lease, first);
    }
}

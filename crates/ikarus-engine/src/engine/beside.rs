//! Befehle nebeneinander: eine freie Liste, in der jeder Schritt nur auf die Schritte wartet, die er braucht.
use super::*;
use ikarus_l0::{CmdList, Event, EventPool};
use std::cell::Cell;

/// Nummer eines Schritts, nur bis `Beside::MOST` Schritte später gültig.
#[derive(Clone, Copy)]
pub(super) struct Step(usize);

pub(super) struct Beside { l: CmdList, events: Vec<Event>, _pool: EventPool, used: Cell<usize> }
impl Beside {
    /// Ein Prüfschritt braucht rund 700. Ein Ereignis kommt erst wieder dran, wenn sein Schritt lange fertig ist.
    const MOST: u32 = 4096;
    pub(super) fn new(d: &Device) -> Result<Self, E> {
        let pool = d.timed_event_pool(Self::MOST)?;
        let events = (0..Self::MOST).map(|i| pool.event(i)).collect::<Result<_, _>>()?;
        Ok(Beside { l: d.compute_list(false)?, events, _pool: pool, used: Cell::new(0) })
    }
    fn next(&self) -> Result<Step, E> {
        let i = self.used.get();
        self.used.set((i + 1) % self.events.len());
        self.events[i].reset()?;
        Ok(Step(i))
    }
    pub(super) fn event(&self, s: Step) -> &Event { &self.events[s.0] }
    /// Anfang neben `l`: alles, was dort schon hängt, ist dann fertig.
    pub(super) fn fork(&self, l: &CmdList) -> Result<Step, E> {
        let s = self.next()?;
        // SAFETY: siehe `MOST`.
        unsafe { l.barrier_on(Some(self.event(s)), None)? };
        Ok(s)
    }
    /// `f` hängt genau einen Befehl an. Er beginnt nach allen `after`.
    pub(super) fn step<T, X>(&self, after: &[Step], f: impl FnOnce(&CmdList) -> Result<T, X>) -> Result<Step, E> where E: From<X> { self.step_on(&self.l, after, f) }
    /// Wie `step` in einer anderen Liste, etwa auf der Copy-Engine.
    pub(super) fn step_on<T, X>(&self, l: &CmdList, after: &[Step], f: impl FnOnce(&CmdList) -> Result<T, X>) -> Result<Step, E> where E: From<X> {
        let s = self.next()?;
        // SAFETY: siehe `MOST`.
        unsafe { for &a in after { l.after(self.event(a)); } l.signal(self.event(s)) };
        f(l)?;
        Ok(s)
    }
    /// `l` macht erst nach allen `after` weiter.
    pub(super) fn join(&self, l: &CmdList, after: &[Step]) -> Result<(), E> {
        // SAFETY: siehe `MOST`.
        Ok(unsafe { l.barrier_after(&after.iter().map(|&s| self.event(s)).collect::<Vec<_>>())? })
    }
    pub(super) fn sync(&self) -> Result<(), E> { Ok(self.l.sync()?) }
}

//! Fehlende Experten auf der CPU, `IKARUS_CPU_WORKERS=N[,KOPIEN[,WACH]]`: N Worker, bis KOPIEN Fehlende holt allein die Copy-Engine (4), so
//! viele µs wartet ein Worker wach auf die nächste Schicht (1000). Vorbild Basalt: Der Start kehrt sofort zurück, die Karte rechnet weiter,
//! und erst vor der Summe über die Experten wartet der Aufrufer und hilft mit.
use super::E;
use ikarus_cpu::{kernel::Fmt, pool::{Job as Work, Model as Form, Pool as Crew, Running, physical_cores}};
use ikarus_l0::{Device, HostBuf};
use ikarus_loader::{GgmlType as Ty, offload::Arena};
use std::cell::{Cell, RefCell};

pub(super) struct Workers {
    /// Vor allen Puffern: Wer ihn verwirft, wartet.
    running: RefCell<Option<Running>>,
    crew: Crew, keep: usize, top: usize, k: usize,
    /// Eingaben [Zeile][k], Ergebnisse [Eintrag][k] und ihre Stellen Zeile * top + Rang.
    pub(super) x: HostBuf, pub(super) out: HostBuf, pub(super) at: HostBuf,
    /// Experten dieser Schicht mit ihren Stellen.
    jobs: Vec<(usize, Vec<u32>)>,
    /// Nano: Ereignis der Eingaben.
    pub(super) given: Cell<Option<usize>>,
}
impl Workers {
    pub(super) fn from_env(d: &Device, rows: usize, top: usize, k: usize) -> Result<Option<Self>, E> {
        let Ok(v) = std::env::var("IKARUS_CPU_WORKERS") else { return Ok(None) };
        let v: Vec<usize> = v.split(',').map(|x| x.trim().parse()).collect::<Result<_, _>>().map_err(|_| format!("IKARUS_CPU_WORKERS={v}"))?;
        let (n, keep, wake) = (v[0], v.get(1).copied().unwrap_or(4), v.get(2).copied().unwrap_or(1000));
        if n == 0 { return Ok(None); }
        let cores = physical_cores();
        if n >= cores.len() { return Err(format!("IKARUS_CPU_WORKERS: höchstens {}", cores.len() - 1).into()); }
        let crew = Crew::new(&cores[1..=n], &ikarus_decode::pack_iq_tables_le(), std::time::Duration::from_micros(wake as u64))?;
        let host = |values: usize| d.alloc_host(values * 4, 4096);
        Ok(Some(Workers { running: Default::default(), crew, keep, top, k, x: host(rows * k)?, out: host(rows * top * k)?, at: host(rows * top)?, jobs: Vec::new(), given: Default::default() }))
    }
    pub(super) fn count(&self) -> usize { self.crew.workers() }
    pub(super) fn rows(&self) -> usize { self.x.size / 4 / self.k }
    /// So viele von `n` Fehlenden rechnet die CPU: nichts, solange die Copy-Engine nebenher fertig wird, sonst höchstens die Hälfte.
    pub(super) fn away(&self, n: usize) -> usize { away(n, self.keep) }
    /// Merkt sich die Stellen ohne Platz im VRAM. Vorher ist der vorige Stapel fertig.
    pub(super) fn assign(&mut self, ids: &[u32], place: &[u32]) {
        self.running.take();
        self.jobs = left(ids, place);
        for (o, i) in self.at.as_mut_slice().as_chunks_mut::<4>().0.iter_mut().zip(self.jobs.iter().flat_map(|j| &j.1)) { *o = i.to_le_bytes(); }
    }
    pub(super) fn idle(&self) -> bool { self.jobs.is_empty() }
    /// Die Eingaben sind da: Worker loslassen.
    pub(super) fn start(&self, form: Form, arena: &Arena, layer: usize) {
        self.running.take();
        let (f, k, shape, size) = (|p: *mut u8| p as *mut f32, self.k, arena.shape(layer), form.bytes());
        let mut at = 0;
        let xs: Vec<Vec<&[f32]>> = self.jobs.iter().map(|j| j.1.iter().map(|w| unsafe { std::slice::from_raw_parts(f(self.x.ptr).add(*w as usize / self.top * k), k) }).collect()).collect();
        let mut jobs: Vec<Work> = self.jobs.iter().zip(&xs).map(|((e, who), x)| unsafe {
            let w = std::slice::from_raw_parts(arena.expert(layer, *e) as *const u8, shape.bytes);
            let out = std::slice::from_raw_parts_mut(f(self.out.ptr).add(at * k), who.len() * k);
            at += who.len();
            let part = |i: usize| &w[shape.part[i]..][..size[i]];
            Work { gate: part(0), up: part(1), down: part(2), x, out }
        }).collect();
        // SAFETY: Die Puffer leben so lange wie `self`, die Arena länger, und bis `finish` fasst sie niemand an.
        *self.running.borrow_mut() = Some(unsafe { self.crew.start(form, &mut jobs) });
    }
    /// Rechnet mit, bis alles fertig ist. Liefert die Zahl der Einträge in `out` und `at`.
    pub(super) fn finish(&self) -> Result<usize, E> {
        self.running.take().ok_or("Experten auf der CPU nicht gestartet")?.finish()?;
        Ok(self.jobs.iter().map(|j| j.1.len()).sum())
    }
    /// Nach einem Fehler: Niemand rechnet mehr.
    pub(super) fn stop(&self) { self.running.take(); }
}

fn away(n: usize, keep: usize) -> usize { n.saturating_sub(keep).min(n / 2) }

/// Experten ohne Platz mit allen Stellen, die sie brauchen.
pub(super) fn left(ids: &[u32], place: &[u32]) -> Vec<(usize, Vec<u32>)> {
    let mut jobs: Vec<(usize, Vec<u32>)> = Vec::new();
    for (i, (_, &e)) in place.iter().zip(ids).enumerate().filter(|x| *x.1.0 == !0) {
        match jobs.iter_mut().find(|j| j.0 == e as usize) { Some(j) => j.1.push(i as u32), None => jobs.push((e as usize, vec![i as u32])) }
    }
    jobs
}

/// Formate von Flash Next für die CPU. `None`: kann sie nicht.
pub(super) fn flash(gate: Ty, up: Ty, down: Ty) -> Option<Form> {
    let g = match gate { Ty::IQ2XXS => Fmt::Iq2Xxs, Ty::IQ2XS => Fmt::Iq2Xs, Ty::IQ2S => Fmt::Iq2S, Ty::IQ3XXS => Fmt::Iq3Xxs, Ty::IQ3S => Fmt::Iq3S, _ => return None };
    let d = match down { Ty::Q2_0 => Fmt::Q2, Ty::IQ4NL => Fmt::Iq4Nl, _ => return None };
    (gate == up).then_some(Form::Flash(g, d))
}
/// Passt die Lage der Teile in der Arena zu dem, was die CPU liest?
pub(super) fn fits(form: Form, arena: &Arena, layer: usize) -> bool {
    let (s, b) = (arena.shape(layer), form.bytes());
    b[0] <= s.part[1] && s.part[1] + b[1] <= s.part[2] && s.part[2] + b[2] <= s.bytes
}

#[cfg(test)]
mod tests {
    use super::away;
    #[test]
    fn few_missing_experts_are_copied() {
        assert_eq!([0, 4, 5, 8, 20].map(|n| away(n, 4)), [0, 0, 1, 4, 10]);
        assert_eq!([0, 1, 2, 5].map(|n| away(n, 0)), [0, 0, 1, 2]);
    }
}

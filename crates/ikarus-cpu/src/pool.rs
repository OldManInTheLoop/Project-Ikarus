//! Worker, die fehlende Experten rechnen, während der Aufrufer die Karte bedient.
//!
//! Je Start ein Stapel mit eigenen Zählern. Ein Worker, der spät aufwacht, hält noch den alten Stapel und findet dort nichts
//! mehr zu tun: So kann er den nächsten nicht stören. Erst kommen alle Teile von gate/up, dann die von down; ein Teil von down
//! wartet auf das gate/up seines Experten. Weil Teile der Reihe nach vergeben werden, rechnet daran dann schon jemand.
//! Das Ergebnis hängt nicht von der Zahl der Worker ab: Jede Ausgabezeile rechnet genau einer.
use crate::{kernel::{self, Fmt, Tables}, nano};
use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Welche Experten ein Stapel rechnet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    /// 2560 → 640 → 2560, Formate von gate/up und down.
    Flash(Fmt, Fmt),
    /// 768 → 4096 → 768 in MXFP4. `Job::gate` ist leer. Eingaben verschränkt (`nano::turn`), Ausgaben in normaler Folge.
    Nano,
    /// Wie `Nano`, `Job::down` spaltenweise aus `nano::by_columns`.
    NanoColumns,
}

/// Maße: Breite außen und innen, Teile der ersten und zweiten Hälfte.
struct Dims { k: usize, n: usize, gu: usize, dn: usize }

impl Model {
    fn dims(self) -> Dims {
        match self {
            Model::Flash(..) => Dims { k: kernel::K, n: kernel::N, gu: 20, dn: 20 },
            Model::Nano => Dims { k: nano::K, n: nano::N, gu: 32, dn: 32 },
            Model::NanoColumns => Dims { k: nano::K, n: nano::N, gu: 32, dn: 12 },
        }
    }
    /// Bytes von gate, up und down.
    pub fn bytes(self) -> [usize; 3] {
        match self {
            Model::Flash(g, d) => { let u = kernel::N * g.row(kernel::K); [u, u, kernel::K * d.row(kernel::N)] }
            Model::Nano | Model::NanoColumns => [0, nano::BYTES, nano::BYTES],
        }
    }
}

/// Ein Experte und die Token, die ihn nehmen.
pub struct Job<'a> { pub gate: &'a [u8], pub up: &'a [u8], pub down: &'a [u8], pub x: &'a [&'a [f32]], /** [Token][Breite] */ pub out: &'a mut [f32] }

struct Raw { gate: *const [u8], up: *const [u8], down: *const [u8], x: Vec<*const [f32]>, out: *mut f32, mid: *mut f32, left: AtomicUsize }

struct Batch { model: Model, tables: Arc<(Tables, [f32; 256])>, jobs: Vec<Raw>, _mid: Vec<f32>, next: AtomicUsize, done: AtomicUsize, failed: AtomicBool }
// Zeiger: Der Aufrufer hält die Puffer bis `finish`, jeder Teil schreibt eigene Zeilen.
unsafe impl Send for Batch {}
unsafe impl Sync for Batch {}

impl Batch {
    fn parts(&self) -> usize { let d = self.model.dims(); self.jobs.len() * (d.gu + d.dn) }

    /// Teile rechnen, bis keiner mehr frei ist.
    fn drain(&self) {
        let Dims { gu, dn, .. } = self.model.dims();
        loop {
            let i = self.next.fetch_add(1, Relaxed);
            if i >= self.parts() { return; }
            let first = self.jobs.len() * gu;
            let job = &self.jobs[if i < first { i / gu } else { (i - first) / dn }];
            if i >= first { while job.left.load(Acquire) != 0 { spin_loop(); } }
            let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                if i < first { self.gate_up(job, i % gu) } else { self.down(job, (i - first) % dn) }
            }));
            if ok.is_err() { self.failed.store(true, Relaxed); }
            if i < first { job.left.fetch_sub(1, Release); }
            self.done.fetch_add(1, Release);
        }
    }

    unsafe fn gate_up(&self, j: &Raw, part: usize) {
        let d = self.model.dims();
        let rows = d.n / d.gu;
        unsafe {
            let x: Vec<&[f32]> = j.x.iter().map(|x| &**x).collect();
            let mut mid: Vec<&mut [f32]> = (0..x.len()).map(|t| std::slice::from_raw_parts_mut(j.mid.add(t * d.n + part * rows), rows)).collect();
            match self.model {
                Model::Flash(f, _) => kernel::gate_up(f, &*j.gate, &*j.up, &self.tables.0, &x, part * rows, &mut mid),
                Model::Nano | Model::NanoColumns => nano::up(&*j.up, &self.tables.1, &x, part * rows, &mut mid),
            }
        }
    }

    unsafe fn down(&self, j: &Raw, part: usize) {
        let d = self.model.dims();
        let rows = d.k / d.dn;
        unsafe {
            let tokens = j.x.len();
            let mid = std::slice::from_raw_parts(j.mid, tokens * d.n);
            let mut out: Vec<&mut [f32]> = (0..tokens).map(|t| std::slice::from_raw_parts_mut(j.out.add(t * d.k + part * rows), rows)).collect();
            match self.model {
                Model::Flash(_, f) => {
                    let mut m = mid.to_vec();
                    if f == Fmt::Iq4Nl { kernel::swap_nl(&mut m); }
                    kernel::down(f, &*j.down, &self.tables.0, &m.chunks_exact(d.n).collect::<Vec<_>>(), part * rows, &mut out);
                }
                Model::Nano => nano::down(&*j.down, &self.tables.1, &mid.chunks_exact(d.n).collect::<Vec<_>>(), part * rows, &mut out),
                Model::NanoColumns => nano::down_columns(&*j.down, &self.tables.1, &mid.chunks_exact(d.n).collect::<Vec<_>>(), part * rows, &mut out),
            }
        }
    }
}

struct Shared { batch: Mutex<Option<Arc<Batch>>>, wake: Condvar, epoch: AtomicU64, stop: AtomicBool, spin: Duration }

pub struct Pool { shared: Arc<Shared>, threads: Vec<JoinHandle<()>>, tables: Arc<(Tables, [f32; 256])> }

impl Pool {
    /// Ein Worker je Eintrag von `cpus`, dort festgebunden. `spin`: so lange wartet ein Worker wach auf den nächsten Stapel, dann schläft er.
    pub fn new(cpus: &[usize], iq: &[u8], spin: Duration) -> std::io::Result<Pool> {
        if !kernel::supported() { return Err(std::io::Error::other("CPU ohne AVX2, FMA oder F16C")); }
        let shared = Arc::new(Shared { batch: Mutex::new(None), wake: Condvar::new(), epoch: AtomicU64::new(0), stop: AtomicBool::new(false), spin });
        let mut pool = Pool { shared, threads: Vec::new(), tables: Arc::new((Tables::new(iq), nano::scales())) };
        for &cpu in cpus {
            let s = pool.shared.clone();
            pool.threads.push(std::thread::Builder::new().name(format!("experte-{cpu}")).spawn(move || { pin(cpu); worker(&s) })?);
        }
        Ok(pool)
    }

    pub fn workers(&self) -> usize { self.threads.len() }

    /// Stapel rechnen und warten; der Aufrufer rechnet mit.
    pub fn run(&mut self, model: Model, jobs: &mut [Job]) { unsafe { self.start(model, jobs) }.finish().unwrap(); }

    /// Stapel an die Worker geben und sofort zurückkehren.
    ///
    /// # Safety
    /// Alle Puffer der `jobs` bleiben gültig und unberührt, bis `finish` zurück ist oder `Running` verworfen wurde. Bis dahin beginnt
    /// kein weiterer Stapel.
    pub unsafe fn start(&self, model: Model, jobs: &mut [Job]) -> Running {
        if let Model::Flash(g, d) = model { assert!(!g.is_down() && d.is_down()); }
        let (Dims { k, n, gu, .. }, size) = (model.dims(), model.bytes());
        let tokens: usize = jobs.iter().map(|j| j.x.len()).sum();
        let mut mid = vec![0f32; tokens * n];
        let (base, mut at) = (mid.as_mut_ptr(), 0);
        let jobs = jobs.iter_mut().map(|j| {
            assert!(!j.x.is_empty() && j.x.iter().all(|x| x.len() == k) && j.out.len() == j.x.len() * k);
            assert!(j.gate.len() >= size[0] && j.up.len() >= size[1] && j.down.len() >= size[2]);
            let mid = unsafe { base.add(at * n) };
            at += j.x.len();
            Raw { gate: j.gate, up: j.up, down: j.down, x: j.x.iter().map(|x| *x as *const [f32]).collect(), out: j.out.as_mut_ptr(), mid, left: AtomicUsize::new(gu) }
        }).collect();
        let b = Arc::new(Batch { model, tables: self.tables.clone(), jobs, _mid: mid, next: AtomicUsize::new(0), done: AtomicUsize::new(0), failed: AtomicBool::new(false) });
        // Beides unter der Sperre, sonst kann ein Worker zwischen Prüfen und Schlafen das Wecken verpassen.
        { let mut g = self.shared.batch.lock().unwrap(); *g = Some(b.clone()); self.shared.epoch.fetch_add(1, Release); }
        self.shared.wake.notify_all();
        Running { batch: b }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        { let _g = self.shared.batch.lock().unwrap(); self.shared.stop.store(true, Release); self.shared.epoch.fetch_add(1, Release); }
        self.shared.wake.notify_all();
        for t in self.threads.drain(..) { let _ = t.join(); }
    }
}

/// Ein laufender Stapel. Wer ihn verwirft, wartet auch.
pub struct Running { batch: Arc<Batch> }

impl Running {
    pub fn done(&self) -> bool { self.batch.done.load(Acquire) == self.batch.parts() }
    /// Rechnet mit, bis der Stapel fertig ist.
    pub fn finish(self) -> Result<(), &'static str> {
        self.wait();
        if self.batch.failed.load(Relaxed) { Err("Experte auf der CPU abgebrochen") } else { Ok(()) }
    }
    fn wait(&self) { self.batch.drain(); while !self.done() { spin_loop(); } }
}
impl Drop for Running { fn drop(&mut self) { self.wait(); } }

fn worker(s: &Shared) {
    let mut seen = 0;
    loop {
        let t0 = Instant::now();
        while s.epoch.load(Acquire) == seen && t0.elapsed() < s.spin { for _ in 0..32 { spin_loop(); } }
        let batch = {
            let mut g = s.batch.lock().unwrap();
            while s.epoch.load(Acquire) == seen { g = s.wake.wait(g).unwrap(); }
            if s.stop.load(Acquire) { return; }
            seen = s.epoch.load(Acquire);
            g.clone()
        };
        if let Some(b) = batch { b.drain(); }
    }
}

fn pin(cpu: usize) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, size_of_val(&set), &set);
    }
}

/// Je physischem Kern ein logischer Prozessor, schnelle Kerne zuerst. Der erste gehört dem Aufrufer.
pub fn physical_cores() -> Vec<usize> {
    let read = |p: String| std::fs::read_to_string(p).unwrap_or_default();
    let list = |s: &str| -> Vec<usize> {
        s.trim().split(',').filter_map(|r| { let (a, b) = r.split_once('-').unwrap_or((r, r)); Some(a.parse().ok()?..=b.parse::<usize>().ok()?) }).flatten().collect()
    };
    let n = std::thread::available_parallelism().map_or(1, |n| n.get());
    let mut all = list(&read("/sys/devices/cpu_core/cpus".into()));
    all.extend(list(&read("/sys/devices/cpu_atom/cpus".into())));
    if all.is_empty() { all = (0..n).collect(); }
    all.retain(|c| list(&read(format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list"))).first().is_none_or(|f| f == c));
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{K, N};
    const GUS: [Fmt; 5] = [Fmt::Iq2Xxs, Fmt::Iq2Xs, Fmt::Iq2S, Fmt::Iq3Xxs, Fmt::Iq3S];

    fn noise(n: usize, mut s: u64) -> Vec<u8> { (0..n).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 56) as u8 }).collect() }
    /// Zufällige Gewichte mit festem Blockfaktor 2^-6.
    fn weights(f: Fmt, rows: usize, k: usize, seed: u64) -> Vec<u8> {
        let mut w = noise(rows * f.row(k), seed);
        let block = match f { Fmt::Q2 | Fmt::Iq4Nl => 18, _ => f.row(256) };
        for b in w.chunks_exact_mut(block) { b[..2].copy_from_slice(&0x2400u16.to_le_bytes()); }
        w
    }

    /// Gleiche Bits für jede Zahl von Workern, und für jedes Token allein wie neben anderen.
    #[test]
    fn result_does_not_depend_on_workers_or_neighbours() {
        // Dieselben Raster wie im Betrieb braucht dieser Test nicht, nur kleine Beträge.
        let iq: Vec<u8> = noise(33920, 9).iter().map(|b| b & 63).collect();
        let x: Vec<Vec<f32>> = (0..4).map(|t| noise(K, 100 + t).iter().map(|b| (*b as f32 - 127.5) / 64.0).collect()).collect();
        let xs: Vec<&[f32]> = x.iter().map(|x| &x[..]).collect();
        for (i, gu) in GUS.into_iter().enumerate() {
            let dn = [Fmt::Q2, Fmt::Iq4Nl][i % 2];
            let w: Vec<[Vec<u8>; 3]> = (0..3).map(|e| [weights(gu, N, K, e), weights(gu, N, K, e + 10), weights(dn, K, N, e + 20)]).collect();
            let calc = |pool: &mut Pool, xs: &[&[f32]]| {
                let mut out = vec![vec![0f32; xs.len() * K]; 3];
                let mut jobs: Vec<Job> = w.iter().zip(&mut out).map(|(w, out)| Job { gate: &w[0], up: &w[1], down: &w[2], x: xs, out }).collect();
                pool.run(Model::Flash(gu, dn), &mut jobs);
                out.iter().map(|o| o.iter().map(|v| v.to_bits()).collect::<Vec<_>>()).collect::<Vec<_>>()
            };
            let mut one = Pool::new(&[], &iq, Duration::ZERO).unwrap();
            let want = calc(&mut one, &xs);
            assert!(want[0].iter().all(|b| f32::from_bits(*b).is_finite()) && want[0].iter().any(|b| *b != 0));
            for spin in [Duration::ZERO, Duration::from_millis(1)] {
                let mut p = Pool::new(&[1, 2, 3], &iq, spin).unwrap();
                for _ in 0..3 { assert!(calc(&mut p, &xs) == want, "{gu:?}/{dn:?}: Worker ändern das Ergebnis"); }
            }
            for t in 0..4 {
                let alone = calc(&mut one, &xs[t..=t]);
                for e in 0..3 { assert!(alone[e] == want[e][t * K..(t + 1) * K], "{gu:?}/{dn:?}: Token {t} allein"); }
            }
        }
    }

    /// Dasselbe für Nano.
    #[test]
    fn nano_does_not_depend_on_workers_or_neighbours() { for m in [Model::Nano, Model::NanoColumns] { nano_alone(m); } }
    fn nano_alone(model: Model) {
        let iq = vec![1u8; 33920];
        let half = nano::N * nano::K / 2;
        let w: Vec<[Vec<u8>; 2]> = (0..3).map(|e| [e, e + 9].map(|s| {
            let mut w = noise(nano::BYTES, s);
            w[half..].iter_mut().for_each(|e| *e = 118 + *e % 8);
            if s < 9 || model == Model::Nano { return w; }
            let mut c = vec![0; nano::BYTES];
            nano::by_columns(&w, &mut c);
            c
        })).collect();
        let x: Vec<Vec<f32>> = (0..6).map(|t| noise(nano::K, 50 + t).iter().map(|b| (*b as f32 - 127.5) / 64.0).collect()).collect();
        let xs: Vec<&[f32]> = x.iter().map(|x| &x[..]).collect();
        let calc = |pool: &mut Pool, xs: &[&[f32]]| {
            let mut out = vec![vec![0f32; xs.len() * nano::K]; 3];
            let mut jobs: Vec<Job> = w.iter().zip(&mut out).map(|(w, out)| Job { gate: &[], up: &w[0], down: &w[1], x: xs, out }).collect();
            pool.run(model, &mut jobs);
            out.iter().map(|o| o.iter().map(|v| v.to_bits()).collect::<Vec<_>>()).collect::<Vec<_>>()
        };
        let mut one = Pool::new(&[], &iq, Duration::ZERO).unwrap();
        let want = calc(&mut one, &xs);
        assert!(want.iter().flatten().all(|b| f32::from_bits(*b).is_finite()) && want[0].iter().any(|b| *b != 0));
        let mut p = Pool::new(&[1, 2, 3], &iq, Duration::from_millis(1)).unwrap();
        for _ in 0..3 { assert!(calc(&mut p, &xs) == want); }
        for t in 0..6 {
            let alone = calc(&mut one, &xs[t..=t]);
            for e in 0..3 { assert!(alone[e] == want[e][t * nano::K..(t + 1) * nano::K]); }
        }
    }

    #[test]
    fn one_cpu_per_core() {
        let c = physical_cores();
        let mut d = c.clone();
        d.sort();
        d.dedup();
        assert!(!c.is_empty() && c.len() == d.len());
    }
}

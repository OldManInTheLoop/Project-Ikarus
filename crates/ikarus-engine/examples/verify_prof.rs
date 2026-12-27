//! Mehrkosten des Prüfschritts: step(T) (Greedy, nur letzte Zeile) gegen verify(T) + accept(T) derselben Länge,
//! Kontext <ctx> Zufallstoken, Option B, Decode. Mit `mtp` zusätzlich MTP an (MTP-KV wird mitgeschrieben).
//! MTP_PROFILE=1: Profil je Abschnitt (mit Sync, nur zur Zerlegung). Aufruf: verify_prof <gguf> <ctx> <T,T,..> [mtp]
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
use std::collections::BTreeMap;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ctx: usize = a[2].parse().unwrap();
    let ts: Vec<usize> = a[3].split(',').map(|s| s.parse().unwrap()).collect();
    let mtp = a.get(4).is_some_and(|s| s == "mtp");
    let prof = std::env::var_os("MTP_PROFILE").is_some();
    let reps = 14;
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let mut e = Engine::new(&m, 512, ctx + 2 * reps * ts.iter().sum::<usize>() + 64, Mode::Fast).expect("Engine");
    if mtp { e.mtp_enable().unwrap(); }
    let mut s = 0x2545_f491_4f6c_dd1du64;
    let mut id = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; 1000 + (s % 120_000) as u32 };
    let ids: Vec<u32> = (0..ctx).map(|_| id()).collect();
    e.step(&mut ring, &ids, true).unwrap();
    e.mode = Mode::Decode;
    e.greedy = true;
    let med = |v: &mut Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    for &t in &ts {
        let (mut vs, mut vv, mut ps, mut pv) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut fs, mut fv): (BTreeMap<&str, f64>, BTreeMap<&str, f64>) = Default::default();
        for i in 0..reps {
            let rows: Vec<u32> = (0..t).map(|_| id()).collect();
            if prof && i >= 2 { e.profile = Some(Default::default()); }
            let t0 = std::time::Instant::now();
            e.step(&mut ring, &rows, true).unwrap();
            let d = t0.elapsed().as_secs_f64() * 1e3;
            if let Some(p) = e.profile.take() { for (k, v) in p { *fs.entry(k).or_default() += v; } }
            if i >= 2 { vs.push(d); ps.push(e.ple_s * 1e3); }
            let rows: Vec<u32> = (0..t).map(|_| id()).collect();
            if prof && i >= 2 { e.profile = Some(Default::default()); }
            let t0 = std::time::Instant::now();
            e.verify(&mut ring, &rows).unwrap();
            e.accept(t).unwrap();
            let d = t0.elapsed().as_secs_f64() * 1e3;
            if let Some(p) = e.profile.take() { for (k, v) in p { *fv.entry(k).or_default() += v; } }
            if i >= 2 { vv.push(d); pv.push(e.ple_s * 1e3); }
        }
        let n = vs.len() as f64;
        println!("T={t}{}: step {:.3} ms · verify+accept {:.3} ms · Mehrkosten {:.3} ms (PLE-Lesen seriell: step {:.3} / verify {:.3} ms)",
            if mtp { " mtp" } else { "" }, med(&mut vs), med(&mut vv), med(&mut vv) - med(&mut vs), med(&mut ps), med(&mut pv));
        if prof {
            let keys: std::collections::BTreeSet<&str> = fs.keys().chain(fv.keys()).copied().collect();
            for k in keys {
                let (a, b) = (fs.get(k).copied().unwrap_or(0.0) / n * 1e3, fv.get(k).copied().unwrap_or(0.0) / n * 1e3);
                if (b - a).abs() > 0.01 { println!("  {k:<22} step {a:.3} · verify {b:.3} · Δ {:+.3} ms", b - a); }
            }
        }
    }
}

//! Determinismus 32K (#212/#215): gleicher LCG-Prompt zweimal (mit reset), Prüfsummen von Mischer-Ausgabe und
//! HC-Strom nach jeder Schicht und jedem Abschnitt; meldet die erste abweichende Stelle.
//! Aufruf: det_check <gguf> <Tokens> <Abschnitt> [Läufe]. Option B wie engine_bench (IKARUS_OPTION_B=1).
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (n, chunk): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let runs: usize = a.get(4).map_or(2, |s| s.parse().unwrap());
    assert!(runs >= 2 && n > 0 && chunk > 0, "need two nonempty runs");
    let mut seed = 42u32;
    let ids: Vec<u32> = (0..n).map(|_| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); 1000 + seed % 30000 }).collect();
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = std::env::var_os("IKARUS_OPTION_B").is_some();
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let mut e = Engine::new(&m, chunk, n, Mode::Fast).expect("Engine");
    let mut all = Vec::new();
    for run in 0..runs {
        e.reset().unwrap();
        e.probe = Some(Vec::new());
        let cs: Vec<&[u32]> = ids.chunks(chunk).collect();
        let mut out = None;
        for (i, c) in cs.iter().enumerate() { out = e.step_next(&mut ring, c, cs.get(i + 1).copied(), i + 1 == cs.len()).unwrap(); }
        let lg = out.unwrap().logits;
        assert!(ikarus_engine::buf::finite_row(&lg));
        let top = (0..lg.len()).max_by(|&x, &y| lg[x].total_cmp(&lg[y])).unwrap();
        println!("Lauf {run}: Top-1 {top} ({:.5})", lg[top]);
        all.push((e.probe.take().unwrap(), lg));
    }
    let mut ok = true;
    for r in 1..runs {
        let (p0, l0) = (&all[0].0, &all[0].1);
        let (p1, l1) = (&all[r].0, &all[r].1);
        let same = ikarus_engine::buf::exact_row(l0, l1);
        println!("Lauf 0 gegen {r}: Logits {}", if same { "bitgleich" } else { "VERSCHIEDEN" });
        ok &= !p0.is_empty() && p0 == p1 && same;
        if p0.len() != p1.len() || p0.is_empty() {
            eprintln!("Ungültige Prüfsummenanzahl: {} / {}", p0.len(), p1.len());
            continue;
        }
        let first = p0.iter().zip(p1).position(|(x, y)| x != y);
        let diff = p0.iter().zip(p1).filter(|(x, y)| x != y).count();
        match first {
            None => println!("Lauf 0 gegen {r}: alle {} Prüfsummen gleich", p0.len()),
            Some(i) => {
                let (pos, ly, tag, _) = p0[i];
                println!("Lauf 0 gegen {r}: erste Abweichung bei Abschnitt ab Position {pos}, Schicht {ly}, {tag} ({diff}/{} Prüfsummen verschieden)", p0.len());
                let ds: Vec<_> = p0.iter().zip(p1).filter(|(x, y)| x != y && x.2 != "groups").take(6).map(|(x, _)| (x.0, x.1, x.2)).collect();
                println!("   erste Abweichungen ohne groups (ungenutzte Plätze): {ds:?}");
                for k in i.saturating_sub(2)..(i + 4).min(p0.len()) { println!("   {:?}  {}", (p0[k].0, p0[k].1, p0[k].2), if p0[k] == p1[k] { "gleich" } else { "VERSCHIEDEN" }); }
            }
        }
    }
    if !ok { std::process::exit(1); }
}

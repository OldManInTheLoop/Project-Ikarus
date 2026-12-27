//! Einlesen eines langen Textes: Zeit und Prüfsummen der Gruppenwahl. Einmal ohne und einmal mit IKARUS_INDEX_FUSED=1 starten, die
//! Zeilen mit `Summe` müssen gleich sein. Nach den Zeitläufen folgt ein Durchgang mit Sonde, dort meldet die Engine auch die Zeilen auf
//! dem Rückweg, oder mit `phasen` einer, der die Zeit der Gruppenwahl und der Attention je 32K misst.
//! Aufruf: index_fused_check <gguf> <Token mit Komma getrennt> <Anzahl> [Zeitläufe] [phasen]
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n: usize = a[2].parse().unwrap();
    let ids: Vec<u32> = std::fs::read_to_string(&a[1]).unwrap().split(',').map(|v| v.trim().parse().unwrap()).take(n).collect();
    assert_eq!(ids.len(), n, "zu wenige Token");
    let mut o = LoadOptions::new(&a[0]);
    o.releasable_experts = true;
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let mut e = Engine::new_budgeted(&m, 4096, n.next_multiple_of(4096), Mode::Fast).expect("Engine");
    let runs = a.get(3).map_or(2, |v| v.parse::<usize>().unwrap());
    for run in 0..=runs {
        e.reset().unwrap();
        let phases = run == runs && a.get(4).is_some_and(|v| v == "phasen");
        e.probe = (run == runs && !phases).then(Vec::new);
        let mut part = std::time::Instant::now();
        let t = std::time::Instant::now();
        let mut out = None;
        let parts: Vec<&[u32]> = ids.chunks(4096).collect();
        for (i, c) in parts.iter().enumerate() {
            if phases && i % 8 == 0 { e.profile = Some(Default::default()); }
            out = e.step_next(&mut ring, c, parts.get(i + 1).copied(), i + 1 == parts.len()).unwrap();
            if i % 8 == 7 || i + 1 == parts.len() {
                let end = (i + 1) * 4;
                if run < runs { println!("Lauf {run} bis {end}K: {:.3} s", part.elapsed().as_secs_f64()); }
                if let Some(p) = e.profile.take() {
                    println!("Phasen bis {end}K:{}", p.iter().filter(|(k, _)| k.starts_with("  davon") || ["indexer", "attention"].contains(k)).map(|(k, v)| format!(" {} {v:.3}", k.trim().trim_start_matches("davon "))).collect::<String>());
                }
                part = std::time::Instant::now();
            }
        }
        let h = out.unwrap().logits.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, v| (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3));
        if run < runs { println!("Lauf {run}: {:.3} s", t.elapsed().as_secs_f64()); }
        println!("Summe Logits {h:016x}");
    }
    // `groups` enthält auch ungenutzte Plätze, deren Inhalt zählt nicht.
    for (at, layer, tag, h) in e.probe.take().unwrap_or_default() {
        if tag != "groups" && (tag.starts_with("groups") || tag == "counts" || tag == "attention") { println!("Summe {at} {layer} {tag} {h:016x}"); }
    }
}

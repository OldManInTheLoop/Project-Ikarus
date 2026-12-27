//! Prüft das PLE-Vorlesen mit Schlüssel (Kontext, ids), `resume_at` und die Replay-Reihenfolge.
//! Aufruf: ple_resume_check <gguf> [Abschnitt, Standard 256]. Option B über IKARUS_OPTION_B.
//!
//! A, B: zwei LCG-Abschnitte; X: zwei andere Token. Alle Vergleiche bitgleich auf den Logits der letzten Position.
//! 1. Referenz R: A, resume_at(|A|, X), B seriell gelesen.
//! 2. Fehlerfall: A mit vorgelesenem B (Kontext A), dann resume_at(|A|, X), B → muss neu lesen und R treffen.
//! 3. Wirksamkeit: A, B im echten Kontext (seriell) muss von R abweichen, sonst prüft 2 nichts.
//! 5. Kette A→B mit Vorlesen = 3; dasselbe mit Replay = 3.
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(2).map_or(256, |v| v.parse().unwrap());
    let mut seed = 42u32;
    let mut lcg = |k: usize| -> Vec<u32> { (0..k).map(|_| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); 1000 + seed % 30000 }).collect() };
    let (ta, tb, tx) = (lcg(n), lcg(n), vec![777u32, 4242]);
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = std::env::var_os("IKARUS_OPTION_B").is_some();
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let mut e = Engine::new(&m, n, 2 * n, Mode::Fast).expect("Engine");
    let mut bad = 0;
    let mut check = |name: &str, ok: bool| { println!("{} {name}", if ok { "ok    " } else { "FEHLER" }); if !ok { bad += 1; } };

    // 1. Referenz
    e.reset().unwrap();
    e.step(&mut ring, &ta, false).unwrap();
    e.resume_at(n, &tx, 0).unwrap();
    let r = e.step(&mut ring, &tb, true).unwrap().unwrap().logits;

    // 2. Fehlerfall: vorgelesener Puffer mit falschem Kontext
    e.reset().unwrap();
    e.step_next(&mut ring, &ta, Some(&tb), false).unwrap();
    e.resume_at(n, &tx, 0).unwrap();
    let r2 = e.step(&mut ring, &tb, true).unwrap().unwrap().logits;
    check("anderer Kontext, gleiche ids: neu gelesen, bitgleich zu R", ikarus_engine::buf::exact_row(&r2, &r));

    // 3. echter Kontext seriell
    e.reset().unwrap();
    e.step(&mut ring, &ta, false).unwrap();
    let c = e.step(&mut ring, &tb, true).unwrap().unwrap().logits;
    let d = ikarus_engine::buf::max_error(&c, &r);
    println!("       Kontext X statt A ändert die Logits um max |Δ| {d:.3e}");
    check("Test ist wirksam (Kontext ändert das Ergebnis)", d.is_finite() && d > 0.0);

    // 5. Kette mit Vorlesen und mit Replay
    e.reset().unwrap();
    e.step_next(&mut ring, &ta, Some(&tb), false).unwrap();
    let c5 = e.step(&mut ring, &tb, true).unwrap().unwrap().logits;
    check("Kette A→B mit Vorlesen bitgleich zu seriell", ikarus_engine::buf::exact_row(&c5, &c));
    e.replay = true;
    e.reset().unwrap();
    e.step_next(&mut ring, &ta, Some(&tb), false).unwrap();
    let c6 = e.step(&mut ring, &tb, true).unwrap().unwrap().logits;
    e.replay = false;
    check("Kette A→B mit Replay + Vorlesen bitgleich zu seriell", ikarus_engine::buf::exact_row(&c6, &c));

    // 6. resume_at: Grenzen für den Kontext (#266)
    e.reset().unwrap();
    check("resume_at(0, []) erlaubt", e.resume_at(0, &[], 0).is_ok());
    check("resume_at(1, []) abgelehnt", e.resume_at(1, &[], 0).is_err());
    check("resume_at(1, [t]) erlaubt", e.resume_at(1, &tx[..1], 0).is_ok());
    check("resume_at(2, [t]) abgelehnt", e.resume_at(2, &tx[..1], 0).is_err());
    check("resume_at(2, [t, t]) erlaubt", e.resume_at(2, &tx, 0).is_ok());

    // 7. simulierter Lesefehler beim Vorlesen, mit Replay (Liste schon abgeschickt): Schritt gilt, Zustand konsistent
    for replay in [false, true] {
        e.replay = replay;
        e.reset().unwrap();
        let err0 = e.ple_prefetch_errors;
        e.ple_fail_after = Some(1); // A liest seriell (1), das Vorlesen von B scheitert
        let ok_a = e.step_next(&mut ring, &ta, Some(&tb), false).is_ok();
        let c7 = e.step(&mut ring, &tb, true).unwrap().unwrap().logits;
        // Den Fehler des Lese-Threads bemerkt erst der Schritt, der die Zeilen braucht.
        check(&format!("Replay {replay}: Lesefehler beim Vorlesen bricht A nicht ab"), ok_a && e.ple_prefetch_errors == err0 + 1);
        check(&format!("Replay {replay}: B danach seriell, bitgleich zu seriell"), ikarus_engine::buf::exact_row(&c7, &c));
        // Fehler beim Lesen neben Schicht 0: Der Schritt scheitert, die Folge beginnt neu, die Engine bleibt nutzbar
        e.reset().unwrap();
        e.ple_fail_after = Some(0);
        check(&format!("Replay {replay}: serieller Lesefehler wird gemeldet"), e.step(&mut ring, &ta, false).is_err());
        e.reset().unwrap();
        e.step(&mut ring, &ta, false).unwrap();
        let c8 = e.step(&mut ring, &tb, true).unwrap().unwrap().logits;
        check(&format!("Replay {replay}: danach wieder bitgleich"), ikarus_engine::buf::exact_row(&c8, &c));
    }
    e.replay = false;

    // 8. Lesefehler im Prüfschritt, nachdem Schicht 0 schon rechnet: verify meldet ihn, danach gleiche Zeilen wie ohne Fehler
    let mut runs = Vec::new();
    for fail in [false, true] {
        e.reset().unwrap();
        e.mode = Mode::Fast;
        e.step(&mut ring, &ta, true).unwrap();
        e.mode = Mode::Decode;
        e.verify_logits = true;
        if fail {
            e.ple_fail_after = Some(0);
            check("Prüfschritt: Lesefehler wird gemeldet", e.verify(&mut ring, &tb[..4]).is_err() && !e.verify_open());
        }
        e.verify(&mut ring, &tb[..4]).unwrap();
        let mut all = e.verify_logits_last().to_vec();
        e.accept(2).unwrap();
        e.verify(&mut ring, &tb[2..6]).unwrap();
        all.extend_from_slice(e.verify_logits_last());
        e.accept(4).unwrap();
        runs.push(all);
    }
    check("Prüfschritt: nach dem Lesefehler bitgleich", ikarus_engine::buf::exact_row(&runs[0], &runs[1]));

    println!("{}", if bad == 0 { "BESTANDEN" } else { "FEHLGESCHLAGEN" });
    if bad > 0 { std::process::exit(1); }
}

//! MTP M2: Prüfschritt mit Rücknahme gegen Einzelschritte. Referenz: Prompt + N Greedy-Einzelschritte (Logits je
//! Position). Danach derselbe Prompt mit `verify` über T Zeilen (letztes Token + Entwürfe aus der Referenzfolge, an
//! einer wechselnden Stelle absichtlich falsch) und `accept(a + 1)`. Erwartet: jede übernommene Zeile hat dieselbe
//! Top-1 und dieselben Logits wie der Einzelschritt; die erzeugte Folge ist gleich.
//! Aufruf: verify_check <gguf> [N] [T] [ids,kommagetrennt]
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};

fn argmax(v: &[f32]) -> u32 {
    assert!(ikarus_engine::buf::finite_row(v));
    let mut b = 0;
    for i in 1..v.len() { if v[i] > v[b] { b = i; } }
    b as u32
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a.get(2).map_or(48, |s| s.parse().unwrap());
    let t: usize = a.get(3).map_or(4, |s| s.parse().unwrap());
    let prompt: Vec<u32> = a.get(4).map_or(vec![760, 6511, 314, 9338, 369], |s| s.split(',').map(|x| x.parse().unwrap()).collect());
    assert!(!prompt.is_empty() && (2..=ikarus_engine::engine::VERIFY_MAX).contains(&t) && n > t,
        "verify requires a nonempty prompt, T in 2..=8 and N > T");
    let mut o = LoadOptions::new(&a[1]);
    o.langfix = std::env::var_os("IKARUS_LANGFIX").map(Into::into);
    o.releasable_experts = true;
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let mut e = Engine::new(&m, 512, prompt.len() + n + 16, Mode::Fast).expect("Engine");

    // Referenz: Einzelschritte. seq[k] = Token an Position k; reflog[p] = Logits nach Token an Position p.
    let out = e.step(&mut ring, &prompt, true).unwrap().unwrap();
    let p0 = prompt.len() - 1;
    let mut seq = prompt.clone();
    let mut reflog: Vec<Vec<f32>> = vec![Vec::new(); prompt.len() + n + 1];
    reflog[p0] = out.logits;
    e.mode = Mode::Decode;
    for k in 0..n {
        let tok = argmax(&reflog[p0 + k]);
        seq.push(tok);
        let o = e.step(&mut ring, &[tok], true).unwrap().unwrap();
        reflog[p0 + k + 1] = o.logits;
    }

    // Prüfschritte.
    e.reset().unwrap();
    e.mode = Mode::Fast;
    e.step(&mut ring, &prompt, true).unwrap();
    e.mode = Mode::Decode;
    e.verify_logits = std::env::var_os("VERIFY_NO_LOGITS").is_none();
    let mut pos = p0 + 1; // nächste zu prüfende Position (Token seq[pos] ist das letzte bestätigte)
    let mut last = argmax(&reflog[p0]);
    let (mut steps, mut rows, mut accepted, mut bit_rows, mut maxd, mut bad) = (0usize, 0usize, 0usize, 0usize, 0f32, 0usize);
    let mut rejected_steps = 0usize;
    let (mut tv, mut ta, mut ta_rej) = (Vec::new(), Vec::new(), Vec::new());
    while pos + t <= p0 + n {
        // Entwürfe: richtige Folgetoken, einer (wechselnde Stelle, jeder 2. Schritt) falsch.
        let mut ids = vec![last];
        ids.extend_from_slice(&seq[pos + 1..pos + t]);
        if steps % 2 == 1 { let j = 1 + (steps / 2) % (t - 1); ids[j] = ids[j].wrapping_add(17) % 200_000; }
        let t0 = std::time::Instant::now();
        let top = e.verify(&mut ring, &ids).unwrap();
        tv.push(t0.elapsed().as_secs_f64() * 1e3);
        let lg = e.verify_logits_last().to_vec();
        let v = reflog[p0].len();
        assert_eq!(top.len(), t);
        assert!(top.iter().all(|&(id, score)| (id as usize) < v && score.is_finite()));
        if e.verify_logits {
            assert_eq!(lg.len(), t * v);
            assert!(ikarus_engine::buf::finite_row(&lg));
        } else {
            assert!(lg.is_empty());
        }
        // Annahme: Zeile i sagt das Token an pos+i+1 voraus; Entwurf ids[i+1] wird angenommen, wenn gleich.
        let mut acc = 0;
        while acc + 1 < t && top[acc].0 == ids[acc + 1] { acc += 1; }
        let keep = acc + 1;
        for i in 0..keep {
            if lg.is_empty() { if top[i].0 != argmax(&reflog[pos + i]) { bad += 1; } continue; }
            let rl = &reflog[pos + i];
            let row = &lg[i * v..(i + 1) * v];
            let d = ikarus_engine::buf::max_error(row, rl);
            maxd = maxd.max(d);
            if ikarus_engine::buf::exact_row(row, rl) { bit_rows += 1; }
            if top[i].0 != argmax(rl) { bad += 1; }
        }
        let t1 = std::time::Instant::now();
        e.accept(keep).unwrap();
        let dt = t1.elapsed().as_secs_f64() * 1e3;
        if keep < t { ta_rej.push(dt); } else { ta.push(dt); }
        if keep < t { rejected_steps += 1; }
        steps += 1; rows += t; accepted += keep;
        last = top[acc].0;
        pos += keep;
        if last != seq[pos] { bad += 1; println!("Folge weicht ab bei Position {pos}: {} statt {}", last, seq[pos]); break; }
    }
    println!("T={t}: {steps} Prüfschritte ({rejected_steps} mit Ablehnung), {accepted} übernommene Zeilen von {rows}");
    if e.verify_logits {
        println!("Übernommene Zeilen: {bit_rows}/{accepted} bitgleich zum Einzelschritt, max |ΔLogit| {maxd:.3e}, Top-1-Abweichungen {bad}");
    } else {
        println!("Nur Top-1 geprüft, keine Logit-Parität. Abweichungen: {bad}");
    }
    let med = |v: &mut Vec<f64>| if v.is_empty() { f64::NAN } else { v.sort_by(f64::total_cmp); v[v.len() / 2] };
    println!("Zeiten (verify_logits={}): verify Median {:.2} ms · accept voll {:.3} ms · accept mit Rücknahme {:.2} ms", e.verify_logits, med(&mut tv), med(&mut ta), med(&mut ta_rej));
    let ok = passed(e.verify_logits, accepted, bit_rows, bad);
    println!("{}", if ok { "BESTANDEN" } else { "FEHLGESCHLAGEN" });
    if !ok { std::process::exit(1); }
}

fn passed(full: bool, accepted: usize, exact: usize, mismatches: usize) -> bool {
    accepted > 0 && mismatches == 0 && (!full || exact == accepted)
}

#[test]
fn matching_ids_do_not_certify_different_logits() {
    assert!(!passed(true, 2, 1, 0));
    assert!(!passed(false, 2, 0, 1));
    assert!(!passed(true, 0, 0, 0));
    assert!(passed(true, 2, 2, 0));
    assert!(passed(false, 2, 0, 0));
}

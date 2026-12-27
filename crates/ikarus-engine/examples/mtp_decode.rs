//! MTP M3 Ende-zu-Ende: Greedy-Decode ohne MTP (Referenz) gegen Draft (Block 40, K Entwürfe) + verify + accept.
//! Erwartet: gleiche Tokenfolge (keine Prüfung auf Logit-Bitgleichheit); gemessen: Annahme je Tiefe, ms je Token.
//! Option B (W4-Experten, Fast-Prefill, Decode). Aufruf: mtp_decode <gguf> <n> <K|auto> [ids,kommagetrennt]
//! Draft-Kopf: Vorgabe der Engine (MTP-PLAN 3d), `IKARUS_MTP_VOCAB=<Datei>|voll` ändert sie.
//! `auto`: adaptive Tiefe (M4, `MtpPolicy`), höchstens MTP_KMAX (Vorgabe 4) Entwürfe je Runde.
use ikarus_engine::{engine::{Engine, Mode}, mtp_policy::MtpPolicy};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};

fn argmax(v: &[f32]) -> u32 { assert!(ikarus_engine::buf::finite_row(v)); let mut b = 0; for i in 1..v.len() { if v[i] > v[b] { b = i; } } b as u32 }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a[2].parse().unwrap();
    let auto = a[3] == "auto";
    let k: usize = if auto { std::env::var("MTP_KMAX").ok().and_then(|v| v.parse().ok()).unwrap_or(4) } else { a[3].parse().unwrap() };
    let prompt: Vec<u32> = a.get(4).map_or(vec![760, 6511, 314, 9338, 369], |s| s.split(',').map(|x| x.parse().unwrap()).collect());
    assert!(n >= 2 && !prompt.is_empty() && (1..ikarus_engine::engine::VERIFY_MAX).contains(&k));
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let ctx = prompt.len() + n + 16;

    // Referenz: Greedy ohne MTP.
    let mut e = Engine::new(&m, 512, ctx, Mode::Fast).expect("Engine");
    let out = e.step(&mut ring, &prompt, true).unwrap().unwrap();
    let vocab = out.logits.len();
    let checked = |(id, score): (u32, f32)| {
        assert!((id as usize) < vocab && score.is_finite());
        id
    };
    let mut refs = vec![argmax(&out.logits)];
    e.mode = Mode::Decode;
    e.greedy = true;
    let t0 = std::time::Instant::now();
    while refs.len() < n {
        e.step(&mut ring, &[*refs.last().unwrap()], true).unwrap();
        refs.push(checked(e.top1.unwrap()));
    }
    let t_ref = t0.elapsed().as_secs_f64() / (n - 1) as f64;
    // MTP (dieselbe Engine: Option B gibt die GGUF-Experten frei, eine zweite Engine könnte sie nicht umpacken).
    e.reset().unwrap();
    e.greedy = false;
    e.mode = Mode::Fast;
    e.mtp_enable().unwrap();
    // Draft-Kopf: Vorgabe der Engine (en + de), IKARUS_MTP_VOCAB=<Datei>|voll ändert sie.
    println!("Draft-Kopf: {}", e.mtp_draft_rows().map_or("ganzes Vokabular".into(), |n| format!("{n} Token")));
    let prof = std::env::var_os("MTP_PROFILE").is_some();
    let mut psum: std::collections::BTreeMap<&'static str, f64> = Default::default();
    let mut pcells = 0usize;
    let out = e.step(&mut ring, &prompt, true).unwrap().unwrap();
    let mut toks = vec![argmax(&out.logits)];
    e.mode = Mode::Decode;
    let (mut steps, mut acc_at) = (0usize, vec![0usize; k + 1]);
    let (mut td, mut tv, mut ta) = (0f64, 0f64, 0f64);
    let mut pol = MtpPolicy::new(k, &[8.7, 11.9, 13.0, 14.4], if e.mtp_draft_rows().is_some() { 0.6 } else { 1.2 });
    let (mut ks, mut ts) = (vec![0usize; k + 1], vec![0usize; k + 2]);
    e.greedy = true;
    let t0 = std::time::Instant::now();
    while toks.len() < n {
        let t = *toks.last().unwrap();
        if auto {
            let kk = pol.depth().min(n - toks.len());
            ks[kk] += 1;
            if kk == 0 {
                let s0 = std::time::Instant::now();
                e.step(&mut ring, &[t], true).unwrap();
                toks.push(checked(e.top1.unwrap()));
                let ms = s0.elapsed().as_secs_f64();
                tv += ms;
                pol.observe(&[], 1, 0, ms * 1e3, None);
                ts[1] += 1; steps += 1;
                continue;
            }
            let s0 = std::time::Instant::now();
            let d = e.draft(t, kk).unwrap();
            let s1 = std::time::Instant::now();
            let probs = e.draft_probs().to_vec();
            let tw = pol.window(&probs);
            ts[tw] += 1;
            let mut ids = vec![t];
            ids.extend(d[..tw - 1].iter().map(|x| x.0));
            let top = e.verify(&mut ring, &ids).unwrap();
            assert_eq!(top.len(), ids.len());
            for &pick in &top { checked(pick); }
            let mut acc = 0;
            while acc + 1 < tw && top[acc].0 == ids[acc + 1] { acc += 1; }
            e.accept(acc + 1).unwrap();
            let s3 = std::time::Instant::now();
            td += (s1 - s0).as_secs_f64(); tv += (s3 - s1).as_secs_f64();
            pol.observe(&probs[..tw - 1], tw, acc, (s3 - s1).as_secs_f64() * 1e3, Some((s1 - s0).as_secs_f64() * 1e3 / kk as f64));
            for x in &mut acc_at[..acc] { *x += 1; }
            toks.extend_from_slice(&ids[1..acc + 1]);
            toks.push(top[acc].0);
            steps += 1;
            continue;
        }
        let kk = k.min(n - toks.len()).max(1);
        let s0 = std::time::Instant::now();
        if prof { e.profile = Some(Default::default()); }
        let d = e.draft(t, kk).unwrap();
        if let Some(p) = e.profile.take() { for (k, v) in p { *psum.entry(k).or_default() += v; } pcells += kk; }
        let s1 = std::time::Instant::now();
        let mut ids = vec![t];
        ids.extend(d.iter().map(|x| x.0));
        let top = e.verify(&mut ring, &ids).unwrap();
        assert_eq!(top.len(), ids.len());
        for &pick in &top { checked(pick); }
        let s2 = std::time::Instant::now();
        let mut acc = 0;
        while acc + 1 < ids.len() && top[acc].0 == ids[acc + 1] { acc += 1; }
        e.accept(acc + 1).unwrap();
        let s3 = std::time::Instant::now();
        td += (s1 - s0).as_secs_f64(); tv += (s2 - s1).as_secs_f64(); ta += (s3 - s2).as_secs_f64();
        for x in &mut acc_at[..acc] { *x += 1; }
        toks.extend_from_slice(&ids[1..acc + 1]);
        toks.push(top[acc].0);
        steps += 1;
    }
    let t_mtp = t0.elapsed().as_secs_f64();
    toks.truncate(n);
    let ntok = (toks.len() - 1) as f64;
    let same = toks.iter().zip(&refs).take_while(|(x, y)| x == y).count();
    if auto {
        let acc: Vec<String> = pol.acceptance().iter().map(|x| format!("{x:.2}")).collect();
        println!("auto (Kmax {k}): Tiefe-Verteilung {ks:?}, Fenster T-Verteilung {:?}, gelernte Annahme je Tiefe [{}]", &ts[1..], acc.join(", "));
    }
    println!("K={k}: {steps} Runden, Token je Runde {:.2}; Annahme je Tiefe {:?} von {steps}", ntok / steps as f64, &acc_at[..k]);
    println!("ms je Token: ohne MTP {:.2} · mit MTP {:.2} (draft {:.2} · verify {:.2} · accept {:.2} ms je Runde)",
        t_ref * 1e3, t_mtp / ntok * 1e3, td / steps as f64 * 1e3, tv / steps as f64 * 1e3, ta / steps as f64 * 1e3);
    if prof {
        let tot: f64 = psum.values().sum();
        println!("Profil je Draft-Zelle (mit Sync je Abschnitt, {pcells} Zellen): gesamt {:.3} ms", tot / pcells as f64 * 1e3);
        for (k, v) in &psum { println!("  {k:<22} {:.3} ms", v / pcells as f64 * 1e3); }
    }
    println!("Folge gleich bis Token {same} von {n}: {}", if same == n { "BESTANDEN" } else { "ABWEICHUNG" });
    if same != n { std::process::exit(1); }
}

//! Qwen3.8-Flash-Next auf der Karte: Prompt in Abschnitten, dann Greedy-Schritte. Experten aus der RAM-Arena.
//! Aufruf: flash_check POOL_GIB ABSCHNITT SCHRITTE ID...   (IKARUS_GGUF)
//! IKARUS_PROBE_DIR=ORDNER legt je Schicht `mischer_y` und `hc` sowie `logits` ab (Vergleich mit `flash_reference`).
//! IKARUS_GEGENPROBE=1 rechnet dieselben Token noch einmal einzeln und vergleicht die Logits.
//! IKARUS_LETZTE=N,DATEI rechnet die letzten N Prompttoken einzeln und schreibt ihre Logits (f32) nach DATEI, sonst nichts.
//! IKARUS_PLE_FEHLER=1 lässt dabei den ersten Abschnitt einmal am PLE-Lesen scheitern und wiederholt ihn.
//! IKARUS_WARM=1 misst den Prompt erst beim zweiten Durchlauf, mit gefülltem Pool.
//! IKARUS_KURZ=8,16,32 misst kurze Folgeabschnitte dieser Längen, mit IKARUS_SPANNEN_PROMPT auch je Kernel.
//! IKARUS_VERIFY=T prüft T Zeilen je Schritt (Token der Greedy-Folge, jeder zweite Schritt mit einem falschen) gegen die Einzelschritte.
//! IKARUS_MTP=K,ORDNER lädt den MTP-Kopf und erzeugt dieselbe Folge mit höchstens K Entwürfen je Runde (IKARUS_MIN_P).
//! IKARUS_REIHE=K:P:NORM,... misst dazu mehrere Einstellungen nacheinander, je Datei in IKARUS_PROMPTS (Leerzeichen: Dateien, darin IDs).
//! IKARUS_DOPPELT=1 rechnet jeden MTP-Prüfschritt dreimal (`verify_abort` dazwischen): Beim zweiten und dritten Mal liegen alle
//! Experten im VRAM. Die Differenz sind die Kosten des Nachladens ohne Profiler, der dritte Lauf ist die Kontrolle.
//! IKARUS_SPANNEN=DATEI dazu: ein vierter Lauf mit Zeitstempeln der Karte, je Zeile Runde, Zeilen, Liste, Start, Ende, angehängt (ns), Name.
//! IKARUS_SPANNEN ohne IKARUS_DOPPELT: dieselben Zeilen für jede ganze Runde (Entwurf, Prüfschritt mit Nachladen, Übernehmen).
//! IKARUS_SPANNEN_PROMPT=DATEI: dieselben Zeitstempel für den Prompt, Datei neu geschrieben.
//! IKARUS_PROFIL=1 misst die Stufen des Prompts (Synchronisation je Stufe, dadurch insgesamt langsamer).
//! Mit einem Modell ohne Arena (Qwen4) dient dasselbe Programm als Kontrolle, POOL_GIB zählt dann nicht.
use ikarus_engine::engine::{Engine, Mode, Output};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
use std::{io::Write as _, time::Instant};

fn top(v: &[f32]) -> u32 {
    assert!(v.iter().all(|x| x.is_finite()), "Logits nicht endlich");
    (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b]).then(b.cmp(&a))).unwrap() as u32
}
fn med(v: &[f64]) -> f64 { let mut v = v.to_vec(); v.sort_by(f64::total_cmp); v.get(v.len() / 2).copied().unwrap_or(0.0) * 1e3 }

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let pool = (a[0].parse::<f64>().unwrap() * (1u64 << 30) as f64) as usize;
    let (chunk, steps): (usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    let ids: Vec<u32> = a[3..].iter().map(|s| s.parse().unwrap()).collect();
    let dir = std::env::var("IKARUS_PROBE_DIR").ok();
    let t = Instant::now();
    let mtp = std::env::var("IKARUS_MTP").ok().map(|v| { let (k, d) = v.split_once(',').unwrap(); (k.parse::<usize>().unwrap(), d.to_string()) });
    let mut lo = LoadOptions::new(std::env::var("IKARUS_GGUF").unwrap());
    lo.mtp_head = mtp.as_ref().map(|m| m.1.clone().into());
    let m = Model::load(&lo).expect("Modell");
    if let Some(off) = &m.offload {
        println!("geladen in {:.1} s: dicht {:.2} GiB VRAM, Arena {:.2} GiB RAM", t.elapsed().as_secs_f64(), off.dense_bytes() as f64 / (1u64 << 30) as f64, off.arena.bytes() as f64 / (1u64 << 30) as f64);
    }
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let ctx = std::env::var("IKARUS_CTX").map_or((ids.len() + steps + 16).max(4096), |v| v.parse().unwrap());
    let mut e = if m.offload.is_some() { Engine::new_offloaded(&m, chunk, ctx, || Ok(pool)) } else { Engine::new(&m, chunk, ctx, Mode::Decode) }.expect("Engine");
    if let Some(n) = e.pool_slots() { println!("Pool: {n} Experten je Schicht"); }
    if dir.is_some() { e.probe = Some(Vec::new()); }
    let run = |e: &mut Engine, ring: &mut PleUring, ids: &[u32], chunk: usize| -> Output {
        let mut out = None;
        let n = ids.len().div_ceil(chunk);
        for (i, c) in ids.chunks(chunk).enumerate() { out = e.step(ring, c, i + 1 == n).unwrap(); }
        out.unwrap()
    };
    if let Ok(v) = std::env::var("IKARUS_REIHE") {
        let mut routes = std::env::var("IKARUS_ROUTEN").ok().map(|f| std::io::BufWriter::new(std::fs::File::create(f).unwrap()));
        if routes.is_some() { e.log_routes(true); }
        for file in std::env::var("IKARUS_PROMPTS").unwrap().split_whitespace() {
            let ids: Vec<u32> = std::fs::read_to_string(file).unwrap().split_whitespace().map(|v| v.parse().unwrap()).collect();
            e.reset().unwrap();
            // Erster Lauf wärmt den Pool auf diesen Text, der zweite zählt.
            let (mut toks, mut single) = (Vec::new(), 0.0);
            // IKARUS_KALT=1: erst MTP auf frischem Text, die Einzelschritte danach nur zum Vergleich der Folge.
            let cold = std::env::var_os("IKARUS_KALT").is_some();
            if cold {
                let f: Vec<&str> = v.split(',').next().unwrap().split(':').collect();
                e.mtp_hnorm_stream = f[2] == "s";
                println!("== {file} kalt");
                speculate(&mut e, &mut ring, &ids, chunk, &vec![0; steps], 1.0, f[0].parse().unwrap(), f[1].parse().unwrap());
                if let Some(w) = &mut routes {
                    for (l, r) in e.log_routes(true) {
                        for v in [l as u32, r.len() as u32].iter().chain(&r) { std::io::Write::write_all(w, &v.to_le_bytes()).unwrap(); }
                    }
                }
                continue;
            }
            for _ in 0..2 {
                e.reset().unwrap();
                toks = vec![top(&run(&mut e, &mut ring, &ids, chunk).logits)];
                let t = Instant::now();
                while toks.len() < steps { let n = [*toks.last().unwrap()]; toks.push(top(&e.step(&mut ring, &n, true).unwrap().unwrap().logits)); }
                single = t.elapsed().as_secs_f64() * 1e3 / (steps - 1) as f64;
            }
            println!("== {file}: {} Prompttoken, einzeln {:.1} tok/s", ids.len(), 1e3 / single);
            for c in v.split(',') {
                let f: Vec<&str> = c.split(':').collect();
                e.mtp_hnorm_stream = f[2] == "s";
                println!("-- {c}");
                speculate(&mut e, &mut ring, &ids, chunk, &toks, single, f[0].parse().unwrap(), f[1].parse().unwrap());
            }
        }
        return;
    }
    if let Ok(v) = std::env::var("IKARUS_LETZTE") {
        let (n, file) = v.split_once(',').unwrap();
        let cut = ids.len() - n.parse::<usize>().unwrap();
        // Nach einem gescheiterten PLE-Zugriff beginnt die Folge neu, der Speicher der Bahn ist zurück.
        if std::env::var_os("IKARUS_PLE_FEHLER").is_some() {
            e.ple_fail_after = Some(0);
            println!("PLE-Fehler: {}", e.step(&mut ring, &ids[..cut.min(chunk)], false).err().expect("Fehler erwartet"));
            e.reset().unwrap();
        }
        run(&mut e, &mut ring, &ids[..cut], chunk);
        let mut o = std::io::BufWriter::new(std::fs::File::create(file).unwrap());
        for id in &ids[cut..] {
            let l = e.step(&mut ring, &[*id], true).unwrap().unwrap().logits;
            for v in l { std::io::Write::write_all(&mut o, &v.to_le_bytes()).unwrap(); }
        }
        if let Some(s) = e.pool_stats() { println!("fehlende Experten {}, davon auf der CPU gerechnet {}", s.missed, s.cpu); }
        return;
    }
    if let Ok(v) = std::env::var("IKARUS_KURZ") {
        // Kurze Folgeabschnitte: Median über 9 verschiedene Stellen des Textes, Pool gefüllt.
        run(&mut e, &mut ring, &ids[..2048], chunk);
        let trace = std::env::var("IKARUS_SPANNEN_PROMPT").ok();
        let mut w = trace.map(|f| std::io::BufWriter::new(std::fs::File::create(f).unwrap()));
        let mut at = 2048;
        for n in v.split(',').map(|n| n.parse::<usize>().unwrap()) {
            let before = e.pool_stats().unwrap_or_default();
            let t: Vec<f64> = (0..9).map(|_| {
                if w.is_some() { ikarus_l0::trace::start(e.device(), 60_000).unwrap(); }
                let t = Instant::now();
                e.step(&mut ring, &ids[at..][..n], true).unwrap();
                let t = t.elapsed().as_secs_f64();
                at += n;
                if let Some(w) = &mut w {
                    for s in ikarus_l0::trace::take(e.device()).unwrap() { writeln!(w, "0 {n} {:x} {:.0} {:.0} {:.0} {}", s.list, s.start, s.end, s.queued, s.name).unwrap(); }
                }
                t
            }).collect();
            let s = e.pool_stats().unwrap_or_default();
            println!("Abschnitt {n:4}: {:7.1} ms, je Abschnitt {} Experten, {} kopiert, {:.0} MiB", med(&t), (s.used - before.used) / 9, (s.missed - before.missed) / 9, (s.bytes - before.bytes) as f64 / 9.0 / (1 << 20) as f64);
        }
        return;
    }
    if std::env::var_os("IKARUS_WARM").is_some() {
        // Ein Durchlauf füllt den leeren Pool, gemessen wird der zweite.
        run(&mut e, &mut ring, &ids, chunk);
        e.reset().unwrap();
    }
    let start = e.pool_stats().unwrap_or_default();
    let prof = std::env::var_os("IKARUS_PROFIL").is_some();
    if prof { e.profile = Some(Default::default()); }
    let trace = std::env::var("IKARUS_SPANNEN_PROMPT").ok();
    if trace.is_some() { ikarus_l0::trace::start(e.device(), 60_000).unwrap(); }
    let t = Instant::now();
    let mut out = run(&mut e, &mut ring, &ids, chunk);
    if let Some(f) = trace {
        let mut w = std::io::BufWriter::new(std::fs::File::create(f).unwrap());
        for s in ikarus_l0::trace::take(e.device()).unwrap() { writeln!(w, "0 {} {:x} {:.0} {:.0} {:.0} {}", ids.len(), s.list, s.start, s.end, s.queued, s.name).unwrap(); }
    }
    if let Some(p) = e.profile.take() {
        let mut v: Vec<_> = p.into_iter().collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (k, s) in v { println!("  {k:<28} {s:8.3} s"); }
    }
    println!("Prompt {} Token in {:.3} s, Top-1 {}, Experten (gebraucht, kopiert, MiB) {:?}", ids.len(), t.elapsed().as_secs_f64(), top(&out.logits), { let s = e.pool_stats().unwrap_or_default(); (s.used - start.used, s.missed - start.missed, (s.bytes - start.bytes) >> 20) });
    if let Some(d) = &dir {
        std::fs::write(format!("{d}/logits.bin"), out.logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        e.probe = None;
    }
    let (mut toks, mut times) = (Vec::new(), Vec::new());
    let before = e.pool_stats().unwrap_or_default();
    let mut refs = vec![out.logits.clone()];
    for _ in 0..steps {
        let id = top(&out.logits);
        toks.push(id);
        let t = Instant::now();
        out = e.step(&mut ring, &[id], true).unwrap().unwrap();
        times.push(t.elapsed().as_secs_f64());
        refs.push(out.logits.clone());
    }
    if let Some((k, _)) = mtp { speculate(&mut e, &mut ring, &ids, chunk, &toks, med(&times), k, std::env::var("IKARUS_MIN_P").map_or(0.5, |v| v.parse().unwrap())); return; }
    if let Ok(v) = std::env::var("IKARUS_VERIFY") { verify(&mut e, &mut ring, &ids, chunk, &toks, &refs, v.parse().unwrap()); return; }
    if steps > 1 {
        let s = e.pool_stats().unwrap_or_default();
        let (used, missed) = (s.used - before.used, s.missed - before.missed);
        println!("erzeugt: {toks:?}");
        println!("Decode B1: Median {:.2} ms, Mittel {:.2} ms = {:.1} tok/s; Treffer {:.1} %, {:.1} Fehlende und {:.1} MiB je Token; {} Starts",
            med(&times[1..]), times[1..].iter().sum::<f64>() / (times.len() - 1) as f64 * 1e3, (times.len() - 1) as f64 / times[1..].iter().sum::<f64>(),
            100.0 * (1.0 - missed as f64 / used.max(1) as f64), missed as f64 / steps as f64, (s.bytes - before.bytes) as f64 / steps as f64 / (1 << 20) as f64, e.launches);
        let half = &times[times.len() / 2..];
        println!("  zweite Hälfte: Median {:.2} ms", med(half));
    }
    if std::env::var_os("IKARUS_GEGENPROBE").is_some() {
        let mut all = ids.clone();
        all.extend(&toks);
        e.reset().unwrap();
        let one = run(&mut e, &mut ring, &all, 1);
        e.reset().unwrap();
        let again = run(&mut e, &mut ring, &all, chunk);
        let d = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("Gegenprobe {} Token: einzeln gegen Decode max |Δ| {:.2e}, Abschnitte gegen einzeln {:.2e}, Top-1 {} / {} / {}", all.len(),
            d(&one.logits, &out.logits), d(&again.logits, &one.logits), top(&out.logits), top(&one.logits), top(&again.logits));
    }
}

/// `toks[k]` folgt auf `refs[k]`. Jeder Schritt nimmt das letzte bestätigte Token und `t - 1` Entwürfe; nach einem falschen
/// Entwurf wird nur bis davor übernommen. Der nächste Schritt rechnet dann auf dem zurückgenommenen Zustand weiter.
fn verify(e: &mut Engine, ring: &mut PleUring, ids: &[u32], chunk: usize, toks: &[u32], refs: &[Vec<f32>], t: usize) {
    e.reset().unwrap();
    for c in ids.chunks(chunk) { e.step(ring, c, true).unwrap(); }
    e.verify_logits = true;
    let before = e.pool_stats().unwrap_or_default();
    if std::env::var_os("IKARUS_PROFIL").is_some() { e.profile = Some(Default::default()); }
    let (mut at, mut n, mut wrong, mut worst, mut rolled) = (0, 0usize, 0usize, 0f32, 0f32);
    let (mut tv, mut ta) = (Vec::new(), Vec::new());
    let (mut after, mut control) = (false, f32::INFINITY);
    while at + t <= toks.len() {
        let mut d = toks[at..at + t].to_vec();
        let mut keep = t;
        if n % 2 == 1 { keep = 1 + (n / 2) % (t - 1); d[keep] = (d[keep] + 17) % 200_000; }
        let c = Instant::now();
        let got = e.verify(ring, &d).unwrap();
        tv.push(c.elapsed().as_secs_f64());
        let width = refs[0].len();
        for j in 0..keep {
            let (a, b) = (&e.verify_logits_last()[j * width..][..width], &refs[at + j + 1]);
            let d = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            worst = worst.max(d);
            if after { rolled = rolled.max(d); }
            wrong += usize::from(got[j].0 != top(b) || top(a) != top(b));
        }
        // Negativkontrolle: Die Zeile mit dem falschen Entwurf muss abweichen.
        if keep < t {
            let (a, b) = (&e.verify_logits_last()[keep * width..][..width], &refs[at + keep + 1]);
            control = control.min(a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max));
        }
        let c = Instant::now();
        e.accept(keep).unwrap();
        ta.push(c.elapsed().as_secs_f64());
        after = keep < t;
        (at, n) = (at + keep, n + 1);
    }
    if let Some(p) = e.profile.take() {
        let mut v: Vec<_> = p.into_iter().collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (k, s) in v.iter().take(16) { println!("  {k:<28} {:8.3} ms je Schritt", s * 1e3 / n as f64); }
    }
    let s = e.pool_stats().unwrap_or_default();
    println!("je Schritt {:.0} Experten, {:.1} fehlend, {:.1} MiB", (s.used - before.used) as f64 / n as f64, (s.missed - before.missed) as f64 / n as f64, (s.bytes - before.bytes) as f64 / n as f64 / (1 << 20) as f64);
    println!("verify T={t}: {n} Schritte, {at} Token, Top-1 abweichend {wrong}, max |Δ| {worst:.2e}, direkt nach Rücknahme {rolled:.2e}, falsche Zeile mindestens {control:.2e}; Schritt {:.1} ms, accept {:.2} ms", med(&tv), med(&ta));
}

/// Greedy mit Entwürfen des MTP-Kopfs. Die Folge muss gleich `toks` sein.
#[allow(clippy::too_many_arguments)]
fn speculate(e: &mut Engine, ring: &mut PleUring, ids: &[u32], chunk: usize, toks: &[u32], single: f64, k: usize, min_p: f32) {
    e.mtp_min_p = min_p;
    e.reset().unwrap();
    let mut out = None;
    let t = Instant::now();
    let n = ids.len().div_ceil(chunk);
    for (i, c) in ids.chunks(chunk).enumerate() { out = e.step(ring, c, i + 1 == n).unwrap(); }
    if std::env::var_os("IKARUS_REIHE").is_none() { println!("Prompt mit MTP-KV {:.3} s", t.elapsed().as_secs_f64()); }
    if std::env::var_os("IKARUS_PROFIL").is_some() { e.profile = Some(Default::default()); }
    let before = e.pool_stats().unwrap_or_default();
    let mut seq = vec![top(&out.unwrap().logits)];
    if std::env::var_os("IKARUS_PROBE_DIR").is_some() {
        // Für den Vergleich mit checks/mtp_head.py: die ersten Entwürfe ohne Abbruch.
        e.mtp_min_p = 0.0;
        println!("Kopf: nach {} folgen {:?}, p {:?}", seq[0], e.draft(seq[0], k).unwrap(), e.draft_probs());
        return;
    }
    let (mut tried, mut held, mut rounds, mut rows) = ([0usize; 8], [0usize; 8], 0usize, 0usize);
    let (mut td, mut tv, mut ta) = (0f64, 0f64, 0f64);
    let mut nl = 0usize;
    let twice = std::env::var_os("IKARUS_DOPPELT").is_some();
    let mut spans = std::env::var("IKARUS_SPANNEN").ok().map(|f| std::io::BufWriter::new(std::fs::OpenOptions::new().create(true).append(true).open(f).unwrap()));
    let t = Instant::now();
    // IKARUS_SPANNEN allein: jede Runde ganz, vom Entwurf bis zum Übernehmen, mit allem Nachladen. Kostet Tempo.
    let whole = !twice && spans.is_some();
    while seq.len() < toks.len() {
        if whole { ikarus_l0::trace::start(e.device(), 6000).unwrap(); }
        let c = Instant::now();
        let d: Vec<u32> = e.draft(*seq.last().unwrap(), k).unwrap().iter().map(|d| d.0).collect();
        td += c.elapsed().as_secs_f64();
        let row: Vec<u32> = seq.last().copied().into_iter().chain(d.iter().copied()).collect();
        let c = Instant::now();
        let m0 = e.pool_stats().unwrap_or_default().missed;
        let mut got = e.verify(ring, &row).unwrap();
        nl += e.launches as usize;
        tv += c.elapsed().as_secs_f64();
        if twice {
            let mut ms = vec![c.elapsed().as_secs_f64() * 1e3];
            let m1 = e.pool_stats().unwrap_or_default().missed;
            for pass in 0..2 + usize::from(spans.is_some()) {
                e.verify_abort().unwrap();
                let d2: Vec<u32> = e.draft(*seq.last().unwrap(), k).unwrap().iter().map(|d| d.0).collect();
                assert_eq!(d, d2, "Entwürfe nach Abbruch anders");
                if pass == 2 { ikarus_l0::trace::start(e.device(), 6000).unwrap(); }
                let c = Instant::now();
                let again = e.verify(ring, &row).unwrap();
                ms.push(c.elapsed().as_secs_f64() * 1e3);
                if let (2, Some(w)) = (pass, &mut spans) {
                    for s in ikarus_l0::trace::take(e.device()).unwrap() {
                        writeln!(w, "{rounds} {} {:x} {:.0} {:.0} {:.0} {}", row.len(), s.list, s.start, s.end, s.queued, s.name).unwrap();
                    }
                }
                assert!(got.iter().zip(&again).all(|(a, b)| a.0 == b.0), "Token beim Wiederholen anders");
                got = again;
            }
            println!("DOPPELT {} {} {} {:.3} {:.3} {:.3} {:.3}", row.len(), m1 - m0, e.pool_stats().unwrap_or_default().missed - m1, ms[0], ms[1], ms[2], ms.get(3).copied().unwrap_or(0.0));
        }
        let ok = d.iter().zip(&got).take_while(|(d, g)| **d == g.0).count();
        for j in 0..d.len().min(ok + 1) { tried[j] += 1; held[j] += usize::from(j < ok); }
        let c = Instant::now();
        e.accept(ok + 1).unwrap();
        ta += c.elapsed().as_secs_f64();
        seq.extend(got[..=ok].iter().map(|g| g.0));
        if let (true, Some(w)) = (whole, &mut spans) {
            for s in ikarus_l0::trace::take(e.device()).unwrap() {
                writeln!(w, "{rounds} {} {:x} {:.0} {:.0} {:.0} {}", row.len(), s.list, s.start, s.end, s.queued, s.name).unwrap();
            }
        }
        rounds += 1;
        rows += row.len();
    }
    let s = t.elapsed().as_secs_f64();
    if let Some(p) = e.profile.take() {
        let mut v: Vec<_> = p.into_iter().collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (k, s) in v.iter().take(18) { println!("  {k:<28} {:8.3} ms je Runde", s * 1e3 / rounds as f64); }
    }
    if let Some(p) = e.pool_stats() {
        println!("  je Runde {:.0} Experten, {:.1} nachgeladen, {:.1} MiB", (p.used - before.used) as f64 / rounds as f64, (p.missed - before.missed) as f64 / rounds as f64, (p.bytes - before.bytes) as f64 / rounds as f64 / 1048576.0);
    }
    println!("  {} Starts je Runde", nl / rounds);
    let same = seq.iter().zip(toks).take_while(|(a, b)| a == b).count();
    println!("MTP K={k}: gleich bis {same}/{}; Annahme {:?}", toks.len(), (0..k).map(|j| format!("{}/{}", held[j], tried[j])).collect::<Vec<_>>());
    println!("  {:.2} Token und {:.2} Zeilen je Runde; draft {:.1}, verify {:.1}, accept {:.1} ms; {:.1} tok/s gegen {:.1} einzeln", (seq.len() - 1) as f64 / rounds as f64,
        rows as f64 / rounds as f64, td * 1e3 / rounds as f64, tv * 1e3 / rounds as f64, ta * 1e3 / rounds as f64, (seq.len() - 1) as f64 / s, 1e3 / single);
}

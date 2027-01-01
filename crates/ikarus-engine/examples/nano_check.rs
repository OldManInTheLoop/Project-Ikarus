//! Mistral 5 Nano auf der Karte.
//!   nano_check soll GOLDEN.json       sechs Token einzeln, am Stück und als Prüffenster gegen die CPU-Referenz
//!   nano_check lauf NEU IDS-DATEI...  Prompt, dann NEU Token ohne und mit MTP: gleicher Text, Zeiten, Treffer
//!   nano_check gemeinsam IDS-DATEI    fünf Prompts in einem Durchgang mit Pause nach jeder Schicht, bitgleich zu allein
//!   nano_check gruppe IDS-DATEI N   2 bis 7 Folgen, je 64 Token einzeln, dann gemeinsam mit Entwürfen, zusammen 8 Zeilen: gleicher Text, Zeiten
//!   nano_check wahr IDS-DATEI N...    NANO_LOGITS: Logits nach N Token (aufsteigend) aus dem Decode
//!   nano_check tempo IDS-DATEI N...   Prefill der ersten N Token: Zeit allein, mit kaltem und warmem Pool; mit IKARUS_SPANNEN=DATEI je Kernel,
//!                                    mit NANO_LOGITS=ORDNER die Logits der letzten Zeile
//!   nano_check kopf ZEILEN MAX IDS-DATEI...  Kopf in zwei Stufen gegen den ganzen Kopf: Fehler der oberen vier Bit und ob die 64 besten stimmen.
//!                                    Liest je Datei höchstens MAX Token nach den ersten 512. NANO_KOPF=DATEI: eine Zeile je Stelle
//! Mehrere Aufträge trennt `+`, das Modell lädt nur einmal.
//! IKARUS_GGUF: erster Teil. NANO_KV=f32: KV ohne Rundung. NANO_ROWS, NANO_CTX, NANO_POOL_GIB. IKARUS_SPANNEN=DATEI: Zeitstempel von acht Einzelschritten und acht Runden.
use ikarus_engine::engine::nano::Nano;
use ikarus_loader::nano::NanoModel;
use std::{io::Write as _, time::Instant};

type R<T> = Result<T, Box<dyn std::error::Error>>;
fn best(l: &[f32]) -> u32 { (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a))).unwrap() as u32 }
fn env(n: &str, d: f64) -> f64 { std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d) }

/// Zahlen einer JSON-Datei der Reihe nach, ab dem Schlüssel `key`.
fn numbers(text: &str, key: &str, n: usize) -> Vec<f64> {
    let at = text.find(&format!("\"{key}\"")).unwrap() + key.len() + 2;
    text[at..].split(|c: char| !(c.is_ascii_digit() || "+-.e".contains(c))).filter_map(|v| v.parse().ok()).take(n).collect()
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let t = Instant::now();
    let m = NanoModel::load(std::path::Path::new(&std::env::var("IKARUS_GGUF")?), 0xe223, 12)?;
    println!("geladen in {:.1} s: dicht {:.2} GiB, Experten {:.2} GiB im RAM", t.elapsed().as_secs_f64(), m.dense_bytes() as f64 / 2f64.powi(30), m.arena.bytes() as f64 / 2f64.powi(30));
    let pool = (env("NANO_POOL_GIB", 20.0) * 2f64.powi(30)) as usize;
    let mut n = Nano::new(&m, env("NANO_ROWS", 8192.0) as usize, env("NANO_CTX", 131072.0) as usize, if a.iter().any(|v| ["gemeinsam", "gruppe"].contains(&v.as_str())) { 8 } else { 1 }, !std::env::var("NANO_KV").is_ok_and(|v| v == "f32"), move || Ok(pool))?;
    println!("Pool: {} Experten je Schicht", n.pool_slots());
    a.split(|v| v == "+").try_for_each(|a| match a[0].as_str() { "soll" => golden(&mut n, &std::fs::read_to_string(&a[1])?), "lauf" => a[2..].iter().try_for_each(|f| run(&mut n, a[1].parse()?, f)), "kopf" => head(&mut n, a[1].parse()?, a[2].parse()?, &a[3..]), "gruppe" => group(&mut n, &std::fs::read_to_string(&a[1])?, a[2].parse()?), "gemeinsam" => together(&mut n, &a[1]), "tempo" => tempo(&mut n, &a[1], &a[2..]), "wahr" => slow(&mut n, &a[1], &a[2..]), _ => Err("soll, lauf, kopf, gruppe, gemeinsam, tempo oder wahr".into()) })
}

/// Eine Stelle: größter Fehler aller Token, größter Betrag bei den 2000 besten, größter einseitiger Fehler (exact - coarse) bei den 2000 besten, Zahl der fehlenden Top-64.
fn compare(coarse: &[f32], exact: &[f32], near: &[(u32, f32)]) -> (f32, f32, f32, usize) {
    let miss = |i: usize| (coarse[i] - exact[i]).abs();
    let under = |i: usize| exact[i] - coarse[i];
    let order = |a: &u32, b: &u32| exact[*b as usize].total_cmp(&exact[*a as usize]).then(a.cmp(b));
    let mut top: Vec<u32> = (0..exact.len() as u32).collect();
    top.select_nth_unstable_by(2000, order);
    top.truncate(2000);
    let best = top.iter().map(|&i| miss(i as usize)).fold(0.0, f32::max);
    let best_under = top.iter().map(|&i| under(i as usize)).fold(f32::NEG_INFINITY, f32::max);
    top.select_nth_unstable_by(near.len(), order);
    let lost = top[..near.len()].iter().filter(|&&i| !near.iter().any(|c| c.0 == i && c.1.to_bits() == exact[i as usize].to_bits())).count();
    ((0..exact.len()).map(miss).fold(0.0, f32::max), best, best_under, lost)
}
/// Ergebnis einer MARGIN-Schwelle über alle Dateien (inkl. echter Nenner und ungeprüfter Rückfallzeilen).
#[derive(Debug, PartialEq, Eq)]
struct Sweep { row_fb: usize, total_r: usize, win_fb: usize, total_w: usize, b8_fb: usize, total_8: usize, lost_passing: usize, unchecked_passing: usize }
/// Fasst die Rückfallquoten für feste MARGIN-Schwellen zusammen; `lost = None` markiert ungeprüfte Rückfallzeilen.
fn margin_sweep(rows_data: &[(usize, f32, Option<usize>)], rows: usize, threshold: f32) -> Sweep {
    let row_fb = rows_data.iter().filter(|r| !(r.1 >= threshold)).count();
    let lost_passing = rows_data.iter().filter(|r| r.1 >= threshold && r.2.is_some_and(|l| l > 0)).count();
    let unchecked_passing = rows_data.iter().filter(|r| r.1 >= threshold && r.2.is_none()).count();
    let (mut win_fb, mut total_w, mut b8_fb, mut total_8) = (0, 0, 0, 0);
    // Gruppen strikt innerhalb derselben Datei zählen, samt echtem Nenner je Datei.
    let mut start = 0;
    while start < rows_data.len() {
        let fid = rows_data[start].0;
        let mut end = start;
        while end < rows_data.len() && rows_data[end].0 == fid { end += 1; }
        let slice = &rows_data[start..end];
        let w_chunks = slice.chunks_exact(rows);
        total_w += w_chunks.len();
        win_fb += w_chunks.filter(|c| c.iter().any(|r| !(r.1 >= threshold))).count();
        let b8_chunks = slice.chunks_exact(8);
        total_8 += b8_chunks.len();
        b8_fb += b8_chunks.filter(|c| c.iter().any(|r| !(r.1 >= threshold))).count();
        start = end;
    }
    Sweep { row_fb, total_r: rows_data.len(), win_fb, total_w, b8_fb, total_8, lost_passing, unchecked_passing }
}
fn head(n: &mut Nano, rows: usize, most: usize, files: &[String]) -> R<()> {
    const START: usize = 512;
    let mut raw = std::env::var_os("NANO_KOPF").map(std::fs::File::create).transpose()?;
    if let Some(f) = &mut raw { writeln!(f, "datei,stelle,gap,fehler_alle,fehler_beste_2000,fehler_einseitig_2000,fehlen_von_64")?; }
    let mut all: Vec<(f32, f32, f32, usize)> = Vec::new();
    // (Datei-Index, gap, Option<fehlen_von_64>) für jede gesehene Zeile (None bei Rückfall).
    let mut gap_rows: Vec<(usize, f32, Option<usize>)> = Vec::new();
    for (fid, file) in files.iter().enumerate() {
        let ids: Vec<u32> = std::fs::read_to_string(file)?.split_whitespace().map(|v| v.parse().unwrap()).collect();
        if ids.len() < START + rows { return Err(format!("{file}: zu kurz").into()); }
        let (t, first, mut windows, mut full) = (Instant::now(), all.len(), 0, 0);
        n.step(0, 0, &ids[..START], false)?;
        for (k, w) in ids[START..].chunks_exact(rows).take(most.div_ceil(rows)).enumerate() {
            let pos = START + k * rows;
            n.verify(0, pos, w)?;
            let gaps = n.verify_gaps().to_vec();
            windows += 1;
            let near = n.verify_best(rows).map(<[_]>::to_vec);
            match (n.verify_coarse(rows)?, near) {
                (Some(coarse), Some(near)) => {
                    let exact = n.verify_rows(rows)?;
                    let v = exact.len() / rows;
                    let got: Vec<_> = std::thread::scope(|s| {
                        let work: Vec<_> = coarse.chunks(v).zip(exact.chunks(v)).zip(&near).map(|((c, e), b)| s.spawn(move || compare(c, e, b))).collect();
                        work.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    for (i, g) in got.iter().enumerate() {
                        let gap = gaps.get(i).copied().unwrap_or(f32::NAN);
                        if let Some(f) = &mut raw { writeln!(f, "{file},{},{},{},{},{},{}", pos + i, gap, g.0, g.1, g.2, g.3)?; }
                        gap_rows.push((fid, gap, Some(g.3)));
                    }
                    all.extend(got);
                }
                _ => {
                    full += 1;
                    for (i, &gap) in gaps.iter().enumerate() {
                        // Ungeprüfte Rückfallzeile: leere Verlustspalte statt falscher 0.
                        if let Some(f) = &mut raw { writeln!(f, "{file},{},{},NaN,NaN,NaN,", pos + i, gap)?; }
                        gap_rows.push((fid, gap, None));
                    }
                }
            }
            n.accept(0, rows)?;
        }
        println!("{file}: {windows} Fenster zu {rows} Zeilen, davon {full} mit ganzem Kopf, {} Stellen verglichen, {:.0} s", all.len() - first, t.elapsed().as_secs_f64());
    }
    if all.is_empty() { return Err("keine Stelle verglichen".into()); }
    let mut e: Vec<f32> = all.iter().map(|a| a.1).collect();
    e.sort_by(f32::total_cmp);
    let mut u: Vec<f32> = all.iter().map(|a| a.2).collect();
    u.sort_by(f32::total_cmp);
    let at = |s: &[f32], q: f64| s[((s.len() - 1) as f64 * q) as usize];
    println!("{} Stellen: Fehler bei den 2000 besten Median {:.3}, 99 % {:.3}, 99,9 % {:.3}, größter {:.3}; einseitig (exact-coarse) 99,9 % {:.3}, größter {:.3}; größter überhaupt {:.3}",
        e.len(), at(&e, 0.5), at(&e, 0.99), at(&e, 0.999), at(&e, 1.0), at(&u, 0.999), at(&u, 1.0), all.iter().map(|a| a.0).fold(0.0, f32::max));
    println!("Stellen mit falschen 64 besten: {} (fehlende Token zusammen {})", all.iter().filter(|a| a.3 > 0).count(), all.iter().map(|a| a.3).sum::<usize>());
    println!("MARGIN-Auswertung (Richtwert 1,46 ms Zusatzkosten je B70-Vollkopf-Rückfall; 8er-Batch konsekutiv vs. unabhängig 1-(1-p)^8):");
    for &m in &[1.0f32, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5] {
        let s = margin_sweep(&gap_rows, rows, m);
        let p_row = s.row_fb as f64 / s.total_r.max(1) as f64;
        let p_win = s.win_fb as f64 / s.total_w.max(1) as f64;
        let p_b8 = s.b8_fb as f64 / s.total_8.max(1) as f64;
        let p_b8_ind = 1.0 - (1.0 - p_row).powi(8);
        println!("  MARGIN={m:.2}: 1-Zeile {:5}/{} ({:5.2}%), {rows}-Zeilen {:4}/{} ({:5.2}%), 8-Zeilen kons. {:4}/{} ({:5.2}%, ~{:+.3} ms) / unabh. ({:5.2}%, ~{:+.3} ms), Top-64-Verlust >=M: {} (ungeprüft: {})",
            s.row_fb, s.total_r, 100.0 * p_row, s.win_fb, s.total_w, 100.0 * p_win, s.b8_fb, s.total_8, 100.0 * p_b8, 1.46 * p_b8, 100.0 * p_b8_ind, 1.46 * p_b8_ind, s.lost_passing, s.unchecked_passing);
    }
    Ok(())
}

fn group(n: &mut Nano, file: &str, slots: usize) -> R<()> {
    const STEPS: usize = 64;
    let all: Vec<u32> = file.split_whitespace().map(|v| v.parse().unwrap()).collect();
    let prompts: Vec<&[u32]> = [2030, 701, 3003, 2049, 1022, 2511, 355][..slots].iter().enumerate().map(|(i, &len)| &all[i * 1511..][..len]).collect();
    let mut want = Vec::new();
    for (s, p) in prompts.iter().enumerate() {
        let mut ids = vec![best(&n.step(s, 0, p, true)?.unwrap())];
        for k in 0..STEPS { let t = n.verify(s, p.len() + k, &[ids[k]])?[0].0; n.accept(s, 1)?; ids.push(t); }
        want.push(ids);
    }
    let mut got = Vec::new();
    for (s, p) in prompts.iter().enumerate() { got.push(vec![best(&n.step(s, 0, p, true)?.unwrap())]); }
    let (mut ms, mut round, mut drafts, mut hits) = (std::collections::BTreeMap::<(usize, usize), Vec<f64>>::new(), 0, 0, 0);
    loop {
        let live: Vec<usize> = (0..slots).filter(|&s| got[s].len() <= STEPS).collect();
        if live.is_empty() { break; }
        // Jede achte Runde ohne Entwurf. Die freien Zeilen wandern reihum.
        let mut room = if round % 8 == 7 { 0 } else { 8 - live.len() };
        let mut asks = Vec::new();
        for i in 0..live.len() {
            let s = live[(i + round) % live.len()];
            let k = room.min(1 + round % 3).min(STEPS - (got[s].len() - 1)).min(3);
            if k > 0 && asks.len() < 4 { room -= k; asks.push((s, prompts[s].len() + got[s].len() - 1, *got[s].last().unwrap(), k)); }
        }
        let t = Instant::now();
        let more = if asks.is_empty() { Vec::new() } else { n.draft_group(&asks)? };
        let mut jobs: Vec<(usize, usize, Vec<u32>)> = live.iter().map(|&s| (s, prompts[s].len() + got[s].len() - 1, vec![*got[s].last().unwrap()])).collect();
        for (a, d) in asks.iter().zip(more) { drafts += d.len(); jobs.iter_mut().find(|j| j.0 == a.0).unwrap().2.extend(d.iter().map(|x| x.0)); }
        let view: Vec<_> = jobs.iter().map(|j| (j.0, j.1, &j.2[..])).collect();
        let tops = n.verify_group(&view)?;
        let keep: Vec<usize> = tops.iter().zip(&jobs).map(|(t, j)| 1 + j.2[1..].iter().zip(t).take_while(|(a, b)| **a == b.0).count()).collect();
        n.accept_group(&keep)?;
        ms.entry((live.len(), jobs.iter().map(|j| j.2.len()).sum())).or_default().push(t.elapsed().as_secs_f64() * 1e3);
        for ((&s, t), &k) in live.iter().zip(&tops).zip(&keep) { got[s].extend(t[..k].iter().map(|x| x.0)); hits += k - 1; }
        round += 1;
    }
    let same = (0..slots).filter(|&s| got[s][..=STEPS] == want[s][..]).count();
    println!("{slots} Folgen, {round} Runden, {drafts} Entwürfe, {hits} angenommen: {same} von {slots} Texten gleich");
    for ((s, r), v) in &mut ms { v.sort_by(f64::total_cmp); println!("{s} Folgen, {r} Zeilen: {:.1} ms mit Entwurf (Median aus {})", v[v.len() / 2], v.len()); }
    if same != slots { return Err("Texte verschieden".into()); }
    Ok(())
}

fn together(n: &mut Nano, file: &str) -> R<()> {
    let all: Vec<u32> = std::fs::read_to_string(file)?.split_whitespace().map(|v| v.parse().unwrap()).collect();
    // Länge, davon schon vorher gerechnet. Bis acht Token liefe allein der FP32-Weg. Der letzte beginnt mitten in einer Folge und reicht über die 2048 Zeilen des Indexers.
    let parts = [(30, 0), (700, 0), (12, 0), (2900, 0), (3300, 2500)];
    let prompts: Vec<&[u32]> = parts.iter().enumerate().map(|(i, p)| &all[i * 37..][..p.0]).collect();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    // Danach je Folge vier Einzelschritte und Vorschläge: So fällt auch falscher Zustand, KV oder MTP-KV auf.
    let after = |n: &mut Nano, s: usize, l: &[f32]| -> R<Vec<u32>> {
        let (mut out, mut last) = (bits(l), best(l));
        for _ in 0..4 {
            let pos = n.position(s);
            out.extend(n.draft(s, pos, last, 3)?.iter().flat_map(|d| [d.0, d.1.to_bits()]));
            let v = n.verify(s, pos, &[last])?[0];
            n.accept(s, 1)?;
            out.extend([v.0, v.1.to_bits()]);
            last = v.0;
        }
        Ok(out)
    };
    n.step(7, 0, &all[..100], false)?;
    let decode = |n: &mut Nano, k: usize| -> R<Vec<u32>> {
        let mut out = Vec::new();
        for i in 0..k { let v = n.verify(7, 100 + i, &[all[100 + i]])?[0]; n.accept(7, 1)?; out.extend([v.0, v.1.to_bits()]); }
        Ok(out)
    };
    let free = decode(n, 120)?;
    n.step(7, 0, &all[..100], false)?;
    let (mut alone, mut ms) = (Vec::new(), 0.0);
    for (s, (p, &(_, from))) in prompts.iter().zip(&parts).enumerate() {
        if from > 0 { n.step(s, 0, &p[..from], false)?; }
        let t = Instant::now();
        let l = n.step(s, from, &p[from..], true)?.unwrap();
        ms += t.elapsed().as_secs_f64() * 1e3;
        alone.push(after(n, s, &l)?);
    }
    println!("allein nacheinander: {ms:.0} ms");
    for pause in [false, true] {
        for (s, (p, &(_, from))) in prompts.iter().zip(&parts).enumerate() { if from > 0 { n.step(s, 0, &p[..from], false)?; } }
        let jobs: Vec<_> = prompts.iter().zip(&parts).enumerate().map(|(s, (p, &(_, from)))| (s, from, &p[from..], true)).collect();
        let (mut beside, mut pauses, t) = (Vec::new(), 0, Instant::now());
        // In den Pausen überholt ein kurzer Durchgang mit zwei Prompts, der selbst pausiert.
        let quick = [(5, 0, prompts[0], true), (6, 0, prompts[2], true)];
        let mut early = None;
        let rows = loop {
            if let Some(r) = n.prefill(true, &jobs, pause.then(Instant::now))? { break r; }
            let i = pauses;
            pauses += 1;
            if early.is_none() && i >= 3 { early = n.prefill(false, &quick, Some(Instant::now() + std::time::Duration::from_millis(20)))?; }
            let v = n.verify(7, 100 + i, &[all[100 + i]])?[0];
            n.accept(7, 1)?;
            beside.extend([v.0, v.1.to_bits()]);
        };
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let mut same = Vec::new();
        for (s, r) in rows.iter().enumerate() { same.push(after(n, s, r.as_ref().unwrap())? == alone[s]); }
        if pause {
            let early = early.ok_or("der kurze Durchgang wurde nicht fertig")?;
            for (s, r, k) in [(5, &early[0], 0), (6, &early[1], 2)] { same.push(after(n, s, r.as_ref().unwrap())? == alone[k]); }
        }
        println!("gemeinsam: {ms:.0} ms, {pauses} Pausen, bitgleich {same:?}, Folge daneben bitgleich {}", beside[..] == free[..beside.len()]);
        if same.contains(&false) || beside[..] != free[..beside.len()] { return Err("Abweichung".into()); }
    }
    Ok(())
}

fn golden(n: &mut Nano, text: &str) -> R<()> {
    let ids: Vec<u32> = numbers(text, "ids", 6).iter().map(|&v| v as u32).collect();
    let want = numbers(text, "top5", 60);
    let check = |r: usize, l: &[f32]| {
        let w = &want[r * 10..][..10];
        let e = (0..5).map(|i| (l[w[i * 2] as usize] as f64 - w[i * 2 + 1]).abs()).fold(0.0, f64::max);
        println!("  Zeile {r}: bestes Token {} (soll {}), Logits höchstens {e:.5} daneben", best(l), w[0]);
        (best(l) == w[0] as u32) as usize
    };
    println!("einzeln:");
    let mut ok = 0;
    for (r, &id) in ids.iter().enumerate() { ok += check(r, &n.step(0, r, &[id], true)?.unwrap()); }
    let mut single = Vec::new();
    for (r, &id) in ids.iter().enumerate() { single.push(n.verify(0, r, &[id])?[0]); n.accept(0, 1)?; }
    println!("Prefill am Stück:");
    ok += check(5, &n.step(0, 0, &ids, true)?.unwrap());
    println!("Prefill fünf, dann Decode:");
    n.step(0, 0, &ids[..5], false)?;
    ok += check(5, &n.step(0, 5, &ids[5..], true)?.unwrap());
    // Fenster 2, 4 mit zwei behaltenen, 3 mit einer: Verworfenes darf nichts ändern.
    let mut same = true;
    let mut pos = 0;
    for (good, bad) in [(2, 0), (2, 2), (1, 2), (1, 0)] {
        let w: Vec<u32> = ids[pos..pos + good].iter().copied().chain([31337, 4242].into_iter().take(bad)).collect();
        let v = n.verify(0, pos, &w)?;
        same &= (0..good).all(|i| v[i].0 == single[pos + i].0 && v[i].1.to_bits() == single[pos + i].1.to_bits());
        n.accept(0, good)?;
        pos += good;
    }
    println!("Fenster bitgleich zu Einzelschritten: {same}");
    if ok != 8 || !same { return Err("Abweichung".into()); }
    println!("bestanden");
    Ok(())
}

/// Derselbe Text in Viererfenstern über den Decode, der in FP32 rechnet: Maßstab für `tempo` mit NANO_LOGITS.
fn slow(n: &mut Nano, file: &str, lens: &[String]) -> R<()> {
    let ids: Vec<u32> = std::fs::read_to_string(file)?.split_whitespace().map(|v| v.parse().unwrap()).collect();
    let (d, mut at) = (std::env::var("NANO_LOGITS")?, 0);
    for len in lens {
        let len: usize = len.parse()?;
        while at < len {
            let to = (at + 4).min(len);
            if let Some(l) = n.step(0, at, &ids[at..to], to == len)? { std::fs::write(format!("{d}/{len}.f32"), l.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?; }
            at = to;
        }
    }
    let s = n.pool_stats();
    println!("fehlende Experten {}, davon auf der CPU gerechnet {}", s.missed, s.cpu);
    Ok(())
}
/// Prefill einzelner Prompts. Jede Länge fünfmal, die erste mit fremdem Pool.
fn tempo(n: &mut Nano, file: &str, lens: &[String]) -> R<()> {
    let ids: Vec<u32> = std::fs::read_to_string(file)?.split_whitespace().map(|v| v.parse().unwrap()).collect();
    let rows = n.shape().2;
    let prompt = |n: &mut Nano, ids: &[u32]| -> R<(Vec<f32>, f64)> {
        let (t, mut out) = (Instant::now(), None);
        for (i, c) in ids.chunks(rows).enumerate() { out = n.step(0, i * rows, c, (i + 1) * rows >= ids.len())?; }
        Ok((out.unwrap(), t.elapsed().as_secs_f64()))
    };
    let mut spans = std::env::var("IKARUS_SPANNEN").ok().map(std::fs::File::create).transpose()?;
    for len in lens {
        let len: usize = len.parse()?;
        // Fremder Text zuvor, damit der erste Lauf keine passenden Experten vorfindet.
        prompt(n, &ids[ids.len() - 4096..])?;
        let mut times = Vec::new();
        let (mut bits, mut logits) = (Vec::new(), Vec::new());
        for _ in 0..if std::env::var_os("NANO_LOGITS").is_some() { 1 } else { 5 } {
            let before = n.pool_stats();
            let (l, t) = prompt(n, &ids[..len])?;
            let now = n.pool_stats();
            bits.push(l.iter().fold(0xcbf29ce484222325u64, |h, v| (h ^ v.to_bits() as u64).wrapping_mul(0x100000001b3)));
            times.push((len as f64 / t, now.missed - before.missed, best(&l)));
            logits = l;
        }
        if let Ok(d) = std::env::var("NANO_LOGITS") { std::fs::write(format!("{d}/{len}.f32"), logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())?; }
        println!("{len} Token: {} tok/s, geladene Experten {:?}, Top-1 {}, immer gleich: {}", times.iter().map(|t| format!("{:.0}", t.0)).collect::<Vec<_>>().join(" "), times.iter().map(|t| t.1).collect::<Vec<_>>(), times[0].2, bits.iter().all(|b| *b == bits[0]));
        if let Some(f) = &mut spans {
            ikarus_l0::trace::start(&n.m.device, 200_000)?;
            prompt(n, &ids[..len])?;
            for s in ikarus_l0::trace::take(&n.m.device)? { writeln!(f, "{len} 0 {:x} {:.0} {:.0} {:.0} {}", s.list, s.start, s.end, s.queued, s.name)?; }
        }
    }
    Ok(())
}
fn run(n: &mut Nano, new: usize, file: &str) -> R<()> {
    let ids: Vec<u32> = std::fs::read_to_string(file)?.split_whitespace().map(|v| v.parse().unwrap()).collect();
    let rows = n.shape().2;
    let prompt = |n: &mut Nano| -> R<(u32, f64)> {
        let (t, mut out) = (Instant::now(), None);
        for (i, c) in ids.chunks(rows).enumerate() { out = n.step(0, i * rows, c, (i + 1) * rows >= ids.len())?; }
        Ok((best(&out.unwrap()), t.elapsed().as_secs_f64()))
    };
    let (first, t0) = prompt(n)?;
    let (_, t1) = prompt(n)?;
    println!("{file}: Prompt {} Token, {:.0} tok/s, wiederholt {:.0}", ids.len(), ids.len() as f64 / t0, ids.len() as f64 / t1);
    let mut plain = vec![first];
    let (mut ms, before) = (Vec::new(), n.pool_stats());
    while plain.len() < new {
        let t = Instant::now();
        let v = n.verify(0, ids.len() + plain.len() - 1, &[*plain.last().unwrap()])?[0].0;
        n.accept(0, 1)?;
        plain.push(v);
        ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let now = n.pool_stats();
    let sum: f64 = ms.iter().sum();
    ms.sort_by(f64::total_cmp);
    println!("  ohne MTP: {:.1} tok/s, Median {:.1} ms, Treffer im Pool {:.1} %", ms.len() as f64 * 1e3 / sum, ms[ms.len() / 2], 100.0 * (1.0 - (now.missed - before.missed) as f64 / (now.used - before.used) as f64));
    if let Ok(f) = std::env::var("IKARUS_SPANNEN") {
        let mut f = std::fs::File::create(f)?;
        // Zeilen 1: Einzelschritt, 3: drei Vorschläge, 4: Prüffenster.
        let mut note = |n: &Nano, i: usize, rows: usize| -> R<()> {
            for s in ikarus_l0::trace::take(&n.m.device)? { writeln!(f, "{i} {rows} {:x} {:.0} {:.0} {:.0} {}", s.list, s.start, s.end, s.queued, s.name)?; }
            Ok(())
        };
        let mut last = *plain.last().unwrap();
        for i in 0..16 {
            let pos = n.position(0);
            let mut w = vec![last];
            if i >= 8 {
                ikarus_l0::trace::start(&n.m.device, 60_000)?;
                w.extend(n.draft(0, pos, last, 3)?.iter().map(|d| d.0));
                note(n, i, 3)?;
            }
            ikarus_l0::trace::start(&n.m.device, 60_000)?;
            let v = n.verify(0, pos, &w)?;
            note(n, i, w.len())?;
            let k = (1..w.len()).take_while(|&i| v[i - 1].0 == w[i]).count();
            n.accept(0, k + 1)?;
            last = v[k].0;
        }
    }
    for sure in std::env::var("NANO_SURE").unwrap_or("0.35".into()).split(',') {
    n.set_sure(sure.parse()?);
    prompt(n)?;
    let (mut out, mut rounds, mut tested, mut hits, mut td) = (vec![first], 0, 0, [0usize; 4], 0.0);
    let t = Instant::now();
    while out.len() < new {
        let (pos, last) = (ids.len() + out.len() - 1, *out.last().unwrap());
        let t = Instant::now();
        let d = n.draft(0, pos, last, 3)?;
        td += t.elapsed().as_secs_f64();
        let w: Vec<u32> = std::iter::once(last).chain(d.iter().map(|d| d.0)).collect();
        let v = n.verify(0, pos, &w)?;
        let k = (0..d.len()).take_while(|&i| v[i].0 == w[i + 1]).count();
        n.accept(0, k + 1)?;
        out.extend(v[..=k].iter().map(|v| v.0));
        rounds += 1;
        tested += d.len();
        hits[k] += 1;
    }
    let s = t.elapsed().as_secs_f64();
    let same = out.iter().zip(&plain).take(new).take_while(|(a, b)| a == b).count();
    println!("  mit MTP ab {sure}: {:.1} tok/s, {:.2} Token je Runde, {:.1} ms je Runde, davon Vorschläge {:.1}; geprüft {:.2} je Runde, Treffer {hits:?}; gleich bis Token {same} von {new}", (out.len() - 1) as f64 / s, (out.len() - 1) as f64 / rounds as f64, s * 1e3 / rounds as f64, td * 1e3 / rounds as f64, tested as f64 / rounds as f64);
    }
    println!("  AUSGABE {}", plain.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prüft einseitigen Fehler (exact - coarse) und Verlustzählung offline ohne Karte.
    #[test]
    fn compare_tracks_one_sided_error_and_missing_top() {
        let mut exact = vec![0.0f32; 2500];
        for i in 0..2000 { exact[i] = 10.0 - (i as f32) * 0.001; }
        let mut coarse = exact.clone();
        // Ein Top-Token stark unterschätzt (+1.4 einseitig), ein anderes stark überschätzt (-2.2 einseitig, 2.2 Betrag).
        coarse[10] -= 1.4;
        coarse[20] += 2.2;
        // Außerhalb der Top-2000 noch größerer Fehler (3.5).
        coarse[2400] -= 3.5;
        let near: Vec<(u32, f32)> = (0..64u32).map(|i| (i, exact[i as usize])).collect();
        let (all, top2k, under2k, lost) = compare(&coarse, &exact, &near);
        assert!((all - 3.5).abs() < 1e-4, "all={all}");
        assert!((top2k - 2.2).abs() < 1e-4, "top2k={top2k}");
        assert!((under2k - 1.4).abs() < 1e-4, "under2k={under2k}");
        assert_eq!(lost, 0);
        // Fehlendes Token in den Top-64 muss auffallen.
        let mut bad_near = near.clone();
        bad_near[63] = (100, exact[100]);
        assert_eq!(compare(&coarse, &exact, &bad_near).3, 1);
        // Nur Überschätzung (exact - coarse < 0 für alle Top-2000) -> negativer einseitiger Maximalfehler.
        let over: Vec<f32> = exact.iter().map(|&v| v + 0.25).collect();
        let (_, _, under_neg, _) = compare(&over, &exact, &near);
        assert!((under_neg + 0.25).abs() < 1e-4, "under_neg={under_neg}");
    }

    /// Prüft MARGIN-Sweep für 1, 4 und 8 Zeilen, echte Dateigrenzen (4+4), Gleichheit, -inf, NaN und ungeprüfte Zeilen.
    #[test]
    fn margin_sweep_counts_rows_windows_and_b8() {
        // Datei 0: 4 Zeilen (inkl. Gleichheit 1.5 und ungeprüft None); Datei 1: 4 Zeilen (inkl. -inf und NaN).
        // Zusammen 8 Zeilen, aber 0 Achtergruppen über Dateigrenzen hinweg!
        let data = vec![
            (0, 1.5, Some(0)), (0, 2.1, None), (0, 1.6, Some(0)), (0, 2.5, Some(1)),
            (1, 2.3, Some(0)), (1, f32::NEG_INFINITY, None), (1, f32::NAN, None), (1, 1.9, Some(0)),
        ];
        // Bei 1.5: gap == 1.5 besteht; nur -inf und NaN fallen zurück -> 2 Zeilen, 1 Viererfenster, 0/0 Achtergruppen.
        assert_eq!(margin_sweep(&data, 4, 1.5), Sweep { row_fb: 2, total_r: 8, win_fb: 1, total_w: 2, b8_fb: 0, total_8: 0, lost_passing: 1, unchecked_passing: 1 });
        // Bei 1.75: zusätzlich 1.5 und 1.6 fallen zurück -> 4 Zeilen, 2 Viererfenster, 0/0 Achtergruppen.
        assert_eq!(margin_sweep(&data, 4, 1.75), Sweep { row_fb: 4, total_r: 8, win_fb: 2, total_w: 2, b8_fb: 0, total_8: 0, lost_passing: 1, unchecked_passing: 1 });
        // Mit 8 Zeilen in Datei 0 muss genau 1 Achtergruppe gezählt werden.
        let mut eight = vec![(0, 2.2, Some(0)); 8];
        eight[7] = (0, 1.9, Some(1));
        assert_eq!(margin_sweep(&eight, 4, 2.0), Sweep { row_fb: 1, total_r: 8, win_fb: 1, total_w: 2, b8_fb: 1, total_8: 1, lost_passing: 0, unchecked_passing: 0 });
    }
}

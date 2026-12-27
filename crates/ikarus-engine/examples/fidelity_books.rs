//! Logits auf festen Buchfortsetzungen, für den Abstand eines Profils zur exakten Rechnung.
//! Aufruf: fidelity_books <gguf> <ids.u32> <ausgabe.f32> <exact|fast> [Abschnitte, Standard 8] [Zeilen je Aufruf, z. B. 608,97,75]
//! Ohne Zeilenliste 4096 Token in vollen Blöcken und 128 Folgetoken. Mit Liste werden 32 Abschnitte à 65536 möglich,
//! jeder Aufruf setzt den Zustand fort (wie Werkzeugantworten), danach 64 Folgetoken.
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
use std::io::Write;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let ids: Vec<u32> = std::fs::read(&a[2])?.as_chunks::<4>().0.iter().map(|v| u32::from_le_bytes(*v)).collect();
    assert_eq!(ids.len(), 8 * 262144);
    let exact = match a[4].as_str() { "exact" => true, "fast" => false, _ => return Err("exact|fast".into()) };
    let sections = a.get(5).map_or(Ok(8), |s| s.parse::<usize>())?;
    let calls: Vec<usize> = a.get(6).map_or(Ok(vec![]), |s| s.split(',').map(str::parse).collect())?;
    let (stride, follow) = if calls.is_empty() { (262144, 128) } else { (65536, 64) };
    let mut o = LoadOptions::new(&a[1]);
    // Exact braucht die ursprünglichen GGUF-Experten.
    o.releasable_experts = !exact;
    let m = Model::load(&o)?;
    let mut ring = PleUring::new(&m.ple, 256)?;
    let (mode, chunk) = if exact { (Mode::Exact, 2048) } else { (Mode::Fast, 4096) };
    let mut e = Engine::new_budgeted(&m, chunk, if calls.is_empty() { 8192 } else { 32768 }, mode)?;
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[3])?);
    for (i, part) in ids.chunks_exact(stride).take(sections).enumerate() {
        let t0 = std::time::Instant::now();
        e.mode = mode;
        e.reset()?;
        let mut row = None;
        let calls = if calls.is_empty() { vec![chunk; 4096 / chunk] } else { calls.clone() };
        let mut n = 0;
        for (j, &c) in calls.iter().enumerate() {
            row = e.step(&mut ring, &part[n..n + c], j + 1 == calls.len())?;
            n += c;
        }
        let mut row = row.ok_or("keine Logits")?;
        // Gleicher Decode-Weg in beiden Fällen: gemessen wird nur der Zustand aus dem Prefill.
        e.mode = Mode::Decode;
        for t in 0..follow {
            assert!(row.logits.iter().all(|x| x.is_finite()));
            f.write_all(&row.logits.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())?;
            if t + 1 < follow { row = e.step(&mut ring, &part[n + t..n + t + 1], true)?.ok_or("keine Logits")?; }
        }
        f.flush()?;
        println!("section {i} {:.1}s", t0.elapsed().as_secs_f64());
    }
    Ok(())
}

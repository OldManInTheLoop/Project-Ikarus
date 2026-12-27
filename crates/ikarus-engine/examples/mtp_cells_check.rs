//! Zellen des Entwurfskopfs nach gemeinsamem Decode (`decode_jobs` mit 8 Slots) gegen denselben Weg Slot für Slot: gleicher
//! Folgezustand samt MTP-KV, gleiche Entwürfe danach. Dazu die besten Logits von der Karte (`decode_best`, `verify_best`) gegen eine
//! Auswahl aus allen, und die Zeit je Schritt.
//! Aufruf: mtp_cells_check <gguf> <ids.bin> [Länge des kürzesten Texts] [Schritte]. Flash-Next: IKARUS_MTP_HEAD, IKARUS_POOL_GIB.
use ikarus_engine::engine::{resident::{Best, Part, Resident}, Engine, Mode};
use ikarus_loader::model::{LoadOptions, Model};
type E = Box<dyn std::error::Error>;
fn main() -> Result<(), E> {
    let a: Vec<String> = std::env::args().collect();
    let ids: Vec<u32> = std::fs::read(&a[2])?.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    o.mtp_head = std::env::var_os("IKARUS_MTP_HEAD").map(Into::into);
    let m = Model::load(&o)?;
    let gib: f64 = std::env::var("IKARUS_POOL_GIB").map_or(16.0, |v| v.parse().unwrap());
    let engine = if m.offload.is_some() { Engine::new_offloaded_slots(&m, 4096, 8192, 8, move || Ok((gib * (1u64 << 30) as f64) as usize))? }
        else { Engine::new(&m, 4096, 8192, Mode::Fast)? };
    let mut dev = Resident::new(engine, 8)?.with_decode_gemv(true);
    dev.mtp_enable()?;
    #[allow(non_snake_case)]
    let N: usize = a.get(3).map_or(300, |v| v.parse().unwrap());
    let steps = a.get(4).map_or(40, |v| v.parse().unwrap());
    let text = |s: usize| &ids[s * 9001..s * 9001 + N + s * 7 + steps + 1];
    // Die 64 besten, bei Gleichstand die kleinere Nummer zuerst, Werte als Bits.
    let sorted = |all: &[f32]| {
        let mut v: Vec<(u32, f32)> = all.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v[..64].iter().map(|c| (c.0, c.1.to_bits())).collect::<Vec<_>>()
    };
    let near = |rows: Vec<Best>| rows.into_iter().map(|r| match r { Best::Top(v) => v.into_iter().map(|c| (c.0, c.1.to_bits())).collect(), Best::All(v) => { println!("alle Logits gebraucht"); sorted(&v) } }).collect::<Vec<_>>();
    let (mut seen_near, mut wrong) = (Vec::<Vec<Vec<(u32, u32)>>>::new(), 0);
    let mut kept = Vec::new();
    let mut seen = Vec::new();
    for joint in [false, true] {
        for s in 0..8 { let n = N + s * 7; dev.prefill(N > 400, &[Part { slot: s, start: 0, ids: &text(s)[..n], last: true, next: &[] }], None)?; }
        let (mut ms, mut full) = (Vec::new(), Vec::new());
        for k in 0..steps {
            let jobs: Vec<_> = (0..8).map(|s| (s, N + s * 7 + k, text(s)[N + s * 7 + k])).collect();
            let t = std::time::Instant::now();
            if joint && k % 2 == 1 {
                let all = dev.decode_jobs(&jobs)?;
                full.push(t.elapsed().as_secs_f64() * 1e3);
                kept.push((k, all));
                continue;
            }
            if joint { near(dev.decode_best(&jobs)?); } else {
                let mut rows = Vec::new();
                for j in &jobs { rows.extend(near(dev.decode_best(&[*j])?)); }
                seen_near.push(rows);
            }
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(f64::total_cmp);
        full.sort_by(f64::total_cmp);
        if joint { println!("mit allen Logits: {:.2} ms", full[full.len() / 2]); }
        println!("{}: {:.2} ms je Schritt mit 8 Zeilen", if joint { "gemeinsam" } else { "einzeln" }, ms[ms.len() / 2]);
        let mut all = Vec::new();
        for s in 0..8 {
            let digest = dev.state_digest(s)?;
            let at = N + s * 7 + steps;
            all.push((digest, dev.draft(s, at, text(s)[at], 3)?.into_iter().map(|d| (d.0, d.1.to_bits())).collect::<Vec<_>>()));
        }
        seen.push(all);
    }
    // Erst nach der Messung, denn das Sortieren lässt die Karte zwischen den Schritten warten.
    for (k, all) in &kept { for (o, near) in all.iter().zip(&seen_near[*k]) { wrong += usize::from(sorted(&o.logits) != *near); } }
    // Prüfschritt: dieselben Zeilen einmal ausgewählt, einmal ganz.
    let at = N + steps;
    dev.verify(0, at, &text(0)[at - 3..at + 1])?;
    let top: Vec<Vec<_>> = dev.verify_best(4)?.ok_or("keine Auswahl")?.iter().map(|r| r.iter().map(|c| (c.0, c.1.to_bits())).collect()).collect();
    let all = dev.verify_rows(4)?.to_vec();
    for (r, t) in all.chunks(all.len() / 4).zip(&top) { wrong += usize::from(sorted(r) != *t); }
    let t = std::time::Instant::now();
    for _ in 0..50 { dev.verify_best(4)?; }
    println!("Auswahl aus 4 Zeilen: {:.2} ms, falsche Zeilen: {wrong}", t.elapsed().as_secs_f64() * 20.0);
    dev.abort(0)?;
    let same: Vec<_> = (0..8).map(|s| (seen[0][s].0 == seen[1][s].0, seen[0][s].1 == seen[1][s].1)).collect();
    println!("Zustand, Entwürfe gleich je Slot: {same:?}");
    if wrong > 0 || same.iter().any(|s| !s.1) { return Err("Zellen verschieden".into()); }
    Ok(())
}

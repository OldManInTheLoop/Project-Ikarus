//! Gemeinsamer Decode von N Slots auf Qwen3.8-Flash-Next: Zeit je Schritt, fehlende Experten, auf Wunsch Zeitstempel der Karte.
//! Aufruf: flash_batch_bench POOL_GIB SCHRITTE N,N,... IDS-DATEI...   (IKARUS_GGUF; je Slot reihum eine Datei mit Token-IDs als Text)
//! IKARUS_SPANNEN=DATEI hängt je Slotzahl acht Schritte an (Format wie flash_check, Auswertung nach Zeilenzahl).
use ikarus_engine::engine::{resident::Resident, Engine};
use ikarus_loader::model::{LoadOptions, Model};
use std::{io::Write as _, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let pool = (a[0].parse::<f64>()? * (1u64 << 30) as f64) as usize;
    let steps: usize = a[1].parse()?;
    let counts: Vec<usize> = a[2].split(',').map(|v| v.parse().unwrap()).collect();
    let texts: Vec<Vec<u32>> = a[3..].iter().map(|f| std::fs::read_to_string(f).unwrap().split_whitespace().map(|v| v.parse().unwrap()).collect()).collect();
    let model = Model::load(&LoadOptions::new(std::env::var("IKARUS_GGUF")?))?;
    let most = *counts.iter().max().unwrap();
    let engine = Engine::new_offloaded_slots(&model, 2048, 8192, most.max(2), move || Ok(pool))?;
    println!("Pool: {} Experten je Schicht", engine.pool_slots().unwrap());
    let mut dev = Resident::new(engine, most.max(2))?;
    let mut file = std::env::var("IKARUS_SPANNEN").ok().map(|f| std::io::BufWriter::new(std::fs::File::create(f).unwrap()));
    for &n in &counts {
        let mut next = Vec::new();
        for s in 0..n {
            // Mehr Slots als Dateien: spätere beginnen mitten im Text.
            let ids = &texts[s % texts.len()];
            let ids = &ids[(s / texts.len() * 40).min(ids.len() / 2)..];
            let (mut pos, mut out) = (0, None);
            for c in ids[..ids.len().min(4000)].chunks(2048) { out = dev.run(s, pos, c, true, None)?; pos += c.len(); }
            let l = out.unwrap().logits;
            next.push((s, pos, (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32));
        }
        let mut ms = Vec::new();
        let mut before = dev.pool_stats().unwrap();
        for step in 0..steps {
            let traced = file.is_some() && step >= steps - 8;
            if step == steps / 3 { before = dev.pool_stats().unwrap(); ms.clear(); }
            if traced && step == steps - 8 { ikarus_l0::trace::start(&model.device, 60_000)?; }
            let t = Instant::now();
            let won = dev.decode_top1(&next)?;
            for (j, (id, _)) in next.iter_mut().zip(won) { (j.1, j.2) = (j.1 + 1, id); }
            if !traced { ms.push(t.elapsed().as_secs_f64() * 1e3); }
            if traced {
                for s in ikarus_l0::trace::take(&model.device)? { writeln!(file.as_mut().unwrap(), "{step} {n} {:x} {:.0} {:.0} {:.0} {}", s.list, s.start, s.end, s.queued, s.name)?; }
                if step + 1 < steps { ikarus_l0::trace::start(&model.device, 60_000)?; }
            }
        }
        let (now, k) = (dev.pool_stats().unwrap(), (steps - steps / 3) as f64);
        ms.sort_by(f64::total_cmp);
        println!("{n} Slots: {:.1} ms je Schritt (Median), {:.0} tok/s; Experten gebraucht {:.0}, nachgeladen {:.1}, {:.0} MiB je Schritt", ms[ms.len() / 2], n as f64 * 1e3 / ms[ms.len() / 2],
            (now.used - before.used) as f64 / k, (now.missed - before.missed) as f64 / k, (now.bytes - before.bytes) as f64 / k / 1048576.0);
    }
    Ok(())
}

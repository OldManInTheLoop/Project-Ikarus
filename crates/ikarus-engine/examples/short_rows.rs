//! Zeit kurzer Fortsetzungen (Werkzeugantworten) im Fast- und im Decode-Weg.
//! Aufruf: short_rows <gguf> <ids.u32> [Vorlauf, Standard 736] [Logits-Datei]
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let ids: Vec<u32> = std::fs::read(&a[2])?.as_chunks::<4>().0.iter().map(|v| u32::from_le_bytes(*v)).collect();
    let head: usize = a.get(3).map_or(Ok(736), |s| s.parse())?;
    let mut dump = Vec::new();
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let m = Model::load(&o)?;
    let mut ring = PleUring::new(&m.ple, 256)?;
    let mut e = Engine::new_budgeted(&m, 4096, head + 8192, Mode::Fast)?;
    if std::env::var_os("IKARUS_PROFILE").is_some() {
        // Phasenzeiten mit Sync je Phase: nur untereinander vergleichbar, nicht mit den Zeiten unten.
        for n in [8usize, 24, 31, 32] {
            e.profile = None;
            e.reset()?;
            e.step(&mut ring, &ids[..head], false)?;
            e.profile = Some(Default::default());
            e.step(&mut ring, &ids[head..head + n], true)?;
            let mut v: Vec<_> = e.profile.take().into_iter().flatten().collect();
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            println!("{n} Zeilen: {}", v.iter().take(9).map(|(k, t)| format!("{k} {:.1}", t * 1e3)).collect::<Vec<_>>().join(" | "));
        }
        return Ok(());
    }
    println!("Zeilen | Fast ms | Decode ms | max |dLogit| | Top-1 gleich");
    let only: Option<Vec<usize>> = std::env::var("ROWS").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect());
    for n in [1usize, 2, 4, 8, 12, 16, 20, 24, 28, 31, 32, 40, 48, 56, 63, 64, 96, 128, 160, 192, 256, 384, 512, 608, 1024, 2048, 4096] {
        if only.as_ref().is_some_and(|o| !o.contains(&n)) { continue; }
        let mut ms = [f64::MAX; 2];
        let mut lg = [Vec::new(), Vec::new()];
        for (k, mode) in [Mode::Fast, Mode::Decode].into_iter().enumerate() {
            if k == 1 && n > 63 { continue; }
            for _ in 0..4 {
                e.mode = Mode::Fast;
                e.reset()?;
                let mut p = 0;
                while p < head { let c = (head - p).min(4096); e.step(&mut ring, &ids[p..p + c], false)?; p += c; }
                e.mode = mode;
                let t = std::time::Instant::now();
                lg[k] = e.step(&mut ring, &ids[head..head + n], true)?.ok_or("Logits")?.logits;
                ms[k] = ms[k].min(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        dump.extend(lg[0].iter().flat_map(|v| v.to_le_bytes()));
        let top = |v: &[f32]| v.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).map(|x| x.0);
        if n > 63 { println!("{n:4} | {:7.2} |", ms[0]); continue; }
        let d = lg[0].iter().zip(&lg[1]).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        println!("{n:4} | {:7.2} | {:7.2} | {d:.3} | {}", ms[0], ms[1], top(&lg[0]) == top(&lg[1]));
    }
    if let Some(p) = a.get(4) { std::fs::write(p, dump)?; }
    Ok(())
}

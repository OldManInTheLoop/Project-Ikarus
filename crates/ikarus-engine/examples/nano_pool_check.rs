//! Warum wird Nano nach langen Prompts langsamer? Immer derselbe Text (MTP, Temperatur 0), dazwischen je eine Änderung:
//! lange Prompts in anderen Folgen, ein kleinerer Expertenpool, Rückgabe des KV.
//!   nano_pool_check KURZ.ids LANG.ids [Token]     NANO_NUR=1: nur Wiederholungen ohne Änderung, zur Kontrolle. IKARUS_GGUF: erster Teil. NANO_POOL_GIB (20,6)
use ikarus_engine::engine::nano::Nano;
use ikarus_loader::nano::NanoModel;
use std::{sync::{Arc, atomic::{AtomicUsize, Ordering::Relaxed}}, time::Instant};

type R<T> = Result<T, Box<dyn std::error::Error>>;
const GIB: f64 = (1u64 << 30) as f64;
fn best(l: &[f32]) -> u32 { (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b]).then(b.cmp(&a))).unwrap() as u32 }
fn ids(f: &str) -> R<Vec<u32>> { Ok(std::fs::read_to_string(f)?.split_whitespace().map(|v| v.parse()).collect::<Result<_, _>>()?) }

fn text(n: &mut Nano, name: &str, p: &[u32], new: usize) -> R<()> {
    let mut last = best(&n.step(0, 0, p, true)?.unwrap());
    let (mut out, mut rounds, mut ms, mut lost) = (vec![last], 0, [0.0; 4], [0u64; 4]);
    let from = n.pool_stats();
    while out.len() < new {
        let (pos, quarter) = (n.position(0), out.len() * 4 / new);
        let (t, before) = (Instant::now(), n.pool_stats());
        let w: Vec<u32> = std::iter::once(last).chain(n.draft(0, pos, last, 3)?.iter().map(|d| d.0)).collect();
        let v = n.verify(0, pos, &w)?;
        let k = (0..w.len() - 1).take_while(|&i| v[i].0 == w[i + 1]).count();
        n.accept(0, k + 1)?;
        out.extend(v[..=k].iter().map(|v| v.0));
        last = v[k].0;
        ms[quarter] += t.elapsed().as_secs_f64() * 1e3;
        lost[quarter] += n.pool_stats().missed - before.missed;
        rounds += 1;
    }
    let (now, sum) = (n.pool_stats(), ms.iter().sum::<f64>());
    let hash = out[..new].iter().fold(0xcbf29ce484222325u64, |h, &v| (h ^ v as u64).wrapping_mul(0x100000001b3));
    println!("{name:28} Pool {:3}  {:6.1} tok/s  {:5.2} ms je Runde  {:5.2} Token je Runde  gefehlt {:4.1} % ({:.0} je Runde)  Viertel ms {:.0?} gefehlt {lost:?}  Text {hash:016x}  Last {}",
        n.pool_slots(), (out.len() - 1) as f64 / sum * 1e3, sum / rounds as f64, (out.len() - 1) as f64 / rounds as f64,
        100.0 * (now.missed - from.missed) as f64 / (now.used - from.used) as f64, (now.missed - from.missed) as f64 / rounds as f64, ms,
        std::fs::read_to_string("/proc/loadavg")?.split(' ').next().unwrap());
    Ok(())
}

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (short, long, new) = (ids(&a[0])?, ids(&a[1])?, a.get(2).map_or(Ok(300), |v| v.parse())?);
    let m = NanoModel::load(std::path::Path::new(&std::env::var("IKARUS_GGUF")?), 0xe223, 12)?;
    let pool = std::env::var("NANO_POOL_GIB").map_or(Ok(20.6), |v| v.parse::<f64>())?;
    let room = Arc::new(AtomicUsize::new((pool * GIB) as usize));
    let r = room.clone();
    let mut n = Nano::new(&m, 8192, 131072, 5, true, move || Ok(r.load(Relaxed)))?;
    let fill = |n: &mut Nano, s: usize, len: usize| -> R<()> {
        if !n.ensure(s, len)? { return Err("kein Platz für den KV".into()); }
        for (i, c) in long[s * 1000..][..len].chunks(8192).enumerate() { n.step(s, i * 8192, c, false)?; }
        Ok(())
    };
    for _ in 0..if std::env::var_os("NANO_NUR").is_some() { 15 } else { 3 } { text(&mut n, "frisch", &short, new)?; }
    if std::env::var_os("NANO_NUR").is_some() { return Ok(()); }
    // Genug Platz: Der Pool bleibt gleich groß, nur sein Inhalt wechselt.
    room.store(GIB as usize, Relaxed);
    fill(&mut n, 1, 25_000)?;
    for _ in 0..3 { text(&mut n, "nach 25K, Pool gleich", &short, new)?; }
    // Kein Platz: Der KV der nächsten Folgen kommt aus dem Pool.
    room.store(0, Relaxed);
    fill(&mut n, 2, 12_000)?;
    for _ in 0..3 { text(&mut n, "nach 12K, Pool kleiner", &short, new)?; }
    fill(&mut n, 3, 25_000)?;
    for _ in 0..3 { text(&mut n, "nach 25K, Pool kleiner", &short, new)?; }
    // KV zurück an den Pool.
    for s in 1..4 { n.trim_idle(s)?; }
    room.store((0.5 * GIB) as usize, Relaxed);
    fill(&mut n, 4, 5_000)?;
    n.trim_idle(4)?;
    for _ in 0..3 { text(&mut n, "KV zurückgegeben", &short, new)?; }
    Ok(())
}

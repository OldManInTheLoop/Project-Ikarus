//! Prüft einen GGUF-Dateisatz und zeigt eine Übersicht.
//! Aufruf: ikarus-inspect <erster-shard.gguf> [--tensors <Namensteil>]
use ikarus_loader::Dataset;
use std::collections::BTreeMap;

fn main() {
    let Some(p) = std::env::args().nth(1) else { eprintln!("Aufruf: ikarus-inspect <erster-shard.gguf>"); std::process::exit(2) };
    let t0 = std::time::Instant::now();
    let ds = match Dataset::open(&p) { Ok(d) => d, Err(e) => { eprintln!("FEHLER: {e}"); std::process::exit(1) } };
    let dt = t0.elapsed();
    println!("Architektur {:?}, {} Shards, {} Tensoren, Kopf geprüft in {:.1} ms",
        ds.architecture(), ds.shards.len(), ds.tensor_count(), dt.as_secs_f64() * 1e3);
    for (i, s) in ds.shards.iter().enumerate() {
        println!("  Shard {i}: {} · {} Tensoren · {:.3} GiB · Daten ab {}", s.path.display(), s.tensors.len(), s.weight_bytes() as f64 / (1u64 << 30) as f64, s.data_start);
    }
    let mut by: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    for l in ds.tensors() { let e = by.entry(l.info.ty.to_string()).or_default(); e.0 += 1; e.1 += l.info.bytes; }
    for (k, (n, b)) in &by { println!("  {k:8} {n:4} Tensoren {:9.3} GiB", *b as f64 / (1u64 << 30) as f64); }
    let a: Vec<String> = std::env::args().collect();
    if let Some(i) = a.iter().position(|x| x == "--tensors") {
        let pat = a.get(i + 1).map(String::as_str).unwrap_or("");
        for l in ds.tensors().filter(|l| l.info.name.contains(pat)) {
            println!("  {:48} {:8} {:?}", l.info.name, l.info.ty.to_string(), l.info.dims);
        }
    }
}

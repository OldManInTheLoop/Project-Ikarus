//! Upload-Probe: ikarus upload <erster-shard> <threads> <limit-MiB|0=alles> [verify]
use ikarus_loader::{Dataset, upload};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let d = Dataset::open(&a[1]).unwrap();
    let threads: usize = a[2].parse().unwrap();
    let lim: u64 = a[3].parse().unwrap();
    let dev = ikarus_l0::Device::open(0xe223).unwrap();
    let g = &d.shards[0];
    let (ds, st) = upload::upload_shard(&dev, g, threads, (lim > 0).then_some(lim << 20)).unwrap();
    println!("{:.3} GiB in {:.3} s = {:.2} GB/s ({} Fäden)", st.bytes as f64 / (1u64 << 30) as f64, st.seconds, st.bytes as f64 / st.seconds / 1e9, threads);
    if a.get(4).map(|s| s == "verify").unwrap_or(false) {
        upload::verify_shard(&dev, g, &ds).unwrap();
        println!("Rücklesen: bitgleich mit der Datei");
    }
    unsafe { dev.free(ds.mem.ptr) }.unwrap();
}

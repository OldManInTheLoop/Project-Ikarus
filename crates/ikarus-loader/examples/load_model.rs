//! Lädt das ganze Modell: load_model <erster-shard> [langfix.lfx] [verify]
use ikarus_loader::model::{LoadOptions, Model};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let mut o = LoadOptions::new(&a[1]);
    o.langfix = a.get(2).filter(|s| s.ends_with(".lfx")).map(Into::into);
    o.verify_readback = a.iter().any(|s| s == "verify");
    let m = Model::load(&o).unwrap();
    let r = m.report;
    println!("{}: {:.3} GiB Gewichte im VRAM, {} Tensoren, Sprachfix {}",
        m.device.info.name, r.upload_bytes as f64 / (1u64 << 30) as f64, m.catalog.device_tensors(true).len(), m.langfix.is_some());
    println!("Kopf {:.3} s · Katalog/PLE/Sprachfix {:.3} s · Gerät {:.3} s · Upload {:.3} s · Rücklesen {:.3} s · gesamt {:.3} s",
        r.header_s, r.catalog_s, r.device_s, r.upload_s, r.verify_s, r.total_s);
    let bad = m.catalog.device_tensors(true).iter().filter(|t| m.device_ptr(t).is_none()).count();
    println!("Tensoren ohne Geräteadresse: {bad}; PLE-Tabelle auf der SSD: {}", m.device_ptr(&m.catalog.ple_table).is_none());
}

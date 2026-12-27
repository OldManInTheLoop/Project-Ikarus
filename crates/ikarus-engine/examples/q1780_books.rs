use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{
    model::{LoadOptions, Model},
    ple::PleUring,
};
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    let ids: Vec<u32> = std::fs::read(&a[2])?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| u32::from_le_bytes(*v))
        .collect();
    assert_eq!(ids.len(), 8 * 262144);
    assert!(ids.iter().all(|v| *v < 248320));
    if a[1] == "smoke" {
        println!("8 sections");
        return Ok(());
    }
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let m = Model::load(&o)?;
    let mut ring = PleUring::new(&m.ple, 256)?;
    let mut e = Engine::new_budgeted(&m, 4096, 8192, Mode::Fast)?;
    let mut f = std::io::BufWriter::new(std::fs::File::create(&a[3])?);
    for (i, part) in ids.chunks_exact(262144).enumerate() {
        e.mode = Mode::Fast;
        e.reset()?;
        let mut row = e.step(&mut ring, &part[..4096], true)?.unwrap();
        e.mode = Mode::Decode;
        for t in 0..128 {
            assert_eq!(row.logits.len(), 248320);
            let bytes: Vec<u8> = row
                .logits
                .iter()
                .flat_map(|x| {
                    assert!(x.is_finite());
                    x.to_le_bytes()
                })
                .collect();
            f.write_all(&bytes)?;
            if t < 127 {
                row = e.step(&mut ring, &part[4096 + t..4097 + t], true)?.unwrap();
            }
        }
        println!("section {i}");
    }
    f.flush()?;
    Ok(())
}

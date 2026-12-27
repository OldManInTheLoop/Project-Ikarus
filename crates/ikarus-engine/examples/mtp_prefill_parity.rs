use ikarus_engine::engine::{Engine, Mode, Output, resident::Resident};
use ikarus_loader::model::{LoadOptions, Model};

const BOOK: usize = 262144;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let raw = std::fs::read(&a[2])?;
    let books: Vec<u32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let model = Model::load(&o)?;
    let engine = Engine::new(&model, 4096, 8192, Mode::Fast)?;
    let mut dev = Resident::new(engine, 2)?.with_decode_gemv(true);
    let run =
        |dev: &mut Resident, slot: usize, n: usize| -> Result<Output, Box<dyn std::error::Error>> {
            let p = &books[slot * BOOK..slot * BOOK + n];
            Ok(dev.run(slot, 0, p, true, None)?.ok_or("no output")?)
        };
    use std::io::{Read, Write};
    let mtp = a[3] == "mtp";
    let mut file = if mtp {
        dev.mtp_enable()?;
        std::fs::File::open(&a[4])?
    } else {
        assert_eq!(a[3], "raw");
        std::fs::File::create_new(&a[4])?
    };
    for n in [40, 63, 64, 258, 576, 4096] {
        for slot in 0..2 {
            let got = run(&mut dev, slot, n)?;
            assert_eq!(got.logits.len(), 248320);
            assert_eq!(got.hidden.len(), 2048);
            for row in [&got.logits, &got.hidden] {
                assert!(ikarus_engine::buf::finite_row(row));
                let bytes: Vec<_> = row.iter().flat_map(|x| x.to_le_bytes()).collect();
                if mtp {
                    let mut expected = vec![0; bytes.len()];
                    file.read_exact(&mut expected)?;
                    assert!(bytes == expected, "slot={slot} n={n} mismatch");
                } else {
                    file.write_all(&bytes)?;
                }
            }
            println!("mtp={mtp} slot={slot} n={n} logits + hidden OK");
        }
    }
    if mtp {
        assert_eq!(file.read(&mut [0u8])?, 0);
    }
    Ok(())
}

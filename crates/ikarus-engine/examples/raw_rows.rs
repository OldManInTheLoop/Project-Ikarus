//! Compare files from two invocations: raw_rows <gguf> <context> <slots> <new-file> [langfix.lfx].
//! Outputs are before the sampler, with the language fix applied if its file is given.
use ikarus_engine::engine::{Engine, Mode, resident::Resident};
use ikarus_loader::model::{LoadOptions, Model};
use std::io::Write;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (ctx, w): (usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap());
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    o.langfix = a.get(5).map(Into::into);
    let m = Model::load(&o).expect("Modell");
    let e = Engine::new(&m, 1024, ctx + 64, Mode::Fast).expect("Engine");
    let mut d = Resident::new(e, w).unwrap().with_decode_gemv(true);
    let mut file = std::io::BufWriter::new(std::fs::File::create_new(&a[4]).unwrap());
    for i in 0..w {
        let ids: Vec<u32> = (0..ctx)
            .map(|j| 1000 + ((j * 7 + i * 131) % 50_000) as u32)
            .collect();
        for (k, c) in ids.chunks(1024).enumerate() {
            d.run(i, k * 1024, c, k * 1024 + c.len() == ids.len(), None)
                .unwrap();
        }
    }

    // Include every width and its follow-up, reversing slot order for odd ticks.
    for k in 0..16 {
        let width = w - (k / 2) % w;
        let mut jobs: Vec<_> = (0..width)
            .map(|i| (i, ctx + k, 9000 + (i * 21 + k) as u32))
            .collect();
        if k % 2 == 1 {
            jobs.reverse();
        }
        let out = d.decode_jobs(&jobs).unwrap();
        assert_eq!(out.len(), width);
        for ((slot, _, _), row) in jobs.into_iter().zip(out) {
            assert_eq!((row.logits.len(), row.hidden.len()), (248320, 2048));
            for x in row.logits.iter().chain(&row.hidden) {
                assert!(x.is_finite());
                file.write_all(&x.to_le_bytes()).unwrap();
            }
            println!("{k} {slot} {:?}", d.state_digest(slot).unwrap());
        }
    }
    file.flush().unwrap();
}

//! Hängt das Ergebnis eines Prompts davon ab, wo er geteilt wird? Der Planer schneidet auf Vielfache von 64 und lässt nie weniger als 64.
//! Aufruf: split_check <gguf> <prompts.txt>; je Zeile Token-IDs, höchstens 4096. Verglichen werden Logits und Zustand mit dem ganzen Prompt.
//! Rückgabe 1 bei einer Abweichung.
use ikarus_engine::engine::{resident::{Part, Resident}, Engine, Mode};
use ikarus_loader::model::{LoadOptions, Model};
type E = Box<dyn std::error::Error>;

fn main() -> Result<(), E> {
    let a: Vec<String> = std::env::args().collect();
    let prompts: Vec<Vec<u32>> = std::fs::read_to_string(&a[2])?.lines().filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().map(|v| v.parse().unwrap()).collect()).collect();
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let m = Model::load(&o)?;
    let mut dev = Resident::new(Engine::new(&m, 4096, 8192, Mode::Fast)?, 2)?.with_decode_gemv(true);
    let mut run = |cuts: &[usize], ids: &[u32]| -> Result<_, E> {
        let (mut at, mut out) = (0, None);
        for &end in cuts.iter().chain([&ids.len()]) {
            let part = Part { slot: 0, start: at, ids: &ids[at..end], last: end == ids.len(), next: &[] };
            out = dev.prefill(ids.len() > 512, &[part], None)?.unwrap().pop().unwrap();
            at = end;
        }
        Ok((out.unwrap().logits, dev.confirmed_digest(0)?))
    };
    let mut bad = false;
    for ids in &prompts {
        let n = ids.len();
        run(&[], ids)?;
        let want = run(&[], ids)?;
        for cut in [64, 128, 192, 256, 1024, n / 64 * 64 - 64, n / 64 * 64 - 128, n / 64 * 64 - 192, n / 64 * 64 - 256] {
            if cut == 0 || cut + 64 > n { continue; }
            let got = run(&[cut], ids)?;
            let far = got.0.iter().zip(&want.0).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            let same = got == want;
            println!("{n} Token, Schnitt {cut:4}, Rest {:4}: {} Logits max |Δ| {far:.2e}", n - cut, if same { "bitgleich" } else { "ANDERS   " });
            bad |= !same;
        }
    }
    println!("{}", if bad { "ABHÄNGIG VOM SCHNITT" } else { "BESTANDEN" });
    if bad { std::process::exit(1); }
    Ok(())
}

//! Greedy-Ausgaben für viele Prompts (Option B, ohne MTP), etwa als Korpus für ein Draft-Vokabular.
//! Aufruf: gen_ids <gguf> <n> <prompts.txt> <aus.txt>; prompts.txt: je Zeile kommagetrennte IDs (Chat-Vorlage
//! schon enthalten). aus.txt: je Prompt eine Zeile mit den erzeugten IDs (Stopp bei <|im_end|> oder n).
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
use std::io::Write;

const IM_END: u32 = 248_046;

fn argmax(v: &[f32]) -> u32 { let mut b = 0; for i in 1..v.len() { if v[i] > v[b] { b = i; } } b as u32 }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n: usize = a[2].parse().unwrap();
    let prompts: Vec<Vec<u32>> = std::fs::read_to_string(&a[3]).unwrap().lines().filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(|x| x.trim().parse().unwrap()).collect()).collect();
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let ctx = prompts.iter().map(Vec::len).max().unwrap_or(0) + n + 16;
    let mut e = Engine::new(&m, 512, ctx, Mode::Fast).expect("Engine");
    let mut f = std::fs::File::create(&a[4]).unwrap();
    let (mut total, t0) = (0usize, std::time::Instant::now());
    for (i, p) in prompts.iter().enumerate() {
        e.reset().unwrap();
        e.mode = Mode::Fast;
        e.greedy = false;
        let out = e.step(&mut ring, p, true).unwrap().unwrap();
        let mut toks = vec![argmax(&out.logits)];
        e.mode = Mode::Decode;
        e.greedy = true;
        while toks.len() < n && *toks.last().unwrap() != IM_END {
            e.step(&mut ring, &[*toks.last().unwrap()], true).unwrap();
            toks.push(e.top1.unwrap().0);
        }
        total += toks.len();
        writeln!(f, "{}", toks.iter().map(u32::to_string).collect::<Vec<_>>().join(",")).unwrap();
        eprintln!("Prompt {}/{}: {} Token", i + 1, prompts.len(), toks.len());
    }
    println!("{} Prompts, {total} Token in {:.1} s", prompts.len(), t0.elapsed().as_secs_f64());
}

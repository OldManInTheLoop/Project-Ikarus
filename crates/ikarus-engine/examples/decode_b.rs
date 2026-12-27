//! Option B (#167): Modell mit freigebbaren Experten, Engine Fast (alle 40 Schichten W4, GGUF-Experten frei),
//! Paris-Prefill + N Greedy-Schritte Decode über Neons W4-GEMV. Gegenprobe: Folge wie der Exact-Lauf
//! (decode_check) und Fast-Prefill der ganzen Folge (W4A8 ab 32 Zeilen).
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};

fn argmax(v: &[f32]) -> u32 { (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap() as u32 }

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let steps: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(32);
    let prompt: Vec<u32> = vec![760, 6511, 314, 9338, 369];
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    {
        let mut e = Engine::new(&m, 512, 4096, Mode::Fast).expect("Engine");
        assert!(e.experts_released, "Option B nicht aktiv");
        let mut out = e.step(&mut ring, &prompt, true).unwrap().unwrap();
        println!("Paris Top-1 {} ({:.5})", argmax(&out.logits), out.logits[argmax(&out.logits) as usize]);
        e.mode = Mode::Decode;
        let (mut toks, mut times) = (Vec::new(), Vec::new());
        for _ in 0..steps {
            let t = argmax(&out.logits);
            toks.push(t);
            let t0 = std::time::Instant::now();
            out = e.step(&mut ring, &[t], true).unwrap().unwrap();
            times.push(t0.elapsed().as_secs_f64());
        }
        println!("erzeugt: {toks:?}");
        let exact: [u32; 7] = [11751, 13, 561, 6511, 314, 9338, 369];
        let same = toks.iter().enumerate().take_while(|&(i, &t)| t == exact[i % 7]).count();
        println!("gleich der Exact-Folge (decode_check): {same}/{steps} Tokens");
        let mut s = times[1..].to_vec();
        s.sort_by(f64::total_cmp);
        println!("Decode B1 Option B: Median {:.2} ms = {:.1} tok/s, {} Starts/Schritt", s[s.len() / 2] * 1e3, 1.0 / s[s.len() / 2], e.launches);
        let last = out.logits.clone();
        e.reset().unwrap();
        e.mode = Mode::Fast;
        let mut all = prompt.clone();
        all.extend_from_slice(&toks);
        let full = e.step(&mut ring, &all, true).unwrap().unwrap();
        let mx = last.iter().zip(&full.logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        println!("Gegenprobe Fast-Prefill {} Tokens (W4A8): max |Δ Logit| {mx:.3}, Top-1 {}", all.len(),
            if argmax(&last) == argmax(&full.logits) { "gleich" } else { "VERSCHIEDEN" });
    }
}

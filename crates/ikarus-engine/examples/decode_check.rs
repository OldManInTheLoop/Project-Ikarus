//! Decode im selben Gerätegraphen: Prompt (Exact) → N Greedy-Schritte (Decode, je 1 Zeile).
//! Prüfung: Logits des letzten Decode-Schritts gegen einen Exact-Prefill von Prompt + erzeugten Tokens.
//! Aufruf: decode_check <erster-shard.gguf> [Schritte]
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};

fn argmax(v: &[f32]) -> u32 {
    assert!(ikarus_engine::buf::finite_row(v));
    (0..v.len()).max_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap().then(b.cmp(&a))).unwrap() as u32
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let steps: usize = a.get(2).map(|s| s.parse().unwrap()).unwrap_or(32);
    let prompt: Vec<u32> = vec![760, 6511, 314, 9338, 369];
    let m = Model::load(&LoadOptions::new(&a[1])).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    {
        let mut e = Engine::new(&m, 512, 4096, Mode::Exact).expect("Engine");
        let mut out = e.step(&mut ring, &prompt, true).unwrap().unwrap();
        let mut toks = Vec::new();
        let mut times = Vec::new();
        let (mut host, mut gpu_end) = (Vec::new(), Vec::new());
        e.mode = Mode::Decode;
        e.replay = std::env::var_os("IKARUS_REPLAY").is_some();
        println!("Liste: {}", if e.replay { "aufgezeichnet (ein Submit je Schritt)" } else { "Immediate In-Order" });
        let prof = std::env::var_os("IKARUS_PROFILE").is_some();
        for _ in 0..steps {
            let t = argmax(&out.logits);
            toks.push(t);
            if prof && toks.len() == steps { e.profile = Some(Default::default()); }
            let t0 = std::time::Instant::now();
            out = e.step(&mut ring, &[t], true).unwrap().unwrap();
            times.push(t0.elapsed().as_secs_f64());
            host.push(e.host_s); gpu_end.push(e.total_s);
        }
        if let Some(p) = e.profile.take() {
            let mut v: Vec<_> = p.into_iter().collect(); v.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (k, t) in v { println!("    {k:14} {:7.2} ms", t * 1e3); }
        }
        let last = out.logits.clone();
        let med = |v: &[f64]| { let mut v = v[1..].to_vec(); v.sort_by(f64::total_cmp); v[v.len() / 2] * 1e3 };
        println!("  davon: Anhängen bis letzter Start {:.2} ms, Ende step (inkl. Sync, Logits, KV-Status) {:.2} ms", med(&host), med(&gpu_end));
        println!("erzeugt: {toks:?}");
        let mut s = times[1..].to_vec();
        s.sort_by(f64::total_cmp);
        println!("Decode B1 (1 Zeile, Schritt inkl. PLE von SSD, Sync, Logits zurück): Median {:.2} ms = {:.1} tok/s, min {:.2} ms, {} Starts/Schritt",
            s[s.len() / 2] * 1e3, 1.0 / s[s.len() / 2], s[0] * 1e3, e.launches);

        // Gegenprobe: alles in einem Exact-Prefill.
        e.reset().unwrap();
        e.mode = Mode::Exact;
        let mut all = prompt.clone();
        all.extend_from_slice(&toks);
        let full = e.step(&mut ring, &all, true).unwrap().unwrap();
        let mx = ikarus_engine::buf::max_error(&last, &full.logits);
        let same = argmax(&last) == argmax(&full.logits);
        println!("Gegenprobe {} Tokens: max |Δ Logit| {mx:.2e}, Top-1 {}", all.len(), if same { "gleich" } else { "VERSCHIEDEN" });
        if !same || mx > 1e-3 { std::process::exit(1) }
    }
}

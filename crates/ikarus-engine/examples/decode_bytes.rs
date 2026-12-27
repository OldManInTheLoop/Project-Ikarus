//! Gelesene Gewichtsbytes je Decode-Token (Untergrenze für B1): dicht (alle Schichten 0..40 ohne Experten, lm_head,
//! HC-Ausgang) und Experten (8 von n aktiv, GGUF bzw. Option-B-W4 mit 4 Bit + f32-Skala je 32).
//! Aufruf: decode_bytes <gguf>. Liest nur den Kopf, keine GPU.
use ikarus_loader::{catalog::{Catalog, Mixer, Tensor}, Dataset};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ds = Dataset::open(&a[1]).expect("GGUF");
    let c = Catalog::build(&ds).expect("Katalog");
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    let (mut dense, mut exp_gguf, mut exp_w4) = (0u64, 0u64, 0u64);
    let mut groups: std::collections::BTreeMap<&str, u64> = Default::default();
    let mut add = |k: &'static str, t: &Tensor, d: &mut u64| { *d += t.bytes; *groups.entry(k).or_default() += t.bytes; };
    for ly in c.layers.iter().take(40) {
        for t in [&ly.hc_attn.up, &ly.hc_attn.down_inject, &ly.hc_ffn.up, &ly.hc_ffn.down_inject] { add("hc up/down", t, &mut dense); }
        match &ly.mixer {
            Mixer::Gdn(g) => { add("gdn qkv_gate", &g.qkv_gate, &mut dense); add("gdn out", &g.out, &mut dense); add("gdn sonst", &g.beta_alpha, &mut dense); }
            Mixer::Qsa(q) => {
                for t in [&q.q, &q.k, &q.v, &q.out] { add("qsa q/k/v/out", t, &mut dense); }
                for t in [&q.indexer.q_proj, &q.indexer.k_proj] { add("indexer", t, &mut dense); }
            }
        }
        let m = &ly.moe;
        add("router", &m.router, &mut dense);
        for t in [&m.gate_sh, &m.up_sh, &m.down_sh] { add("shared expert", t, &mut dense); }
        if let Some(p) = &ly.ple { add("ple", &p.key, &mut dense); add("ple", &p.value, &mut dense); }
        for t in [&m.gate_exps, &m.up_exps, &m.down_exps] {
            let n_exp = *t.dims.last().unwrap();
            exp_gguf += t.bytes / n_exp * 8;
            let per = t.dims.iter().take(2).product::<u64>(); // Gewichte je Experte
            exp_w4 += per / 2 * 8 + per / 32 * 4 * 8;
        }
    }
    add("lm_head", &c.output, &mut dense);
    for t in [&c.output_hc_up, &c.output_hc_down] { add("hc Ausgang", t, &mut dense); }
    for (k, v) in &groups { println!("  {k:16} {:8.1} MiB", mib(*v)); }
    println!("dicht {:.1} MiB · Experten aktiv GGUF {:.1} MiB / W4 {:.1} MiB", mib(dense), mib(exp_gguf), mib(exp_w4));
    for (name, e) in [("Option B (W4)", exp_w4), ("GGUF", exp_gguf)] {
        let b = dense + e;
        println!("{name}: {:.1} MiB je Token → Untergrenze bei 608 GB/s {:.2} ms", mib(b), b as f64 / 608e9 * 1e3);
    }
}

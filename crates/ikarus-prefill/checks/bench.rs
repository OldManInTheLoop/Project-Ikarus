//! Warm B1 prefill. Inputs are deterministic synthetic IDs with nested prefixes.
use super::*;
use std::time::Instant;
unsafe extern "C" {
    fn reset_meter();
    fn read_meter(out: *mut u64);
}
fn trace(cmd: &str) {
    if let Ok(name) = std::env::var("PREFILL_TRACE") {
        assert!(
            std::process::Command::new("unitrace")
                .env_remove("LD_PRELOAD")
                .args([cmd, &name])
                .status()
                .unwrap()
                .success()
        );
    }
}
pub fn run(model: &Model, fix: &Langfix, lengths: &[u32]) {
    assert_eq!(std::env::var("PREFILL_DEVICE").as_deref(), Ok("0xe223"));
    assert!(!lengths.is_empty() && lengths.iter().all(|n| (1..=4096).contains(n)));
    if std::env::var_os("PREFILL_TRACE").is_some() {
        std::thread::sleep(std::time::Duration::from_secs(2));
    }
    assert!(
        std::process::Command::new("python3")
            .env_remove("LD_PRELOAD")
            .arg("checks/idle.py")
            .status()
            .unwrap()
            .success()
    );
    model.device.replace(Some(b70::Engine::new(&model.ds)));
    let mut seed = 42u32;
    let ids = (0..4096)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            1000 + seed % 30000
        })
        .collect::<Vec<_>>();
    for (i, n) in std::iter::once(32)
        .chain(lengths.iter().copied())
        .enumerate()
    {
        let tokens = &ids[..n as usize];
        let prompt = Prompt::new(1, 0, tokens, 1, 262144).unwrap();
        let mut cache = Kv::default();
        let params = SamplingParams {
            temperature: 0.,
            ..Default::default()
        };
        println!("start case={i} n={n}");
        if i == 1 {
            trace("--resume");
        }
        unsafe { reset_meter() };
        let start = Instant::now();
        let y = forward::run(model, &mut cache, prompt, State::default()).unwrap();
        let pre = start.elapsed().as_secs_f64();
        let tr = LangfixTransform::new(fix, &y.hidden).unwrap();
        let token = sample(&y.logits, &params, tokens, 0, 0, Some(&tr))
            .unwrap()
            .token;
        let ttft = start.elapsed().as_secs_f64();
        let mut a = [0u64; 7];
        unsafe { read_meter(a.as_mut_ptr()) };
        if i == lengths.len() {
            trace("--pause");
        }
        assert!(a[0] > 0 && a[1] > 0 && a[6] > 0);
        assert!(cache.0.iter().all(|x| x.len() == tokens.len()));
        y.state.handoff(1, tokens.len(), model.hash.eos).unwrap();
        let [k, c, ka, ca, kw, cw, bytes] = a;
        let host = ttft - (ka + ca + kw + cw) as f64 * 1e-9;
        assert!(host >= 0.);
        println!(
            "case={i} n={n} pre_s={pre:.6} ttft_s={ttft:.6} tok_s={:.3} token={token} kernels={k} copies={c} bytes={bytes} kernel_append_ns={ka} copy_append_ns={ca} kernel_wait_ns={kw} copy_wait_ns={cw} other_s={host:.6}",
            n as f64 / pre
        );
    }
}

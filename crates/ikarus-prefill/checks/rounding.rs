// CPU ablation for board #107. Keep the FP64 dots and route selection unchanged.
use super::*;
#[derive(Default)]
pub struct Probe {
    pub mode: u8,
    pub trace: std::cell::RefCell<Vec<[u32; 8]>>,
    pub enabled: bool,
    #[cfg(feature = "b70")]
    pub fixed: bool,
    #[cfg(feature = "b70")]
    pub scores: std::cell::RefCell<std::collections::BTreeMap<String, Vec<V>>>,
}

pub fn half(x: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        assert!(is_x86_feature_detected!("f16c") && x.len() % 8 == 0);
        for v in x.chunks_exact_mut(8) {
            // F16C immediate 0 selects round-to-nearest, ties-to-even.
            unsafe {
                let h = _mm256_cvtps_ph::<0>(_mm256_loadu_ps(v.as_ptr()));
                _mm256_storeu_ps(v.as_mut_ptr(), _mm256_cvtph_ps(h));
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    panic!("rounding diagnostic needs F16C");
}
pub fn compare(
    tag: &str,
    base: &[f32],
    other: &[f32],
    trace: &[[u32; 8]],
    actual: &[[u32; 8]],
    rows: usize,
) {
    assert_eq!(trace.len(), 39 * rows + 1);
    assert_eq!(actual.len(), trace.len());
    assert_eq!(base.len(), other.len());
    let mut peak = 0f64;
    let mut sq = 0.;
    for (&a, &b) in base.iter().zip(other) {
        let d = a as f64 - b as f64;
        assert!(d.is_finite());
        peak = peak.max(d.abs());
        sq += d * d;
    }
    let mut swaps = Vec::new();
    let mut reorder = 0;
    for (i, (a, b)) in trace.iter().zip(actual).enumerate() {
        if a != b {
            let n = a.iter().filter(|x| !b.contains(x)).count();
            if n > 0 {
                swaps.push((
                    i / rows,
                    if i / rows == 39 { rows - 1 } else { i % rows },
                    n,
                ));
            } else {
                reorder += 1;
            }
        }
    }
    println!(
        "{tag} peak={peak:.8} rms={:.8} reordered={reorder} swaps_layer_row_count={swaps:?}",
        (sq / base.len() as f64).sqrt()
    );
}
pub fn run(model: &mut Model, ids: &[u32], fix: &Langfix) {
    assert!((1..=32).contains(&ids.len()));
    model.probe.enabled = true;
    let mut base = Vec::new();
    let mut trace = Vec::new();
    for (mode, label) in ["reference", "activations", "weights", "both"]
        .into_iter()
        .enumerate()
    {
        model.probe.mode = mode as u8;
        let y = forward::run(
            model,
            &mut Kv::default(),
            Prompt::new(1, 0, ids, 1, 262144).unwrap(),
            State::default(),
        )
        .unwrap();
        let routes = model.probe.trace.take();
        let tr = LangfixTransform::new(fix, &y.hidden).unwrap();
        let tok = sample(
            &y.logits,
            &SamplingParams {
                temperature: 0.,
                ..Default::default()
            },
            ids,
            0,
            0,
            Some(&tr),
        )
        .unwrap()
        .token;
        println!("ids={ids:?} mode={label} token={tok}");
        if mode == 0 {
            base = y.logits;
            trace = routes;
        } else {
            compare(label, &base, &y.logits, &trace, &routes, ids.len());
            if mode == 3 {
                let path = std::env::var("PREFILL_ROUND").unwrap();
                let mut data = y
                    .logits
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>();
                data.extend(routes.iter().flatten().map(|&v| u8::try_from(v).unwrap()));
                std::fs::write(format!("{path}/{ids:?}.bin"), data).unwrap();
            }
        }
    }
}

#[cfg(feature = "b70")]
pub fn device(model: &mut Model, ids: &[u32], fix: &Langfix, path: String) {
    assert!((1..=32).contains(&ids.len()));
    assert_eq!(std::env::var("PREFILL_XMX").as_deref(), Ok("1"));
    assert_eq!(std::env::var("PREFILL_DEVICE").as_deref(), Ok("0xe223"));
    let bytes = std::fs::read(format!("{path}/{ids:?}.bin")).unwrap();
    let (logits, routes) = bytes.split_at(ikarus_prefill::VOCAB as usize * 4);
    let logits = logits
        .chunks_exact(4)
        .map(|s| f32::from_le_bytes(s.try_into().unwrap()))
        .collect::<V>();
    assert_eq!(routes.len(), 8 * (39 * ids.len() + 1));
    let routes = routes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|a| a.map(u32::from))
        .collect::<Vec<_>>();
    assert!(
        std::process::Command::new("python3")
            .arg("checks/idle.py")
            .status()
            .unwrap()
            .success()
    );
    model.probe.enabled = true;
    model.device.replace(Some(b70::Engine::new(&model.ds)));
    let mut base = None;
    for (fp, fixed) in [(false, false), (true, false), (true, true)] {
        model.probe.fixed = fixed;
        use ikarus_prefill::xmx::Path;
        model.device.borrow_mut().as_mut().unwrap().path = if fp { Path::F16 } else { Path::F32 };
        let y = forward::run(
            model,
            &mut Kv::default(),
            Prompt::new(1, 0, ids, 1, 262144).unwrap(),
            State::default(),
        )
        .unwrap();
        let tr = LangfixTransform::new(fix, &y.hidden).unwrap();
        let tok = sample(
            &y.logits,
            &SamplingParams {
                temperature: 0.,
                ..Default::default()
            },
            ids,
            0,
            0,
            Some(&tr),
        )
        .unwrap()
        .token;
        println!("ids={ids:?} mode=B70 fp16={fp} fixed={fixed} token={tok}");
        let actual = model.probe.trace.take();
        if !fp {
            base = Some((y.logits, actual));
            continue;
        }
        let (base_logits, base_routes) = base.as_ref().unwrap();
        if fixed {
            assert_eq!(&actual, base_routes);
            compare(
                "fixed_vs_F32",
                base_logits,
                &y.logits,
                base_routes,
                &actual,
                ids.len(),
            );
            continue;
        }
        compare(
            "B70_vs_F32",
            &base_logits,
            &y.logits,
            &base_routes,
            &actual,
            ids.len(),
        );
        compare(
            "both_vs_F32",
            &base_logits,
            &logits,
            &base_routes,
            &routes,
            ids.len(),
        );
        compare(
            "B70_vs_both",
            &logits,
            &y.logits,
            &routes,
            &actual,
            ids.len(),
        );
    }
}

//! B-Decode bei langem Kontext: <w> Slots je <ctx> Token (Fast-Prefill, 512er-Abschnitte), dann `B_LONG_STEPS`
//! gemeinsame Greedy-Decode-Schritte über `Resident::decode_top1` (wie der Dienst; erste 2 Schritte = Warmup).
//! Aufruf: b_long <gguf> <ctx> <w>. Option B (W4-Experten), Decode-GEMV wie decode_m8.
//! B_LONG_STEPS: Schritte (Vorgabe 9, mindestens 3 für ≥1 gemessenen Schritt nach 2 Warmup-Schritten).
//! Mediandefinition: Standard-Median über sortierte Messwerte (ungerade: `s[n/2]`, gerade: `0.5*(s[n/2-1]+s[n/2])`).
//! Hinweis: Andere Beispiele (`decode_long`, `decode_b`, `decode_check`, `decode_host`, `engine_bench`,
//! `verify_check`, `verify_cost`) nutzen bei gerader Probenzahl den oberen mittleren Wert `s[n/2]`.
//! B_LONG_RESUME=<Sitzung>: nach dem Prefill `unitrace --resume <Sitzung>`
//! (Aufzeichnung mit `unitrace --start-paused --session <Sitzung>` nur über die Decode-Schritte).
use ikarus_engine::engine::{Engine, Mode, resident::Resident};
use ikarus_loader::model::{LoadOptions, Model};
use std::time::Instant;

const WARMUP_STEPS: usize = 2;
const DEFAULT_STEPS: usize = 9;

fn parse_steps(raw: Option<&str>) -> Result<usize, String> {
    let steps = match raw {
        None => DEFAULT_STEPS,
        Some(v) => v
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("ungültiges B_LONG_STEPS={v:?} (erwartet ganze Zahl >= {})", WARMUP_STEPS + 1))?,
    };
    if steps <= WARMUP_STEPS {
        return Err(format!(
            "B_LONG_STEPS={steps} zu klein: nach {WARMUP_STEPS} Warmup-Schritten bleiben 0 Messwerte (erwartet >= {})",
            WARMUP_STEPS + 1
        ));
    }
    Ok(steps)
}

fn parse_args(args: &[String]) -> Result<(String, usize, usize), String> {
    if args.len() < 4 {
        return Err("Aufruf: b_long <gguf> <ctx> <w>".into());
    }
    let ctx = args[2]
        .parse::<usize>()
        .map_err(|_| format!("ungültiges ctx={:?}", args[2]))?;
    let w = args[3]
        .parse::<usize>()
        .map_err(|_| format!("ungültiges w={:?}", args[3]))?;
    if ctx == 0 || w == 0 {
        return Err(format!("ctx ({ctx}) und w ({w}) müssen > 0 sein"));
    }
    Ok((args[1].clone(), ctx, w))
}

fn median_ms(samples: &[f64]) -> Result<f64, String> {
    if samples.is_empty() {
        return Err("keine Messwerte für Median vorhanden".into());
    }
    if let Some((i, v)) = samples.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(format!("nicht-endlicher Messwert an Position {i}: {v}"));
    }
    let mut s = samples.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    Ok(if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    })
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (gguf, ctx, w) = match parse_args(&a) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("b_long Fehler: {e}");
            std::process::exit(2);
        }
    };
    let steps = match parse_steps(std::env::var("B_LONG_STEPS").ok().as_deref()) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("b_long Fehler: {e}");
            std::process::exit(2);
        }
    };
    let mut o = LoadOptions::new(&gguf);
    o.releasable_experts = true;
    let m = Model::load(&o).expect("Modell");
    let e = Engine::new(&m, 512, ctx + 64, Mode::Fast).expect("Engine");
    let mut d = Resident::new(e, w).unwrap().with_decode_gemv(true);
    let t0 = Instant::now();
    for i in 0..w {
        let ids: Vec<u32> = (0..ctx).map(|j| 1000 + ((j * 7 + i * 131) % 50_000) as u32).collect();
        for (k, c) in ids.chunks(512).enumerate() {
            d.run(i, k * 512, c, k * 512 + c.len() == ids.len(), None).unwrap();
        }
    }
    println!("Prefill {w} × {ctx} Token: {:.1} s", t0.elapsed().as_secs_f64());
    if let Ok(sess) = std::env::var("B_LONG_RESUME") {
        let ok = std::process::Command::new("unitrace").args(["--resume", &sess]).status().is_ok_and(|s| s.success());
        println!("unitrace --resume {sess}: {}", if ok { "ok" } else { "FEHLER" });
    }
    let mut times = Vec::with_capacity(steps - WARMUP_STEPS);
    let mut picks = Vec::with_capacity(steps);
    for k in 0..steps {
        let jobs: Vec<_> = (0..w).map(|i| (i, ctx + k, 9000 + (i * 21 + k) as u32)).collect();
        let t = Instant::now();
        picks.push(d.decode_top1(&jobs).unwrap().iter().map(|p| p.0).collect::<Vec<_>>());
        if k >= WARMUP_STEPS {
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    let med = median_ms(&times).expect("Median");
    println!(
        "B{w} Kontext {ctx}: Schritte {:?} ms, Median {:.2} ms = {:.1} tok/s",
        times.iter().map(|t| (t * 100.0).round() / 100.0).collect::<Vec<_>>(),
        med,
        w as f64 * 1e3 / med
    );
    println!("Top-1 je Schritt {picks:?}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_steps_defaults_and_rejects_short_or_invalid() {
        assert_eq!(parse_steps(None).unwrap(), 9);
        assert_eq!(parse_steps(Some("3")).unwrap(), 3);
        assert_eq!(parse_steps(Some("9")).unwrap(), 9);
        assert_eq!(parse_steps(Some("15")).unwrap(), 15);
        for bad in ["0", "1", "2", "", "abc", "-1"] {
            assert!(parse_steps(Some(bad)).is_err(), "expected error for {bad:?}");
        }
    }

    #[test]
    fn parse_args_validates_before_model_load() {
        let ok = vec!["b_long".into(), "m.gguf".into(), "2048".into(), "8".into()];
        assert_eq!(parse_args(&ok).unwrap(), ("m.gguf".into(), 2048, 8));
        assert!(parse_args(&["b_long".into(), "m.gguf".into()]).is_err());
        assert!(parse_args(&["b_long".into(), "m.gguf".into(), "0".into(), "8".into()]).is_err());
        assert!(parse_args(&["b_long".into(), "m.gguf".into(), "2048".into(), "0".into()]).is_err());
    }

    #[test]
    fn median_ms_handles_9_15_even_short_empty_and_nonfinite() {
        // 9 Schritte -> 7 Messwerte (Index 3)
        let s9 = [21.5, 20.8, 21.1, 20.9, 21.3, 20.7, 21.0];
        assert_eq!(median_ms(&s9).unwrap(), 21.0);

        // 15 Schritte -> 13 Messwerte (Index 6, echte B8-Messreihe aus #1280 b8_2k_qsa4)
        let s15 = [20.68, 21.44, 20.59, 20.80, 20.67, 21.10, 20.54, 20.74, 20.96, 21.06, 20.25, 20.44, 21.07];
        assert_eq!(median_ms(&s15).unwrap(), 20.74);
        // Gegenprobe zum e83abdc-Bug (festes s[3] lieferte 20.59 statt 20.74)
        let mut sorted = s15.to_vec();
        sorted.sort_by(f64::total_cmp);
        assert_ne!(sorted[3], median_ms(&s15).unwrap());

        // Kurze ungerade Reihe (3 Schritte -> 1 Messwert)
        assert_eq!(median_ms(&[19.25]).unwrap(), 19.25);

        // Gerade Reihen (4 Schritte -> 2 Messwerte; 10 Schritte -> 8 Messwerte)
        assert_eq!(median_ms(&[22.0, 20.0]).unwrap(), 21.0);
        assert_eq!(median_ms(&[24.0, 20.0, 22.0, 21.0, 25.0, 23.0, 26.0, 19.0]).unwrap(), 22.5);

        // Leer und nicht-endlich sauber abweisen
        assert!(median_ms(&[]).is_err());
        assert!(median_ms(&[20.0, f64::NAN, 21.0]).is_err());
        assert!(median_ms(&[20.0, f64::INFINITY, 21.0]).is_err());
        assert!(median_ms(&[20.0, f64::NEG_INFINITY, 21.0]).is_err());
    }
}

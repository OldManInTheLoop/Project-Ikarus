//! Gegenprobe am echten Qwen4-Dateisatz. Läuft nur, wenn die Datei vorhanden ist:
//! IKARUS_QWEN4_GGUF=/pfad/…-00001-of-00002.gguf cargo test -p ikarus-loader --test real_dataset -- --ignored
use ikarus_loader::{Dataset, GgmlType};
use std::collections::BTreeMap;

#[test]
#[ignore]
fn qwen4_dateisatz() {
    let p = std::env::var("IKARUS_QWEN4_GGUF").unwrap_or_else(|_|
        "/path/to/models/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf".into());
    let d = Dataset::open(&p).expect("Dateisatz");
    assert_eq!(d.architecture(), Some("qwen4exp"));
    assert_eq!(d.shards.len(), 2);
    assert_eq!(d.tensor_count(), 912);
    assert_eq!(d.shards[0].tensors.len(), 911);
    // Werte aus dem unabhängigen Python-Parser (brain fakt-2026-12-18-loader-inputs).
    assert_eq!(d.shards[0].data_start, 11_006_752);
    let ple = d.tensor("per_layer_token_embd.weight").expect("PLE");
    assert_eq!(ple.shard, 1);
    assert_eq!(ple.info.ty, GgmlType::BF16);
    assert_eq!(ple.info.dims, vec![128, 160_003_584]);
    assert_eq!(ple.info.bytes, 40_960_917_504);
    let mut by: BTreeMap<GgmlType, u64> = BTreeMap::new();
    for l in d.shards[0].tensors.iter() { *by.entry(l.ty).or_default() += l.bytes; }
    let gib = |t| by[&t] as f64 / (1u64 << 30) as f64;
    assert!((gib(GgmlType::IQ3S) - 7.09).abs() < 0.01);
    assert!((gib(GgmlType::IQ2S) - 1.762).abs() < 0.001);
    assert!((d.shards[0].weight_bytes() as f64 / (1u64 << 30) as f64 - 14.461).abs() < 0.001);
    assert_eq!(d.tensor("blk.40.nextn.eh_proj.weight").unwrap().info.ty, GgmlType::Q4K);
}

#[test]
#[ignore]
fn qwen4_katalog() {
    use ikarus_loader::catalog::{Catalog, Mixer};
    let p = std::env::var("IKARUS_QWEN4_GGUF").unwrap_or_else(|_|
        "/path/to/models/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf".into());
    let d = Dataset::open(&p).unwrap();
    let c = Catalog::build(&d).expect("Katalog");
    assert_eq!(c.layers.len(), 41);
    assert_eq!(c.config.n_main(), 40);
    let qsa: Vec<usize> = c.layers.iter().filter(|l| matches!(l.mixer, Mixer::Qsa(_))).map(|l| l.index).collect();
    assert_eq!(qsa, [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40]);
    assert!(c.layers[1].ple.is_some() && c.layers.iter().filter(|l| l.ple.is_some()).count() == 1);
    assert!(c.layers[40].nextn.is_some());
    let gib = |v: &[&ikarus_loader::catalog::Tensor]| v.iter().map(|t| t.bytes).sum::<u64>() as f64 / (1u64 << 30) as f64;
    let all = gib(&c.device_tensors(true));
    assert!((all - 14.461).abs() < 0.001, "{all}");
    assert!((all - gib(&c.device_tensors(false)) - 0.453).abs() < 0.01);
    assert_eq!(c.device_tensors(true).len(), 911);
}

/// Qwen4 bleibt verschmolzen, Engine-Form passt weiter.
#[test]
#[ignore]
fn qwen4_bleibt_verschmolzen() {
    use ikarus_loader::catalog::{Catalog, Mixer};
    let p = std::env::var("IKARUS_QWEN4_GGUF").unwrap_or_else(|_|
        "/path/to/models/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf".into());
    let c = ikarus_loader::catalog::Catalog::build(&ikarus_loader::Dataset::open(&p).unwrap()).unwrap();
    c.config.check_engine_form().unwrap();
    for l in &c.layers {
        assert!(l.hc_attn.inject.is_none() && l.hc_ffn.inject.is_none());
        if let Mixer::Gdn(g) = &l.mixer { assert!(g.gate.is_none() && g.alpha.is_none()); }
    }
}

/// Qwen3.8-Flash-Next: gleiche Architektur, andere Maße, getrennte Tensoren, keine MTP-Schicht.
#[test]
#[ignore]
fn flash_next_katalog() {
    use ikarus_loader::catalog::{Catalog, Mixer};
    let p = std::env::var("IKARUS_FLASH_GGUF").unwrap_or_else(|_|
        "/path/to/models/qwen3.8-flash-next/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf".into());
    let d = Dataset::open(&p).unwrap();
    let c = Catalog::build(&d).expect("Katalog");
    let k = &c.config;
    assert_eq!((k.n_main(), k.n_nextn, k.n_embd, k.n_head, k.ssm_heads, k.ssm_inner), (48, 0, 2560, 24, 48, 6144));
    assert_eq!((k.n_expert, k.n_expert_used, k.expert_ff, k.shared_ff, k.hc_count, k.hc_rank), (512, 10, 640, 640, 4, 320));
    let qsa: Vec<usize> = c.layers.iter().filter(|l| matches!(l.mixer, Mixer::Qsa(_))).map(|l| l.index).collect();
    assert_eq!(qsa, (0..12).map(|i| 4 * i + 3).collect::<Vec<_>>());
    for l in &c.layers {
        assert!(l.nextn.is_none() && l.hc_attn.inject.is_some() && l.hc_ffn.inject.is_some());
        if let Mixer::Gdn(g) = &l.mixer {
            assert_eq!(g.gate.as_ref().unwrap().dims, [2560, 6144]);
            assert_eq!(g.alpha.as_ref().unwrap().dims, [2560, 48]);
        }
    }
    // Jeder Gerätetensor genau einmal, alle in Shard 0; Typen der down-Experten.
    let dev = c.device_tensors(true);
    assert_eq!((dev.len(), d.tensor_count()), (1223, 1224));
    assert!(dev.iter().all(|t| t.shard == 0));
    let down = |ty| c.layers.iter().filter(|l| l.moe.down_exps.ty == ty).count();
    assert_eq!((down(GgmlType::Q2_0), down(GgmlType::IQ4NL)), (30, 18));
    assert_eq!((c.ple_table.ty, &c.ple_table.dims[..]), (GgmlType::IQ4NL, &[160u64, 320_001_536][..]));
    assert!(k.is_flash_next());
    k.check_engine_form().unwrap();
    // Summen für das Speicherbudget (PLAN.md).
    let gib = |v: &[&ikarus_loader::catalog::Tensor]| v.iter().map(|t| t.bytes).sum::<u64>() as f64 / (1u64 << 30) as f64;
    let ex: Vec<_> = c.layers.iter().flat_map(|l| [&l.moe.gate_exps, &l.moe.up_exps, &l.moe.down_exps]).collect();
    println!("Gerät {:.3} GiB, davon Experten {:.3} GiB", gib(&dev), gib(&ex));
}

/// Eine fremde Form wird anhand der Kopfdaten abgelehnt, bevor etwas geladen wird.
#[test]
#[ignore]
fn fremde_form_wird_abgelehnt() {
    let p = std::env::var("IKARUS_FLASH_GGUF").unwrap_or_else(|_|
        "/path/to/models/qwen3.8-flash-next/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf".into());
    let mut c = ikarus_loader::catalog::Catalog::build(&ikarus_loader::Dataset::open(std::path::Path::new(&p)).unwrap()).unwrap();
    c.config.check_engine_form().unwrap();
    c.config.n_expert_used = 8;
    assert!(c.config.check_engine_form().unwrap_err().to_string().contains("nichts geladen"));
}

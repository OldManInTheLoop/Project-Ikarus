//! Mistral 5 Nano (MXFP4, zwei Teile) an der echten Datei:
//! IKARUS_NANO_GGUF=/pfad/…-00001-of-00002.gguf cargo test -p ikarus-loader --test nemochonk -- --ignored
use ikarus_loader::nemochonk::{expert_range, mix_diagonal, BiasSpace, Catalog, FfnKind, Mixer};
use ikarus_loader::{catalog, hash, Dataset, GgmlType, Value};
use std::os::unix::fs::FileExt;

fn open() -> Dataset {
    let p = std::env::var("IKARUS_NANO_GGUF").unwrap_or_else(|_|
        "/path/to/models/mistral-5-nano/Mistral-5-Nano-95B-A7B-MXFP4-Q8_0-00001-of-00002.gguf".into());
    Dataset::open(p).expect("Dateisatz")
}

#[test]
#[ignore]
fn katalog_ordnet_alle_tensoren_zu() {
    let d = open();
    let c = Catalog::build(&d).expect("Katalog");
    let k = &c.config;
    assert_eq!((k.n_main(), k.n_nextn, k.n_embd, k.n_vocab, k.hc_count), (40, 1, 3072, 262_144, 3));
    assert_eq!((k.n_expert, k.n_expert_used, k.latent, k.idx_top_k, k.bias_space), (512, 10, 768, 2048, BiasSpace::Score));
    let att: Vec<usize> = c.layers.iter().filter(|l| matches!(l.mixer, Mixer::Attention(_))).map(|l| l.index).collect();
    assert_eq!(att, [3, 7, 12, 17, 22, 27, 32, 36, 40]);
    let dense: Vec<usize> = c.layers.iter().filter(|l| matches!(l.ffn.as_ref().map(|f| &f.kind), Some(FfnKind::Dense { .. }))).map(|l| l.index).collect();
    assert_eq!(dense, [0, 1, 38, 39]);
    assert_eq!(c.layers.iter().filter(|l| l.ffn.is_none()).map(|l| l.index).collect::<Vec<_>>(), [2, 6, 11, 16, 21, 26, 31, 35]);
    // Nur die MTP-Schicht hat keine Ströme.
    assert!(c.layers.iter().all(|l| l.hc.is_some() == (l.index < 40) && l.nextn.is_some() == (l.index == 40)));

    // Jeder Tensor genau einmal; Summen aus der Python-Referenz.
    let (dn, ex) = (c.dense_tensors(true), c.expert_tensors());
    let mut names: Vec<&str> = dn.iter().map(|t| t.name.as_str()).chain(ex.iter().flat_map(|(_, u, w)| [u.name.as_str(), w.name.as_str()])).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!((dn.len() + 2 * ex.len(), names.len(), d.tensor_count()), (1075, 1075, 1075));
    let sum = |v: Vec<&catalog::Tensor>| v.iter().map(|t| t.bytes).sum::<u64>();
    assert_eq!(sum(dn), 5_536_262_188);
    assert_eq!(sum(c.dense_tensors(false)), 5_447_548_204);
    assert_eq!(sum(ex.iter().flat_map(|(_, u, w)| [*u, *w]).collect()), 49_627_004_928);
    assert!(ex.iter().all(|(_, u, w)| u.ty == GgmlType::MXFP4 && w.ty == GgmlType::MXFP4));
}

/// Dieselben Bytes wie `ref/nemochonk_ref.py`, in beiden Teilen, erster und letzter Experte.
#[test]
#[ignore]
fn experten_liegen_an_der_richtigen_stelle() {
    let d = open();
    let c = Catalog::build(&d).unwrap();
    let want = [
        (3, false, 0, "8ae529665eff64cd161a9fa14c07da71946cb14d575610a1ba9c69346359a3f1"),
        (27, true, 300, "fbb304d3e90c7fb5ec8717973b20223e9154a22fade738c56c8d74d4949863ec"),
        (28, false, 17, "4a3c3611b60e6a0e0bdb393f06be81012606066bf4e8b4023ad30342ff8a7b83"),
        (40, true, 511, "e2563421b8629f197406c706bba2e4d137543ea7a842ab67aec53554adbdebe6"),
    ];
    let dir = std::env::temp_dir().join(format!("ikarus-nano-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut shards = std::collections::BTreeSet::new();
    for (layer, down, e, sha) in want {
        let (_, up, dn) = c.expert_tensors().into_iter().find(|x| x.0 == layer).unwrap();
        let (shard, off, bytes) = expert_range(if down { dn } else { up }, e).unwrap();
        assert_eq!(bytes, 1_671_168);
        let mut b = vec![0; bytes as usize];
        std::fs::File::open(&d.shards[shard].path).unwrap().read_exact_at(&mut b, off).unwrap();
        let p = dir.join("e.bin");
        std::fs::write(&p, &b).unwrap();
        assert_eq!(hash::hex(&hash::sha256_file(&p).unwrap()), sha, "Schicht {layer} Experte {e}");
        shards.insert(shard);
        assert!(expert_range(up, 512).is_err());
    }
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(shards.len(), 2);
    assert!(expert_range(&c.output, 0).is_err());
}

/// Alle 72 Mischmatrizen sind diagonal. Um einen Wert verschoben gelesen, fällt es auf.
#[test]
#[ignore]
fn mischmatrizen_sind_diagonal() {
    let d = open();
    let c = Catalog::build(&d).unwrap();
    let mut n = 0;
    for hc in c.layers.iter().flat_map(|l| l.hc.iter().chain(l.ffn.iter().filter_map(|f| f.hc.as_ref()))) {
        let v = mix_diagonal(&d, hc).unwrap();
        assert!(v.len() == 3 && v.iter().all(|x| x.is_finite() && *x != 0.), "{} {v:?}", hc.mix.name);
        let mut bad = hc.clone();
        bad.mix.file_offset += 2;
        assert!(mix_diagonal(&d, &bad).is_err());
        n += 1;
    }
    assert_eq!(n, 72);
    println!("{:?}", mix_diagonal(&d, c.layers[3].hc.as_ref().unwrap()).unwrap());
}

/// Kopf und Tensorliste einzeln verfälscht: Der Katalog muss jedes Mal ablehnen.
#[test]
#[ignore]
fn abweichungen_werden_abgelehnt() {
    let set = |d: &mut Dataset, k: &str, v: Value| d.shards[0].kv.iter_mut().find(|(n, _)| n == k).unwrap().1 = v;
    let fails = |f: &dyn Fn(&mut Dataset), want: &str| {
        let mut d = open();
        f(&mut d);
        let e = Catalog::build(&d).expect_err(want).to_string();
        assert!(e.contains(want), "{want}: {e}");
    };
    fails(&|d| { d.shards[1].tensors.pop(); }, "fehlt");
    fails(&|d| { let mut t = d.shards[0].tensors[0].clone(); t.name = "blk.3.fremd.weight".into(); d.shards[0].tensors.push(t); }, "ohne Rolle");
    fails(&|d| d.shards[0].tensors.iter_mut().find(|t| t.name == "blk.0.attn_k.weight").unwrap().dims[1] = 3072, "blk.0.attn_k.weight: Form");
    fails(&|d| d.shards[0].tensors.iter_mut().find(|t| t.name == "blk.0.attn_norm.weight").unwrap().dims[3] = 2, "blk.0.attn_norm.weight: Form");
    fails(&|d| set(d, "nemochonk.router_bias_space", Value::Str("logit".into())), "router_bias_space");
    fails(&|d| set(d, "nemochonk.moe_latent_size", Value::U32(512)), "Form");
    fails(&|d| set(d, "nemochonk.attention.head_count_kv", Value::Array(vec![Value::U32(1); 40])), "Schichtlisten");
    fails(&|d| set(d, "nemochonk.expert_gating_func", Value::U32(1)), "Sigmoid");
    fails(&|d| set(d, "general.architecture", Value::Str("qwen4exp".into())), "Architektur");
}

/// Die Engine rechnet Nano noch nicht: Der Qwen-Katalog, den `Model::load` benutzt, lehnt weiter ab.
#[test]
#[ignore]
fn engine_weg_lehnt_nano_weiter_ab() {
    let e = catalog::Catalog::build(&open()).unwrap_err().to_string();
    assert!(e.contains("nemochonk"), "{e}");
}

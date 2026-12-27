//! Prüfungen mit kleinen, selbst erzeugten GGUF-Dateien.
use ikarus_loader::{Dataset, GgmlType, GgufFile};
use std::path::PathBuf;

struct T { name: &'static str, dims: Vec<u64>, ty: u32, offset: u64 }

fn s(b: &mut Vec<u8>, x: &str) { b.extend((x.len() as u64).to_le_bytes()); b.extend(x.as_bytes()); }

fn build(kv: &[(&str, u64)], tensors: &[T], data_len: usize, magic: &[u8; 4], version: u32) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(magic); b.extend(version.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes()); b.extend((kv.len() as u64 + 1).to_le_bytes());
    s(&mut b, "general.architecture"); b.extend(8u32.to_le_bytes()); s(&mut b, "qwen4exp");
    for (k, v) in kv { s(&mut b, k); b.extend(10u32.to_le_bytes()); b.extend(v.to_le_bytes()); }
    for t in tensors {
        s(&mut b, t.name); b.extend((t.dims.len() as u32).to_le_bytes());
        for d in &t.dims { b.extend(d.to_le_bytes()); }
        b.extend(t.ty.to_le_bytes()); b.extend(t.offset.to_le_bytes());
    }
    while b.len() % 32 != 0 { b.push(0); }
    b.extend(std::iter::repeat_n(0xAB, data_len));
    b
}

fn tmp(name: &str, bytes: &[u8]) -> PathBuf {
    let d = std::env::temp_dir().join(format!("ikarus-loader-test-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let p = d.join(name);
    std::fs::write(&p, bytes).unwrap();
    p
}

fn q8(name: &'static str, rows: u64, offset: u64) -> T { T { name, dims: vec![64, rows], ty: 8, offset } }

#[test]
fn liest_gueltige_datei() {
    let f = build(&[], &[q8("a", 2, 0), T { name: "b", dims: vec![4], ty: 0, offset: 160 }], 176, b"GGUF", 3);
    let g = GgufFile::open(tmp("ok.gguf", &f)).unwrap();
    assert_eq!(g.tensors.len(), 2);
    let a = g.tensor("a").unwrap();
    assert_eq!(a.ty, GgmlType::Q8_0);
    assert_eq!(a.bytes, 2 * 2 * 34);
    assert_eq!(g.data_start % 32, 0);
}

#[test]
fn lehnt_falsches_magic_und_version_ab() {
    assert!(GgufFile::open(tmp("m.gguf", &build(&[], &[], 0, b"GGUX", 3))).is_err());
    assert!(GgufFile::open(tmp("v.gguf", &build(&[], &[], 0, b"GGUF", 2))).is_err());
}

#[test]
fn lehnt_ueberlappung_ab() {
    let f = build(&[], &[q8("a", 2, 0), q8("b", 2, 64)], 400, b"GGUF", 3);
    let e = GgufFile::open(tmp("ov.gguf", &f)).unwrap_err().to_string();
    assert!(e.contains("überlappt"), "{e}");
}

#[test]
fn lehnt_tensor_hinter_dateiende_ab() {
    let f = build(&[], &[q8("a", 2, 0)], 100, b"GGUF", 3);
    let e = GgufFile::open(tmp("end.gguf", &f)).unwrap_err().to_string();
    assert!(e.contains("endet"), "{e}");
}

#[test]
fn lehnt_unausgerichteten_versatz_ab() {
    let f = build(&[], &[q8("a", 1, 8)], 200, b"GGUF", 3);
    assert!(GgufFile::open(tmp("al.gguf", &f)).unwrap_err().to_string().contains("ausgerichtet"));
}

#[test]
fn lehnt_unpassende_zeilenlaenge_ab() {
    let f = build(&[], &[T { name: "a", dims: vec![48, 1], ty: 8, offset: 0 }], 200, b"GGUF", 3);
    assert!(GgufFile::open(tmp("row.gguf", &f)).unwrap_err().to_string().contains("teilbar"));
}

#[test]
fn lehnt_doppelte_tensoren_ab() {
    let f = build(&[], &[q8("a", 1, 0), q8("a", 1, 64)], 200, b"GGUF", 3);
    assert!(GgufFile::open(tmp("dup.gguf", &f)).unwrap_err().to_string().contains("doppelt"));
}

#[test]
fn lehnt_abgeschnittenen_kopf_ab() {
    let f = build(&[], &[q8("a", 1, 0)], 0, b"GGUF", 3);
    assert!(GgufFile::open(tmp("cut.gguf", &f[..40])).is_err());
}

#[test]
fn split_satz_wird_als_einheit_geprueft() {
    let s1 = build(&[("split.no", 0), ("split.count", 2), ("split.tensors.count", 2)], &[q8("a", 1, 0)], 96, b"GGUF", 3);
    let s2 = build(&[("split.no", 1), ("split.count", 2)], &[q8("b", 1, 0)], 96, b"GGUF", 3);
    let p = tmp("m-00001-of-00002.gguf", &s1);
    tmp("m-00002-of-00002.gguf", &s2);
    let d = Dataset::open(&p).unwrap();
    assert_eq!(d.tensor_count(), 2);
    assert_eq!(d.tensor("b").unwrap().shard, 1);
    // falsche Gesamtzahl
    let s1bad = build(&[("split.no", 0), ("split.count", 2), ("split.tensors.count", 3)], &[q8("a", 1, 0)], 96, b"GGUF", 3);
    let p = tmp("n-00001-of-00002.gguf", &s1bad);
    tmp("n-00002-of-00002.gguf", &s2);
    assert!(Dataset::open(&p).unwrap_err().to_string().contains("split.tensors.count"));
}

#[test]
fn kennt_q2_0_und_seine_blockgroesse() {
    // Typ 42 (Flash-Next, ffn_down): 64 Elemente in 18 Byte. 640 × 2 → 10 Blöcke je Zeile.
    let f = build(&[], &[T { name: "a", dims: vec![640, 2], ty: 42, offset: 0 }], 384, b"GGUF", 3);
    let g = GgufFile::open(tmp("q2_0.gguf", &f)).unwrap();
    let a = g.tensor("a").unwrap();
    assert_eq!((a.ty, a.bytes), (GgmlType::Q2_0, 2 * 10 * 18));
    let f = build(&[], &[T { name: "a", dims: vec![96, 1], ty: 42, offset: 0 }], 64, b"GGUF", 3);
    assert!(GgufFile::open(tmp("q2_0_row.gguf", &f)).unwrap_err().to_string().contains("teilbar"));
}

#[test]
fn kennt_mxfp4_und_seine_blockgroesse() {
    // Typ 39 (Mistral 5 Nano, Experten): 32 Elemente in 17 Byte. 768 × 2 → 24 Blöcke je Zeile.
    let f = build(&[], &[T { name: "a", dims: vec![768, 2], ty: 39, offset: 0 }], 832, b"GGUF", 3);
    let g = GgufFile::open(tmp("mxfp4.gguf", &f)).unwrap();
    let a = g.tensor("a").unwrap();
    assert_eq!((a.ty, a.bytes), (GgmlType::MXFP4, 2 * 24 * 17));
    let f = build(&[], &[T { name: "a", dims: vec![48, 1], ty: 39, offset: 0 }], 64, b"GGUF", 3);
    assert!(GgufFile::open(tmp("mxfp4_row.gguf", &f)).unwrap_err().to_string().contains("teilbar"));
}

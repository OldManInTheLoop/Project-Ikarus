//! Bildkodierer auf der B70 gegen das Original (`checks/vit_ref.py`, Mistral 5 Nano: `checks/pixtral_ref.py`):
//! vit_check <mmproj.gguf> <AUSGABE der Referenz>...
use ikarus_l0::{CmdList, Device};
use ikarus_prefill::{pixtral::{self, Pixtral}, vit::{Patches, Vit}};
use std::{ffi::c_void, path::Path, time::Instant};

enum Any<'d> { Qwen(Vit<'d>), Pixtral(Pixtral<'d>) }
impl Any<'_> {
    fn form(&self, patches: usize) -> (usize, usize, usize) {
        match self { Any::Qwen(v) => (v.host_bytes(), v.dim, v.bytes(patches)), Any::Pixtral(v) => (v.host_bytes(), v.dim, v.bytes(patches)) }
    }
    fn image(&self, rows: usize, cols: usize, px: &[f32]) -> Patches {
        match self {
            Any::Qwen(_) => Patches { rows, cols, px: px.iter().map(|v| ((v * 0.5 + 0.5) * 255.0).round() as u8).collect() },
            Any::Pixtral(_) => pixtral::patches(rows, cols, px).unwrap(),
        }
    }
    unsafe fn encode(&self, l: &CmdList, p: *mut c_void, i: &Patches) -> Vec<f32> {
        unsafe { match self { Any::Qwen(v) => v.encode(l, p, i), Any::Pixtral(v) => v.encode(l, p, i) } }.unwrap().expect("ungültige Werte")
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let d = Device::open(ikarus_loader::model::B70).unwrap();
    let l = d.compute_list(true).unwrap();
    let s = Instant::now();
    let path = args.next().unwrap();
    let path = Path::new(&path);
    let v = Vit::load(&d, path).map(Any::Qwen).or_else(|_| Pixtral::load(&d, path).map(Any::Pixtral)).unwrap();
    println!("geladen in {:.2} s, {:.0} MB im Host-RAM, Ausgabebreite {}", s.elapsed().as_secs_f64(), v.form(0).0 as f64 / 1e6, v.form(0).1);
    let mut bad = false;
    for name in args {
        let read = |x: &str| -> (usize, usize, Vec<f32>) {
            let b = std::fs::read(format!("{name}.{x}")).unwrap();
            let u = |i: usize| u32::from_le_bytes(b[i * 4..][..4].try_into().unwrap()) as usize;
            (u(0), u(1), b[8..].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
        };
        let ((rows, cols, px), (n, dim, want)) = (read("px"), read("emb"));
        let img = v.image(rows, cols, &px);
        let (_, width, bytes) = v.form(rows * cols);
        assert_eq!((img.tokens(), width), (n, dim));
        let mem = d.alloc_device(bytes, 64).unwrap();
        let mut ms = Vec::new();
        let mut got = Vec::new();
        for _ in 0..5 { let s = Instant::now(); let e = unsafe { v.encode(&l, mem.ptr, &img) }; ms.push(s.elapsed().as_secs_f64() * 1e3); assert!(got.is_empty() || got == e, "nicht wiederholbar"); got = e; }
        if std::env::var_os("VIT_SPANNEN").is_some() {
            ikarus_l0::trace::start(&d, 2048).unwrap();
            unsafe { v.encode(&l, mem.ptr, &img) };
            let mut sum = std::collections::BTreeMap::<String, (usize, f64)>::new();
            for t in ikarus_l0::trace::take(&d).unwrap() { let e = sum.entry(t.name.to_string()).or_default(); e.0 += 1; e.1 += (t.end - t.start) / 1e6; }
            for (n, (k, ms)) in sum { println!("  {ms:8.1} ms in {k:4} {n}"); }
        }
        unsafe { d.free(mem.ptr).unwrap() };
        ms.sort_by(f64::total_cmp);
        let cos = |a: &[f32], b: &[f32]| { let s = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>(); s(a, b) / (s(a, a) * s(b, b)).sqrt() };
        let worst = want.chunks_exact(dim).zip(got.chunks_exact(dim)).map(|(a, b)| cos(a, b)).fold(1f64, f64::min);
        let err = (want.iter().zip(&got).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>() / want.iter().map(|a| (*a as f64).powi(2)).sum::<f64>()).sqrt();
        // Der Betrag einzelner Bildzeilen hängt an wenigen Werten: Verschiebt man die Pixel um 1e-3 (ein Fünfzehntel einer Farbstufe),
        // weicht das Original von Mistral 5 Nano selbst um 9e-2 ab, das schlechteste Token hat dann Kosinus 0,50.
        let far = want.chunks_exact(dim).zip(got.chunks_exact(dim)).filter(|(a, b)| cos(a, b) < 0.95).count();
        println!("{name}: {n} Token, {:.0} MB auf der Karte, {:.1} ms, relativer Fehler {err:.2e}, Kosinus gesamt {:.6}, schlechtestes Token {worst:.6}, unter 0,95: {far}", bytes as f64 / 1e6, ms[2], cos(&want, &got));
        // The original itself moves by 9e-2 (worst token 0.60) when its pixels move by 1e-3; the encoder amplifies FP16 rounding.
        // A wrong kernel, order or position lands far outside: errors near 1.
        bad |= !(err < 0.05 && far * 50 <= n);
    }
    println!("{}", if bad { "FEHLGESCHLAGEN" } else { "BESTANDEN" });
    std::process::exit(bad as i32);
}

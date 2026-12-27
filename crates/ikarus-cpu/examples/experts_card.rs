//! Rechnet dieselben echten Experten auf der B70 und auf der CPU und vergleicht. Die Karte muss frei sein, Dauer wenige Sekunden.
//! Aufruf: experts_card MODELL.gguf
use ikarus_cpu::{kernel::{Fmt, K, N}, pool::{Job, Model, Pool}};
use ikarus_l0::Device;
use ikarus_loader::{Dataset, ggml::GgmlType as Ty};
use ikarus_prefill::row_experts::{OVERREAD, RowExperts};
use std::{collections::BTreeMap, ffi::c_void, fs::File, os::unix::fs::FileExt, time::Duration};
type P = *const c_void;

fn main() {
    let ds = Dataset::open(std::env::args().nth(1).unwrap()).unwrap();
    let files: Vec<File> = ds.shards.iter().map(|s| File::open(&s.path).unwrap()).collect();
    let iq = ikarus_decode::pack_iq_tables_le();
    let mut pool = Pool::new(&[2, 4, 6, 8, 10, 12, 14], &iq, Duration::ZERO).unwrap();
    let d = Device::open(ikarus_loader::model::B70).unwrap();
    let l = d.compute_list(true).unwrap();
    let card = RowExperts::load(&d, &iq).unwrap();
    let find = |l: usize, p: &str| ds.tensor(&format!("blk.{l}.ffn_{p}_exps.weight"));
    let fmt = |t: Ty| match t { Ty::IQ2XXS => Fmt::Iq2Xxs, Ty::IQ2XS => Fmt::Iq2Xs, Ty::IQ2S => Fmt::Iq2S, Ty::IQ3XXS => Fmt::Iq3Xxs, Ty::IQ3S => Fmt::Iq3S,
        Ty::Q2_0 => Fmt::Q2, Ty::IQ4NL => Fmt::Iq4Nl, t => panic!("{t:?}") };
    let mut layers: BTreeMap<String, usize> = BTreeMap::new();
    for i in 0..48 { let (g, w) = (find(i, "gate").unwrap(), find(i, "down").unwrap()); layers.entry(format!("{} + {}", g.info.ty.name(), w.info.ty.name())).or_insert(i); }
    let up = |b: &[u8]| { let mut h = d.alloc_host(b.len(), 64).unwrap(); h.as_mut_slice().copy_from_slice(b); let p = d.alloc_device(b.len(), 64).unwrap().ptr;
        unsafe { l.copy(p, h.ptr as P, b.len(), None).unwrap(); l.sync().unwrap(); d.free(h.ptr as *mut c_void).unwrap(); } p };
    let raw = |v: &[f32]| v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let mut s = 7u64;
    let mut u = || { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 40) as f32 + 0.5) / 16777216.0 };
    println!("Format                    Werte bitgleich   größter Abstand relativ zum größten Wert");
    let mut bad = false;
    for (name, layer) in layers {
        let t = ["gate", "up", "down"].map(|p| find(layer, p).unwrap());
        let (fg, fd) = (fmt(t[0].info.ty), fmt(t[2].info.ty));
        let size = [N * fg.row(K), N * fg.row(K), K * fd.row(N)];
        let mut at = [0usize; 4];
        for i in 0..3 { at[i + 1] = (at[i] + size[i]).next_multiple_of(64); }
        let step = at[3];
        // Zehn Experten, zwei Token: jeder Experte für beide.
        let mut mem = vec![0u8; 10 * step + OVERREAD];
        for e in 0..10 { for p in 0..3 { files[t[p].shard].read_exact_at(&mut mem[e * step + at[p]..][..size[p]], t[p].file_offset + (e * 51 * size[p]) as u64).unwrap(); } }
        let x: Vec<Vec<f32>> = (0..2).map(|_| (0..K).map(|_| (-2.0 * u().ln()).sqrt() * (6.2831853 * u()).cos()).collect()).collect();
        let route: Vec<u8> = (0..20u32).flat_map(|i| ((i % 10) * (step / 64) as u32).to_le_bytes()).collect();
        let (pm, px, pr) = (up(&mem), up(&raw(&x.concat())), up(&route));
        let (mid, out) = (d.alloc_device(20 * N * 4, 64).unwrap().ptr, d.alloc_device(20 * K * 4, 64).unwrap().ptr);
        let h = d.alloc_host(20 * K * 4, 64).unwrap();
        unsafe {
            card.gate_up(&l, t[0].info.ty, pm as P, [0, at[1] as u32], px as P, pr as P, mid as P, 2).unwrap();
            card.down(&l, t[2].info.ty, pm as P, at[2] as u32, mid as P, pr as P, out as P, 2).unwrap();
            l.copy(h.ptr as *mut c_void, out as P, 20 * K * 4, None).unwrap();
            l.sync().unwrap();
        }
        let gpu: Vec<f32> = h.as_slice().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        let xs: Vec<&[f32]> = x.iter().map(|x| &x[..]).collect();
        let mut cpu = vec![0f32; 20 * K];
        let mut jobs: Vec<Job> = cpu.chunks_exact_mut(2 * K).enumerate().map(|(e, out)| {
            let p = |i: usize| &mem[e * step + at[i]..][..size[i]];
            Job { gate: p(0), up: p(1), down: p(2), x: &xs, out }
        }).collect();
        pool.run(Model::Flash(fg, fd), &mut jobs);
        let (mut same, mut worst, mut top) = (0, 0f32, 0f32);
        for e in 0..10 { for t in 0..2 { for i in 0..K {
            let (a, b) = (gpu[(t * 10 + e) * K + i], cpu[(e * 2 + t) * K + i]);
            same += (a.to_bits() == b.to_bits()) as usize;
            worst = worst.max((a - b).abs());
            top = top.max(b.abs());
        } } }
        println!("{name:<24} {same:>6}/{}      {:.1e}", 20 * K, worst / top);
        bad |= !(worst / top < 2e-6);
        unsafe { for p in [pm, px, pr, mid, out, h.ptr as *mut c_void] { d.free(p).unwrap(); } }
    }
    println!("{}", if bad { "FEHLER" } else { "BESTANDEN" });
    std::process::exit(bad as i32);
}

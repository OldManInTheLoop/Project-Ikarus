use super::*;
use std::{
    io::Write,
    process::{Command, Stdio},
};
pub fn verify(model: &Model, path: String) {
    let mut process = Command::new(path).stdin(Stdio::piped()).spawn().unwrap();
    let mut pipe = process.stdin.take().unwrap();
    pipe.write_all(&ikarus_decode::pack_iq_tables_le()).unwrap();
    let mut seen = std::collections::BTreeSet::new();
    for l in model.ds.tensors() {
        let ty = l.info.ty;
        let dims = &l.info.dims;
        if !(2..=3).contains(&dims.len())
            || dims[0] < 256
            || dims[1] < 16
            || !seen.insert((ty.name(), dims[0]))
        {
            continue;
        }
        let name = kernel(ty);
        let k = dims[0] as usize;
        let mut raw =
            vec![0; 16 * (l.info.bytes / dims[1] / dims.get(2).copied().unwrap_or(1)) as usize];
        model.files[l.shard]
            .read_exact_at(&mut raw, l.file_offset)
            .unwrap();
        let mut w = vec![0.; 16 * k];
        unpack(ty, &raw, &mut w);
        for m in [1, 8, 13] {
            let x: Vec<f32> = (0..m * k)
                .map(|i| ((i * 73 + 17) % 257) as f32 / 128. - 1.)
                .collect();
            let mut tag = [0u8; 16];
            tag[..name.len()].copy_from_slice(name.as_bytes());
            pipe.write_all(&tag).unwrap();
            for n in [k, m, raw.len()] {
                pipe.write_all(&(n as u32).to_ne_bytes()).unwrap();
            }
            pipe.write_all(&raw).unwrap();
            for v in &x {
                pipe.write_all(&v.to_ne_bytes()).unwrap();
            }
            for a in x.chunks_exact(k) {
                for b in w.chunks_exact(k) {
                    let dot: f64 = a
                        .iter()
                        .zip(b)
                        .map(|(&i, &j)| f64::from(i) * f64::from(j))
                        .sum();
                    pipe.write_all(&dot.to_ne_bytes()).unwrap();
                }
            }
        }
    }
    assert_eq!(
        seen.iter()
            .map(|x| x.0)
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        13
    );
    drop(pipe);
    assert!(process.wait().unwrap().success());
}
pub fn kernel(ty: Ty) -> &'static str {
    match ty {
        Ty::BF16 => "bf16",
        Ty::F32 => "fp32",
        Ty::Q8_0 => "q8",
        Ty::Q4K => "q4",
        Ty::Q5K => "q5",
        Ty::Q6K => "q6",
        Ty::IQ4XS => "iq4",
        Ty::IQ1M => "iq1m",
        Ty::IQ2XXS => "iq2xxs",
        Ty::IQ2XS => "iq2xs",
        Ty::IQ2S => "iq2s",
        Ty::IQ3XXS => "iq3xxs",
        Ty::IQ3S => "iq3s",
        _ => panic!("unexpected {ty}"),
    }
}

//! Rechnet Experten von Nano für `checks/nano.py`. Aufruf: nano_file GEWICHTE EINGABEN AUSGABEN
//! GEWICHTE: [Experte][up, down], EINGABEN: [Token][768] verschränkt. AUSGABEN: [Experte], darin up ohne Aktivierung [Token][4096], dann der ganze Experte [Token][768].
use ikarus_cpu::{nano::{BYTES, K, N, product}, pool::{Job, Model, Pool}};
use std::time::Duration;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let w = std::fs::read(&a[1]).unwrap();
    let x: Vec<f32> = std::fs::read(&a[2]).unwrap().as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let xs: Vec<&[f32]> = x.chunks_exact(K).collect();
    let mut pool = Pool::new(&[2, 4, 6], &ikarus_decode::pack_iq_tables_le(), Duration::ZERO).unwrap();
    let mut file = Vec::new();
    for e in w.chunks_exact(2 * BYTES) {
        let (up, down) = e.split_at(BYTES);
        let (mut raw, mut out) = (vec![0f32; xs.len() * N], vec![0f32; xs.len() * K]);
        product(up, N, K, &xs, &mut raw.chunks_exact_mut(N).collect::<Vec<_>>());
        pool.run(Model::Nano, &mut [Job { gate: &[], up, down, x: &xs, out: &mut out }]);
        file.extend(raw.iter().chain(&out).flat_map(|v| v.to_le_bytes()));
    }
    std::fs::write(&a[3], file).unwrap();
}

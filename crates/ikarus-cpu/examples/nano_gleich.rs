//! Rechnet Experten von Nano für `checks/nano_gleich.py`. Aufruf: nano_gleich DATEI ZIEL
//! DATEI aus `checks/nano_nullen.py`. ZIEL je Experte: Zwischenwerte [Token][4096] verschränkt, down zeilenweise und spaltenweise je [Token][768].
use ikarus_cpu::nano::{by_columns, down, down_columns, scales, up, BYTES, K, N};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    assert!(ikarus_cpu::kernel::supported());
    let (file, sc, mut at, mut to) = (std::fs::read(&a[1]).unwrap(), scales(), 0, Vec::new());
    while at < file.len() {
        let rows = u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        let (u, d) = (&file[at + 4..][..BYTES], &file[at + 4 + BYTES..][..BYTES]);
        at += 4 + 2 * BYTES;
        let x: Vec<f32> = file[at..at + rows * K * 4].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        at += rows * K * 4;
        let (mut mid, mut y, mut z, mut c) = (vec![0f32; rows * N], vec![0f32; rows * K], vec![0f32; rows * K], vec![0u8; BYTES]);
        by_columns(d, &mut c);
        unsafe {
            up(u, &sc, &x.chunks_exact(K).collect::<Vec<_>>(), 0, &mut mid.chunks_exact_mut(N).collect::<Vec<_>>());
            let m: Vec<&[f32]> = mid.chunks_exact(N).collect();
            down(d, &sc, &m, 0, &mut y.chunks_exact_mut(K).collect::<Vec<_>>());
            down_columns(&c, &sc, &m, 0, &mut z.chunks_exact_mut(K).collect::<Vec<_>>());
        }
        to.extend(mid.iter().chain(&y).chain(&z).flat_map(|v| v.to_le_bytes()));
    }
    std::fs::write(&a[2], to).unwrap();
}

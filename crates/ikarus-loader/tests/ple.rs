#![allow(clippy::needless_range_loop)]
use ikarus_loader::ple::PleHash;

fn h() -> PleHash {
    PleHash {
        ngram: 3, per_gram: 8, eos: 248_044, image_token: 248_056,
        multipliers: vec![23703573157769, 20109073645365, 8052911324071],
        offsets: vec![0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747],
        vocab: vec![10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339],
    }
}

/// Unabhängig von Hand gerechnet (Python, u64-Arithmetik) aus der Referenzformel.
#[test]
fn zeilen_wie_referenz() {
    let h = h();
    let mut o = [0u32; 16];
    // Token 1000 mit Vorgängern 7, 42 (ältester zuerst)
    h.rows(1000, &[Some(7), Some(42)], &mut o);
    let m = &h.multipliers;
    let c = [1000u64, 42, 7];
    let m2 = c[0].wrapping_mul(m[0]) ^ c[1].wrapping_mul(m[1]);
    let m3 = m2 ^ c[2].wrapping_mul(m[2]);
    for g in 0..8 { assert_eq!(o[g] as u64, m2 % h.vocab[g] + h.offsets[g]); }
    for g in 8..16 { assert_eq!(o[g] as u64, m3 % h.vocab[g] + h.offsets[g]); }
    // Python mit Ganzzahlen beliebiger Größe, mod 2^64:
    assert_eq!(o, [1641717, 14369067, 29955014, 34329995, 48864181, 59377925, 66774587, 72293577, 89852279, 94124639, 107047541, 111390449, 127208686, 134525256, 148267225, 155576291]);
}

#[test]
fn eos_und_fehlende_vorgaenger_schneiden_ab() {
    let h = h();
    let (mut a, mut b, mut c) = ([0u32; 16], [0u32; 16], [0u32; 16]);
    // EOS als direkter Vorgänger: alles davor zählt als EOS
    h.rows(5, &[Some(99), Some(h.eos)], &mut a);
    h.rows(5, &[None, Some(h.eos)], &mut b);
    assert_eq!(a, b);
    // fehlender Vorgänger = EOS
    h.rows(5, &[], &mut c);
    assert_eq!(a, c);
    // eigenes EOS schneidet nicht
    let (mut d, mut e) = ([0u32; 16], [0u32; 16]);
    h.rows(h.eos, &[Some(1), Some(2)], &mut d);
    h.rows(h.eos, &[Some(3), Some(2)], &mut e);
    assert_eq!(d[..8], e[..8]);
    assert_ne!(d[8..], e[8..]);
}

#[test]
#[ignore]
fn echte_tabelle_beide_lesewege_gleich() {
    use ikarus_loader::{Dataset, ple::PleTable};
    let d = Dataset::open("/path/to/models/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf").unwrap();
    let h = PleHash::from_dataset(&d).unwrap();
    assert_eq!(h.n_heads(), 16);
    let mut rows = vec![0u32; 16 * 64];
    for (i, ch) in rows.chunks_mut(16).enumerate() { h.rows(1000 + i as u32 * 3871, &[Some(i as u32), Some(17)], ch); }
    let buffered = PleTable::open(&d, false).unwrap();
    let direct = PleTable::open(&d, true).unwrap();
    assert_eq!(buffered.row_bytes, 256);
    let mut a = vec![0u8; rows.len() * 256];
    let mut b = vec![0u8; rows.len() * 256];
    buffered.read_rows(&rows, &mut a, 4).unwrap();
    direct.read_rows(&rows, &mut b, 4).unwrap();
    assert_eq!(a, b);
    assert!(a.iter().any(|&x| x != 0));
    let mut c = vec![0u8; rows.len() * 256];
    let mut u = ikarus_loader::ple::PleUring::new(&direct, 64).unwrap();
    u.read_rows(&rows, &mut c).unwrap();
    assert_eq!(a, c);
    c.fill(0);
    u.read_rows(&rows, &mut c).unwrap();
    assert_eq!(a, c, "zweiter Durchgang mit demselben Ring");
}

/// Flash-Next: 90-Byte-Zeilen (IQ4_NL, 160 breit) liegen quer zu Sektoren; O_DIRECT und gepuffert gleich.
#[test]
#[ignore]
fn flash_next_tabelle_beide_lesewege_gleich() {
    use ikarus_loader::{Dataset, ple::PleTable};
    let d = Dataset::open("/path/to/models/qwen3.8-flash-next/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf").unwrap();
    let h = PleHash::from_dataset(&d).unwrap();
    assert_eq!(h.n_heads(), 16);
    let mut rows = vec![0u32; 16 * 64];
    for (i, ch) in rows.chunks_mut(16).enumerate() { h.rows(1000 + i as u32 * 3871, &[Some(i as u32), Some(17)], ch); }
    rows[0] = 0;
    let (buffered, direct) = (PleTable::open(&d, false).unwrap(), PleTable::open(&d, true).unwrap());
    assert_eq!((buffered.row_bytes, direct.row_bytes), (90, 90));
    let (mut a, mut b) = (vec![0u8; rows.len() * 90], vec![0u8; rows.len() * 90]);
    buffered.read_rows(&rows, &mut a, 4).unwrap();
    direct.read_rows(&rows, &mut b, 4).unwrap();
    assert!(a == b && a.iter().any(|&x| x != 0));
    b.fill(0);
    ikarus_loader::ple::PleUring::new(&direct, 64).unwrap().read_rows(&rows, &mut b).unwrap();
    assert!(a == b, "io_uring");
}

use ikarus_loader::langfix::Langfix;

fn file(k: u32, h: u32, v: u32, c: u32, cls: &[u8], extra: usize) -> Vec<u8> {
    let mut f = b"IKLFX001".to_vec();
    for x in [k, h, v, c] { f.extend(x.to_le_bytes()); }
    for x in [1.0f32, 0.9, 0.99, 0.1] { f.extend(x.to_le_bytes()); }
    for i in 0..k { let mut s = [0u8; 16]; s[0] = b'a' + i as u8; f.extend(s); }
    for _ in 0..(k * h + k + c * k) { f.extend(0.5f32.to_le_bytes()); }
    f.extend(cls);
    f.extend(std::iter::repeat_n(0u8, extra));
    f
}

#[test]
fn liest_gueltige_datei() {
    let l = Langfix::parse(&file(2, 4, 3, 2, &[0, 1, 1], 0)).unwrap();
    assert_eq!((l.k, l.h, l.v, l.c), (2, 4, 3, 2));
    assert_eq!(l.langs, ["a", "b"]);
    assert_eq!(l.d.len(), 8);
    l.check_model(4, 3).unwrap();
    assert!(l.check_model(4, 4).is_err());
}

#[test]
fn lehnt_kaputte_dateien_ab() {
    assert!(Langfix::parse(&file(2, 4, 3, 2, &[0, 1, 2], 0)).is_err(), "Klasse außerhalb");
    assert!(Langfix::parse(&file(2, 4, 3, 2, &[0, 1, 1], 1)).is_err(), "überzählige Bytes");
    let f = file(2, 4, 3, 2, &[0, 1, 1], 0);
    assert!(Langfix::parse(&f[..f.len() - 1]).is_err(), "zu kurz");
    let mut g = f.clone(); g[0] = b'X';
    assert!(Langfix::parse(&g).is_err(), "Magic");
}

#[test]
#[ignore]
fn echte_datei() {
    let l = Langfix::open("/path/to/ikarus-packs/qwen4-langfix-v4.lfx").unwrap();
    assert_eq!((l.k, l.h, l.v, l.c), (30, 2048, 248_320, 18));
    l.check_model(2048, 248_320).unwrap();
}

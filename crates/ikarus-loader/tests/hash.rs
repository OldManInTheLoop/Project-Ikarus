use ikarus_loader::hash::HashCache;

#[test]
fn cache_trifft_und_erkennt_aenderung() {
    let d = std::env::temp_dir().join(format!("ikarus-hash-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let f = d.join("x.bin");
    std::fs::write(&f, b"abc").unwrap();
    let c = HashCache::new(d.join("cache/sha256.txt"));
    // bekannter Wert: SHA-256("abc")
    let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    assert_eq!(c.sha256(&f).unwrap(), (abc.to_owned(), false));
    assert_eq!(c.sha256(&f).unwrap(), (abc.to_owned(), true));
    c.verify(&f, abc).unwrap();
    std::fs::write(&f, b"abd").unwrap();
    let (h, cached) = c.sha256(&f).unwrap();
    assert!(!cached);
    assert_ne!(h, abc);
    assert!(c.verify(&f, abc).is_err());
}

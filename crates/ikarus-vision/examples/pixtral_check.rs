//! Aufbereitung für Mistral 5 Nano gegen das Original (`ikarus-engine/checks/pixtral_ref.py`): pixtral_check (<Bild> <AUSGABE>)...
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    for a in a.as_chunks::<2>().0 {
        let p = ikarus_vision::pixtral::prepare(&std::fs::read(&a[0]).unwrap(), 16384).unwrap();
        let b = std::fs::read(format!("{}.px", a[1])).unwrap();
        let u = |i: usize| u32::from_le_bytes(b[i * 4..][..4].try_into().unwrap()) as usize;
        assert_eq!((p.rows, p.cols), (u(0), u(1)));
        let want: Vec<f32> = b[8..].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        assert_eq!(want.len(), p.px.len());
        // Ein Farbwert Unterschied sind rund 0,015.
        let d = want.iter().zip(&p.px).map(|(a, b)| (a - b).abs());
        println!("{}: {} x {}, {} von {} Werten über 1e-3 daneben, höchstens {:.6}", a[1], p.rows, p.cols, d.clone().filter(|d| *d > 1e-3).count(), want.len(), d.fold(0.0, f32::max));
    }
}

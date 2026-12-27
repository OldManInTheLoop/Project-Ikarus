//! Aufbereitung gegen das Original (`ikarus-engine/checks/vit_ref.py`): prep_check <Bild> <AUSGABE von vit_ref.py>
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let p = ikarus_vision::prepare(&std::fs::read(&a[0]).unwrap(), 16384).unwrap();
    let b = std::fs::read(format!("{}.px", a[1])).unwrap();
    let u = |i: usize| u32::from_le_bytes(b[i * 4..][..4].try_into().unwrap()) as usize;
    assert_eq!((p.rows, p.cols), (u(0), u(1)));
    let want: Vec<i32> = b[8..].as_chunks::<4>().0.iter().map(|b| ((f32::from_le_bytes(*b) * 0.5 + 0.5) * 255.0).round() as i32).collect();
    assert_eq!(want.len(), p.px.len());
    let d: Vec<i32> = want.iter().zip(&p.px).map(|(a, &b)| (a - b as i32).abs()).collect();
    println!("{} x {}: {} von {} Werten weichen ab, höchstens um {}", p.rows, p.cols, d.iter().filter(|d| **d > 0).count(), d.len(), d.iter().max().unwrap());
}

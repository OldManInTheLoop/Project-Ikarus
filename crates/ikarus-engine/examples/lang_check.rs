//! Sprachfilter auf der B70 gegen die Rechnung des Samplers in FP64: lang_check <datei.lfx>. Ohne Modell.
//! Ein bis acht Zeilen, jede Zeile unabhängig von den Nachbarn, dazu die Zeit je Start.
use ikarus_engine::{buf::Buf, Glue, LangTables};
use ikarus_loader::langfix::Langfix;

fn main() {
    let f = Langfix::open(std::env::args().nth(1).expect("lang_check <datei.lfx>")).unwrap();
    let d = ikarus_l0::Device::open(0xe223).unwrap();
    let (g, l) = (Glue::load(&d).unwrap(), d.compute_list(true).unwrap());
    let t = LangTables::new(&d, &l, &f, 8).unwrap();
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x >> 40) as f32 / (1u64 << 24) as f32 };
    let (hid, lg) = (Buf::new(&d, 8 * f.h * 4), Buf::new(&d, 8 * f.v * 4));
    let back = |b: &Buf, n: usize| {
        let h = d.alloc_host(n * 4, 64).unwrap();
        unsafe { l.copy(h.ptr as *mut _, b.ptr(), n * 4, None).unwrap() };
        l.sync().unwrap();
        h.as_slice()[..n * 4].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect::<Vec<_>>()
    };
    let (mut worst, mut used) = (0f32, 0f32);
    for round in 0..40 {
        // Zwischen zwei Sprachen, damit auch die unsicheren Fälle vorkommen.
        let mut h = Vec::new();
        for _ in 0..8 {
            let (a, b, u, v, n) = ((rnd() * f.k as f32) as usize % f.k, (rnd() * f.k as f32) as usize % f.k, rnd() * 60., rnd() * 60., rnd() * 3.);
            h.extend((0..f.h).map(|i| f.d[a * f.h + i] * u + f.d[b * f.h + i] * v + (rnd() - 0.5) * n));
        }
        let logits: Vec<f32> = (0..8 * f.v).map(|_| rnd() * 30. - 15.).collect();
        let rows = round % 8 + 1;
        hid.put(&l, &h);
        let run = |rows| { lg.put(&l, &logits); g.lang_fix(&l, &t, hid.ptr(), lg.ptr(), rows as u32).unwrap(); back(&lg, 8 * f.v) };
        let (got, all) = (run(rows), run(8));
        assert_eq!(got[..rows * f.v], all[..rows * f.v], "Zeile hängt von den Nachbarn ab");
        assert_eq!(got[rows * f.v..], logits[rows * f.v..], "Zeile dahinter verändert");
        for r in 0..rows {
            let want = ikarus_sampler::class_bias(&f, &h[r * f.h..][..f.h]).unwrap();
            for i in 0..f.v {
                let bias = want[f.class_of_token[i] as usize];
                used = used.max(bias.abs());
                worst = worst.max((got[r * f.v + i] - (logits[r * f.v + i] + bias)).abs());
            }
        }
    }
    println!("größte Abweichung {worst:.6}, größter Zuschlag {used:.2}");
    assert!(worst < 1e-3 && used > 1.0);
    for rows in [1u32, 4, 8] {
        let s = std::time::Instant::now();
        for _ in 0..500 { g.lang_fix(&l, &t, hid.ptr(), lg.ptr(), rows).unwrap(); }
        l.sync().unwrap();
        println!("{rows} Zeilen: {:.1} µs", s.elapsed().as_secs_f64() * 2e3);
    }
}

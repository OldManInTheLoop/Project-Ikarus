//! Güte des schnellen Prefills von Qwen4: Je Text rechnet der Prefill den Vortext, danach laufen feste Folgetoken in Prüfschritten zu
//! acht Zeilen. Schalter kommen aus der Umgebung, je Variante ein Aufruf. Verglichen wird gepaart über die Ausgabedateien.
//! Aufruf: prefill_nll <gguf> <Aufgaben> <Abschnitt> <Bezug.f32> <schreiben|lesen>   (Aufgaben je Zeile: Name Vortext ID ID ...)
//! Ausgabe je Text: Name, Folgetoken, mittlere NLL, KL gegen den Bezug, Top-1 gleich / verglichen (jede 32. Position), Sekunden Vortext.
use ikarus_engine::engine::{Engine, Mode, VERIFY_MAX};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};
use std::{fs::File, io::{Read, Write}, time::Instant};

const VOCAB: usize = 248320;

fn top(v: &[f32]) -> usize { (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b]).then(b.cmp(&a))).unwrap() }
/// Größter Wert und Logarithmus der Summe.
fn norm(v: &[f32]) -> f64 {
    let m = v.iter().copied().fold(f32::MIN, f32::max) as f64;
    m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let chunk: usize = a[2].parse().unwrap();
    let jobs: Vec<(String, usize, Vec<u32>)> = std::fs::read_to_string(&a[1]).unwrap().lines().map(|l| {
        let mut w = l.split_whitespace();
        (w.next().unwrap().into(), w.next().unwrap().parse().unwrap(), w.map(|v| v.parse().unwrap()).collect())
    }).collect();
    let write = a[4] == "schreiben";
    let mut file = if write { File::create(&a[3]) } else { File::open(&a[3]) }.unwrap();
    let mut o = LoadOptions::new(&a[0]);
    o.releasable_experts = true;
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let ctx = jobs.iter().map(|j| j.2.len()).max().unwrap().next_multiple_of(4096) + 64;
    let mut e = Engine::new_budgeted(&m, chunk, ctx, Mode::Fast).expect("Engine");
    e.verify_logits = true;
    let mut raw = vec![0u8; VOCAB * 4];
    for (name, cut, ids) in &jobs {
        e.mode = Mode::Fast;
        e.reset().unwrap();
        let t = Instant::now();
        for part in ids[..*cut].chunks(chunk) { e.step(&mut ring, part, true).unwrap(); }
        let s = t.elapsed().as_secs_f64();
        e.mode = Mode::Decode;
        let (mut nll, mut kl, mut same, mut seen, mut n) = (0.0, 0.0, 0, 0, 0usize);
        // Jede Zeile sagt das nächste Token voraus; das letzte Token hat keinen Nachfolger mehr.
        let last = ids.len() - 1;
        for at in (*cut..last).step_by(VERIFY_MAX) {
            let rows = &ids[at..(at + VERIFY_MAX).min(last)];
            e.verify(&mut ring, rows).unwrap();
            let l = e.verify_logits_last();
            let z: Vec<f64> = std::thread::scope(|s| l.chunks_exact(VOCAB).take(rows.len()).map(|v| s.spawn(move || norm(v))).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect());
            assert_eq!(z.len(), rows.len());
            for (i, z) in z.iter().enumerate() {
                let v = &l[i * VOCAB..][..VOCAB];
                assert!(z.is_finite());
                nll += z - v[ids[at + i + 1] as usize] as f64;
                n += 1;
                if (at + i - cut) % 32 != 31 { continue; }
                seen += 1;
                if write {
                    for (o, x) in raw.as_chunks_mut::<4>().0.iter_mut().zip(v) { *o = x.to_le_bytes(); }
                    file.write_all(&raw).unwrap();
                } else {
                    file.read_exact(&mut raw).unwrap();
                    let r: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
                    let y = norm(&r);
                    kl += r.iter().zip(v).map(|(&p, &q)| (p as f64 - y).exp() * (p as f64 - y - q as f64 + z)).sum::<f64>();
                    same += usize::from(top(&r) == top(v));
                }
            }
            e.accept(rows.len()).unwrap();
        }
        println!("{name} {n} {:.6} {:.6} {same}/{seen} {s:.3}", nll / n as f64, kl / seen.max(1) as f64);
    }
}

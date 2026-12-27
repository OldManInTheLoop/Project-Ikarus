//! Token-IDs für `nano_check`: nano_ids GGUF ids DATEI (Text mit Chat-Steuerzeichen, `<s>` kommt davor) | text < IDs | zaehlen < Dateiliste (je Token: Nummer Anzahl)
use std::io::Read;
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let t = ikarus_server::tokenizer::QwenTokenizer::from_gguf(std::path::Path::new(&a[0])).unwrap();
    if a[1] == "ids" {
        let v = t.encode(&std::fs::read_to_string(&a[2]).unwrap(), true);
        println!("1 {}", v.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(" "));
    } else if a[1] == "zaehlen" {
        let files: Vec<String> = std::io::stdin().lines().map(|l| l.unwrap()).collect();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let sum = std::sync::Mutex::new(vec![0u64; 262_144]);
        std::thread::scope(|s| for _ in 0..8 { s.spawn(|| {
            let mut n = vec![0u64; 262_144];
            while let Some(f) = files.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                let Ok(b) = std::fs::read(f) else { continue };
                for p in String::from_utf8_lossy(&b).as_ref().split_inclusive("\n\n") { for i in t.encode(p, false) { n[i as usize] += 1; } }
            }
            for (s, n) in sum.lock().unwrap().iter_mut().zip(n) { *s += n; }
        }); });
        for (i, n) in sum.into_inner().unwrap().iter().enumerate().filter(|x| *x.1 > 0) { println!("{i} {n}"); }
    } else {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).unwrap();
        println!("{}", t.decode(&s.split_whitespace().map(|v| v.parse().unwrap()).collect::<Vec<_>>()));
    }
}

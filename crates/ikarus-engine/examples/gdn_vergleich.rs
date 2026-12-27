//! Ein schneller Abschnitt von Qwen4 mit Sonde: jede GDN-Schicht rechnet dieselbe Eingabe mit demselben Zustand zusätzlich in FP32.
//! Rohwerte (`gdn`, `gdn_f32`, `gdnst`, `gdnst_f32`, je Schicht) landen in IKARUS_PROBE_DIR; IKARUS_PROBE_TAG=gdn begrenzt auf diese.
//! IKARUS_MODUS=exact|decode rechnet statt des schnellen Wegs den genauen bzw. den Decode-Weg (Vergleich mit `flash_reference`).
//! Mehrere Zeilenzahlen laufen als aufeinanderfolgende Abschnitte, die Dateien hängen aneinander.
//! Aufruf: gdn_vergleich <gguf> <Aufgaben> <Name> <Zeilen,Zeilen,...>   (Aufgaben wie bei prefill_nll)
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::{model::{LoadOptions, Model}, ple::PleUring};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let rows: Vec<usize> = a[3].split(',').map(|v| v.parse().unwrap()).collect();
    let text = std::fs::read_to_string(&a[1]).unwrap();
    let ids: Vec<u32> = text.lines().find(|l| l.split_whitespace().next() == Some(&a[2])).expect("Name").split_whitespace().skip(2).map(|v| v.parse().unwrap()).collect();
    let mode = match std::env::var("IKARUS_MODUS").as_deref() { Ok("exact") => Mode::Exact, Ok("decode") => Mode::Decode, _ => Mode::Fast };
    let mut o = LoadOptions::new(&a[0]);
    o.releasable_experts = mode == Mode::Fast;
    let m = Model::load(&o).expect("Modell");
    let mut ring = PleUring::new(&m.ple, 256).expect("io_uring");
    let mut e = Engine::new_budgeted(&m, 4096, 32768, mode).expect("Engine");
    e.reset().unwrap();
    e.probe = Some(Vec::new());
    let (mut at, mut out) = (0, None);
    for n in rows {
        out = e.step(&mut ring, &ids[at..at + n], true).unwrap();
        at += n;
    }
    if let Ok(d) = std::env::var("IKARUS_PROBE_DIR") {
        std::fs::write(format!("{d}/logits.bin"), out.unwrap().logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
    }
    println!("{} Sonden", e.probe.take().unwrap().len());
}

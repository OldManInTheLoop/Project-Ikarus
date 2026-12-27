//! `Resident::prefill`: mehrere Prompts in einem Durchgang gegen jeden für sich. Verglichen werden Logits, Folgezustand und die
//! nächsten Token. Mit Pausen nach jeder Schicht rechnet daneben eine Folge weiter, und ein kurzer Durchgang überholt den langen.
//! Aufruf: prefill_check <gguf> <ids.bin> [Zeilen je Durchgang]. Flash-Next: IKARUS_MTP_HEAD, IKARUS_POOL_GIB.
use ikarus_engine::engine::{resident::{Part, Resident}, Engine, Mode};
use ikarus_loader::model::{LoadOptions, Model};
use std::time::{Duration, Instant};
type E = Box<dyn std::error::Error>;

const LENS: [usize; 5] = [1200, 700, 333, 1024, 90];
const STEPS: usize = 12;
struct Seen { logits: Vec<f32>, digest: (u64, u64, usize), next: Vec<u32> }

fn main() -> Result<(), E> {
    let a: Vec<String> = std::env::args().collect();
    let chunk = a.get(3).map_or(4096, |v| v.parse().unwrap());
    let ids: Vec<u32> = std::fs::read(&a[2])?.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    o.mtp_head = std::env::var_os("IKARUS_MTP_HEAD").map(Into::into);
    let m = Model::load(&o)?;
    let gib: f64 = std::env::var("IKARUS_POOL_GIB").map_or(16.0, |v| v.parse().unwrap());
    let engine = if m.offload.is_some() { Engine::new_offloaded_slots(&m, chunk, 16384, 8, move || Ok((gib * (1u64 << 30) as f64) as usize))? }
        else { Engine::new(&m, chunk, 16384, Mode::Fast)? };
    let mut dev = Resident::new(engine, 8)?.with_decode_gemv(true);
    dev.mtp_enable()?;
    let top = |v: &[f32]| (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b }) as u32;
    let text = |i: usize| { let at = (i * 611) % (ids.len() - LENS[i]); &ids[at..at + LENS[i]] };
    let part = |slot: usize, i: usize| Part { slot, start: 0, ids: text(i), last: true, next: &[] };
    let look = |dev: &mut Resident, slot: usize, n: usize, logits: Vec<f32>| -> Result<Seen, E> {
        let digest = dev.state_digest(slot)?;
        let mut next = vec![top(&logits)];
        for k in 0..STEPS { let t = dev.decode_top1(&[(slot, n + k, next[k])])?[0].0; next.push(t); }
        Ok(Seen { logits, digest, next })
    };
    // Einmal alles, damit Karte und Expertenpool warm sind.
    let mut alone = Vec::new();
    let mut ms = 0.0;
    for warm in [true, false] {
        for i in 0..LENS.len() {
            let t = Instant::now();
            let out = dev.prefill(true, &[part(i, i)], None)?.unwrap().pop().unwrap().unwrap();
            if warm { continue; }
            ms += t.elapsed().as_secs_f64() * 1e3;
            alone.push(look(&mut dev, i, LENS[i], out.logits)?);
        }
    }
    println!("allein nacheinander: {ms:.0} ms");
    let mut bad = 0;
    let mut compare = |name: &str, i: usize, s: &Seen| {
        let far = s.logits.iter().zip(&alone[i].logits).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let same = s.next.iter().zip(&alone[i].next).take_while(|(a, b)| a == b).count();
        println!("  {name} {:5} Token: Logits max |Δ| {far:.2e}, Zustand gleich {}, gleiche Token {same}/{}", LENS[i], s.digest == alone[i].digest, STEPS + 1);
        bad += usize::from(s.next[0] != alone[i].next[0]);
    };
    // Eine Folge, die daneben antwortet.
    let mut beside = vec![top(&dev.prefill(true, &[part(7, 3)], None)?.unwrap()[0].as_ref().unwrap().logits)];
    for pause in [false, true] {
        let jobs: Vec<Part> = (0..LENS.len()).map(|i| part(i, i)).collect();
        let quick = [part(5, 2), part(6, 4)];
        let (t, mut stops, mut early) = (Instant::now(), 0, None);
        let rows = loop {
            if let Some(rows) = dev.prefill(true, &jobs, pause.then(Instant::now))? { break rows; }
            stops += 1;
            if beside.len() <= STEPS { let k = beside.len() - 1; beside.push(dev.decode_top1(&[(7, LENS[3] + k, beside[k])])?[0].0); }
            if early.is_none() && stops > 3 { early = dev.prefill(false, &quick, Some(Instant::now() + Duration::from_millis(20)))?; }
        };
        println!("gemeinsam: {:.0} ms, {stops} Pausen", t.elapsed().as_secs_f64() * 1e3);
        for (i, r) in rows.into_iter().enumerate() { let s = look(&mut dev, i, LENS[i], r.unwrap().logits)?; compare("lang", i, &s); }
        for (k, r) in early.into_iter().flatten().enumerate() { let i = [2, 4][k]; let s = look(&mut dev, 5 + k, LENS[i], r.unwrap().logits)?; compare("kurz", i, &s); }
    }
    println!("daneben gleich: {}", beside == alone[3].next);
    // Derselbe Prompt in Stücken zu ganzen 64 Zeilen.
    for cut in [64, 512, 832] {
        let all = text(0);
        dev.prefill(true, &[Part { slot: 0, start: 0, ids: &all[..cut], last: false, next: &all[cut..] }], None)?;
        let out = dev.prefill(true, &[Part { slot: 0, start: cut, ids: &all[cut..], last: true, next: &[] }], None)?.unwrap().pop().unwrap().unwrap();
        let s = look(&mut dev, 0, LENS[0], out.logits)?;
        compare(&format!("Schnitt {cut:4}"), 0, &s);
    }
    if bad > 0 || beside != alone[3].next { return Err(format!("{bad} andere erste Token").into()); }
    Ok(())
}

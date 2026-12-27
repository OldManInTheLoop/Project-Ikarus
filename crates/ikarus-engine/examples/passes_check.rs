//! Hängt das Ergebnis eines Prompts davon ab, wer mit ihm im selben Durchgang rechnet? Prefill und Decode getrennt.
//! 1. Prefill: jeder Prompt allein (zweimal), dann in wechselnden Gruppen. Verglichen werden Logits, Zustand und erstes Token.
//! 2. Decode: aus demselben Zustand jede Folge allein, dann alle im Stapel und in wechselnden Teilgruppen, mit denselben Eingaben.
//! 3. Freier Lauf aus dem gemeinsamen Prefill gegen den aus dem einzelnen: erste andere Stelle und der Abstand der beiden besten Token dort.
//! Aufruf: passes_check <gguf> <prompts.txt> [Schritte]; prompts.txt: je Zeile Token-IDs, höchstens acht Zeilen, zusammen bis 512 Token.
//! IKARUS_MTP_HEAD, IKARUS_POOL_GIB wie bei prefill_check. Rückgabe 1, wenn Prefill oder Decode von den Nachbarn abhängt.
use ikarus_engine::engine::{resident::{Best, Part, Resident}, Engine, Mode};
use ikarus_loader::model::{LoadOptions, Model};
type E = Box<dyn std::error::Error>;
type Digest = (u64, u64, usize);

fn main() -> Result<(), E> {
    let a: Vec<String> = std::env::args().collect();
    let steps: usize = a.get(3).map_or(128, |v| v.parse().unwrap());
    let prompts: Vec<Vec<u32>> = std::fs::read_to_string(&a[2])?.lines().filter(|l| !l.trim().is_empty())
        .map(|l| l.split_whitespace().map(|v| v.parse().unwrap()).collect()).collect();
    let n = prompts.len();
    assert!((2..=8).contains(&n) && prompts.iter().map(Vec::len).sum::<usize>() <= 512);
    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    o.mtp_head = std::env::var_os("IKARUS_MTP_HEAD").map(Into::into);
    let m = Model::load(&o)?;
    let gib: f64 = std::env::var("IKARUS_POOL_GIB").map_or(16.0, |v| v.parse().unwrap());
    let engine = if m.offload.is_some() { Engine::new_offloaded_slots(&m, 4096, 4096, 8, move || Ok((gib * (1u64 << 30) as f64) as usize))? }
        else { Engine::new(&m, 4096, 4096, Mode::Fast)? };
    let mut dev = Resident::new(engine, 8)?.with_decode_gemv(true);
    dev.mtp_enable()?;
    let top = |v: &[f32]| (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b }) as u32;
    let prefill = |dev: &mut Resident, who: &[usize]| -> Result<Vec<(Vec<f32>, Digest)>, E> {
        let parts: Vec<Part> = who.iter().map(|&i| Part { slot: i, start: 0, ids: &prompts[i], last: true, next: &[] }).collect();
        let out = dev.prefill(false, &parts, None)?.unwrap();
        out.into_iter().zip(who).map(|(o, &i)| Ok((o.unwrap().logits, dev.confirmed_digest(i)?))).collect()
    };
    let alone = |dev: &mut Resident| -> Result<Vec<(Vec<f32>, Digest)>, E> { (0..n).map(|i| Ok(prefill(dev, &[i])?.pop().unwrap())).collect() };
    alone(&mut dev)?;
    let want = alone(&mut dev)?;
    println!("Prompts: {:?} Token", prompts.iter().map(Vec::len).collect::<Vec<_>>());
    let again = alone(&mut dev)?;
    let ms: Vec<String> = prompts.iter().enumerate().map(|(i, p)| {
        let mut t: Vec<f64> = (0..9).map(|_| {
            let t = std::time::Instant::now();
            dev.prefill(false, &[Part { slot: i, start: 0, ids: p, last: true, next: &[] }], None)?;
            Ok(t.elapsed().as_secs_f64() * 1e3)
        }).collect::<Result<_, E>>()?;
        t.sort_by(f64::total_cmp);
        Ok(format!("{:.0}", t[4]))
    }).collect::<Result<_, E>>()?;
    println!("Prefill allein, Median aus 9 in ms: {ms:?}");
    // Zum Vergleich zweier Bauten.
    let bits = |r: &[(Vec<f32>, Digest)]| r.iter().map(|r| format!("{:08x}", r.0.iter().fold(r.1.0, |h, v| (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)) as u32)).collect::<Vec<_>>().join(" ");
    println!("Bits allein   {}", bits(&want));
    println!("Bits zusammen {}", bits(&prefill(&mut dev, &(0..n).collect::<Vec<_>>())?));
    println!("Prefill allein, wiederholt: {} von {n} bitgleich", (0..n).filter(|&i| want[i] == again[i]).count());
    let mut bad = (0..n).any(|i| want[i] != again[i]);

    // Erst Paare und Vierer, dann alle, dann alle in anderer Reihenfolge.
    let mut groups: Vec<Vec<usize>> = (0..n / 2).map(|i| vec![2 * i, 2 * i + 1]).collect();
    if n >= 4 { groups.push((0..4).collect()); }
    groups.push((0..n).collect());
    groups.push((0..n).rev().collect());
    for g in &groups {
        let got = prefill(&mut dev, g)?;
        let rows: usize = g.iter().map(|&i| prompts[i].len()).sum();
        let far: Vec<String> = got.iter().zip(g).map(|(r, &i)| format!("{:.1e}", r.0.iter().zip(&want[i].0).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max))).collect();
        let (same, first) = (got.iter().zip(g).filter(|(r, i)| **r == want[**i]).count(), got.iter().zip(g).filter(|(r, i)| top(&r.0) == top(&want[**i].0)).count());
        println!("Prefill gemeinsam {g:?}, {rows} Zeilen: bitgleich {same}/{}, erstes Token gleich {first}/{}, Logits max |Δ| {far:?}", g.len(), g.len());
        bad |= same != g.len();
    }

    // Decode, immer ab dem Zustand des einzelnen Prefills.
    alone(&mut dev)?;
    let mut tokens: Vec<Vec<u32>> = want.iter().map(|w| vec![top(&w.0)]).collect();
    // Je Schritt die beiden besten Logits.
    let step = |dev: &mut Resident, jobs: &[(usize, usize, u32)]| -> Result<Vec<(u32, f32, f32)>, E> {
        Ok(dev.decode_best(jobs)?.into_iter().map(|b| match b {
            Best::Top(v) => (v[0].0, v[0].1, v[1].1),
            Best::All(v) => { let t = top(&v); (t, v[t as usize], (0..v.len()).filter(|&i| i as u32 != t).map(|i| v[i]).fold(f32::MIN, f32::max)) }
        }).collect())
    };
    let mut seen: Vec<Vec<(u32, f32, f32)>> = vec![Vec::new(); n];
    for i in 0..n { for k in 0..steps {
        let r = step(&mut dev, &[(i, prompts[i].len() + k, tokens[i][k])])?[0];
        seen[i].push(r);
        tokens[i].push(r.0);
    } }
    let end: Vec<Digest> = (0..n).map(|i| dev.confirmed_digest(i)).collect::<Result<_, _>>()?;
    for mixed in [false, true] {
        alone(&mut dev)?;
        let mut at = vec![0; n];
        let mut first: Vec<Option<usize>> = vec![None; n];
        let mut round = 0;
        while at.iter().any(|&k| k < steps) {
            // Gemischt: Die Gruppe wechselt in jedem Schritt zwischen einer Folge und allen.
            let who: Vec<usize> = (0..n).filter(|&i| at[i] < steps && (!mixed || (i * 5 + round * 3) % 8 <= round % 8)).collect();
            round += 1;
            if who.is_empty() { continue; }
            let jobs: Vec<_> = who.iter().map(|&i| (i, prompts[i].len() + at[i], tokens[i][at[i]])).collect();
            for (r, &i) in step(&mut dev, &jobs)?.iter().zip(&who) {
                if *r != seen[i][at[i]] && first[i].is_none() { first[i] = Some(at[i]); }
                at[i] += 1;
            }
        }
        let same = (0..n).map(|i| Ok(dev.confirmed_digest(i)?.0 == end[i].0)).collect::<Result<Vec<_>, E>>()?;
        println!("Decode {}: erste andere Logits {first:?}, Zustand gleich {same:?}", if mixed { "wechselnde Gruppen" } else { "alle zusammen" });
        bad |= first.iter().any(Option::is_some) || same.contains(&false);
    }

    // Freier Lauf nach gemeinsamem Prefill.
    prefill(&mut dev, &(0..n).collect::<Vec<_>>())?;
    for i in 0..n {
        let mut id = tokens[i][0];
        let mut far = 0f32;
        let mut end = None;
        for k in 0..steps {
            let r = step(&mut dev, &[(i, prompts[i].len() + k, id)])?[0];
            far = far.max((r.1 - seen[i][k].1).abs());
            if r.0 != seen[i][k].0 { end = Some((k + 1, seen[i][k].1 - seen[i][k].2, r.1 - r.2)); break; }
            id = r.0;
        }
        match end {
            Some((k, x, y)) => println!("Folge {i}: anderes Token an Stelle {k}, Abstand der besten zwei {x:.3} und {y:.3}, Logit davor bis {far:.3} verschoben"),
            None => println!("Folge {i}: {steps} Token gleich, Logit bis {far:.3} verschoben"),
        }
    }
    println!("{}", if bad { "ABHÄNGIG VON DEN NACHBARN" } else { "BESTANDEN" });
    if bad { std::process::exit(1); }
    Ok(())
}

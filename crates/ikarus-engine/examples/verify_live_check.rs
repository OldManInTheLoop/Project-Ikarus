//! P1 (#984/#991): verify/accept/abort per slot in Resident against plain greedy decode.
//! Slot pairs (2i reference, 2i+1 test) get the same prompt. Reference: greedy single-row decode. Test, round robin
//! over the test slots: [anchor, drafts] → verify → accept(keep); drafts from the reference sequence with a varying
//! wrong token, or from MTP (`mtp`). Every third verify is aborted first and repeated (resume). Some rounds use a
//! plain decode step instead. Expected: identical tokens and identical state digests (main and MTP-KV) per pair,
//! abort restores the digest exactly, foreign slot selection with an open verify is refused.
//! Usage: verify_live_check <gguf> <books.ids> [slots=4] [prompt=512] [steps=48] [rows=4] [ref|mtp]
use ikarus_engine::engine::{resident::Resident, Engine, Mode};
use ikarus_loader::model::{LoadOptions, Model};

const BOOK: usize = 262144;

fn argmax(v: &[f32]) -> u32 {
    let mut b = 0;
    for i in 1..v.len() {
        if v[i] > v[b] {
            b = i;
        }
    }
    b as u32
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let arg = |i: usize, d: usize| a.get(i).map_or(d, |s| s.parse().unwrap());
    let (slots, plen, steps, t) = (arg(3, 4), arg(4, 512), arg(5, 48), arg(6, 4));
    let use_mtp = a.get(7).is_some_and(|s| s == "mtp");
    assert!(slots >= 2 && slots % 2 == 0 && slots <= 8 && (2..=8).contains(&t));
    let raw = std::fs::read(&a[2])?;
    let books: Vec<u32> = raw.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let pairs = slots / 2;
    let prompt = |i: usize| &books[(i % 8) * BOOK..(i % 8) * BOOK + plen];

    let mut o = LoadOptions::new(&a[1]);
    o.releasable_experts = true;
    let model = Model::load(&o)?;
    let chunk = 512;
    let engine = Engine::new(&model, chunk, plen + steps + 16, Mode::Fast)?;
    let mut dev = Resident::new(engine, slots)?.with_decode_gemv(true);
    if use_mtp {
        dev.mtp_enable()?;
    }
    println!("slots={slots} prompt={plen} steps={steps} rows={t} drafts={}", if use_mtp { "mtp" } else { "ref" });

    // Prefill both slots of every pair; first generated token from the prefill logits.
    let mut first = vec![0u32; pairs];
    for i in 0..pairs {
        for s in [2 * i, 2 * i + 1] {
            let p = prompt(i);
            let mut out = None;
            for (j, c) in p.chunks(chunk).enumerate() {
                let last = (j + 1) * chunk >= p.len();
                out = dev.run(s, j * chunk, c, last, None)?;
            }
            let tok = argmax(&out.ok_or("no prefill output")?.logits);
            if s == 2 * i { first[i] = tok } else { assert_eq!(tok, first[i], "prefill pair {i}") }
        }
    }

    // Reference: plain greedy decode on the even slots.
    let mut refseq: Vec<Vec<u32>> = vec![Vec::new(); pairs];
    for i in 0..pairs {
        let mut tok = first[i];
        refseq[i].push(tok);
        for k in 0..steps {
            tok = dev.decode_top1(&[(2 * i, plen + k, tok)])?[0].0;
            refseq[i].push(tok);
        }
    }

    // Test: round robin over the odd slots.
    let mut got: Vec<Vec<u32>> = first.iter().map(|&f| vec![f]).collect();
    let (mut verifies, mut rows, mut accepted, mut aborts, mut plain, mut refused, mut abort_bad) = (0, 0, 0, 0, 0, 0, 0);
    let mut round = 0usize;
    while got.iter().any(|g| g.len() <= steps) {
        for i in 0..pairs {
            let s = 2 * i + 1;
            let done = got[i].len() - 1; // tokens computed by the model after the prompt
            if done >= steps {
                continue;
            }
            let pos = plen + done;
            let anchor = *got[i].last().unwrap();
            if round % 5 == 4 {
                let tok = dev.decode_top1(&[(s, pos, anchor)])?[0].0;
                got[i].push(tok);
                plain += 1;
                continue;
            }
            let k = (t - 1).min(steps - done - 1);
            let mut ids = vec![anchor];
            if k > 0 {
                if use_mtp {
                    ids.extend(dev.draft(s, pos, anchor, k)?.iter().map(|d| d.0));
                } else {
                    ids.extend_from_slice(&refseq[i][done + 1..done + 1 + k]);
                    if round % 2 == 1 {
                        let j = 1 + (round / 2) % k;
                        ids[j] = (ids[j] + 17) % 200_000;
                    }
                }
            }
            if round % 3 == 2 {
                let before = dev.confirmed_digest(s)?;
                let raw = dev.state_digest(s)?;
                dev.verify(s, pos, &ids)?;
                // Another slot must not be selectable while this verify is open.
                if dev.decode_top1(&[(2 * i, plen + steps, 0)]).is_err() {
                    refused += 1;
                }
                dev.abort(s)?;
                aborts += 1;
                if dev.state_digest(s)? != raw { println!("storage changed at pos {pos}"); }
                if dev.confirmed_digest(s)? != before {
                    abort_bad += 1;
                }
            }
            let top = dev.verify(s, pos, &ids)?;
            let mut acc = 0;
            while acc + 1 < ids.len() && top[acc].0 == ids[acc + 1] {
                acc += 1;
            }
            dev.accept(s, acc + 1)?;
            got[i].extend(top[..=acc].iter().map(|x| x.0));
            verifies += 1;
            rows += ids.len();
            accepted += acc + 1;
        }
        round += 1;
    }

    let mut ok = abort_bad == 0 && refused == aborts;
    for i in 0..pairs {
        let same_tok = got[i][..=steps] == refseq[i][..];
        println!("pair {i}: full storage equal {}", dev.state_digest(2*i)? == dev.state_digest(2*i+1)?);
        let (r, x) = (dev.confirmed_digest(2 * i)?, dev.confirmed_digest(2 * i + 1)?);
        for (a,b) in dev.state_parts(2*i)?.iter().zip(dev.state_parts(2*i+1)?) {
            if a.1!=b.1 { println!("pair {i} different {}", a.0); }
        }
        let first_diff = got[i].iter().zip(&refseq[i]).position(|(a, b)| a != b);
        println!(
            "pair {i}: tokens {} (first diff {:?}) confirmed {} mtp {} pos {}/{}",
            if same_tok { "gleich" } else { "VERSCHIEDEN" },
            first_diff,
            if r.0 == x.0 { "bitgleich" } else { "VERSCHIEDEN" },
            if r.1 == x.1 { "bitgleich" } else { "VERSCHIEDEN" },
            r.2,
            x.2
        );
        ok &= same_tok && r.0 == x.0 && r.2 == x.2 && (!use_mtp || r.1 == x.1);
    }
    println!(
        "verifies={verifies} rows={rows} accepted={accepted} ({:.2}/verify) plain={plain} aborts={aborts} abort_restored={} refused_foreign={refused}/{aborts}",
        accepted as f64 / verifies.max(1) as f64,
        aborts - abort_bad
    );
    println!("{}", if ok { "BESTANDEN" } else { "FEHLGESCHLAGEN" });
    if !ok {
        std::process::exit(1);
    }
    Ok(())
}

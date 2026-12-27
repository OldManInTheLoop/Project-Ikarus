//! Gemeinsamer Prüfschritt (`verify_group`) gegen gewöhnlichen Decode: Jeder Slot rechnet erst allein
//! Token für Token, dann nach neuem Prefill gemeinsam mit wechselnden Fensterlängen. Entwürfe aus der Referenz (jedes dritte Fenster mit einem
//! falschen Token) oder vom MTP-Kopf. Erwartet: gleiche Token und gleicher bestätigter Zustand. Die Prompts sind verschieden
//! lang, damit die Grenze des Indexers (2048) und jeder Rest der Vierergruppen vorkommt. Dazu Zeiten je Slot- und Zeilenzahl.
//! Aufruf: verify_group_check <gguf> <ids.bin> [Slots 2..7] [Schritte] [ref|mtp] [Entwürfe je Slot, z. B. 1,2: feste Fenster für
//! Kernelprofile, alle Entwürfe richtig; 0: nur die Referenz]. KURZ=1: alle Prompts unter 2048.
use ikarus_engine::engine::{resident::Resident, Engine, Mode};
use ikarus_loader::model::{LoadOptions, Model};
use std::{collections::BTreeMap, time::Instant};


fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<String> = std::env::args().collect();
    let arg = |i: usize, d: usize| a.get(i).map_or(d, |s| s.parse().unwrap());
    let (n, steps, mtp) = (arg(3, 4), arg(4, 96), a.get(5).is_some_and(|s| s == "mtp"));
    assert!((2..=7).contains(&n));
    // KURZ=1: alle Prompts bleiben unter Position 2048, wo jede Folge noch alle Gruppen liest.
    #[allow(non_snake_case)]
    let PLEN: [usize; 7] = if std::env::var_os("KURZ").is_some() { [1830, 701, 1503, 1049, 1022, 1511, 355] } else { [2030, 701, 3003, 2049, 1022, 2511, 355] };
    let fixed: Option<Vec<usize>> = a.get(6).map(|s| s.split(',').map(|x| x.parse().unwrap()).collect());
    let raw = std::fs::read(&a[2])?;
    let ids: Vec<u32> = raw.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
    let mut o = LoadOptions::new(&a[1]);
    o.langfix = std::env::var_os("IKARUS_LANGFIX").map(Into::into);
    o.releasable_experts = true;
    o.mtp_head = std::env::var_os("IKARUS_MTP_HEAD").map(Into::into);
    let model = Model::load(&o)?;
    // Flash-Next: Experten im RAM, der Pool (IKARUS_POOL_GIB) gibt beim Wachsen des KV Plätze ab.
    let gib: f64 = std::env::var("IKARUS_POOL_GIB").map_or(20.0, |v| v.parse().unwrap());
    let engine = if model.offload.is_some() {
        Engine::new_offloaded_slots(&model, 4096, 4096, n, move || Ok((gib * (1u64 << 30) as f64) as usize))?
    } else { Engine::new(&model, 4096, 4096, Mode::Fast)? };
    let mut dev = Resident::new(engine, n)?.with_decode_gemv(true);
    dev.mtp_enable()?;

    let top = |v: &[f32]| (0..v.len()).fold(0, |b, i| if v[i] > v[b] { i } else { b }) as u32;
    let (mut want, mut end): (Vec<Vec<u32>>, Vec<_>) = Default::default();
    let mut fresh = Vec::new();
    let prompt = |i: usize| &ids[(i * 262_144) % (ids.len() - 4096)..][..PLEN[i]];
    for i in 0..n {
        want.push(vec![top(&dev.run(i, 0, prompt(i), true, None)?.ok_or("Prefill ohne Ausgabe")?.logits)]);
        fresh.push(dev.confirmed_digest(i)?);
        for k in 0..steps { let t = dev.decode_top1(&[(i, PLEN[i] + k, want[i][k])])?[0].0; want[i].push(t); }
        end.push((dev.confirmed_digest(i)?, dev.state_parts(i)?));
    }
    if fixed.as_deref() == Some(&[0]) { return Ok(()); }
    // Dieselben Prompts noch einmal, jetzt rechnen alle Slots gemeinsam.
    for i in 0..n { assert_eq!(top(&dev.run(i, 0, prompt(i), true, None)?.ok_or("Prefill ohne Ausgabe")?.logits), want[i][0], "Prefill {i}"); assert_eq!(dev.confirmed_digest(i)?, fresh[i], "Zustand nach Prefill {i}"); }
    let mut got: Vec<Vec<u32>> = want.iter().map(|w| vec![w[0]]).collect();
    let mut ms: BTreeMap<(usize, usize), Vec<f64>> = BTreeMap::new();
    let mut dms: BTreeMap<(usize, usize), Vec<(f64, f64)>> = BTreeMap::new();
    let (mut draft_ms, mut drafts, mut hits, mut round) = (0.0, 0, 0, 0usize);
    loop {
        let live: Vec<usize> = (0..n).filter(|&i| got[i].len() <= steps).collect();
        if live.is_empty() { break; }
        let mut room = 8 - live.len();
        let mut jobs: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        let mut asks: Vec<(usize, usize, u32, usize)> = Vec::new();
        for (j, &i) in live.iter().enumerate() {
            let (done, anchor) = (got[i].len() - 1, *got[i].last().unwrap());
            let k = fixed.as_ref().map_or((round + 2 * j) % 5, |f| f[j]).min(room).min(steps - done - 1);
            room -= k;
            let mut w = vec![anchor];
            if k > 0 && mtp {
                asks.push((i, PLEN[i] + done, anchor, k));
            } else if k > 0 {
                w.extend_from_slice(&want[i][done + 1..done + 1 + k]);
                if fixed.is_none() && (round + j) % 3 == 0 { let at = 1 + round % k; w[at] = (w[at] + 17) % 200_000; }
            }
            drafts += k;
            jobs.push((i, PLEN[i] + done, w));
        }
        if !asks.is_empty() {
            // Alle Entwürfe einzeln, dann dieselben gemeinsam aus demselben Zustand. Die offene Zelle setzt die Marke zurück.
            let n: usize = asks.iter().map(|a| a.3).sum();
            let marks: Vec<_> = asks.iter().map(|a| dev.pending_cell(a.0)).collect::<Result<_, _>>()?;
            let t = Instant::now();
            let one: Vec<_> = asks.iter().map(|&(s, p, a, k)| dev.draft(s, p, a, k)).collect::<Result<_, _>>()?;
            let single = t.elapsed().as_secs_f64() * 1e3;
            draft_ms += single;
            if asks.len() > 1 {
                let kv = |dev: &mut Resident| asks.iter().map(|a| dev.draft_digest(a.0, a.3)).collect::<Result<Vec<_>, _>>();
                let before = kv(&mut dev)?;
                for (a, m) in asks.iter().zip(marks) { dev.reopen_cell(a.0, m)?; }
                let t = Instant::now();
                let all = dev.draft_group(&asks)?.ok_or("gemeinsamer Entwurf abgelehnt")?;
                dms.entry((asks.len(), n)).or_default().push((single, t.elapsed().as_secs_f64() * 1e3));
                if model.offload.is_some() {
                    // Ab drei Slots rechnet das Eingangsprodukt von Block 40 zwölf Zeilen auf XMX (FP16): Token gleich, Logits fast.
                    // Knapp unter der Schwelle für unsichere Entwürfe darf die Zahl der Entwürfe abweichen.
                    for (o, g) in one.iter().zip(&all) { for (x, y) in o.iter().zip(g) { assert!(x.0 == y.0 && (x.1 - y.1).abs() < 0.05, "Entwürfe {asks:?}: {one:?} {all:?}"); } }
                } else {
                    assert_eq!(one, all, "Entwürfe {asks:?}");
                    assert_eq!(before, kv(&mut dev)?, "MTP-KV {asks:?}");
                }
            }
            for (a, d) in asks.iter().zip(&one) { jobs.iter_mut().find(|j| j.0 == a.0).unwrap().2.extend(d.iter().map(|x| x.0)); }
        }
        let rows: usize = jobs.iter().map(|j| j.2.len()).sum();
        let t = Instant::now();
        let tops: Vec<Vec<u32>> = if live.len() == 1 {
            let (s, p, w) = &jobs[0];
            let v = dev.verify(*s, *p, w)?;
            vec![v.iter().map(|x| x.0).collect()]
        } else if fixed.is_none() && round % 7 == 6 {
            // Zwischendurch der gewöhnliche Stapel: Beide Wege müssen auf demselben Zustand weiterrechnen.
            for j in &mut jobs { j.2.truncate(1); }
            if mtp { // schon verbrauchte Entwurfszellen schließt der Stapel selbst
            }
            dev.decode_top1(&jobs.iter().map(|j| (j.0, j.1, j.2[0])).collect::<Vec<_>>())?.iter().map(|x| vec![x.0]).collect()
        } else {
            let view: Vec<_> = jobs.iter().map(|j| (j.0, j.1, &j.2[..])).collect();
            let v = dev.verify_group(&view)?.ok_or("Gruppe abgelehnt")?;
            // Bis zur Übernahme bleibt alles andere gesperrt.
            assert!(dev.decode_top1(&[(jobs[0].0, jobs[0].1, 0)]).is_err());
            v.iter().map(|x| x.iter().map(|y| y.0).collect()).collect()
        };
        let keep: Vec<usize> = tops.iter().zip(&jobs).map(|(t, j)| 1 + j.2[1..].iter().zip(t).take_while(|(a, b)| a == b).count()).collect();
        if live.len() == 1 { dev.accept(jobs[0].0, keep[0])?; }
        else if fixed.is_some() || round % 7 != 6 {
            dev.accept_group(&keep)?;
            ms.entry((live.len(), rows)).or_default().push(t.elapsed().as_secs_f64() * 1e3);
        } else { ms.entry((live.len(), 0)).or_default().push(t.elapsed().as_secs_f64() * 1e3); }
        for ((&i, t), &k) in live.iter().zip(&tops).zip(&keep) { got[i].extend(&t[..k]); hits += k - 1; }
        round += 1;
    }
    let mut ok = true;
    for i in 0..n {
        let diff = got[i].iter().zip(&want[i]).position(|(a, b)| a != b);
        let (r, x) = (end[i].0, dev.confirmed_digest(i)?);
        let same = got[i].len() == steps + 1 && diff.is_none();
        println!("Slot {i} ab {}: Token {} (erste Abweichung {diff:?}), Zustand {}", PLEN[i], if same { "gleich" } else { "VERSCHIEDEN" }, if (r.0, r.2) == (x.0, x.2) { "gleich" } else { "VERSCHIEDEN" });
        if (r.0, r.2) != (x.0, x.2) {
            for (p, q) in end[i].1.iter().zip(dev.state_parts(i)?) { if p.1 != q.1 { println!("  anders: {}", p.0); } }
        }
        ok &= same && (r.0, r.2) == (x.0, x.2);
    }
    println!("{round} Runden, {drafts} Entwürfe, {hits} angenommen, Entwurf {:.2} ms je Token", draft_ms / drafts.max(1) as f64);
    for ((s, k), v) in &dms {
        let med = |f: fn(&(f64, f64)) -> f64| { let mut x: Vec<_> = v.iter().map(f).collect(); x.sort_by(f64::total_cmp); x[x.len() / 2] };
        println!("{s} Slots, {k} Entwürfe: einzeln {:.2} ms, gemeinsam {:.2} ms (Median aus {})", med(|x| x.0), med(|x| x.1), v.len());
    }
    for ((s, r), v) in &mut ms {
        v.sort_by(f64::total_cmp);
        println!("{s} Slots, {}: {:.2} ms (Median aus {})", if *r == 0 { "Stapel ohne Entwurf".into() } else { format!("{r} Zeilen") }, v[v.len() / 2], v.len());
    }
    println!("{}", if ok { "BESTANDEN" } else { "NICHT BESTANDEN" });
    if !ok { std::process::exit(1); }
    Ok(())
}

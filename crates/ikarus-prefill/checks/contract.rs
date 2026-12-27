mod moe_config;
use ikarus_kv::{Sequence, TOKEN_BYTES, Token};
use ikarus_prefill::{Prompt, qsa::Selector};

#[test]
fn prefill_kv() {
    let n = 2055;
    let mut seq = Sequence::new(n, Sequence::<usize>::bytes_for(n).unwrap(), 0usize).unwrap();
    let ids = vec![1; n];
    let prompt = Prompt::new(seq.generation(), 0, &ids, 0, n).unwrap();
    let mut selector = Selector::default();
    let t = Token::encode(&[[1.; 256]; 2], &[[2.; 256]; 2]).unwrap();
    for budget in [2047, 8] {
        let b = prompt.block(seq.visible(), budget).unwrap().unwrap();
        {
            let mut batch = seq.begin(b.generation(), b.start(), b.ids().len()).unwrap();
            batch.append(3, b.start(), &t).unwrap();
        }
        assert_eq!(seq.visible(), b.start());
        assert_eq!(*seq.state(), b.start());
        let mut batch = seq.begin(b.generation(), b.start(), b.ids().len()).unwrap();
        for layer in (3..40).step_by(4) {
            for i in b.start()..b.end() {
                batch.append(layer, i, &t).unwrap();
            }
            for i in (b.start()..b.end()).filter(|&i| i < 8 || i >= 2046) {
                let groups = selector.select(i, |id| id as f32).unwrap();
                let view = batch.select(layer, i, groups).unwrap();
                assert_eq!(view.tail().len(), (i + 1) % 4 * TOKEN_BYTES);
                assert_eq!(view.tail_position(), (i + 1) / 4 * 4);
                assert!(
                    view.groups()
                        .map(|g| g.0)
                        .eq(((i + 1) / 4).saturating_sub(512) as u32..((i + 1) / 4) as u32)
                );
            }
        }
        batch.commit(b.ids().len(), b.end()).unwrap();
    }
    assert_eq!(seq.visible(), n);
    assert_eq!(*seq.state(), n);
}

#[test]
fn decode_same_visible_tokens() {
    let scores: Vec<_> = (0..513).map(|i| i as f32).collect();
    let mut selector = Selector::default();
    let mut mismatches = Vec::new();
    for pos in [2, 3, 4, 2046, 2047, 2048, 2050, 2051, 2052] {
        let groups = selector.select(pos, |id| scores[id as usize]).unwrap();
        let decode = ikarus_decode::select_causal_groups(pos as u32, &scores).unwrap();
        if groups != decode.selected_group_ids || decode.tail_tokens as usize != (pos + 1) % 4 {
            mismatches.push((
                pos,
                groups.len(),
                decode.selected_group_ids.len(),
                decode.attended_positions(),
            ));
        }
    }
    assert!(
        mismatches.is_empty(),
        "(position, prefill groups, decode groups, decode positions): {mismatches:?}"
    );
}

#[test]
fn signed_zero_tie() {
    let mut scores = [-0.0; 513];
    scores[512] = 0.;
    let mut selector = Selector::default();
    let ids = selector.select(2052, |id| scores[id as usize]).unwrap();
    assert!(ids.iter().copied().eq(0..512));
    let decode = ikarus_decode::select_causal_groups(2052, &scores).unwrap();
    assert_eq!(
        decode
            .selected_group_ids
            .iter()
            .zip(ids)
            .position(|(a, b)| a != b),
        None
    );
    assert_eq!(decode.selected_group_ids.len(), ids.len());
}

#[test]
fn r6_prefill_and_decode_shared_length_and_finiteness_contract_b1_b8() {
    // Neon-3 (R6): Gemeinsame Abnahme Prefill `Selector::select_slice` vs. Decode `select_causal_groups`
    // über fehlende Scores, NaN/±Inf, 512/513 Gruppen, Grenzpositionen, Gleichstände und B1/B8-Batches.
    let mut sel = Selector::default();

    // 1. Fehlende Scores bei 513 Gruppen (pos=2051): beide lehnen ab.
    assert_eq!(sel.select_slice(2051, &[1.0]), Err(ikarus_prefill::Error::Shape));
    assert_eq!(
        ikarus_decode::select_causal_groups(2051, &[1.0]),
        Err(ikarus_decode::QsaError::MissingScores { expected: 513, actual: 1 })
    );

    // 2. NaN / +Inf / -Inf bei 513 Gruppen: beide lehnen mit NonFinite ab.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut sc = vec![1.0_f32; 513];
        sc[256] = bad;
        assert_eq!(sel.select_slice(2051, &sc), Err(ikarus_prefill::Error::NonFinite));
        assert_eq!(
            ikarus_decode::select_causal_groups(2051, &sc),
            Err(ikarus_decode::QsaError::NonFinite)
        );
    }

    // 3. Grenzpositionen >= MAX_TOKENS: beide lehnen mit BadPosition ab.
    assert_eq!(sel.select_slice(ikarus_prefill::MAX_TOKENS, &[]), Err(ikarus_prefill::Error::BadPosition));
    assert_eq!(
        ikarus_decode::select_causal_groups(ikarus_decode::QSA_MAX_TOKENS, &[]),
        Err(ikarus_decode::QsaError::BadPosition)
    );

    // 4. B1 & B8 Kontrollfälle (gemischte Positionen 0..32767, 512/513, Gleichstände inkl. -0.0/+0.0).
    let b8_positions = [0usize, 3, 2047, 2050, 2051, 2052, 4095, 32767];
    for (row, &pos) in b8_positions.iter().enumerate() {
        let count = (pos + 1) / 4;
        let mut sc: Vec<f32> = (0..count)
            .map(|g| match (g + row) % 5 {
                0 => -0.0,
                1 => 0.0,
                2 => ((g % 37) as f32) * 0.25,
                3 => -((g % 19) as f32) * 0.5,
                _ => 42.0,
            })
            .collect();
        // Zukünftiges NaN hinter `count` darf keinen der beiden Pfade beeinflussen.
        sc.push(f32::NAN);
        let p_ids = sel.select_slice(pos, &sc).unwrap().to_vec();
        let d_sel = ikarus_decode::select_causal_groups(pos as u32, &sc).unwrap();
        assert_eq!(d_sel.selected_group_ids, p_ids, "mismatch at pos={pos}");
        assert_eq!(d_sel.total_complete_groups as usize, count);
        assert_eq!(d_sel.tail_tokens as usize, (pos + 1) % 4);
    }
}

#[test]
#[ignore = "requires IKARUS_GGUF pointing to shard 1"]
fn real_index() {
    use ikarus_prefill::indexer::*;
    use std::{fs::File, os::unix::fs::FileExt};
    let ds = ikarus_loader::Dataset::open(std::env::var("IKARUS_GGUF").unwrap()).unwrap();
    for layer in (3..40).step_by(4) {
        let read = |suffix: &str, shape: &[u64], ty: &str| {
            let t = ds
                .tensor(&format!("blk.{layer}.indexer.{suffix}.weight"))
                .unwrap();
            assert_eq!(t.info.dims, shape);
            assert_eq!(t.info.ty.to_string(), ty);
            let mut buf = vec![0; t.info.bytes as usize];
            File::open(&ds.shards[t.shard].path)
                .unwrap()
                .read_exact_at(&mut buf, t.file_offset)
                .unwrap();
            buf
        };
        let norm = |suffix| {
            let bytes = read(suffix, &[128], "F32");
            std::array::from_fn(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
        };
        let kw = read("k_proj", &[2048, 128], "BF16");
        let qw = read("q_proj", &[2048, 512], "BF16");
        let mut x = [0.; 2048];
        x[2031] = 1.;
        let raw = raw_key(&x, &kw).unwrap();
        for (i, &v) in raw.iter().enumerate() {
            let p = 4096 * i + 4062;
            assert_eq!(
                v,
                f32::from_bits(u32::from(u16::from_le_bytes([kw[p], kw[p + 1]])) << 16)
            );
        }
        let key = group_key(&[raw; 4], &norm("k_norm"), 512).unwrap();
        let q = query(&x, &qw, &norm("q_norm"), 2051).unwrap();
        assert!(score(&q, &key).unwrap().is_finite());
        assert!(key.iter().any(|&x| x != 0.));
        for head in q {
            assert!(head.iter().any(|&x| x != 0.));
        }
    }
}

#[test]
fn opencl_body_against_rust() {
    use ikarus_prefill::indexer::*;
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let mut seed = 71u32;
    let mut number = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((seed >> 8) as f32 / 8388608.) - 1.
    };
    let mut worst = 0f32;
    for (first, rows) in [(0usize, 7usize), (2044, 11), (262143, 1)] {
        let stride = ((first + rows) / 4).next_multiple_of(16);
        let keys: Vec<Key> = (0..stride)
            .map(|_| std::array::from_fn(|_| number()))
            .collect();
        let q: Vec<Query> = (0..rows)
            .map(|_| std::array::from_fn(|_| std::array::from_fn(|_| number())))
            .collect();
        let mut input = Vec::new();
        for x in [first, rows, stride] {
            input.extend((x as u32).to_ne_bytes());
        }
        for tile in keys.chunks_exact(16) {
            for d in 0..128 {
                for k in tile {
                    input.extend(k[d].to_ne_bytes());
                }
            }
        }
        for x in q.iter().flatten().flatten() {
            input.extend(x.to_ne_bytes());
        }
        let mut child = Command::new(std::env::var("INDEX_HOST").unwrap())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(&input).unwrap();
        let result = child.wait_with_output().unwrap();
        assert!(result.status.success());
        assert_eq!(result.stdout.len(), rows * stride * 4);
        for (r, query) in q.iter().enumerate() {
            for (g, key) in keys.iter().enumerate() {
                let off = (r * stride + g) * 4;
                let got = f32::from_ne_bytes(result.stdout[off..off + 4].try_into().unwrap());
                if g >= (first + r + 1) / 4 {
                    assert_eq!(got, f32::NEG_INFINITY);
                    continue;
                }
                let delta = (got - score(query, key).unwrap()).abs();
                assert!(delta < 5e-5, "row {r}, group {g}, delta {delta}");
                worst = worst.max(delta);
            }
        }
    }
    println!("host maximum absolute error {worst:e}");
}

#[test]
fn topk_simd16() {
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let mut selector = Selector::default();
    for (pos, mode) in [
        (2, 0),
        (2047, 0),
        (2051, 0),
        (2052, 1),
        (4097, 2),
        (32767, 3),
        (262143, 4),
        (2051, 5),
    ] {
        let mut scores = vec![f32::NAN; 65536];
        for (i, v) in scores[..(pos + 1) / 4].iter_mut().enumerate() {
            *v = match mode {
                0 => i as f32,
                1 => {
                    if i % 2 == 0 {
                        -0.
                    } else {
                        0.
                    }
                }
                2 => -((i % 17) as f32),
                3 => ((i * 293) % 113) as f32 - 56.,
                4 => ((i as u32).wrapping_mul(2654435761) as i32) as f32,
                _ => f32::INFINITY,
            };
        }
        let mut child = Command::new(std::env::var("TOPK_HOST").unwrap())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut bytes = (pos as u32).to_ne_bytes().to_vec();
        for x in &scores {
            bytes.extend(x.to_ne_bytes());
        }
        child.stdin.take().unwrap().write_all(&bytes).unwrap();
        let out = child.wait_with_output().unwrap();
        assert!(out.status.success());
        let ids: Vec<_> = out
            .stdout
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_ne_bytes)
            .collect();
        assert_eq!(ids.len(), 513);
        match selector.select(pos, |g| scores[g as usize]) {
            Ok(expected) => {
                assert_eq!(ids[0] as usize, expected.len());
                assert_eq!(&ids[1..1 + expected.len()], expected);
            }
            Err(ikarus_prefill::Error::NonFinite) => assert_eq!(ids[0], u32::MAX),
            Err(e) => panic!("{e:?}"),
        }
    }
}

#[test]
#[ignore = "requires IKARUS_GGUF"]
fn grouped_expert_inputs() {
    let ds = ikarus_loader::Dataset::open(std::env::var("IKARUS_GGUF").unwrap()).unwrap();
    let catalog = ikarus_loader::catalog::Catalog::build(&ds).unwrap();
    let c = &catalog.config;
    moe_config::check(c);
    println!(
        "main={} mtp={} experts={} used={} expert_ff={} shared_ff={}",
        c.n_main(),
        c.n_nextn,
        c.n_expert,
        c.n_expert_used,
        c.expert_ff,
        c.shared_ff
    );
    let mut different = 0;
    for i in 0..40 {
        let ty = |key: &str, shape: [u64; 3]| {
            let t = ds
                .tensor(&format!("blk.{i}.ffn_{key}_exps.weight"))
                .unwrap();
            assert_eq!(t.info.dims, shape);
            t.info.ty
        };
        let gate = ty("gate", [2048, 512, 256]);
        assert_eq!(gate, ty("up", [2048, 512, 256]));
        let down = ty("down", [512, 2048, 256]);
        different += usize::from(gate != down);
        println!("layer={i} gate_up={gate} down={down}");
    }
    println!("different_down={different}");
}

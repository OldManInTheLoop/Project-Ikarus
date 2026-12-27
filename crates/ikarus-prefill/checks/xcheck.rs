use super::*;
use ikarus_l0::{CmdList, Device, DevicePtr};
use ikarus_loader::model::{LoadOptions, Model as Resident};
use ikarus_prefill::xmx::{Path, Product, Routes, Xmx};
use std::{ffi::c_void, time::Instant};
type P = *mut c_void;
struct Mem<'a>(&'a Device, DevicePtr);
impl Drop for Mem<'_> {
    fn drop(&mut self) {
        unsafe { self.0.free(self.1.ptr) }.unwrap();
    }
}
impl Mem<'_> {
    fn p(&self) -> P {
        self.1.ptr
    }
    fn put<T: Copy>(&self, l: &CmdList, x: &[T]) {
        let bytes = std::mem::size_of_val(x);
        assert!(bytes <= self.1.size);
        unsafe { l.copy(self.p(), x.as_ptr().cast(), bytes, None) }.unwrap();
        l.sync().unwrap();
    }
    fn get<T: Copy + Default>(&self, l: &CmdList, n: usize) -> Vec<T> {
        let mut x = vec![T::default(); n];
        let bytes = n * size_of::<T>();
        assert!(bytes <= self.1.size);
        unsafe { l.copy(x.as_mut_ptr().cast(), self.p(), bytes, None) }.unwrap();
        l.sync().unwrap();
        x
    }
}
fn random(n: usize) -> V {
    let mut seed = 17u32;
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed as i32 as f32 / 2147483648.
        })
        .collect()
}
fn dot(w: &[f32], x: &[f32]) -> V {
    w.chunks_exact(x.len())
        .map(|a| {
            a.iter()
                .zip(x)
                .map(|(&i, &j)| i as f64 * j as f64)
                .sum::<f64>() as f32
        })
        .collect()
}
fn error(name: &str, got: &[f32], want: &[f32], limit: f64) {
    assert_eq!(got.len(), want.len());
    let mut se = 0.;
    let mut ss = 0.;
    let mut peak = 0f32;
    for (&a, &b) in got.iter().zip(want) {
        assert!(a.is_finite() && b.is_finite());
        se += ((a - b) as f64).powi(2);
        ss += (b as f64).powi(2);
        peak = peak.max((a - b).abs());
    }
    let rel = (se / ss).sqrt();
    println!(
        "{name} len={} max_abs={peak:e} relative_l2={rel:e}",
        got.len()
    );
    assert!(rel < limit);
}
fn time(l: &CmdList, mut f: impl FnMut()) -> f64 {
    let mut t = [0.; 5];
    f();
    l.sync().unwrap();
    for v in &mut t {
        let start = Instant::now();
        f();
        l.sync().unwrap();
        *v = start.elapsed().as_secs_f64() * 1e6;
    }
    t.sort_by(f64::total_cmp);
    t[2]
}
pub fn run(model: &Model) {
    assert_eq!(std::env::var("PREFILL_DEVICE").as_deref(), Ok("0xe223"));
    assert!(
        std::process::Command::new("python3")
            .arg("checks/idle.py")
            .status()
            .unwrap()
            .success()
    );
    let mut o = LoadOptions::new(model.ds.shards[0].path.clone());
    o.langfix = Some(std::env::var("IKARUS_LANGFIX").unwrap().into());
    let res = Resident::load(&o).unwrap();
    let d = &res.device;
    let l = d.compute_list(true).unwrap();
    let mut kernels = Xmx::load(d).unwrap();
    sequence(d, &l, &mut kernels);
    if std::env::var_os("PREFILL_SEQ_ONLY").is_some() {
        return;
    }
    let mem = |n: usize| Mem(d, d.alloc_device(n * 4, 64).unwrap());
    let lut = mem(33920 / 4);
    lut.put(&l, &ikarus_decode::pack_iq_tables_le());
    let x = mem(4096 * 8192);
    let y = mem(4096 * 8 * 2048);
    let mid = mem(4096 * 8 * 512);
    let ids = mem(4096 * 8);
    let perm = mem(4096 * 8);
    let offset = mem(257);
    let weight = |name: &str| {
        let a = res.dataset.tensor(name).unwrap();
        let p = res
            .weights
            .ptr_at_file_offset(a.file_offset, a.info.bytes)
            .unwrap();
        (a.info.ty, p, a.info.dims[0] as u32, a.info.dims[1] as u32)
    };
    if std::env::var_os("PREFILL_SWEEP").is_some() {
        // Repeat the same inputs per layer to isolate grouped dispatch.
        unsafe extern "C" {
            fn reset_meter();
            fn read_meter(out: *mut u64);
        }
        let rows = 4096;
        let routes = Routes {
            rows,
            perm: perm.p(),
            offset: offset.p(),
        };
        let products = (0..40)
            .map(|layer| {
                let name = |part: &str| format!("blk.{layer}.ffn_{part}_exps.weight");
                let (gt, g, k, n) = weight(&name("gate"));
                let (ut, u, uk, un) = weight(&name("up"));
                assert_eq!((gt, k, n), (ut, uk, un));
                let gate = Product {
                    ty: gt,
                    w: g,
                    x: x.p(),
                    out: mid.p(),
                    k,
                    n,
                };
                let (dt, d, k, n) = weight(&name("down"));
                let down = Product {
                    ty: dt,
                    w: d,
                    x: mid.p(),
                    out: y.p(),
                    k,
                    n,
                };
                (gate, u, down)
            })
            .collect::<Vec<_>>();
        let input = random(rows as usize * 2048);
        x.put(&l, &input);
        for skew in [false, true] {
            let top = (0..rows * 8)
                .map(|i| {
                    let r = i / 8;
                    let base = if skew && r % 3 == 0 { 0 } else { r * 37 };
                    (base + i % 8 * 31) % 256
                })
                .collect::<Vec<_>>();
            ids.put(&l, &top);
            for path in [Path::F16, Path::F32] {
                let mut times = Vec::new();
                for pass in 0..4 {
                    unsafe { reset_meter() };
                    let start = Instant::now();
                    for &(gate, u, down) in &products {
                        unsafe {
                            kernels.group(&l, ids.p(), routes).unwrap();
                            kernels.gate_up(&l, path, routes, gate, u, lut.p()).unwrap();
                            kernels.down(&l, path, routes, down, lut.p()).unwrap();
                        }
                    }
                    l.sync().unwrap();
                    let s = start.elapsed().as_secs_f64();
                    let mut meter = [0u64; 7];
                    unsafe { read_meter(meter.as_mut_ptr()) };
                    assert_eq!(&meter[..2], &[120, 0]);
                    if pass > 0 {
                        times.push(s);
                    }
                    println!(
                        "skew={skew} {path:?} pass={pass} s={s:.6} launches={} copies={}",
                        meter[0], meter[1]
                    );
                }
                times.sort_by(f64::total_cmp);
                println!(
                    "skew={skew} {path:?} median_s={:.6} tera_ops_s={:.3}",
                    times[1],
                    40. * 6. * 4096. * 8. * 2048. * 512. / times[1] / 1e12
                );
                let order = perm.get::<u32>(&l, 32768);
                let off = offset.get::<u32>(&l, 257);
                let mut sorted = order.clone();
                sorted.sort_unstable();
                assert!(sorted.into_iter().eq(0..32768));
                assert_eq!((off[0], off[256]), (0, 32768));
                for e in 0..256 {
                    assert!(
                        order[off[e] as usize..off[e + 1] as usize]
                            .iter()
                            .all(|&i| top[i as usize] == e as u32)
                    );
                }
                for p in [0usize, 16387, 32767] {
                    let read = |s| {
                        model.read(
                            &format!("blk.39.ffn_{s}_exps.weight"),
                            Some(top[p] as usize),
                        )
                    };
                    let inp = &input[p / 8 * 2048..][..2048];
                    let mut gate = dot(&read("gate"), inp);
                    for (g, u) in gate.iter_mut().zip(dot(&read("up"), inp)) {
                        *g *= u / (1. + (-*g).exp());
                    }
                    let mut result = vec![0f32; 2048];
                    unsafe {
                        l.copy(
                            result.as_mut_ptr().cast(),
                            y.p().byte_add(p * 8192),
                            8192,
                            None,
                        )
                    }
                    .unwrap();
                    l.sync().unwrap();
                    error(
                        "layer39",
                        &result,
                        &dot(&read("down"), &gate),
                        if path == Path::F32 { 1e-5 } else { 0.005 },
                    );
                }
            }
        }
        return;
    }
    for ty in [
        Ty::Q8_0,
        Ty::Q5K,
        Ty::Q4K,
        Ty::Q6K,
        Ty::IQ4XS,
        Ty::BF16,
        Ty::F32,
    ] {
        let t = model
            .ds
            .tensors()
            .find(|t| {
                t.info.dims.len() == 2
                    && t.info.dims[0] >= 256
                    && t.info.dims[1] >= 16
                    && t.info.ty == ty
                    && t.info.dims[1] <= 12288
            })
            .unwrap();
        let (_, w, k, n) = weight(&t.info.name);
        let input = random(512 * k as usize);
        x.put(&l, &input);
        let p = Product {
            ty,
            w,
            x: x.p(),
            out: y.p(),
            n,
            k,
        };
        let weights = model.read(&t.info.name, None);
        for path in [Path::F16, Path::I8] {
            if path == Path::I8 && ty != Ty::Q8_0 {
                continue;
            }
            let us = time(&l, || unsafe { kernels.mm(&l, path, 512, p).unwrap() });
            println!("mm {ty} {path:?} m=512 n={n} k={k} median_us={us:.3}");
            unsafe { kernels.mm(&l, path, 19, p).unwrap() };
            l.sync().unwrap();
            let got = y.get::<f32>(&l, 19 * n as usize);
            let want = input
                .chunks_exact(k as usize)
                .take(19)
                .flat_map(|r| dot(&weights, r))
                .collect::<V>();
            error(
                "mm",
                &got,
                &want,
                if path == Path::F16 { 0.002 } else { 0.025 },
            );
        }
    }
    for m in [1usize, 19, 512, 4096] {
        let routes = Routes {
            rows: m as u32,
            perm: perm.p(),
            offset: offset.p(),
        };
        let top = (0..m * 8)
            .map(|i| ((i % 8 * 31 + if m <= 19 { 255 } else { i / 8 * 37 + 255 }) % 256) as u32)
            .collect::<Vec<_>>();
        ids.put(&l, &top);
        let input = random(m * 2048);
        x.put(&l, &input);
        let us = time(&l, || unsafe {
            kernels.group(&l, ids.p(), routes).unwrap()
        });
        let off = offset.get::<u32>(&l, 257);
        let order = perm.get::<u32>(&l, m * 8);
        assert_eq!(off[0], 0);
        assert_eq!(off[256] as usize, m * 8);
        let mut seen = vec![false; m * 8];
        for e in 0..256 {
            assert!(off[e] <= off[e + 1]);
            for &v in &order[off[e] as usize..off[e + 1] as usize] {
                assert!(!seen[v as usize]);
                seen[v as usize] = true;
                assert_eq!(top[v as usize], e as u32);
            }
        }
        assert!(seen.iter().all(|&b| b));
        println!("route rows={m} exact median_us={us:.3}");
        for layer in [7, 0, 1, 2, 3, 5, 13] {
            if m != 19 && layer != 7 && layer != 0 {
                continue;
            }
            let name = |part: &str| format!("blk.{layer}.ffn_{part}_exps.weight");
            let (gt, g, _, _) = weight(&name("gate"));
            let (_, u, _, _) = weight(&name("up"));
            let (dt, dw, _, _) = weight(&name("down"));
            let gate = Product {
                ty: gt,
                w: g,
                x: x.p(),
                out: mid.p(),
                n: 512,
                k: 2048,
            };
            let down = Product {
                ty: dt,
                w: dw,
                x: mid.p(),
                out: y.p(),
                n: 2048,
                k: 512,
            };
            let mut reference = Vec::new();
            {
                for (p, &e) in top.iter().enumerate().filter(|(i, _)| {
                    if m <= 19 {
                        *i % 8 == (*i / 8) % 8
                    } else {
                        [0, m * 4 + 3, m * 8 - 1].contains(i)
                    }
                }) {
                    let r = p / 8;
                    let inp = &input[r * 2048..r * 2048 + 2048];
                    let read = |s| model.read(&name(s), Some(e as usize));
                    let mut gate = dot(&read("gate"), inp);
                    for (g, u) in gate.iter_mut().zip(dot(&read("up"), inp)) {
                        *g *= u / (1. + (-*g).exp());
                    }
                    reference.push((p, gate.clone(), dot(&read("down"), &gate)));
                }
            }
            for path in [Path::F16, Path::I8] {
                if path == Path::I8 && layer != 7 && layer != 0 {
                    continue;
                }
                let elapsed = time(&l, || unsafe {
                    kernels.gate_up(&l, path, routes, gate, u, lut.p()).unwrap();
                    kernels.down(&l, path, routes, down, lut.p()).unwrap();
                });
                println!(
                    "grouped {layer} {gt}/{dt} {path:?} m={m} median_us={elapsed:.3} tops={:.3}",
                    6. * m as f64 * 8. * 2048. * 512. / elapsed / 1e6
                );
                {
                    for (buffer, width) in [(&mid, 512), (&y, 2048)] {
                        let mut actual = Vec::new();
                        let mut want = Vec::new();
                        for (p, a, b) in &reference {
                            let j = if width == 512 {
                                order.iter().position(|&q| q as usize == *p).unwrap()
                            } else {
                                *p
                            };
                            let mut sample = vec![0f32; width];
                            assert!((j + 1) * width * 4 <= buffer.1.size);
                            unsafe {
                                l.copy(
                                    sample.as_mut_ptr().cast(),
                                    buffer.p().byte_add(j * width * 4),
                                    width * 4,
                                    None,
                                )
                            }
                            .unwrap();
                            l.sync().unwrap();
                            actual.extend_from_slice(&sample);
                            want.extend_from_slice(if width == 512 { a } else { b });
                        }
                        error(
                            if width == 512 { "swiglu" } else { "down" },
                            &actual,
                            &want,
                            if path == Path::F16 { 0.005 } else { 0.04 },
                        );
                    }
                }
            }
        }
    }
}

fn sequence(d: &Device, l: &CmdList, xmx: &mut Xmx) {
    use ikarus_prefill::xmx::Pool;
    let mem = |n: usize| Mem(d, d.alloc_device(n * 4, 64).unwrap());
    let state = mem(524288);
    let input = mem(512 * 8256);
    let out = mem(512 * 4096);
    let mut packed = random(512 * 8256);
    for (i, r) in packed.chunks_exact_mut(8256).enumerate() {
        for a in &mut r[..4096] {
            *a *= 0.15
        }
        for a in &mut r[8192..8224] {
            *a = a.abs()
        }
        for a in &mut r[8224..] {
            *a = if i == 11 { 0. } else { 0.999 }
        }
    }
    input.put(l, &packed);
    let initial = random(524288).into_iter().map(|v| v * 0.05).collect::<V>();
    let mut cpu = initial.clone();
    let expect = forward::recurrent_cpu(&mut cpu, &packed[..35 * 8256])
        .unwrap()
        .concat();
    for scan in [false, true] {
        for split in [false, true] {
            state.put(l, &initial);
            let cut = if split { 17 } else { 35 };
            unsafe {
                xmx.gdn(l, scan, cut, state.p(), input.p(), out.p())
                    .unwrap();
                if split {
                    xmx.gdn(
                        l,
                        scan,
                        18,
                        state.p(),
                        input.p().byte_add(17 * 8256 * 4),
                        out.p().byte_add(17 * 4096 * 4),
                    )
                    .unwrap();
                }
            }
            l.sync().unwrap();
            println!("gdn scan={scan} split={split}");
            let tol = if scan { 0.002 } else { 0.00001 };
            error("gdn output", &out.get(l, 35 * 4096), &expect, tol);
            error("gdn state", &state.get(l, 524288), &cpu, tol);
        }
        let us = time(l, || unsafe {
            xmx.gdn(l, scan, 512, state.p(), input.p(), out.p())
                .unwrap()
        });
        println!("gdn scan={scan} rows=512 median_us={us:.3}");
    }
    let first = 2048usize;
    let rows = 7usize;
    let vals = random((first + rows) * 1024);
    let history = vals
        .chunks_exact(1024)
        .map(|v| {
            *Token::encode(
                v[..512].as_chunks::<256>().0.try_into().unwrap(),
                v[512..].as_chunks::<256>().0.try_into().unwrap(),
            )
            .unwrap()
            .bytes()
        })
        .collect::<Vec<_>>();
    let pool = mem(history.len() * 132);
    pool.put(l, &history);
    let status = mem(history.len());
    status.put(l, &vec![0u32; history.len()]);
    let groups = mem(rows * 512);
    let counts = mem(rows);
    let group_ids = (0..rows)
        .flat_map(|r| {
            let stop = ((first + r + 1) / 4) as u32;
            stop - 512..stop
        })
        .collect::<Vec<_>>();
    groups.put(l, &group_ids);
    counts.put(l, &vec![512u32; rows]);
    let q = random(rows * 8192);
    input.put(l, &q);
    let hs = (0..rows)
        .map(|r| history[((first + r + 1) / 4 - 512) * 4..=first + r].to_vec())
        .collect::<Vec<_>>();
    let reference = reference(
        &q.chunks_exact(8192).map(|r| r.to_vec()).collect::<Vec<_>>(),
        &hs,
    )
    .unwrap()
    .concat();
    let launch = |xmx: &mut Xmx| {
        unsafe {
            xmx.attention(
                l,
                first as u32,
                rows as u32,
                input.p(),
                out.p(),
                Pool {
                    tokens: pool.p(),
                    status: status.p(),
                    groups: groups.p(),
                    counts: counts.p(),
                },
            )
            .unwrap();
        }
        l.sync().unwrap();
        out.get::<f32>(l, rows * 4096)
    };
    error("pool", &launch(xmx), &reference, 1e-5);
    let mut bad = vec![0u32; history.len()];
    bad[first + 4] = 1;
    status.put(l, &bad);
    let got = launch(xmx);
    assert!(
        got[..4 * 4096].iter().all(|x| x.is_finite()) && got[4 * 4096..].iter().all(|x| x.is_nan())
    );
    status.put(l, &vec![0u32; history.len()]);
    let mut invalid = group_ids;
    invalid[0] = u32::MAX;
    groups.put(l, &invalid);
    assert!(launch(xmx)[..4096].iter().all(|x| x.is_nan()));
    println!("pool status and group guards passed");
}

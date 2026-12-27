//! Einzelne GEMV-Kernel von Nano auf Zufallsgewichten: nano_gemv_bench MODUL FALL...
//! FALL: Art:Zeilen:N:K:Zeilen je Untergruppe:Vorbild:Kernel[,Kernel]. Art q8, hi (obere 4 Bit davon), b16 oder mxE (E bis 8 Experten, Zeilen = Verbraucher je Experte, N und K je Experte).
//! Zeigt Zeit, Lesebandbreite und die größte Abweichung vom Vorbild, bezogen auf dessen größten Wert.
use ikarus_engine::buf::Buf;
use std::ffi::c_void;
type R<T> = Result<T, Box<dyn std::error::Error>>;

fn main() -> R<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let d = ikarus_l0::Device::open(0xe223)?;
    let m = d.module_native(&std::fs::read(&a[0])?)?;
    let l = d.compute_list(true)?;
    let size = 1usize << 30;
    let (w, x, y, out) = (Buf::new(&d, size + (16 << 20)), Buf::new(&d, 4 << 20), Buf::new(&d, 8 << 20), d.alloc_host(8 << 20, 4096)?);
    // Bytes, die als int8, half und float brauchbare Werte beiderlei Vorzeichens geben.
    let mut h = d.alloc_host(16 << 20, 4096)?;
    let mut s = 1u64;
    for b in h.as_mut_slice() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; *b = 0x2c + (s >> 20) as u8 % 16 + ((s >> 40) as u8 & 0x80); }
    for at in (0..size + (16 << 20)).step_by(16 << 20) { unsafe { l.copy((w.ptr() as *mut c_void).wrapping_byte_add(at), h.ptr as _, 16 << 20, None)? }; }
    l.sync()?;
    for (i, b) in h.as_mut_slice()[..4 << 20].as_chunks_mut::<4>().0.iter_mut().enumerate() { *b = (((i as f32) * 12.9898).sin() * 1.7).to_le_bytes(); }
    unsafe { l.copy(x.ptr() as *mut c_void, h.ptr as _, 4 << 20, None)? };
    l.sync()?;
    // Verschränkte Fassung für die Kernel, deren Name mit s oder t beginnt.
    let turn = |n: usize| n / 64 * 64 + n % 4 * 16 + n % 64 / 4;
    let xt = Buf::new(&d, 4 << 20);
    let v: Vec<f32> = x.get(&l, 1 << 20);
    let mut t = v.clone();
    for (i, v) in v.iter().enumerate() { t[turn(i)] = *v; }
    xt.put(&l, &t);
    for case in &a[1..] {
        let f: Vec<&str> = case.split(':').collect();
        let (kind, rows, n, k) = (f[0], f[1].parse::<usize>()?, f[2].parse::<usize>()?, f[3].parse::<usize>()?);
        let (kind, experts) = match kind.strip_prefix("mx") { Some(e) => ("mx", e.parse::<usize>()?), None => (kind, 1) };
        let bytes = experts * match kind { "q8" => n * k + n * k / 16, "b16" => n * k * 2, "hi" => n * k / 2 + n * k / 16, _ => n * k / 2 + n * k / 32 };
        let mut base: Vec<f32> = Vec::new();
        for (j, name) in f[4..].iter().enumerate() {
            let (name, per) = name.split_once('=').ok_or("Kernel=Zeilen je Gruppe")?;
            let (kr, per) = (m.kernel(name)?, per.parse::<usize>()?);
            kr.group_size(64, 1, 1)?;
            let turned = kind == "mx" && name.starts_with(['s', 't']);
            let x = if turned { &xt } else { &x };
            let spots = (size / bytes.next_multiple_of(4096)).max(1);
            let run = |i: usize| -> R<()> {
                let at = i * 7 % spots * bytes.next_multiple_of(4096);
                if kind == "mx" {
                    // Höchstens acht Experten, jeder hat `rows` Verbraucher.
                    if experts > 8 { return Err("höchstens acht Experten je Aufruf".into()); }
                    let who = |half: usize| std::array::from_fn::<u32, 16, _>(|i| { let (e, r) = (half * 4 + i / 4, i % 4); if e < experts && r < rows { (r * experts + e) as u32 } else { !0 } });
                    kr.ptr(0, w.ptr())?;
                    kr.arg(1, std::array::from_fn::<u64, 8, _>(|e| (at + e * bytes / experts) as u64))?;
                    kr.arg(2, who(0))?;
                    kr.arg(3, who(1))?;
                    for (i, p) in [x.ptr(), y.ptr()].iter().enumerate() { kr.ptr(4 + i as u32, *p)?; }
                    for (i, v) in [n, k, experts, experts, (n < k) as usize].iter().enumerate() { kr.arg(6 + i as u32, *v as u32)?; }
                } else if kind == "hi" {
                    // Skalen liegen hinter dem Platz der ganzen Q8-Matrix.
                    for (i, p) in [w.ptr(), w.ptr().wrapping_byte_add(at % (256 << 20)), x.ptr(), y.ptr(), y.ptr()].iter().enumerate() { kr.ptr(i as u32, *p)?; }
                    for (i, v) in [n, k, n].iter().enumerate() { kr.arg(5 + i as u32, *v as u32)?; }
                } else {
                    for (i, p) in [w.ptr().wrapping_byte_add(at), x.ptr(), y.ptr()].iter().enumerate() { kr.ptr(i as u32, *p)?; }
                    let last: &[usize] = if kind == "q8" { &[n, k, 0, n] } else { &[n, k, n] };
                    for (i, v) in last.iter().enumerate() { kr.arg(3 + i as u32, *v as u32)?; }
                }
                l.launch(&kr, [(experts * n).div_ceil(per) as u32, 1, 1])?;
                Ok(())
            };
            run(0)?;
            let count = experts * rows * n;
            unsafe { l.copy(out.ptr as *mut c_void, y.ptr(), count * 4, None)? };
            l.sync()?;
            let mut v: Vec<f32> = out.as_slice()[..count * 4].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            if turned && n > k { v = (0..v.len()).map(|i| v[turn(i)]).collect(); }
            if j == 0 { base = v.clone(); }
            let (top, off) = base.iter().zip(&v).fold((0f32, 0f32), |(t, o), (a, b)| (t.max(a.abs()), o.max((a - b).abs())));
            let mut ns = Vec::new();
            ikarus_l0::trace::start(&d, 4096)?;
            for i in 1..60 { run(i)?; }
            l.sync()?;
            for s in ikarus_l0::trace::take(&d)? { if !s.name.starts_with("kopie") { ns.push(s.end - s.start); } }
            ns.sort_by(f64::total_cmp);
            let t = ns[ns.len() / 2];
            println!("{kind} {rows} Zeilen {n}x{k} {name:16} {:8.1} us {:5.0} GB/s  Abweichung {:.1e}", t / 1e3, bytes as f64 / t, off / top);
        }
    }
    Ok(())
}

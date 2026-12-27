//! Rechenkern: eine Zeile Gewichte in den Registern entpacken und gleich auf bis zu vier Token anwenden, die den Experten nehmen.
//!
//! Reihenfolge wie auf der Karte: 32 Spuren, je Gewicht `f·a` gerundet und dann `(f·a)·s + acc` in einem Schritt, am Ende
//! paarweise über Hälften summiert. `FUSED = false` rundet doppelt, wie die Nachbildung des Kartenkernels auf der CPU; nur
//! für die Prüfung in `examples/experts_check.rs`.
use std::arch::x86_64::*;

/// Eingänge und innere Breite der Experten von Flash Next.
pub const K: usize = 2560;
pub const N: usize = 640;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fmt { Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs, Iq3S, Q2, Iq4Nl }

impl Fmt {
    /// Bytes einer Zeile mit `n` Gewichten.
    pub const fn row(self, n: usize) -> usize {
        match self {
            Fmt::Iq2Xxs => n / 256 * 66, Fmt::Iq2Xs => n / 256 * 74, Fmt::Iq2S => n / 256 * 82,
            Fmt::Iq3Xxs => n / 256 * 98, Fmt::Iq3S => n / 256 * 110,
            Fmt::Q2 => n / 64 * 18, Fmt::Iq4Nl => n / 32 * 18,
        }
    }
    pub const fn is_down(self) -> bool { matches!(self, Fmt::Q2 | Fmt::Iq4Nl) }
}

pub fn supported() -> bool { is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("bmi2") }

/// Raster der IQ-Formate als FP32, aus `ikarus_decode::pack_iq_tables_le`. Fertige Beträge und Vorzeichenmasken sparen je acht Gewichte die
/// Umwandlung aus Ganzzahlen.
#[repr(C, align(64))]
pub struct Tables {
    xxs2: [[f32; 8]; 256], xs2: [[f32; 8]; 512], s2: [[f32; 8]; 1024], xxs3: [[f32; 4]; 256], s3: [[f32; 4]; 512],
    /// Bit i gesetzt: Vorzeichen von Wert i. `even` ergänzt sieben Bits um das achte, sodass ihre Zahl gerade ist.
    sign: [[u32; 8]; 256], even: [[u32; 8]; 128],
}

impl Tables {
    pub fn new(iq: &[u8]) -> Self {
        let f8 = |at: usize| std::array::from_fn(|j| iq[at + j] as f32);
        let f4 = |at: usize| std::array::from_fn(|j| iq[at + j] as f32);
        let mask = |s: usize| std::array::from_fn(|j| ((s >> j & 1) as u32) << 31);
        Tables {
            xxs2: std::array::from_fn(|i| f8(128 + i * 8)), xs2: std::array::from_fn(|i| f8(2176 + i * 8)), s2: std::array::from_fn(|i| f8(6272 + i * 8)),
            xxs3: std::array::from_fn(|i| f4(14464 + i * 4)), s3: std::array::from_fn(|i| f4(15488 + i * 4)),
            sign: std::array::from_fn(mask), even: std::array::from_fn(|i| mask(i | (i.count_ones() as usize & 1) << 7)),
        }
    }
}

const XXS2: u8 = 0; const XS2: u8 = 1; const S2: u8 = 2; const XXS3: u8 = 3; const S3: u8 = 4; const TWO: u8 = 5; const NL4: u8 = 6;
/// Bytes und Pakete zu 32 Gewichten eines Blocks. IQ4_NL rechnet zwei Blöcke auf einmal.
const fn block(f: u8) -> (usize, usize) { match f { XXS2 => (66, 8), XS2 => (74, 8), S2 => (82, 8), XXS3 => (98, 8), S3 => (110, 8), TWO => (18, 2), _ => (36, 2) } }

#[target_feature(enable = "avx2,fma,f16c,bmi2")]
#[inline]
unsafe fn half(b: *const u8) -> f32 { unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(b.cast::<u16>().read_unaligned() as i32))) } }

/// Paket `c` des Blocks `b`: 32 Gewichte und ihre Faktoren für die erste und zweite Hälfte. `d`: Blockfaktoren aus `heads`.
/// IQ4_NL kommt in der Folge des Kartenkernels: Aus je 64 Gewichten zweier Blöcke sind die mittleren beiden Sechzehner vertauscht
/// (`swap_nl` ordnet die Eingaben genauso).
///
/// # Safety
/// `b` zeigt auf einen ganzen Block und `c` liegt darin. Alle Tabellen haben für jeden möglichen Index einen Eintrag.
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
#[inline]
unsafe fn packet<const F: u8>(b: *const u8, c: usize, d: [f32; 2], t: &Tables) -> ([__m256; 4], [__m256; 2]) {
    unsafe {
        let u8_ = |i: usize| *b.add(i) as usize;
        let u32_ = |i: usize| b.add(i).cast::<u32>().read_unaligned() as usize;
        let f8 = |p: &[f32; 8], s: &[u32; 8]| _mm256_xor_ps(_mm256_load_ps(p.as_ptr()), _mm256_load_ps(s.as_ptr().cast()));
        let f4 = |lo: &[f32; 4], hi: &[f32; 4], s: &[u32; 8]| _mm256_xor_ps(_mm256_insertf128_ps::<1>(_mm256_castps128_ps256(_mm_load_ps(lo.as_ptr())), _mm_load_ps(hi.as_ptr())), _mm256_load_ps(s.as_ptr().cast()));
        let one = |s: f32| [_mm256_set1_ps(s); 2];
        match F {
            XXS2 => {
                let w = b.add(2 + 8 * c).cast::<u64>().read_unaligned() as usize;
                let g = |l: usize| f8(&t.xxs2[w >> (8 * l) & 255], &t.even[w >> (32 + 7 * l) & 127]);
                ([g(0), g(1), g(2), g(3)], one(((w >> 60) as i32 as f32 + 0.5) * d[0]))
            }
            XXS3 => {
                let (q, a) = (b.add(2 + 8 * c).cast::<u64>().read_unaligned() as usize, u32_(66 + 4 * c));
                let g = |l: usize| f4(&t.xxs3[q >> (16 * l) & 255], &t.xxs3[q >> (16 * l + 8) & 255], &t.even[a >> (7 * l) & 127]);
                ([g(0), g(1), g(2), g(3)], one(((a >> 28) as i32 as f32 + 0.5) * d[0]))
            }
            XS2 => {
                let q = b.add(2 + 8 * c).cast::<u64>().read_unaligned() as usize;
                let g = |l: usize| f8(&t.xs2[q >> (16 * l) & 511], &t.even[q >> (16 * l + 9) & 127]);
                let s = |n: usize| _mm256_set1_ps(((n & 15) as i32 as f32 + 0.5) * d[0]);
                ([g(0), g(1), g(2), g(3)], [s(u8_(66 + c)), s(u8_(66 + c) >> 4)])
            }
            S2 => {
                let (q, h, v) = (u32_(2 + 4 * c), u8_(66 + c), u32_(34 + 4 * c));
                // Vier Nummern zu 16 Bit: unten das Byte, darüber die beiden hohen Bits.
                let i = _pdep_u64(q as u64, 0x00FF_00FF_00FF_00FF) | _pdep_u64(h as u64, 0x0300_0300_0300_0300);
                let g = |l: usize| f8(&t.s2[(i >> (16 * l)) as u16 as usize & 1023], &t.sign[v >> (8 * l) & 255]);
                let s = |n: usize| _mm256_set1_ps(((n & 15) as i32 as f32 + 0.5) * d[0]);
                ([g(0), g(1), g(2), g(3)], [s(u8_(74 + c)), s(u8_(74 + c) >> 4)])
            }
            S3 => {
                let (q, h0, v) = (b.add(2 + 8 * c).cast::<u64>().read_unaligned() as usize, u8_(66 + c), u32_(74 + 4 * c));
                // Acht Nummern zu 16 Bit: unten das Byte, darüber das neunte Bit.
                let i = |h: usize| _pdep_u64((q >> (32 * h)) as u32 as u64, 0x00FF_00FF_00FF_00FF) | _pdep_u64((h0 >> (4 * h)) as u64, 0x0100_0100_0100_0100);
                let i = [i(0), i(1)];
                let n = |j: usize| (i[j / 4] >> (16 * (j % 4))) as u16 as usize & 511;
                let g = |l: usize| f4(&t.s3[n(2 * l)], &t.s3[n(2 * l + 1)], &t.sign[v >> (8 * l) & 255]);
                ([g(0), g(1), g(2), g(3)], one(((u8_(106 + c / 2) >> (4 * (c & 1)) & 15) as i32 as f32 * 2.0 + 1.0) * d[0]))
            }
            TWO => {
                // Die Auswahl nimmt drei Bits, das dritte gehört schon zum nächsten Wert: Die Tabelle steht deshalb doppelt.
                let lut = _mm256_setr_ps(-1.0, 0.0, 1.0, 2.0, -1.0, 0.0, 1.0, 2.0);
                let (lo, hi) = (_mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14), _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30));
                let g = |i: usize, by: __m256i| _mm256_permutevar8x32_ps(lut, _mm256_srlv_epi32(_mm256_set1_epi32(u32_(i) as i32), by));
                ([g(2 + 8 * c, lo), g(2 + 8 * c, hi), g(6 + 8 * c, lo), g(6 + 8 * c, hi)], one(d[0]))
            }
            _ => {
                let lut = _mm_setr_epi8(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);
                let n = |i: usize| {
                    let v = _mm_loadu_si128(b.add(i).cast());
                    let v = _mm_shuffle_epi8(lut, _mm_and_si128(if c == 0 { v } else { _mm_srli_epi16::<4>(v) }, _mm_set1_epi8(15)));
                    (_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v))))
                };
                let ((a, b), (c, e)) = (n(2), n(20));
                ([a, b, c, e], [_mm256_set1_ps(d[0]), _mm256_set1_ps(d[1])])
            }
        }
    }
}

/// Eingaben von `down` in der Folge, die `packet` für IQ4_NL liefert.
pub fn swap_nl(x: &mut [f32]) { for c in x.chunks_exact_mut(64) { let (a, b) = c.split_at_mut(32); a[16..].swap_with_slice(&mut b[..16]); } }

/// Wie `reduce` auf der Karte: Hälften addieren, 32 → 16 → 8 → 4 → 2 → 1.
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
fn reduce(a: [__m256; 4]) -> f32 {
    let v = _mm256_add_ps(_mm256_add_ps(a[0], a[2]), _mm256_add_ps(a[1], a[3]));
    let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
    _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps::<1>(v, v)))
}

/// Eine Zeile Gewichte mal `G` Eingaben, entpackt in den Registern.
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
fn dot<const F: u8, const G: usize, const FUSED: bool>(w: &[u8], t: &Tables, x: &[&[f32]; G]) -> [f32; G] {
    let ((size, packets), k) = (block(F), x[0].len());
    assert!(k % (32 * packets) == 0 && w.len() == k / (32 * packets) * size && x.iter().all(|x| x.len() == k));
    let mut acc = [[_mm256_setzero_ps(); 4]; G];
    for i in 0..k / (32 * packets) {
        // Grenzen: siehe assert.
        unsafe {
            let b = w.as_ptr().add(i * size);
            let scale = match F { XXS2 | XS2 | S2 => 0.25, XXS3 => 0.5, _ => 1.0 };
            let d = [half(b) * scale, if F == NL4 { half(b.add(18)) } else { 0.0 }];
            for c in 0..packets {
                let (f, s) = packet::<F>(b, c, d, t);
                for (x, acc) in x.iter().zip(&mut acc) {
                    let v = |q: usize| _mm256_loadu_ps(x.as_ptr().add((i * packets + c) * 32 + q * 8));
                    if FUSED {
                        // Erst die Gewichte mit gleichem Faktor, dann einmal der Faktor: fünf oder sechs Schritte statt acht.
                        if matches!(F, XS2 | S2 | NL4) {
                            for h in 0..2 { acc[c % 2 * 2 + h] = _mm256_fmadd_ps(_mm256_fmadd_ps(f[2 * h + 1], v(2 * h + 1), _mm256_mul_ps(f[2 * h], v(2 * h))), s[h], acc[c % 2 * 2 + h]); }
                        } else {
                            let mut y = _mm256_mul_ps(f[0], v(0));
                            for q in 1..4 { y = _mm256_fmadd_ps(f[q], v(q), y); }
                            acc[c % 4] = _mm256_fmadd_ps(y, s[0], acc[c % 4]);
                        }
                    } else {
                        for q in 0..4 { acc[q] = _mm256_add_ps(acc[q], _mm256_mul_ps(_mm256_mul_ps(f[q], v(q)), s[q / 2])); }
                    }
                }
            }
        }
    }
    acc.map(|a| reduce(a))
}

/// Eine Zeile mal alle Eingaben, je vier teilen sich das Entpacken.
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
fn row<const F: u8, const FUSED: bool>(w: &[u8], t: &Tables, x: &[&[f32]], out: &mut [f32]) {
    for (x, o) in x.chunks(4).zip(out.chunks_mut(4)) {
        macro_rules! go { ($($g:literal)*) => { match x.len() { $($g => o.copy_from_slice(&dot::<F, $g, FUSED>(w, t, x.try_into().unwrap())),)* _ => unreachable!() } } }
        go!(1 2 3 4)
    }
}

/// e^x, Fehler unter 1e-7 relativ (Test unten). Der eingebaute Befehl der Karte rundet anders.
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
fn exp8(x: __m256) -> __m256 {
    let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0)), _mm256_set1_ps(88.0));
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)));
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
    let mut p = _mm256_set1_ps(1.0 / 5040.0);
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] { p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c)); }
    let e = _mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)));
    _mm256_mul_ps(p, _mm256_castsi256_ps(e))
}

/// Ein Wert von `exp8`, für die Prüfung.
pub fn exp(x: f32) -> f32 {
    assert!(supported());
    unsafe { _mm256_cvtss_f32(exp8(_mm256_set1_ps(x))) }
}

/// silu(g)·u, Reihenfolge wie auf der Karte.
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
fn swiglu(g: &[f32; 8], u: &[f32; 8], out: &mut [f32; 8]) {
    unsafe {
        let v = _mm256_loadu_ps(g.as_ptr());
        let e = _mm256_add_ps(_mm256_set1_ps(1.0), exp8(_mm256_xor_ps(v, _mm256_set1_ps(-0.0))));
        _mm256_storeu_ps(out.as_mut_ptr(), _mm256_mul_ps(_mm256_div_ps(v, e), _mm256_loadu_ps(u.as_ptr())));
    }
}

/// Zeilen `n0..n0 + 8·m` von silu(gate)·up für alle Eingaben `x`. `mid[t]` erhält nur diese Zeilen.
///
/// # Safety
/// AVX2, FMA und F16C müssen da sein (`supported`).
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
pub unsafe fn gate_up<const FUSED: bool>(fmt: Fmt, gate: &[u8], up: &[u8], t: &Tables, x: &[&[f32]], n0: usize, mid: &mut [&mut [f32]]) {
    match fmt {
        Fmt::Iq2Xxs => pairs::<XXS2, FUSED>(fmt, gate, up, t, x, n0, mid), Fmt::Iq2Xs => pairs::<XS2, FUSED>(fmt, gate, up, t, x, n0, mid),
        Fmt::Iq2S => pairs::<S2, FUSED>(fmt, gate, up, t, x, n0, mid), Fmt::Iq3Xxs => pairs::<XXS3, FUSED>(fmt, gate, up, t, x, n0, mid),
        Fmt::Iq3S => pairs::<S3, FUSED>(fmt, gate, up, t, x, n0, mid), Fmt::Q2 | Fmt::Iq4Nl => panic!("{fmt:?} gehört zu down"),
    }
}
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
fn pairs<const F: u8, const FUSED: bool>(fmt: Fmt, gate: &[u8], up: &[u8], t: &Tables, x: &[&[f32]], n0: usize, mid: &mut [&mut [f32]]) {
    let (size, len, n) = (fmt.row(K), mid[0].len(), x.len());
    assert!(len % 8 == 0 && n == mid.len() && x.iter().all(|x| x.len() == K));
    let (mut buf, mut one) = (vec![[[0f32; 8]; 2]; n], vec![0f32; n]);
    for i in 0..len {
        let at = (n0 + i) * size;
        for (h, w) in [gate, up].into_iter().enumerate() {
            row::<F, FUSED>(&w[at..at + size], t, x, &mut one);
            for (b, v) in buf.iter_mut().zip(&one) { b[h][i % 8] = *v; }
        }
        if i % 8 == 7 { for (m, b) in mid.iter_mut().zip(&buf) { swiglu(&b[0], &b[1], (&mut m[i - 7..=i]).try_into().unwrap()); } }
    }
}

/// Zeilen ab `n0` von `down`, je Eingabe `out[t].len()`. `mid[t]`: 640 Werte, bei IQ4_NL nach `swap_nl`.
///
/// # Safety
/// Wie `gate_up`.
#[target_feature(enable = "avx2,fma,f16c,bmi2")]
pub unsafe fn down<const FUSED: bool>(fmt: Fmt, w: &[u8], t: &Tables, mid: &[&[f32]], n0: usize, out: &mut [&mut [f32]]) {
    assert!(fmt.is_down() && mid.len() == out.len() && mid.iter().all(|m| m.len() == N));
    let size = fmt.row(N);
    let mut one = vec![0f32; mid.len()];
    for i in 0..out[0].len() {
        let w = &w[(n0 + i) * size..][..size];
        if fmt == Fmt::Q2 { row::<TWO, FUSED>(w, t, mid, &mut one) } else { row::<NL4, FUSED>(w, t, mid, &mut one) }
        for (o, v) in out.iter_mut().zip(&one) { o[i] = *v; }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn exp_is_accurate() {
        let worst = (-8600..8790).map(|i| { let x = i as f32 * 0.01; ((super::exp(x) as f64 - (x as f64).exp()) / (x as f64).exp()).abs() }).fold(0.0, f64::max);
        assert!(worst < 2e-7, "{worst:e}");
        assert_eq!(super::exp(0.0), 1.0);
        assert!(super::exp(500.0).is_finite());
    }
}

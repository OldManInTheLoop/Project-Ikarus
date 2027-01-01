//! Rechenkern für die Experten von Mistral 5 Nano (MXFP4): up 768 → 4096, gekappte ReLU², down 4096 → 768.
//!
//! Folge wie `nano_gemv_mx` (`ikarus-decode/kernels/nano.cl`): 16 Spuren zu je vier Gewichten. Eingaben und Zwischenwerte liegen
//! deshalb verschränkt (`turn`), genau wie im Decode auf der Karte. Entpackt wird in den Registern: Drei Bits eines Halbbytes
//! wählen den Betrag, das vierte ist das Vorzeichen.
use std::arch::x86_64::*;

/// Ein- und Ausgänge, innere Breite, Bytes der beiden Matrizen (Halbbytes, dahinter die Exponenten).
pub const K: usize = 768;
pub const N: usize = 4096;
pub const BYTES: usize = N * (K / 2 + K / 32);

/// Platz des Wertes `n` im verschränkten Feld.
pub const fn turn(n: usize) -> usize { n / 64 * 64 + n % 4 * 16 + n % 64 / 4 }

/// 2^(e - 128) je Exponent: Die Beträge stehen doppelt so groß in `rows`.
pub fn scales() -> [f32; 256] { std::array::from_fn(|e| 2f64.powi(e as i32 - 128) as f32) }

/// Eine Zeile W (`w` Halbbytes, `ex` Exponenten) mal `G` Eingaben.
#[target_feature(enable = "avx2,fma,f16c")]
fn row<const G: usize>(w: &[u8], ex: &[u8], sc: &[f32; 256], x: &[&[f32]; G]) -> [f32; G] {
    let k = w.len() * 2;
    assert!(k % 64 == 0 && ex.len() == k / 32 && x.iter().all(|x| x.len() == k));
    let lut = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0);
    let sign = _mm256_set1_epi32(i32::MIN);
    let mut acc = [[_mm256_setzero_ps(); 2]; G];
    for b in 0..k / 64 {
        for h in 0..2 {
            // Je 32 Bit vier Halbbytes, das unterste zuerst. Grenzen: b < k / 64, siehe assert.
            unsafe {
                let q = _mm256_cvtepu16_epi32(_mm_loadu_si128(w.as_ptr().add(b * 32 + h * 16).cast()));
                let s = _mm256_broadcast_ss(&sc[*ex.get_unchecked(b * 2 + h) as usize]);
                let f = |i: __m256i, s: __m256i| _mm256_xor_ps(_mm256_permutevar8x32_ps(lut, i), _mm256_castsi256_ps(_mm256_and_si256(s, sign)));
                let f = [
                    f(q, _mm256_slli_epi32::<28>(q)),
                    f(_mm256_srli_epi32::<4>(q), _mm256_slli_epi32::<24>(q)),
                    f(_mm256_srli_epi32::<8>(q), _mm256_slli_epi32::<20>(q)),
                    f(_mm256_srli_epi32::<12>(q), _mm256_slli_epi32::<16>(q)),
                ];
                for t in 0..G {
                    let v = |j: usize| _mm256_loadu_ps(x[t].as_ptr().add(b * 64 + j * 16 + h * 8));
                    let mut p = _mm256_mul_ps(f[0], v(0));
                    for j in 1..4 { p = _mm256_fmadd_ps(f[j], v(j), p); }
                    acc[t][h] = _mm256_fmadd_ps(p, s, acc[t][h]);
                }
            }
        }
    }
    std::array::from_fn(|t| {
        let v = _mm256_add_ps(acc[t][0], acc[t][1]);
        let v = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps::<1>(v, v)))
    })
}

/// (16 tanh(max(y, 0) / 16))². tanh z = t / (t + 2) mit t = e^2z - 1, ohne Auslöschung bei kleinen Werten. Schritt für Schritt wie `relu2` in
/// `nano.cl`: Karte und CPU liefern dieselben Bits. Beide Fassungen gemeinsam ändern.
#[target_feature(enable = "avx2,fma,f16c")]
fn relu2(y: &mut [f32; 8]) {
    unsafe {
        let x = _mm256_min_ps(_mm256_mul_ps(_mm256_max_ps(_mm256_loadu_ps(y.as_ptr()), _mm256_setzero_ps()), _mm256_set1_ps(0.125)), _mm256_set1_ps(40.0));
        let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)));
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_4), x);
        let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
        let mut p = _mm256_set1_ps(1.0 / 5040.0);
        for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0] { p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c)); }
        let two = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127))));
        let t = _mm256_fmadd_ps(_mm256_mul_ps(p, r), two, _mm256_sub_ps(two, _mm256_set1_ps(1.0)));
        // Division aus genau gerundeten Schritten wie auf der Karte, deren eigene Division rundet anders.
        let d = _mm256_add_ps(t, _mm256_set1_ps(2.0));
        let mut i = _mm256_castsi256_ps(_mm256_sub_epi32(_mm256_set1_epi32(0x7EF3_11C7), _mm256_castps_si256(d)));
        for _ in 0..3 { i = _mm256_fmadd_ps(i, _mm256_fnmadd_ps(d, i, _mm256_set1_ps(1.0)), i); }
        let q = _mm256_mul_ps(t, i);
        let v = _mm256_mul_ps(_mm256_set1_ps(16.0), _mm256_fmadd_ps(_mm256_fnmadd_ps(d, q, t), i, q));
        _mm256_storeu_ps(y.as_mut_ptr(), _mm256_mul_ps(v, v));
    }
}

/// Zeilen ab `n0` einer Matrix [n][k] auf alle Eingaben, je Eingabe `out[t].len()` Zeilen. Vier Eingaben teilen sich das Entpacken.
#[target_feature(enable = "avx2,fma,f16c")]
fn mat(w: &[u8], n: usize, k: usize, sc: &[f32; 256], x: &[&[f32]], n0: usize, out: &mut [&mut [f32]]) {
    let (w, ex) = w.split_at(n * k / 2);
    assert!(x.len() == out.len());
    for i in 0..out[0].len() {
        let r = n0 + i;
        let (w, ex) = (&w[r * k / 2..][..k / 2], &ex[r * k / 32..][..k / 32]);
        for (x, o) in x.chunks(4).zip(out.chunks_mut(4)) {
            macro_rules! go { ($($g:literal)*) => { match x.len() { $($g => for (o, v) in o.iter_mut().zip(row::<$g>(w, ex, sc, x.try_into().unwrap())) { o[i] = v },)* _ => unreachable!() } } }
            go!(1 2 3 4)
        }
    }
}

/// Zeilen `n0..` von up samt Aktivierung. `x` verschränkt, `mid[t]` erhält diese Zeilen verschränkt, Länge durch 64 teilbar.
///
/// # Safety
/// AVX2, FMA und F16C müssen da sein (`kernel::supported`).
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn up(w: &[u8], sc: &[f32; 256], x: &[&[f32]], n0: usize, mid: &mut [&mut [f32]]) {
    let len = mid[0].len();
    assert!(len % 64 == 0 && n0 % 64 == 0);
    let mut plain = vec![0f32; len * x.len()];
    mat(w, N, K, sc, x, n0, &mut plain.chunks_exact_mut(len).collect::<Vec<_>>());
    for (p, m) in plain.chunks_exact_mut(len).zip(mid) {
        for v in p.as_chunks_mut::<8>().0 { relu2(v); }
        for (i, v) in p.iter().enumerate() { m[turn(i)] = *v; }
    }
}

/// Zeilen ab `n0` von down. `mid` verschränkt, `out` in normaler Folge.
///
/// # Safety
/// Wie `up`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn down(w: &[u8], sc: &[f32; 256], mid: &[&[f32]], n0: usize, out: &mut [&mut [f32]]) { mat(w, K, N, sc, mid, n0, out) }

/// down spaltenweise umsortiert, gleich viele Bytes. Je Block aus 32 Spalten erst die Exponenten der `K` Zeilen, dann die Spalten zu
/// `K / 2` Bytes: Byte `c * 32 + i` trägt Zeile `c * 64 + i` unten und `c * 64 + 32 + i` oben. Nach der gekappten ReLU² sind rund 88 % der
/// Zwischenwerte null (gemessen 31.12.2026), ihre Spalten liest `down_columns` nicht. Vorbild: Basalt, `mxfp4_down_sparse.cuh`.
pub fn by_columns(w: &[u8], out: &mut [u8]) {
    assert!(w.len() == BYTES && out.len() == BYTES);
    let (q, ex) = w.split_at(N * K / 2);
    for (g, o) in out.chunks_exact_mut(BLOCK).enumerate() {
        let (e, o) = o.split_at_mut(K);
        for (r, e) in e.iter_mut().enumerate() { *e = ex[r * (N / 32) + g]; }
        // Zwei Spalten n und n + 1 teilen sich in jeder Zeile ein Byte.
        for c in 0..K / 2 {
            let row = |r: usize| -> &[u8; 16] { q[r * (N / 2) + g * 16..].first_chunk().unwrap() };
            let (a, b) = (row(c / 32 * 64 + c % 32), row(c / 32 * 64 + 32 + c % 32));
            for p in 0..16 {
                o[2 * p * (K / 2) + c] = a[p] & 15 | b[p] << 4;
                o[(2 * p + 1) * (K / 2) + c] = a[p] >> 4 | b[p] & 0xf0;
            }
        }
    }
}
const BLOCK: usize = K * 17;

/// Wie `down`, `w` aus `by_columns`. `n0` und die Länge von `out[t]` durch 64 teilbar. Jeder Token rechnet allein, das Ergebnis hängt also
/// nicht von den Nachbarn ab. Die Summe läuft anders als in `down` und weicht in den letzten Bits ab.
/// Gleiche Folge wie `nano_down_columns` in `nano.cl`, also dieselben Bits wie die Karte.
///
/// # Safety
/// Wie `up`.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn down_columns(w: &[u8], sc: &[f32; 256], mid: &[&[f32]], n0: usize, out: &mut [&mut [f32]]) {
    assert!(w.len() == BYTES && mid.len() == out.len() && n0 % 64 == 0);
    let lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12));
    let low = _mm256_set1_epi8(15);
    for (mid, out) in mid.iter().zip(out) {
        assert!(mid.len() == N && out.len() % 64 == 0 && n0 + out.len() <= K);
        out.fill(0.0);
        let mut part = [0f32; K];
        for (g, block) in w.chunks_exact(BLOCK).enumerate() {
            let (mut col, mut val, mut n) = ([0usize; 32], [0f32; 32], 0);
            // Folge der Karte: Eine Spur hält vier Spalten, erst kommt die erste Spalte aller acht Spuren.
            for c in (0..32).map(|i| i % 8 * 4 + i / 8) {
                let v = mid[turn(g * 32 + c)];
                (col[n], val[n]) = (c, v);
                n += (v != 0.0) as usize;
            }
            if n > 0 { for i in 0..out.len() / 64 {
                let r = n0 + i * 64;
                // Grenzen: r + 64 <= K und col < 32, ein Block hat K + 32 * K / 2 Bytes, part K Werte.
                unsafe {
                    let mut acc = [_mm256_setzero_ps(); 8];
                    for (c, v) in col[..n].iter().zip(&val[..n]) {
                        let q = _mm256_loadu_si256(block.as_ptr().add(K + c * (K / 2) + r / 2).cast());
                        let v = _mm256_set1_ps(*v);
                        let q = [_mm256_shuffle_epi8(lut, _mm256_and_si256(q, low)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16::<4>(q), low))];
                        for (h, q) in q.into_iter().enumerate() {
                            let (a, b) = (_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
                            for (j, q) in [a, _mm_srli_si128::<8>(a), b, _mm_srli_si128::<8>(b)].into_iter().enumerate() {
                                acc[h * 4 + j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), v, acc[h * 4 + j]);
                            }
                        }
                    }
                    for (j, a) in acc.into_iter().enumerate() {
                        let s: [f32; 8] = std::array::from_fn(|k| sc[block[r + j * 8 + k] as usize]);
                        let o = part.as_mut_ptr().add(i * 64 + j * 8);
                        _mm256_storeu_ps(o, _mm256_fmadd_ps(a, _mm256_loadu_ps(s.as_ptr()), _mm256_loadu_ps(o)));
                    }
                }
            } }
            // Je vier Blöcke rechnet eine Untergruppe der Karte, deren Summen kommen nacheinander dazu.
            if g % 4 == 3 { for (o, p) in out.iter_mut().zip(&mut part) { *o += std::mem::take(p); } }
        }
    }
}

/// Eine ganze Matrix ohne Aktivierung, für die Prüfung.
pub fn product(w: &[u8], n: usize, k: usize, x: &[&[f32]], out: &mut [&mut [f32]]) {
    assert!(crate::kernel::supported());
    unsafe { mat(w, n, k, &scales(), x, 0, out) }
}

#[cfg(test)]
mod tests {
    #[test]
    fn activation_is_accurate() {
        assert!(crate::kernel::supported());
        let mut worst = 0f64;
        for i in 0..40000 {
            let x = 1.0005f64.powi(i - 30000) as f32;           // 3e-7 bis 148
            let mut v = [x; 8];
            unsafe { super::relu2(&mut v) };
            let want = (16.0 * (x as f64 / 16.0).tanh()).powi(2);
            worst = worst.max((v[0] as f64 / want - 1.0).abs());
        }
        assert!(worst < 6e-7, "{worst:e}");
        let mut v = [-3.0, 0.0, -0.0, 1e30, 500.0, -1e30, 1e-30, -1e-30];
        unsafe { super::relu2(&mut v) };
        assert_eq!(v[..6], [0.0, 0.0, 0.0, 256.0, 256.0, 0.0]);
    }
    /// Spaltenweise gegen zeilenweise und gegen eine einfache Rechnung in f64: dichte, dünne und leere Eingaben, in Teilen und am Stück.
    #[test]
    fn down_by_columns_matches_rows() {
        use super::*;
        assert!(crate::kernel::supported());
        let mut s = 7u32;
        let mut next = || { s = s.wrapping_mul(1664525).wrapping_add(1013904223); s >> 8 };
        let mut w: Vec<u8> = (0..BYTES).map(|_| next() as u8).collect();
        w[N * K / 2..].iter_mut().for_each(|e| *e = 110 + *e % 16);
        let mid: Vec<Vec<f32>> = [100, 12, 1, 0].iter().map(|p| (0..N).map(|_| if next() % 100 < *p { next() as f32 / 65536.0 } else { 0.0 }).collect()).collect();
        let mid: Vec<&[f32]> = mid.iter().map(|m| &m[..]).collect();
        let (mut c, sc) = (vec![0u8; BYTES], scales());
        by_columns(&w, &mut c);
        for (r, n) in [(0, 0), (31, 1), (32, 2), (63, 31), (64, 32), (767, 4095), (400, 77)] {
            let byte = c[n / 32 * BLOCK + K + n % 32 * (K / 2) + r / 64 * 32 + r % 32];
            assert_eq!(byte >> (r / 32 % 2 * 4) & 15, w[r * (N / 2) + n / 2] >> (n % 2 * 4) & 15, "Zeile {r}, Spalte {n}");
            assert_eq!(c[n / 32 * BLOCK + r], w[N * K / 2 + r * (N / 32) + n / 32]);
        }
        let run = |columns: bool, part: usize, mid: &[&[f32]]| {
            let mut out = vec![vec![9f32; K]; mid.len()];
            for n0 in (0..K).step_by(part) {
                let mut o: Vec<&mut [f32]> = out.iter_mut().map(|o| &mut o[n0..n0 + part]).collect();
                unsafe { if columns { down_columns(&c, &sc, mid, n0, &mut o) } else { down(&w, &sc, mid, n0, &mut o) } }
            }
            out
        };
        let (a, b) = (run(false, K, &mid), run(true, K, &mid));
        assert!(b == run(true, 64, &mid) && (0..4).all(|t| run(true, K, &mid[t..=t])[0] == b[t]));
        for t in 0..4 {
            for r in 0..K {
                let (mut want, mut size) = (0f64, 0f64);
                for n in 0..N {
                    let q = w[r * (N / 2) + n / 2] >> (n % 2 * 4) & 15;
                    let m = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][q as usize & 7] * 2f64.powi(w[N * K / 2 + r * (N / 32) + n / 32] as i32 - 127);
                    let p = if q > 7 { -m } else { m } * mid[t][turn(n)] as f64;
                    want += p;
                    size += p.abs();
                }
                for v in [a[t][r], b[t][r]] { assert!((v as f64 - want).abs() <= size * 1e-6, "Token {t}, Zeile {r}: {v} statt {want}"); }
            }
        }
        assert!(b[3].iter().all(|v| *v == 0.0));
    }
    #[test]
    fn turn_is_a_permutation() { let mut v: Vec<usize> = (0..256).map(super::turn).collect(); v.sort(); assert!(v.into_iter().eq(0..256)); }
}

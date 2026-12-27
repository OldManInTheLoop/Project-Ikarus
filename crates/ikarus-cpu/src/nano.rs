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

/// (16 tanh(max(y, 0) / 16))². tanh z = t / (t + 2) mit t = e^2z - 1, ohne Auslöschung bei kleinen Werten.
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
        let v = _mm256_mul_ps(_mm256_set1_ps(16.0), _mm256_div_ps(t, _mm256_add_ps(t, _mm256_set1_ps(2.0))));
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
    #[test]
    fn turn_is_a_permutation() { let mut v: Vec<usize> = (0..256).map(super::turn).collect(); v.sort(); assert!(v.into_iter().eq(0..256)); }
}

//! Entpacken der Gewichte Schritt für Schritt über Ganzzahlen und Zwischenspeicher: Maßstab für das schnelle Entpacken in `src/kernel.rs`.
use ikarus_cpu::kernel::{Fmt, K};
use std::arch::x86_64::*;

/// Raster der IQ-Formate, aus `ikarus_decode::pack_iq_tables_le`.
pub struct Tables { xxs2: [u64; 256], xs2: [u64; 512], s2: [u64; 1024], xxs3: [u32; 256], s3: [u32; 512], parity: [u8; 128] }

impl Tables {
    pub fn new(iq: &[u8]) -> Self {
        let q = |at: usize, i: usize| u64::from_le_bytes(iq[at + i * 8..][..8].try_into().unwrap());
        let d = |at: usize, i: usize| u32::from_le_bytes(iq[at + i * 4..][..4].try_into().unwrap());
        Tables {
            xxs2: std::array::from_fn(|i| q(128, i)), xs2: std::array::from_fn(|i| q(2176, i)), s2: std::array::from_fn(|i| q(6272, i)),
            xxs3: std::array::from_fn(|i| d(14464, i)), s3: std::array::from_fn(|i| d(15488, i)),
            parity: std::array::from_fn(|i| i as u8 | ((i.count_ones() as u8 & 1) << 7)),
        }
    }
}

/// Eine entpackte Zeile: Gewichte und je 16 Gewichte ein Faktor.
#[repr(C, align(64))]
pub struct Row { pub f: [f32; K], pub s: [f32; K / 16] }
impl Row { pub const fn zero() -> Self { Row { f: [0.0; K], s: [0.0; K / 16] } } }

#[target_feature(enable = "avx2,fma,f16c")]
fn half(b: &[u8]) -> f32 { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(u16::from_le_bytes([b[0], b[1]]) as i32))) }

/// Acht Beträge mit Vorzeichen als FP32.
#[target_feature(enable = "avx2,fma,f16c")]
fn put8(out: &mut [f32], mag: u64, sign: u8) {
    let out: &mut [f32; 8] = (&mut out[..8]).try_into().unwrap();
    let v = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_cvtsi64_si128(mag as i64)));
    let bits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    let neg = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(sign as i32), bits), bits);
    let v = _mm256_xor_ps(v, _mm256_and_ps(_mm256_castsi256_ps(neg), _mm256_set1_ps(-0.0)));
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), v) }
}

/// `raw` entpacken. IQ4_NL liegt danach in der Folge des Kartenkernels: Aus je 64 Gewichten zweier Blöcke sind die mittleren
/// beiden Sechzehner vertauscht (`swap_nl` ordnet die Eingaben genauso).
#[target_feature(enable = "avx2,fma,f16c")]
pub fn decode(fmt: Fmt, raw: &[u8], t: &Tables, r: &mut Row) {
    let pair = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
    match fmt {
        Fmt::Iq2Xxs | Fmt::Iq3Xxs => {
            let three = fmt == Fmt::Iq3Xxs;
            for (b, raw) in raw.chunks_exact(if three { 98 } else { 66 }).enumerate() {
                let d = half(raw) * if three { 0.5 } else { 0.25 };
                for c in 0..8 {
                    let at = if three { 66 + 4 * c } else { 6 + 8 * c };
                    let aux = u32::from_le_bytes(raw[at..at + 4].try_into().unwrap());
                    let s = ((aux >> 28) as f32 + 0.5) * d;
                    let o = b * 256 + c * 32;
                    r.s[o / 16] = s;
                    r.s[o / 16 + 1] = s;
                    for l in 0..4 {
                        let mag = if three { let g = &raw[2 + 8 * c + 2 * l..]; pair(t.xxs3[g[0] as usize], t.xxs3[g[1] as usize]) }
                            else { t.xxs2[raw[2 + 8 * c + l] as usize] };
                        put8(&mut r.f[o + 8 * l..], mag, t.parity[(aux >> (7 * l) & 127) as usize]);
                    }
                }
            }
        }
        Fmt::Iq2Xs | Fmt::Iq2S => {
            let small = fmt == Fmt::Iq2S;
            let (size, sc) = if small { (82, 74) } else { (74, 66) };
            for (b, raw) in raw.chunks_exact(size).enumerate() {
                let d = half(raw) * 0.25;
                for i in 0..16 { r.s[b * 16 + i] = ((raw[sc + i / 2] >> (4 * (i & 1)) & 15) as f32 + 0.5) * d; }
                for i in 0..32 {
                    let (mag, sign) = if small {
                        (t.s2[raw[2 + i] as usize | ((raw[66 + i / 4] >> (2 * (i & 3)) & 3) as usize) << 8], raw[34 + i])
                    } else {
                        let q = u16::from_le_bytes([raw[2 + 2 * i], raw[3 + 2 * i]]);
                        (t.xs2[(q & 511) as usize], t.parity[(q >> 9) as usize])
                    };
                    put8(&mut r.f[b * 256 + 8 * i..], mag, sign);
                }
            }
        }
        Fmt::Iq3S => for (b, raw) in raw.chunks_exact(110).enumerate() {
            let d = half(raw);
            for c in 0..8 {
                let s = ((raw[106 + c / 2] >> (4 * (c & 1)) & 15) as f32 * 2.0 + 1.0) * d;
                r.s[b * 16 + 2 * c] = s;
                r.s[b * 16 + 2 * c + 1] = s;
            }
            for i in 0..32 {
                let g = |j: usize| t.s3[raw[2 + j] as usize | ((raw[66 + j / 8] >> (j & 7) & 1) as usize) << 8];
                put8(&mut r.f[b * 256 + 8 * i..], pair(g(2 * i), g(2 * i + 1)), raw[74 + i]);
            }
        },
        Fmt::Q2 => for (b, raw) in raw.chunks_exact(18).enumerate() {
            let d = half(raw);
            r.s[b * 4..b * 4 + 4].fill(d);
            for i in 0..8 {
                let c = _mm256_set1_epi32(u16::from_le_bytes([raw[2 + 2 * i], raw[3 + 2 * i]]) as i32);
                let v = _mm256_and_si256(_mm256_srlv_epi32(c, _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)), _mm256_set1_epi32(3));
                let v = _mm256_cvtepi32_ps(_mm256_sub_epi32(v, _mm256_set1_epi32(1)));
                let out: &mut [f32; 8] = (&mut r.f[b * 64 + 8 * i..][..8]).try_into().unwrap();
                unsafe { _mm256_storeu_ps(out.as_mut_ptr(), v) }
            }
        },
        Fmt::Iq4Nl => for (b, raw) in raw.chunks_exact(18).enumerate() {
            const VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
            let d = half(raw);
            let codes: &[u8; 16] = raw[2..18].try_into().unwrap();
            let (c, lut) = unsafe { (_mm_loadu_si128(codes.as_ptr().cast()), _mm_loadu_si128(VALUES.as_ptr().cast())) };
            let m = _mm_set1_epi8(15);
            for h in 0..2 {
                let n = if h == 0 { _mm_and_si128(c, m) } else { _mm_and_si128(_mm_srli_epi16::<4>(c), m) };
                let v = _mm_shuffle_epi8(lut, n);
                let at = b / 2 * 4 + (b & 1) + 2 * h;           // Sechzehner: A niedrig, B niedrig, A hoch, B hoch
                r.s[at] = d;
                let out: &mut [f32; 16] = (&mut r.f[at * 16..][..16]).try_into().unwrap();
                unsafe {
                    _mm256_storeu_ps(out.as_mut_ptr(), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)));
                    _mm256_storeu_ps(out.as_mut_ptr().add(8), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(v))));
                }
            }
        },
    }
}


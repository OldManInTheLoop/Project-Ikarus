//! K4/V4 transport layout (IKV4VH02): K plain INT4, V Hadamard-H256 + INT4, FP16 scales.
//! 520 bytes per token (512 B nibbles + 8 B four trailing LE f16 scales).
use crate::Error;

pub const DIM: usize = 256;
pub const HEADS: usize = 2;
pub const TOKEN_BYTES: usize = 520;
pub const GROUP_BYTES: usize = 4 * TOKEN_BYTES;
pub const FORMAT: [u8; 8] = *b"IKV4VH02";
pub type Heads = [[f32; DIM]; HEADS];

/// Orthonormal Walsh-Hadamard transform H256 (self-inverse).
pub fn fwht256_in_place(a: &mut [f32; DIM]) {
    let mut half = 1usize;
    while half < DIM {
        for pair in a.chunks_exact_mut(half * 2) {
            for j in 0..half {
                let x = pair[j];
                let y = pair[j + half];
                pair[j] = x + y;
                pair[j + half] = x - y;
            }
        }
        half <<= 1;
    }
    for v in a.iter_mut() {
        *v *= 0.0625;
    }
}

/// IEEE-754 f32 -> f16 (round to nearest even).
pub fn f32_to_f16_bits(f: f32) -> u16 {
    let u = f.to_bits();
    let sign = ((u >> 16) & 0x8000) as u16;
    let exp = ((u >> 23) & 0xff) as i32;
    let frac = u & 0x7fffff;
    if exp == 255 {
        if frac != 0 {
            return sign | 0x7e00 | ((frac >> 13) as u16);
        }
        return sign | 0x7c00;
    }
    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7c00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let m = frac | 0x800000;
        let shift = (14 - unbiased) as u32;
        let half_bit = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut q = m >> shift;
        if rem > half_bit || (rem == half_bit && (q & 1) != 0) {
            q += 1;
        }
        return sign | (q as u16);
    }
    let mut q = frac >> 13;
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
        q += 1;
        if q == 0x400 {
            let e = (unbiased + 1) as u16;
            if e >= 31 {
                return sign | 0x7c00;
            }
            return sign | (e << 10);
        }
    }
    sign | ((unbiased as u16) << 10) | (q as u16)
}

/// IEEE-754 f16 -> f32.
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x3ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let v = (frac as f32) * (2.0f32).powi(-24);
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f800000 | (frac << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13))
}

/// Two K then two V (Hadamard-H256 rotated) heads, signed two's-complement nibbles, four trailing LE f16 scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct Token([u8; TOKEN_BYTES]);

impl Token {
    /// K is already normalized and position-encoded; V is raw and rotated with H256 here.
    pub fn encode(k: &Heads, v: &Heads) -> Result<Self, Error> {
        let mut token = Self([0; TOKEN_BYTES]);
        let mut v_rot = *v;
        for head in &mut v_rot {
            for &a in head.iter() {
                if !a.is_finite() {
                    return Err(Error::InvalidNumber);
                }
            }
            fwht256_in_place(head);
        }
        for (i, x) in k.iter().chain(v_rot.iter()).enumerate() {
            let mut peak = 0.0f32;
            for &a in x {
                if !a.is_finite() {
                    return Err(Error::InvalidNumber);
                }
                peak = peak.max(a.abs());
            }
            let s_raw = if peak == 0.0 { 1.0 } else { peak / 7.0 };
            let s_bits = f32_to_f16_bits(s_raw);
            let s = f16_bits_to_f32(s_bits);
            // Reject zero/subnormal/non-finite f16 scales.
            if !s.is_normal() || s < 6.1035156e-5 || !(s * 7.0).is_finite() {
                return Err(Error::InvalidNumber);
            }
            token.0[512 + 2 * i..514 + 2 * i].copy_from_slice(&s_bits.to_le_bytes());
            let quant = |a: f32| ((a / s).round_ties_even().clamp(-7., 7.) as i8 as u8) & 15;
            for (dst, pair) in token.0[i * 128..(i + 1) * 128]
                .iter_mut()
                .zip(x.as_chunks::<2>().0)
            {
                *dst = quant(pair[0]) | quant(pair[1]) << 4;
            }
        }
        Ok(token)
    }
    /// CPU oracle for the four lanes K0, K1, V0 (inverse H256), V1 (inverse H256).
    pub fn decode(&self) -> [[f32; DIM]; 4] {
        let mut out: [[f32; DIM]; 4] = std::array::from_fn(|i| {
            let h = u16::from_le_bytes(self.0[512 + 2 * i..514 + 2 * i].try_into().unwrap());
            let s = f16_bits_to_f32(h);
            std::array::from_fn(|j| {
                let a = self.0[i * 128 + j / 2] >> (4 * (j % 2));
                ((a << 4) as i8 >> 4) as f32 * s
            })
        });
        fwht256_in_place(&mut out[2]);
        fwht256_in_place(&mut out[3]);
        out
    }
    pub fn bytes(&self) -> &[u8; TOKEN_BYTES] {
        &self.0
    }
}

/// A DMA unit has no padding, even in an array. Never publish unfilled tail bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
#[repr(C, align(32))]
pub struct Group(pub(crate) [u8; GROUP_BYTES]);
impl Group {
    pub fn bytes(&self) -> &[u8; GROUP_BYTES] {
        &self.0
    }
    pub fn token(&self, i: usize) -> Option<Token> {
        if i >= 4 {
            return None;
        }
        Some(Token(
            self.0[i * TOKEN_BYTES..(i + 1) * TOKEN_BYTES]
                .try_into()
                .unwrap(),
        ))
    }
}
const _: () = assert!(std::mem::size_of::<Group>() == GROUP_BYTES);

// Admission boundary for bytes returned by ikv4_pack. Status is per token and head.
impl Token {
    pub fn from_packed(raw: [u8; TOKEN_BYTES], status: [u8; 4]) -> Result<Self, Error> {
        if status != [0; 4] {
            return Err(Error::InvalidNumber);
        }
        for scale in raw[512..].as_chunks::<2>().0 {
            let s = f16_bits_to_f32(u16::from_le_bytes(*scale));
            if !s.is_normal() || s < 6.1035156e-5 || !(s * 7.).is_finite() {
                return Err(Error::InvalidNumber);
            }
        }
        // Code 8 is not generated by this symmetric quantizer.
        if raw[..512].iter().any(|b| b & 15 == 8 || b >> 4 == 8) {
            return Err(Error::InvalidNumber);
        }
        Ok(Self(raw))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_layout() {
        let mut k = [[0.; DIM]; 2];
        k[0][..8].copy_from_slice(&[-7., 7., -2.5, -1.5, 0.5, 1.5, -0.5, 0.]);
        let t = Token::encode(&k, &[[0.; DIM]; 2]).unwrap();
        assert_eq!(&t.bytes()[..4], &[0x79, 0xee, 0x20, 0]);
        assert_eq!(&t.decode()[0][..8], &[-7., 7., -2., -2., 0., 2., 0., 0.]);
        assert_eq!(t.decode()[3], [0.; DIM]);
    }
    #[test]
    fn v_hadamard_roundtrip() {
        let mut v = [[0.; DIM]; 2];
        v[0][0] = 10.0;
        for j in 1..DIM {
            v[0][j] = ((j % 7) as f32 - 3.0) * 0.1;
        }
        let t = Token::encode(&[[0.; DIM]; 2], &v).unwrap();
        let dec = t.decode();
        let mse: f32 = v[0].iter().zip(dec[2].iter()).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / DIM as f32;
        assert!(mse < 0.02, "V Hadamard MSE too high: {mse}");
    }
    #[test]
    fn numeric_guard() {
        for val in [f32::NAN, f32::INFINITY, f32::MIN_POSITIVE] {
            assert_eq!(
                Token::encode(&[[val; DIM]; 2], &[[0.; DIM]; 2]),
                Err(Error::InvalidNumber)
            );
        }
    }
    #[test]
    fn admission_rejects_bad_status_or_code8() {
        let valid = Token::encode(&[[1.; DIM]; 2], &[[1.; DIM]; 2]).unwrap();
        let mut raw = *valid.bytes();
        assert!(Token::from_packed(raw, [0; 4]).is_ok());
        assert_eq!(Token::from_packed(raw, [0, 1, 0, 0]), Err(Error::InvalidNumber));
        raw[0] = 8;
        assert_eq!(Token::from_packed(raw, [0; 4]), Err(Error::InvalidNumber));
    }
}

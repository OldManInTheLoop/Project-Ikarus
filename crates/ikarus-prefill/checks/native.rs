//! Rust-only GGUF reader for the CPU end-to-end check. IQ lookup data comes
//! from the new shared Decode implementation. No external inference runtime.
use ikarus_decode::{iq_tables::*, reference::*};
use ikarus_loader::GgmlType as Ty;

fn word(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}
fn nibble(b: &[u8], i: usize) -> u8 {
    (b[i / 2] >> (4 * (i % 2))) & 15
}
fn expert(ty: Ty, b: &[u8], out: &mut [f32]) {
    let scale = if ty == Ty::IQ1M {
        (0..4).fold(0u16, |v, i| v | ((word(b, 48 + 2 * i) >> 12) << (4 * i)))
    } else {
        word(b, 0)
    };
    let base = f16_to_f32(scale);
    for (i, row) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let g = i / 4;
        let j = i % 4;
        let grid;
        let signs;
        let factor;
        match ty {
            Ty::IQ1M => {
                let hi = nibble(&b[32..], i);
                let code = usize::from(b[i]) + 256 * usize::from(hi & 7);
                let shift = 3 * ((i / 2) % 4);
                let s = (word(b, 48 + 2 * (i / 8)) >> shift) & 7;
                let delta = if hi & 8 == 0 { IQ1S_DELTA } else { -IQ1S_DELTA };
                for (dst, q) in row.iter_mut().zip(IQ1S_GRID[code].to_le_bytes()) {
                    *dst = base * f32::from(2 * s + 1) * (f32::from(q as i8) + delta);
                }
                continue;
            }
            Ty::IQ2XXS | Ty::IQ3XXS => {
                let p = if ty == Ty::IQ2XXS {
                    6 + g * 8
                } else {
                    66 + g * 4
                };
                let bits = u32::from_le_bytes(b[p..p + 4].try_into().unwrap());
                signs = KSIGNS_IQ2XS[((bits >> (7 * j)) & 127) as usize];
                factor = base * ((bits >> 28) as f32 + 0.5);
                if ty == Ty::IQ2XXS {
                    grid = IQ2XXS_GRID[b[2 + g * 8 + j] as usize].to_le_bytes();
                } else {
                    let a = IQ3XXS_GRID[b[2 + i * 2] as usize];
                    let z = IQ3XXS_GRID[b[3 + i * 2] as usize];
                    grid = (u64::from(a) | (u64::from(z) << 32)).to_le_bytes();
                }
            }
            Ty::IQ2XS => {
                let code = word(b, 2 + 2 * i) as usize;
                grid = IQ2XS_GRID[code & 511].to_le_bytes();
                signs = KSIGNS_IQ2XS[code >> 9];
                factor = base * (0.5 + f32::from(nibble(&b[66..], i / 2)));
            }
            Ty::IQ2S => {
                let code = usize::from(b[2 + i]) + 256 * usize::from((b[66 + g] >> (2 * j)) & 3);
                grid = IQ2S_GRID[code].to_le_bytes();
                signs = b[34 + i];
                factor = base * (0.5 + f32::from(nibble(&b[74..], i / 2)));
            }
            Ty::IQ3S => {
                let sub = |n: usize| {
                    let code =
                        usize::from(b[2 + n]) + 256 * usize::from((b[66 + g] >> (n % 8)) & 1);
                    u64::from(IQ3S_GRID[code])
                };
                grid = (sub(i * 2) | (sub(i * 2 + 1) << 32)).to_le_bytes();
                signs = b[74 + i];
                factor = base * f32::from(1 + 2 * nibble(&b[106..], g));
            }
            _ => panic!("unsupported expert {ty}"),
        }
        let d = factor
            * match ty {
                Ty::IQ3S => 1.,
                Ty::IQ3XXS => 0.5,
                _ => 0.25,
            };
        for (lane, (v, q)) in row.iter_mut().zip(grid).enumerate() {
            *v = if signs & (1 << lane) == 0 { d } else { -d } * f32::from(q);
        }
    }
}

pub fn unpack(ty: Ty, input: &[u8], out: &mut [f32]) {
    let (n, bytes) = ty.block();
    assert_eq!(out.len() % n as usize, 0);
    assert_eq!(input.len(), out.len() / n as usize * bytes as usize);
    if ty == Ty::BF16 {
        for (v, b) in out.iter_mut().zip(input.as_chunks::<2>().0) {
            *v = f32::from_le_bytes([0, 0, b[0], b[1]]);
        }
        return;
    }
    if ty == Ty::F32 {
        for (v, b) in out.iter_mut().zip(input.as_chunks::<4>().0) {
            *v = f32::from_le_bytes(*b);
        }
        return;
    }
    if ty == Ty::F16 {
        for (v, b) in out.iter_mut().zip(input.as_chunks::<2>().0) {
            *v = f16_to_f32(u16::from_le_bytes(*b));
        }
        return;
    }
    for (raw, values) in input
        .chunks_exact(bytes as usize)
        .zip(out.chunks_exact_mut(n as usize))
    {
        match ty {
            Ty::Q8_0 => values.copy_from_slice(&dequant_q8_0_block(raw)),
            Ty::Q4K => values.copy_from_slice(&dequant_q4_k_block(raw)),
            Ty::Q5K => values.copy_from_slice(&dequant_q5_k_block(raw)),
            Ty::Q6K => values.copy_from_slice(&dequant_q6_k_block(raw)),
            Ty::IQ4XS => values.copy_from_slice(&dequant_iq4_xs_block(raw)),
            Ty::IQ4NL => values.copy_from_slice(&dequant_iq4_nl_block(raw)),
            Ty::Q2_0 => values.copy_from_slice(&dequant_q2_0_block(raw)),
            _ => expert(ty, raw, values),
        }
    }
}

//! Text-only Qwen4exp index reference. Matrix rows use the GGUF little-endian BF16 layout.
use crate::{Error, MAX_TOKENS, qsa::Selector};
pub type Input = [f32; 2048];
pub type Key = [f32; 128];
pub type Query = [Key; 4];

fn project(x: &Input, bytes: &[u8], rows: &mut [Key]) -> Result<(), Error> {
    if bytes.len() != rows.len() * 128 * 4096 {
        return Err(Error::Shape);
    }
    for (out, w) in rows.iter_mut().flatten().zip(bytes.as_chunks::<4096>().0) {
        let dot = x
            .iter()
            .zip(w.as_chunks::<2>().0)
            .map(|(&v, b)| {
                let weight = f32::from_le_bytes([0, 0, b[0], b[1]]);
                f64::from(weight) * f64::from(v)
            })
            .sum::<f64>() as f32;
        if !dot.is_finite() {
            return Err(Error::NonFinite);
        }
        *out = dot;
    }
    Ok(())
}

fn transform(x: &mut Key, norm: &Key, pos: usize) -> Result<(), Error> {
    if pos >= MAX_TOKENS {
        return Err(Error::BadPosition);
    }
    let rms = (x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / 128. + 1e-6).sqrt();
    for (v, &scale) in x.iter_mut().zip(norm) {
        *v = (f64::from(*v) * f64::from(scale) / rms) as f32;
    }
    // Text positions coincide on all three MRoPE axes.
    for i in 0..32 {
        let (sin, cos) = (pos as f64 * 1e7_f64.powf(-(i as f64) / 32.)).sin_cos();
        let (a, b) = (f64::from(x[i]), f64::from(x[i + 32]));
        x[i] = (a * cos - b * sin) as f32;
        x[i + 32] = (a * sin + b * cos) as f32;
    }
    if !x.iter().all(|v| v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(())
}

pub fn raw_key(x: &Input, weights: &[u8]) -> Result<Key, Error> {
    let mut k = [0.; 128];
    project(x, weights, std::slice::from_mut(&mut k))?;
    Ok(k)
}

pub fn query(x: &Input, weights: &[u8], norm: &Key, pos: usize) -> Result<Query, Error> {
    let mut q = [[0.; 128]; 4];
    project(x, weights, &mut q)?;
    for head in &mut q {
        transform(head, norm, pos)?;
    }
    Ok(q)
}

pub fn group_key(raw: &[Key; 4], norm: &Key, id: u32) -> Result<Key, Error> {
    if id >= (MAX_TOKENS / 4) as u32 {
        return Err(Error::BadPosition);
    }
    let mut key =
        std::array::from_fn(|i| (raw.iter().map(|k| f64::from(k[i])).sum::<f64>() * 0.25) as f32);
    transform(&mut key, norm, id as usize * 4)?;
    Ok(key)
}

pub fn score(q: &Query, k: &Key) -> Result<f32, Error> {
    let mut total = 0.;
    for head in q {
        let dot = head
            .iter()
            .zip(k)
            .map(|(&a, &b)| f64::from(a) * f64::from(b))
            .sum::<f64>();
        if !dot.is_finite() {
            return Err(Error::NonFinite);
        }
        total += dot.max(0.);
    }
    let out = total as f32;
    if !out.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(out)
}

/// Keys start at absolute group zero. Any later groups in the same tile remain invisible.
pub fn select<'a>(
    selector: &'a mut Selector,
    pos: usize,
    q: &Query,
    keys: &[Key],
) -> Result<&'a [u32], Error> {
    if pos >= MAX_TOKENS {
        return Err(Error::BadPosition);
    }
    if keys.len() < (pos + 1) / 4 {
        return Err(Error::Shape);
    }
    selector.select(pos, |id| score(q, &keys[id as usize]).unwrap_or(f32::NAN))
}

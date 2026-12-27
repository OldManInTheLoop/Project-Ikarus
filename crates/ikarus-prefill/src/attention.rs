//! Streaming CPU reference for the query heads sharing one KV head (Qwen4: 8, Flash-Next: 12).
use crate::Error;
pub type Head = [f32; 256];
pub type Queries<const N: usize = 8> = [Head; N];

/// Supply already rotated queries and keys, raw values and pre-sigmoid gates.
/// The iterator contains only the selected positions, including the visible tail once.
pub fn attend<'a, const N: usize>(
    query: &Queries<N>,
    gate: &Queries<N>,
    selected: impl IntoIterator<Item = (&'a Head, &'a Head)>,
) -> Result<Queries<N>, Error> {
    if !query.iter().chain(gate).flatten().all(|x| x.is_finite()) {
        return Err(Error::NonFinite);
    }
    let mut max = [f64::NEG_INFINITY; N];
    let mut sum = [0.; N];
    let mut accum = [[0f64; 256]; N];
    for (key, value) in selected {
        if !key.iter().chain(value).all(|x| x.is_finite()) {
            return Err(Error::NonFinite);
        }
        for h in 0..N {
            let score = query[h]
                .iter()
                .zip(key)
                .map(|(&q, &k)| f64::from(q) * f64::from(k))
                .sum::<f64>()
                / 16.;
            let next = max[h].max(score);
            let old = (max[h] - next).exp();
            let new = (score - next).exp();
            sum[h] = sum[h] * old + new;
            for (a, &v) in accum[h].iter_mut().zip(value) {
                *a = *a * old + new * f64::from(v);
            }
            max[h] = next;
        }
    }
    if sum[0] == 0. {
        return Err(Error::Empty);
    }
    Ok(std::array::from_fn(|h| {
        std::array::from_fn(|d| {
            let g = 1. / (1. + (-f64::from(gate[h][d])).exp());
            (accum[h][d] / sum[h] * g) as f32
        })
    }))
}

use ikarus_prefill::{Error, attention::*};

#[test]
fn grouped_against_two_pass() {
    let q: Queries = std::array::from_fn(|h| [h as f32 - 3.; 256]);
    let g: Queries = std::array::from_fn(|h| std::array::from_fn(|d| ((d + h) % 9) as f32 - 4.));
    let keys = [-1000., 1000., 999.96875, -999.875].map(|x| [x; 256]);
    let values = [2., 5., -7., 3.].map(|x| [x; 256]);
    let result = attend(&q, &g, keys.iter().zip(&values)).unwrap();
    for h in 0..8 {
        let scores = keys.map(|k| 16. * f64::from(q[h][0]) * f64::from(k[0]));
        let peak = scores.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let weights = scores.map(|x| (x - peak).exp());
        let mean = (2. * weights[0] + 5. * weights[1] - 7. * weights[2] + 3. * weights[3])
            / weights.iter().sum::<f64>();
        for d in 0..256 {
            let e = f64::from(g[h][d]).exp();
            assert!((f64::from(result[h][d]) - mean * e / (1. + e)).abs() < 5e-7);
        }
    }
}
#[test]
fn rejects_empty_or_nonfinite() {
    let mut q = [[0.; 256]; 8];
    let k = [0.; 256];
    let bad = [f32::NAN; 256];
    assert_eq!(attend(&q, &q, []).unwrap_err(), Error::Empty);
    assert_eq!(attend(&q, &q, [(&k, &bad)]).unwrap_err(), Error::NonFinite);
    q[7][255] = f32::INFINITY;
    assert_eq!(attend(&q, &q, [(&k, &k)]).unwrap_err(), Error::NonFinite);
}

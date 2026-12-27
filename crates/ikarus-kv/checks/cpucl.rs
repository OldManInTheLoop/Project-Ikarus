// Host and OpenCL receive identical FP32 bit patterns, including ties and invalid heads.
use ikarus_kv::*;
unsafe extern "C" {
    fn run_cpu(
        rows: usize,
        k: *const Heads,
        v: *const Heads,
        out: *mut [u8; TOKEN_BYTES],
        status: *mut [u8; 4],
    );
}
fn main() {
    let mut seed = 0x12345678u32;
    let mut heads = |scale: f32| {
        std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32 / 2147483648.) * scale
            })
        })
    };
    let mut k: Vec<Heads> = vec![[[0.; DIM]; 2]];
    let mut v = k.clone();
    for i in 0..4096 {
        k.push(heads(2f32.powi(i % 201 - 100)));
        v.push(heads(2f32.powi(100 - i % 201)));
    }
    for value in [
        -6.5,
        -1.5,
        -0.5,
        0.5,
        2.5,
        6.5,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::MAX,
    ] {
        for h in 0..4 {
            let mut row = [[0.; DIM]; 4];
            row[h][255] = value;
            if value.abs() >= 0.5 {
                row[h][0] = 7.;
            }
            k.push([row[0], row[1]]);
            v.push([row[2], row[3]]);
        }
    }
    let synthetic = k.len();
    for file in std::env::args().skip(1) {
        let data = std::fs::read(file).unwrap();
        let stride = (2 + 1024 + 8192) * 4;
        assert_eq!(data.len() % stride, 0);
        for row in data.chunks_exact(stride) {
            let mut values = row[8..]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()));
            let mut pair =
                || std::array::from_fn(|_| std::array::from_fn(|_| values.next().unwrap()));
            k.push(pair());
            v.push(pair());
        }
    }
    let n = k.len();
    let mut out = vec![[0; TOKEN_BYTES]; n];
    let mut status = vec![[0; 4]; n];
    // SAFETY: contiguous arrays of exactly n rows, all live through synchronous reads.
    unsafe {
        run_cpu(
            n,
            k.as_ptr(),
            v.as_ptr(),
            out.as_mut_ptr(),
            status.as_mut_ptr(),
        );
    }
    let mut rejected = 0;
    for i in 0..n {
        let expected = Token::encode(&k[i], &v[i]);
        let actual = Token::from_packed(out[i], status[i]);
        assert!(
            expected == actual,
            "mismatch row {i} status {:?} first byte {:?}",
            status[i],
            expected.as_ref().ok().and_then(|t| t
                .bytes()
                .iter()
                .zip(out[i])
                .position(|(&x, y)| x != y))
        );
        if expected.is_err() {
            assert_eq!(status[i].iter().filter(|&&x| x == 1).count(), 1);
            rejected += 1
        }
    }
    println!(
        "rows={n} synthetic={synthetic} model={} rejected={rejected} exact={} mismatches=0",
        n - synthetic,
        n - rejected
    );
}

//! Read concatenated equal-sized u32 LE streams. Emit proposal metadata
//! before feeding each next token. Rotate row order across steps.
use ikarus_lookup::Lookup;
use std::io::{self, Read, Write};

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().unwrap())
        .collect();
    let [width, start] = args[..] else {
        panic!("width start")
    };
    assert!((1..=8).contains(&width));
    let mut raw = Vec::new();
    io::stdin().read_to_end(&mut raw).unwrap();
    assert_eq!(raw.len() % (4 * width), 0);
    let ids: Vec<_> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    let n = ids.len() / width;
    assert!(start > 0 && start < n);
    let mut slots: Vec<_> = ids
        .chunks_exact(n)
        .map(|stream| {
            let mut l = Lookup::new(n).unwrap();
            l.append(0, &stream[..start]).unwrap();
            (l, stream)
        })
        .collect();
    let mut out = io::BufWriter::new(io::stdout().lock());
    for pos in start..n {
        for row in 0..width {
            let slot = (row + pos) % width;
            let (l, stream) = &mut slots[slot];
            assert_eq!(l.anchor(), Some(stream[pos - 1]));
            if let Some(p) = l.proposal(7) {
                write!(out, "{slot} {pos} {} {}", p.matched, p.source).unwrap();
                for id in p.drafts {
                    write!(out, " {id}").unwrap();
                }
                writeln!(out).unwrap();
            } else {
                writeln!(out, "{slot} {pos} 0 -1").unwrap();
            }
            l.append(pos, &stream[pos..pos + 1]).unwrap();
        }
    }
    out.flush().unwrap();
}

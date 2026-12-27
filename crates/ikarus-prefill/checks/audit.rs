//! Exclusive wall intervals on the single dispatch thread. The temporary
//! benchmark subtracts wrapped Level Zero calls in each device adapter.
use std::{cell::RefCell, collections::BTreeMap, time::Instant};
#[derive(Default)]
struct Data {
    spent: BTreeMap<&'static str, i128>,
    weights: BTreeMap<(String, usize), [usize; 5]>,
    nested: i128,
}
thread_local! {static DATA:RefCell<Data>=RefCell::default();}
pub struct Span(&'static str, Instant, i128);
pub fn span(key: &'static str) -> Span {
    Span(key, Instant::now(), DATA.with_borrow(|d| d.nested))
}
impl Drop for Span {
    fn drop(&mut self) {
        let elapsed = self.1.elapsed().as_nanos() as i128;
        DATA.with_borrow_mut(|d| {
            *d.spent.entry(self.0).or_default() += elapsed - (d.nested - self.2);
            d.nested = self.2 + elapsed;
        });
    }
}
pub fn device(t: i128, b: usize) {
    DATA.with_borrow_mut(|d| {
        *d.spent.entry("L0").or_default() += t;
        d.nested += t;
        *d.spent.entry("transfer_bytes").or_default() += b as i128;
    });
}
pub fn record(name: &str, part: Option<usize>, m: usize, bytes: usize, elems: usize) {
    DATA.with_borrow_mut(|d| {
        let row = d
            .weights
            .entry((name.into(), part.unwrap_or(usize::MAX)))
            .or_default();
        row[0] += 1;
        row[1] += m;
        row[2] += m.div_ceil(8);
        row[3] = bytes;
        row[4] = elems;
    });
}
pub fn reset() {
    DATA.with_borrow_mut(|d| *d = Data::default());
}
pub fn finish() {
    DATA.with_borrow(|d| {
        for (k, v) in &d.spent {
            println!("time {k} {v}");
        }
        for ((k, id), [calls, rows, tiles, bytes, elems]) in &d.weights {
            let part = if *id == usize::MAX {
                "-".into()
            } else {
                id.to_string()
            };
            println!("weight {k} {part} {calls} {rows} {tiles} {bytes} {elems}");
        }
    });
}

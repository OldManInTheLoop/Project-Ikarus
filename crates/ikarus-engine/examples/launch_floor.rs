//! Kosten abhängiger Kernelstarts auf der B70: N winzige Starts in einer In-Order-Liste.
use ikarus_engine::{buf::Buf, Glue};
use ikarus_l0::Device;
fn main() {
    let d = Device::open(0xe223).unwrap();
    let g = Glue::load(&d).unwrap();
    let a = Buf::new(&d, 4096); let b = Buf::new(&d, 4096);
    for (name, inorder) in [("Immediate In-Order", true)] {
        let l = d.compute_list(inorder).unwrap();
        for n in [100u32, 1000, 1500] {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = std::time::Instant::now();
                for _ in 0..n { g.split_sum(&l, a.ptr(), b.ptr(), 1, 16).unwrap(); }
                l.sync().unwrap();
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!("{name}: {n} Starts {:.3} ms = {:.2} µs/Start", best * 1e3, best * 1e6 / n as f64);
        }
    }
    let q = d.compute_queue().unwrap();
    let l = d.recorded_list(true).unwrap();
    for _ in 0..1500 { g.split_sum(&l, a.ptr(), b.ptr(), 1, 16).unwrap(); }
    l.close().unwrap();
    let mut best = f64::MAX;
    for _ in 0..5 { let t = std::time::Instant::now(); q.execute(&l).unwrap(); q.sync().unwrap(); best = best.min(t.elapsed().as_secs_f64()); }
    println!("Aufgezeichnet (In-Order-Flag), 1500 Starts wiederholt: {:.3} ms = {:.2} µs/Start", best * 1e3, best * 1e6 / 1500.);
}

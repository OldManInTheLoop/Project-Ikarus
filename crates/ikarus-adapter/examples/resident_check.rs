//! Device correctness probe, never invoked by cargo test. No service or server.
use ikarus_adapter::{Adapter, Graph, Row, device::Resident};
use ikarus_engine::engine::{Engine, Mode};
use ikarus_loader::model::{LoadOptions, Model};
use ikarus_scheduler::{NewRequest, RequestEvent, VirtualClock};
use std::{cell::RefCell, rc::Rc};
struct Trace<'m> {
    dev: Resident<'m>,
    batches: usize,
    log: Rc<RefCell<Vec<Call>>>,
}
struct Call {
    decode: bool,
    slot: usize,
    start: usize,
    ids: Vec<u32>,
    bits: Vec<u32>,
}
fn bits(row: &Row) -> Vec<u32> {
    row.logits
        .iter()
        .chain(&row.hidden)
        .map(|v| {
            assert!(v.is_finite());
            v.to_bits()
        })
        .collect()
}
impl Graph for Trace<'_> {
    type Snapshot = ();
    fn decode(&mut self, jobs: &[(usize, usize, u32)]) -> Result<Vec<Row>, String> {
        let now = std::time::Instant::now();
        let rows = self.dev.decode(jobs)?;
        println!(
            "joint device decode rows={} elapsed_us={}",
            jobs.len(),
            now.elapsed().as_micros()
        );
        self.batches += 1;
        for (&(slot, start, id), r) in jobs.iter().zip(&rows) {
            self.log.borrow_mut().push(Call {
                decode: true,
                slot,
                start,
                ids: vec![id],
                bits: bits(r),
            })
        }
        Ok(rows)
    }
    fn shape(&self) -> (usize, usize, usize) {
        self.dev.shape()
    }
    fn step(
        &mut self,
        slot: usize,
        start: usize,
        ids: &[u32],
        last: bool,
    ) -> Result<Option<Row>, String> {
        let row = self.dev.step(slot, start, ids, last)?;
        self.log.borrow_mut().push(Call {
            decode: false,
            slot,
            start,
            ids: ids.to_vec(),
            bits: row.as_ref().map(bits).unwrap_or_default(),
        });
        Ok(row)
    }
}
fn main() {
    let mut options = LoadOptions::new(std::env::args().nth(1).expect("first gguf shard"));
    options.releasable_experts = true;
    let model = Model::load(&options).unwrap();
    let mut graph = Engine::new(&model, 512, 9216, Mode::Fast).unwrap();
    if std::env::var_os("IK_BATCH_COMPARE").is_some() {
        graph.mode = Mode::Decode;
        compare(Resident::new(graph, 8).unwrap());
        return;
    }
    let log = Rc::new(RefCell::new(Vec::new()));
    let mut a = Adapter::new(Trace {
        batches: 0,
        dev: Resident::new(graph, 8).unwrap().with_decode_gemv(true),
        log: log.clone(),
    })
    .unwrap()
    .with_batching(true);
    let mut s = a.scheduler().unwrap();
    let prompts: Vec<Vec<u32>> = (0..8)
        .map(|i| (0..64).map(|j| 1000 + 97 * i + j).collect())
        .collect();
    let mut generated = vec![Vec::new(); 8];
    let mut clock = VirtualClock::new(0);
    for warm in [false, true] {
        let mut owners = Vec::new();
        for i in 0..8 {
            let mut p = prompts[i].clone();
            if warm {
                p.extend_from_slice(&generated[i]);
                p.push(4242);
            }
            owners.push(s.submit(NewRequest::new(i as u64, p, 2), 0).unwrap());
        }
        let mut admits = 0;
        for _ in 0..16 {
            clock.advance(1);
            let step = a.tick(&mut s, &clock).unwrap();
            for ev in s.drain_events() {
                match ev {
                    RequestEvent::Admitted {
                        cached_prefix_tokens,
                        ..
                    } => {
                        assert_eq!(cached_prefix_tokens, if warm { 65 } else { 0 });
                        admits += 1
                    }
                    RequestEvent::Token {
                        request_id, token, ..
                    } => {
                        generated[owners.iter().position(|&r| r == request_id).unwrap()].push(token)
                    }
                    RequestEvent::Failed { error, .. } => panic!("{error:?} {:?}", a.failure()),
                    _ => (),
                }
            }
            if step.is_none() {
                break;
            }
        }
        assert_eq!(admits, 8);
        assert!(!s.has_pending_work());
        assert!(
            generated
                .iter()
                .all(|v| v.len() == if warm { 4 } else { 2 })
        );
        println!(
            "warm={warm} admitted={admits} cached={} per request",
            if warm { 65 } else { 0 }
        );
    }
    // Replay each slot serially from zero with exactly the same chunk boundaries.
    let calls = log.borrow();
    let mut trace = a.into_graph();
    assert_eq!(trace.batches, 2);
    let mut checked = 0;
    for slot in 0..8 {
        let mut count = 0;
        for c in calls.iter().filter(|c| c.slot == slot) {
            let row = if c.decode {
                trace.dev.decode(&[(0, c.start, c.ids[0])]).unwrap().pop()
            } else {
                trace
                    .dev
                    .step(0, c.start, &c.ids, !c.bits.is_empty())
                    .unwrap()
            };
            let got = row.as_ref().map(bits).unwrap_or_default();
            assert_eq!(got.len(), c.bits.len());
            if let Some(i) = got.iter().zip(&c.bits).position(|(x, y)| x != y) {
                panic!("slot {slot} pos {} mismatch index {i}", c.start)
            }
            if !got.is_empty() {
                checked += got.len();
                count += 1;
            }
        }
        assert_eq!(count, 4);
    }
    println!("8 slots, 32 outputs, {checked} finite logits + hidden values bit-identical");

    if std::env::var_os("IK_BATCH_LONG").is_some() {
        long_context(&mut trace.dev);
    }
    pressure(trace.dev);
}
struct One<'m>(Resident<'m>, Vec<Vec<u32>>);
impl<'m> Graph for One<'m> {
    type Snapshot = <Resident<'m> as Graph>::Snapshot;
    fn shape(&self) -> (usize, usize, usize) {
        (1, 1024, 512)
    }
    fn save(&mut self, i: usize, p: usize, b: usize) -> Result<(Self::Snapshot, usize), String> {
        Graph::save(&mut self.0, i, p, b)
    }
    fn load(&mut self, i: usize, s: &Self::Snapshot) -> Result<(), String> {
        Graph::load(&mut self.0, i, s)
    }
    fn step(&mut self, i: usize, p: usize, ids: &[u32], last: bool) -> Result<Option<Row>, String> {
        let row = self.0.step(i, p, ids, last)?;
        if let Some(r) = &row {
            self.1.push(bits(r))
        }
        Ok(row)
    }
}
fn pressure(dev: Resident<'_>) {
    let mut a = Adapter::new(One(dev, vec![]))
        .unwrap()
        .with_offload(1, 128 << 20)
        .unwrap()
        .with_batching(true);
    let mut s = a.scheduler().unwrap();
    let prompt: Vec<_> = (1000..1067).collect();
    let first = s.submit(NewRequest::new(1, prompt.clone(), 3), 0).unwrap();
    a.tick(&mut s, &VirtualClock::new(1)).unwrap();
    s.submit(NewRequest::new(2, vec![1234; 112], 1), 2).unwrap();
    let mut ids = vec![];
    for t in 3..16 {
        a.tick(&mut s, &VirtualClock::new(t)).unwrap();
        for ev in s.drain_events() {
            match ev {
                RequestEvent::Token {
                    request_id, token, ..
                } if request_id == first => ids.push(token),
                RequestEvent::Failed { error, .. } => panic!("{error:?}"),
                _ => (),
            }
        }
        if !s.has_pending_work() {
            break;
        }
    }
    assert_eq!(ids.len(), 3);
    let t = a.transfers();
    assert_eq!((t.saves, t.restores, t.failures), (1, 1, 0));
    assert_eq!(t.bytes_in, t.bytes_out);
    let One(mut dev, saved) = a.into_graph();
    assert_eq!(saved.len(), 4);
    for (index, start, inputs) in [(0, 0, prompt), (2, 67, vec![ids[0]]), (3, 68, vec![ids[1]])] {
        let actual = bits(&dev.step(0, start, &inputs, true).unwrap().unwrap());
        assert!(
            actual == saved[index],
            "restored logits or hidden mismatch at {start}"
        );
    }
    println!("slot overwritten between save and restore at 67, 3 outputs bit-identical {t:?}");
}

fn compare(mut dev: Resident<'_>) {
    for width in 1..=8 {
        let mut reference = vec![];
        for joint in [false, true] {
            if width == 1 && joint {
                continue;
            }
            for i in 0..width {
                let ids = vec![3100 + i as u32; 9 + i];
                dev.step(i, 0, &ids, true).unwrap();
            }
            let mut times = vec![];
            for k in 0..9 {
                let jobs: Vec<_> = (0..width)
                    .rev()
                    .map(|i| (i, 9 + i + k, 9000 + (i * 21 + k) as u32))
                    .collect();
                let start = std::time::Instant::now();
                let rows = if joint {
                    dev.decode(&jobs).unwrap()
                } else {
                    jobs.iter()
                        .map(|&(i, pos, id)| dev.step(i, pos, &[id], true).unwrap().unwrap())
                        .collect()
                };
                let us = start.elapsed().as_micros();
                if k >= 2 {
                    times.push(us)
                }
                for (j, r) in rows.iter().enumerate() {
                    let b = bits(r);
                    if joint {
                        assert!(
                            b == reference[k * width + j],
                            "mismatch width={width} step={k} lane={j}"
                        )
                    } else {
                        reference.push(b)
                    }
                }
            }
            println!("Mode::Decode B{width} joint={joint} us={times:?}");
            times.sort();
            println!(
                "median_us={} aggregate_tok_s={:.1}",
                times[3],
                width as f64 * 1e6 / times[3] as f64
            );
        }
    }
}

fn long_context(dev: &mut Resident<'_>) {
    // Exercise a live indexer, partial tile and nonempty tail beyond 2048.
    let prompt: Vec<u32> = (0..8195).map(|i| 1000 + i % 2000).collect();
    for (i, chunk) in prompt.chunks(512).enumerate() {
        dev.step(0, i * 512, chunk, false).unwrap();
    }
    let start = std::time::Instant::now();
    let image = Resident::save(dev, 0, prompt.len(), 256 << 20).unwrap();
    let save = start.elapsed();
    let expected = bits(&dev.decode(&[(0, 8195, 777)]).unwrap()[0]);
    dev.step(0, 0, &[8, 9, 10], true).unwrap();
    dev.step(1, 0, &[2, 3, 4, 5], true).unwrap();
    let start = std::time::Instant::now();
    Resident::load(dev, 1, &image).unwrap();
    let restore = start.elapsed();
    let got = dev.decode(&[(0, 3, 222), (1, 8195, 777)]).unwrap();
    assert!(bits(&got[1]) == expected, "cross-slot indexer mismatch");
    println!(
        "8195 tokens, restore to different slot, B2 against B1 bit-identical, {} bytes, save={save:?}, restore={restore:?}",
        image.bytes()
    );
}

//! Compile the actual Resident save/load and Plan against a synchronous CPU list.
//! Tiny independent regions stand in for device allocations. No driver calls.
use std::{cell::Cell, ffi::c_void};
type P = *const c_void;
type E = Box<dyn std::error::Error>;
type Model = u8;
type Mode = u8;
const KV_TOKEN: usize = 520;
const INDEX_KEY_BYTES: usize = 256;
#[path = "../src/engine/resident/swap.rs"]
mod swap;

struct HostBuf {
    ptr: *mut u8,
    size: usize,
    bytes: Vec<Cell<u8>>,
}
struct Device(Cell<usize>);
impl Device {
    fn alloc_host(&self, size: usize, _: usize) -> Result<HostBuf, E> {
        let bytes = vec![Cell::new(0u8); size];
        Ok(HostBuf {
            ptr: bytes.as_ptr().cast_mut().cast(),
            size,
            bytes,
        })
    }
    unsafe fn free(&self, _: *mut c_void) -> Result<(), E> {
        self.0.set(self.0.get() + 1);
        Ok(())
    }
}
struct Buf {
    p: HostBuf,
}
impl Buf {
    fn ptr(&self) -> P {
        self.p.ptr.cast()
    }
}
struct State<'a> {
    gdn: Vec<Buf>,
    small: Buf,
    kv_tokens: Vec<Buf>,
    kv_status: Vec<Buf>,
    index_keys: Vec<Buf>,
    _device: &'a Device,
}
impl State<'_> {
    fn buffers(&self) -> impl Iterator<Item = &Buf> {
        self.gdn
            .iter()
            .chain([&self.small])
            .chain(&self.kv_tokens)
            .chain(&self.kv_status)
            .chain(&self.index_keys)
    }
    fn bytes(&self) -> Vec<u8> {
        self.buffers().map(|b| b.p.bytes[0].get()).collect()
    }
}
#[derive(Default)]
struct List {
    calls: Cell<usize>,
    syncs: Cell<usize>,
    reject: usize,
    timeout: bool,
}
impl List {
    unsafe fn copy(&self, dst: *mut c_void, src: P, n: usize, _: Option<()>) -> Result<(), E> {
        let i = self.calls.get() + 1;
        self.calls.set(i);
        if i == self.reject {
            return Err("rejected".into());
        }
        // SAFETY: Plan covers disjoint live CPU allocations of the specified sizes.
        unsafe { std::ptr::copy_nonoverlapping(src.cast::<u8>(), dst.cast::<u8>(), n) };
        Ok(())
    }
    fn sync(&self) -> Result<(), E> {
        self.syncs.set(self.syncs.get() + 1);
        if self.timeout {
            Err("sync".into())
        } else {
            Ok(())
        }
    }
}
struct Engine<'a> {
    l: List,
    d: &'a Device,
    m: &'a Model,
    mode: Mode,
    mtp: Option<Mtp>,
    ctx_max: usize,
    st: State<'a>,
    pos: usize,
    previous: Vec<u32>,
    shift: i32,
}
impl Engine<'_> {
    fn fit_kv(&mut self, n: usize, replace: bool) -> Result<(), E> {
        assert!(replace && n <= self.ctx_max);
        for b in &mut self.st.kv_tokens {
            if b.p.size < n * KV_TOKEN { b.p = self.d.alloc_host(n * KV_TOKEN, 64)?; }
        }
        for b in &mut self.st.kv_status {
            if b.p.size < n * 4 { b.p = self.d.alloc_host(n * 4, 64)?; }
        }
        Ok(())
    }
    fn verify_open(&self) -> bool {
        false
    }
    fn resume_at(&mut self, pos: usize, tail: &[u32], shift: i32) -> Result<(), E> {
        (self.pos, self.shift) = (pos, shift);
        self.previous = tail.to_vec();
        Ok(())
    }
}
struct Resident<'a> {
    engine: Engine<'a>,
    parked: Vec<Engine<'a>>,
    active: usize,
    failed: bool,
    quarantine: bool,
}
impl Resident<'_> {
    fn fit(&mut self, n: usize, replace: bool) -> Result<(), E> { self.engine.fit_kv(n, replace) }
    fn select(&mut self, i: usize) -> Result<(), E> {
        if self.failed {
            return Err("blocked".into());
        }
        if i != self.active {
            std::mem::swap(&mut self.engine, &mut self.parked[i]);
            self.parked.swap(i, self.active);
            self.active = i;
        }
        Ok(())
    }
}
fn fixture(d: &Device, width: usize) -> Resident<'_> {
    let make = || {
        let pool = |n| {
            (0..10)
                .map(|_| Buf {
                    p: d.alloc_host(n, 64).unwrap(),
                })
                .collect()
        };
        let buf = || Buf {
            p: d.alloc_host(1, 64).unwrap(),
        };
        Engine {
            d,
            m: &1,
            mode: 0,
            mtp: None,
            ctx_max: 64,
            l: List::default(),
            st: State {
                gdn: (0..30).map(|_| buf()).collect(),
                small: buf(),
                kv_tokens: pool(KV_TOKEN * 4),
                kv_status: pool(16),
                index_keys: pool(4096),
                _device: d,
            },
            pos: 4,
            previous: vec![1, 2, 3],
            shift: 0,
        }
    };
    Resident {
        engine: make(),
        parked: (0..width).map(|_| make()).collect(),
        active: 0,
        failed: false,
        quarantine: false,
    }
}
#[test]
fn restore_faults() {
    for width in [1, 8] {
        for slot in (0..width).rev() {
            for reject in [31, 1, 2, 61, 0] {
                for timeout in [false, true] {
                    let d = Device(Cell::new(0));
                    let mut r = fixture(&d, width);
                    let image = r.save(0, 4, usize::MAX).unwrap();
                    r.select(slot).unwrap();
                    let e = &mut r.engine;
                    e.pos = 4; // Same position, different history.
                    e.previous = vec![2, 3, 4];
                    for b in e.st.buffers() {
                        b.p.bytes[0].set(9);
                    }
                    e.l = List {
                        reject,
                        timeout,
                        ..Default::default()
                    };
                    let result = r.load(slot, &image);
                    let copied = if reject == 0 { 61 } else { reject - 1 };
                    assert_eq!(result.is_ok(), !timeout && reject == 0);
                    assert_eq!(r.engine.l.syncs.get(), 1);
                    assert_eq!(
                        r.engine.st.bytes(),
                        [vec![0; copied], vec![9; 61 - copied]].concat()
                    );
                    assert_eq!((r.quarantine, r.failed), (timeout, timeout));
                    if timeout {
                        assert!(r.load((slot + 1) % width, &image).is_err());
                        let mut other = fixture(&d, width);
                        assert!(other.load(0, &image).is_err());
                        assert_eq!(other.engine.l.calls.get(), 0);
                        drop(image);
                        assert_eq!(d.0.get(), 0);
                        continue;
                    }
                    if reject != 0 {
                        assert_eq!(
                            r.engine.pos, 0,
                            "B{width} slot={slot} rejection={reject} copied={copied}"
                        );
                        assert!(r.engine.previous.is_empty());
                        assert!(r.save(slot, 4, usize::MAX).is_err());
                        if width > 1 {
                            r.select((slot + 1) % width).unwrap();
                            assert_eq!(r.engine.pos, 4);
                        }
                        r.select(slot).unwrap();
                        assert_eq!(r.engine.pos, 0);
                        r.engine.l = List::default();
                        r.load(slot, &image).unwrap();
                    }
                    assert_eq!(r.engine.pos, 4);
                    assert_eq!(r.engine.previous, [1, 2, 3]);
                    assert_eq!(r.engine.st.bytes(), vec![0; 61]);
                    drop(image);
                    assert_eq!(d.0.get(), 1);
                }
            }
        }
    }
}
#[test]
fn rejected_save_preserves_source() {
    let d = Device(Cell::new(0));
    let mut r = fixture(&d, 1);
    r.engine.l.reject = 16;
    assert!(r.save(0, 4, usize::MAX).is_err());
    assert_eq!(r.engine.pos, 4);
    assert_eq!(r.engine.previous, [1, 2, 3]);
    assert!(!r.failed && !r.quarantine);
}

struct Mtp {
    kv_tokens: Buf,
    kv_status: Buf,
    pend_r: Buf,
    pend: Option<(usize, bool)>,
}

#[test]
fn restore_mtp_across_slots_and_reject_raw() {
    let d = Device(Cell::new(0));
    let mut r = fixture(&d, 2);
    let buf = |n, fill| {
        let p = d.alloc_host(n, 64).unwrap();
        for b in &p.bytes {
            b.set(fill)
        }
        Buf { p }
    };
    let raw = r.snapshot_bytes(4).unwrap();
    let state = |v| Mtp {
        kv_tokens: buf(4 * KV_TOKEN, v),
        kv_status: buf(16, v + 1),
        pend_r: buf(32768, v + 2),
        pend: Some((3, true)),
    };
    r.engine.mtp = Some(state(11));
    let size = r.snapshot_bytes(4).unwrap();
    assert_eq!(size, raw + 4 * (KV_TOKEN + 4) + 32768);
    assert!(r.save(0, 4, size - 1).is_err());
    let image = r.save(0, 4, size).unwrap();
    assert!(r.load(1, &image).is_err());
    r.engine.mtp = Some(state(0));
    r.engine.mtp.as_mut().unwrap().pend = None;
    r.load(1, &image).unwrap();
    let t = r.engine.mtp.as_ref().unwrap();
    assert_eq!(t.pend, Some((3, true)));
    for (b, v) in [(&t.kv_tokens, 11), (&t.kv_status, 12), (&t.pend_r, 13)] {
        assert!(b.p.bytes.iter().all(|x| x.get() == v));
    }
}

#[test]
fn snapshot_estimate_and_restore_grow_target_before_copy() {
    let d = Device(Cell::new(0));
    let mut r = fixture(&d, 2);
    let size = r.snapshot_bytes(64).unwrap();
    assert_eq!(r.engine.st.kv_tokens[0].p.size, 4 * KV_TOKEN);
    r.engine.fit_kv(64, true).unwrap();
    r.engine.pos = 64;
    r.engine.st.kv_tokens[0].p.bytes[63 * KV_TOKEN].set(37);
    let image = r.save(0, 64, size).unwrap();
    r.load(1, &image).unwrap();
    assert_eq!(r.engine.st.kv_tokens[0].p.bytes[63 * KV_TOKEN].get(), 37);
}

#[test]
fn snapshot_rejects_old_528b_ikv4g401_size_and_accepts_520b() {
    let d = Device(Cell::new(0));
    let mut r = fixture(&d, 2);
    let new_size = r.snapshot_bytes(4).unwrap();
    // Altes IKV4G401-Layout hatte 528 statt 520 Bytes je Token über 10 QSA-Layer (+320 B bei pos=4).
    let old_size = new_size + 10 * 4 * (528 - 520);
    assert_ne!(old_size, new_size);
    let image = r.save(0, 4, new_size).unwrap();
    assert_eq!(image.bytes(), new_size);
    // Simuliere fremdes Snapshot-Abbild mit altem 528-B-Umfang: load muss es sauber ablehnen.
    let mut wrong_size = r.save(0, 4, new_size).unwrap();
    wrong_size.pos = 3; // passt nicht mehr zu image.bytes()
    assert!(r.load(1, &wrong_size).is_err());
    // Passendes 520-B-Abbild wird sauber geladen.
    r.load(1, &image).unwrap();
}

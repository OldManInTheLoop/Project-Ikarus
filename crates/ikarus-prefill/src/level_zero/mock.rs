#![allow(non_snake_case)]
use super::*;
use std::cell::RefCell;
#[derive(Default)]
struct State {
    created: usize,
    destroyed: usize,
    args: Vec<usize>,
    launched: Vec<([u32; 3], Vec<usize>)>,
    fail: bool,
    sync_fail: bool,
    syncs: usize,
}
thread_local! {static STATE:RefCell<State>=RefCell::default();}
pub(super) unsafe fn zeModuleCreate(
    _: Handle,
    _: Handle,
    d: *const ModuleDesc,
    m: *mut Handle,
    _: *mut Handle,
) -> u32 {
    unsafe {
        assert_eq!(((*d).kind, (*d).format), (0x1b, 1));
        assert!((*d).size > 100);
        assert_eq!(std::slice::from_raw_parts((*d).data, 4), b"\x7fELF");
        *m = std::ptr::dangling_mut::<c_void>();
    }
    STATE.with_borrow_mut(|s| s.created += 1);
    0
}
pub(super) unsafe fn zeKernelCreate(_: Handle, d: *const KernelDesc, k: *mut Handle) -> u32 {
    unsafe {
        assert_eq!((*d).kind, 0x1d);
        let name = CStr::from_ptr((*d).name);
        assert!(
            name == c"index_scores"
                || name == c"index_topk"
                || name.to_bytes().starts_with(b"prefill_")
        );
        *k = std::ptr::dangling_mut::<c_void>();
    }
    STATE.with_borrow_mut(|s| s.created += 1);
    0
}
pub(super) unsafe fn zeModuleDestroy(_: Handle) -> u32 {
    STATE.with_borrow_mut(|s| s.destroyed += 1);
    0
}
pub(super) unsafe fn zeKernelDestroy(_: Handle) -> u32 {
    STATE.with_borrow_mut(|s| s.destroyed += 1);
    0
}
pub(super) unsafe fn zeKernelSetGroupSize(_: Handle, x: u32, y: u32, z: u32) -> u32 {
    assert_eq!([x, y, z], [16, 1, 1]);
    0
}
pub(super) unsafe fn zeKernelSetArgumentValue(
    _: Handle,
    i: u32,
    n: usize,
    value: *const c_void,
) -> u32 {
    STATE.with_borrow_mut(|s| {
        if i == 5 {
            assert_eq!(n, size_of::<Handle>());
            assert_eq!(unsafe { *value.cast::<Handle>() as usize }, 4 << 26);
            return;
        }
        assert_eq!(i as usize, s.args.len());
        let arg = if i < 3 {
            assert_eq!(n, size_of::<Handle>());
            unsafe { *value.cast::<Handle>() as usize }
        } else {
            assert_eq!(n, 4);
            unsafe { *value.cast::<u32>() as usize }
        };
        s.args.push(arg);
    });
    0
}
pub(super) unsafe fn zeCommandListAppendLaunchKernel(
    _: Handle,
    _: Handle,
    groups: *const [u32; 3],
    _: Handle,
    _: u32,
    _: *mut Handle,
) -> u32 {
    STATE.with_borrow_mut(|s| {
        s.launched
            .push((unsafe { *groups }, std::mem::take(&mut s.args)));
        if s.fail { 7 } else { 0 }
    })
}
fn buffers(t: Tile) -> [(Handle, usize); 5] {
    std::array::from_fn(|i| (((i + 1) << 26) as Handle, t.bytes()[i]))
}
#[test]
fn dispatch() {
    STATE.with_borrow_mut(|s| *s = State::default());
    let h = std::ptr::dangling_mut::<c_void>();
    let mut pipeline = unsafe { Index::load(h, h) }.unwrap();
    for (first, rows) in [(0, 1), (2044, 11), (262112, 32)] {
        let t = Tile::new(first, rows).unwrap();
        unsafe { pipeline.run(h, t, buffers(t)) }.unwrap();
    }
    drop(pipeline);
    STATE.with_borrow(|s| {
        assert_eq!((s.created, s.destroyed), (4, 4));
        let launches = &s.launched;
        assert_eq!(launches.len(), 5);
        assert_eq!(s.syncs, 5);
        assert_eq!(launches[0].0, [1, 1, 1]);
        assert_eq!(
            launches[1],
            ([33, 3, 1], vec![1 << 26, 2 << 26, 3 << 26, 2044, 11])
        );
        assert_eq!(
            launches[2],
            ([11, 1, 1], vec![3 << 26, 4 << 26, 5 << 26, 2044, 528])
        );
        assert_eq!(launches[3].0, [4096, 8, 1]);
        assert_eq!(launches[4].0, [32, 1, 1]);
    });
}
#[test]
fn reject_before_launch() {
    for (pos, n) in [(0, 0), (0, 33), (262143, 2), (u32::MAX, 1)] {
        assert_eq!(Tile::new(pos, n).unwrap_err(), Failure::Range);
    }
    let t = Tile::new(2044, 11).unwrap();
    for i in 0..5 {
        let mut b = buffers(t);
        b[i].1 -= 1;
        assert_eq!(t.check(&b), Err(Failure::Buffer(i)));
    }
    let mut b = buffers(t);
    b[3].0 = b[2].0;
    assert_eq!(t.check(&b), Err(Failure::Buffer(3)));
}
#[test]
fn stops_on_error() {
    STATE.with_borrow_mut(|s| {
        *s = State {
            fail: true,
            ..Default::default()
        }
    });
    let h = std::ptr::dangling_mut::<c_void>();
    let mut pipeline = unsafe { Index::load(h, h) }.unwrap();
    let t = Tile::new(2051, 1).unwrap();
    assert_eq!(
        unsafe { pipeline.run(h, t, buffers(t)) },
        Err(Failure::Driver("launch", 7))
    );
    STATE.with_borrow(|s| assert_eq!(s.launched.len(), 1));
}

pub(super) unsafe fn zeCommandListHostSynchronize(_: Handle, t: u64) -> u32 {
    assert_eq!(t, u64::MAX);
    STATE.with_borrow_mut(|s| {
        s.syncs += 1;
        assert_eq!(s.launched.len(), s.syncs);
        if s.sync_fail { 9 } else { 0 }
    })
}
#[test]
fn no_topk_after_failed_sync() {
    STATE.with_borrow_mut(|s| {
        *s = State {
            sync_fail: true,
            ..Default::default()
        }
    });
    let h = std::ptr::dangling_mut::<c_void>();
    let mut pipeline = unsafe { Index::load(h, h) }.unwrap();
    let t = Tile::new(2051, 1).unwrap();
    assert_eq!(
        unsafe { pipeline.run(h, t, buffers(t)) },
        Err(Failure::Driver("sync", 9))
    );
    STATE.with_borrow(|s| assert_eq!(s.launched.len(), 1));
}

#[test]
fn dense_partial_tile() {
    STATE.with_borrow_mut(|s| *s = State::default());
    let h = std::ptr::dangling_mut::<c_void>();
    let mut d = unsafe { Dense::load(h, h, Format::Q5K) }.unwrap();
    let sizes = Format::Q5K.bytes(13, 2048, 4096).unwrap();
    assert_eq!(sizes, [2048 * 16 * 176, 13 * 4096 * 4, 13 * 2048 * 4]);
    let mut b = std::array::from_fn(|i| (((i + 1) << 26) as Handle, sizes[i]));
    unsafe { d.run(h, 13, 2048, 4096, b) }.unwrap();
    b[0].1 -= 1;
    assert_eq!(
        unsafe { d.run(h, 13, 2048, 4096, b) },
        Err(Failure::Buffer(0))
    );
    assert_eq!(Format::Q6K.bytes(1, 2048, 4095), Err(Failure::Range));
    STATE.with_borrow(|s| {
        assert_eq!(
            s.launched,
            [([2048, 2, 1], vec![1 << 26, 2 << 26, 3 << 26, 4096, 13])]
        )
    });
}

#[test]
fn required_expert_tables() {
    STATE.with_borrow_mut(|s| *s = State::default());
    let h = std::ptr::dangling_mut::<c_void>();
    let mut d = unsafe { Dense::load(h, h, Format::Iq2S) }.unwrap();
    let sizes = Format::Iq2S.bytes(13, 512, 2048).unwrap();
    assert_eq!(sizes[0], 82 * 8 * 512);
    let mut b = std::array::from_fn(|i| {
        (
            ((i + 1) << 26) as Handle,
            if i == 3 { 33920 } else { sizes[i] },
        )
    });
    assert_eq!(
        unsafe { d.run(h, 13, 512, 2048, [b[0], b[1], b[2]]) },
        Err(Failure::Buffer(3))
    );
    unsafe { d.run_expert(h, 13, 512, 2048, b) }.unwrap();
    b[3].1 -= 1;
    assert_eq!(
        unsafe { d.run_expert(h, 13, 512, 2048, b) },
        Err(Failure::Buffer(3))
    );
}

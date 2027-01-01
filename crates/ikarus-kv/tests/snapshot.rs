use ikarus_kv::{
    MAX_CONTEXT, QSA_LAYERS,
    snapshot::{Direction::*, Host, LayerBytes, Plan, TransferError::*},
};
use std::{
    cell::{Cell, RefCell},
    ffi::c_void,
};

#[test]
fn live_lengths_and_tile_boundaries() {
    for (pos, tiles) in [
        (1, 0),
        (3, 0),
        (4, 1),
        (63, 1),
        (64, 1),
        (65, 1),
        (67, 1),
        (68, 2),
        (MAX_CONTEXT, 4096),
    ] {
        let l = LayerBytes::new(pos).unwrap();
        assert_eq!(
            (l.tokens, l.status, l.index_keys),
            (pos * 520, pos * 4, tiles * 8192)
        );
    }
    for pos in [0, MAX_CONTEXT + 1, usize::MAX] {
        assert_eq!(LayerBytes::new(pos), Err(Position))
    }
}

fn host<'a>(data: &mut [u8], quarantine: &'a Cell<bool>) -> Host<'a> {
    Host {
        ptr: data.as_mut_ptr().cast(),
        bytes: data.len(),
        quarantine,
    }
}

#[test]
fn deferred_roundtrip_all_layers_and_extra_regions() {
    let l = LayerBytes::new(68).unwrap();
    let sizes = [13, 17, 23, 29].into_iter().chain(
        [l.tokens, l.status, l.index_keys]
            .into_iter()
            .flat_map(|n| std::iter::repeat_n(n, QSA_LAYERS)),
    );
    let mut device: Vec<Vec<u8>> = sizes
        .enumerate()
        .map(|(i, n)| (0..n + 1).map(|j| (i * 17 + j) as u8).collect())
        .collect();
    let expected = device.clone();
    let regions: Vec<(*const c_void, usize)> = device
        .iter_mut()
        .map(|v| (v.as_mut_ptr().cast_const().cast(), v.len() - 1))
        .collect();
    let packed: Vec<u8> = expected
        .iter()
        .flat_map(|v| &v[..v.len() - 1])
        .copied()
        .collect();
    let plan = Plan::new(&regions, packed.len()).unwrap();
    let mut ram = vec![0; plan.bytes()];
    let q = Cell::new(false);
    let mut resident = false;
    for dir in [Save, Restore] {
        let queue = RefCell::new(Vec::new());
        let h = host(&mut ram, &q);
        let base = h.ptr.addr();
        let mut fences = 0;
        plan.transfer(
            dir,
            h,
            &mut resident,
            |dst, src, n| {
                assert!(q.get());
                queue.borrow_mut().push((dst.addr(), src.addr(), n));
                Ok::<_, ()>(())
            },
            || {
                fences += 1;
                assert!(q.get());
                assert_eq!(queue.borrow().len(), device.len());
                for (i, (dst, src, n)) in queue.borrow_mut().drain(..).enumerate() {
                    let (r, d) = match dir {
                        Save => (dst, src),
                        Restore => (src, dst),
                    };
                    assert_eq!(d, regions[i].0.addr());
                    let off = r - base;
                    let part = &mut ram[off..off + n];
                    match dir {
                        Save => part.copy_from_slice(&device[i][..n]),
                        Restore => device[i][..n].copy_from_slice(part),
                    }
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(fences, 1);
        assert!(!resident && !q.get());
        assert_eq!(ram, packed);
        if dir == Save {
            for v in &mut device {
                let n = v.len() - 1;
                v[..n].fill(0)
            }
        }
    }
    assert_eq!(device, expected);
}

#[test]
fn admission_precedes_submission() {
    let p = std::ptr::dangling::<c_void>();
    for v in [
        &[][..],
        &[(p, 0)],
        &[(std::ptr::null(), 1)],
        &[(std::ptr::without_provenance(usize::MAX), 2)],
    ] {
        assert_eq!(Plan::new(v, 100).unwrap_err(), Shape);
    }
    assert_eq!(
        Plan::new(&[(p, isize::MAX as usize); 3], usize::MAX).unwrap_err(),
        Budget
    );
    let v = [(p, 4); 2];
    assert_eq!(Plan::new(&v, 7).unwrap_err(), Budget);
    let plan = Plan::new(&v, 8).unwrap();
    for n in [7, 9] {
        let q = Cell::new(false);
        let mut resident = false;
        assert_eq!(
            plan.transfer::<()>(
                Restore,
                host(&mut vec![0; n], &q),
                &mut resident,
                |_, _, _| panic!(),
                || panic!()
            ),
            Err(Shape)
        );
        assert!(!resident && !q.get());
    }
}

#[test]
fn partial_submission_drains_and_unknown_completion_blocks_both_owners() {
    let regions = [(std::ptr::dangling::<c_void>(), 1); 3];
    let plan = Plan::new(&regions, 3).unwrap();
    for dir in [Save, Restore] {
        for (fail_at, sync, expected) in [
            (2, Ok(()), Rejected("copy")),
            (2, Err("sync"), Unconfirmed("sync")),
            (4, Err("sync"), Unconfirmed("sync")),
        ] {
            let mut ram = [0; 3];
            let q = Cell::new(false);
            let mut resident = false;
            let mut count = 0;
            let mut fences = 0;
            let result = plan.transfer(
                dir,
                host(&mut ram, &q),
                &mut resident,
                |_, _, _| {
                    count += 1;
                    if count == fail_at {
                        Err("copy")
                    } else {
                        Ok(())
                    }
                },
                || {
                    fences += 1;
                    sync
                },
            );
            assert_eq!(result, Err(expected));
            assert_eq!((count, fences), (fail_at.min(3), 1));
            assert_eq!((resident, q.get()), (sync.is_err(), sync.is_err()));
            if sync.is_err() {
                for (flag, mut blocked) in [(&q, false), (&Cell::new(false), resident)] {
                    assert_eq!(
                        plan.transfer::<()>(
                            dir,
                            host(&mut ram, flag),
                            &mut blocked,
                            |_, _, _| panic!(),
                            || panic!()
                        ),
                        Err(Quarantined)
                    );
                }
            }
        }
    }
}

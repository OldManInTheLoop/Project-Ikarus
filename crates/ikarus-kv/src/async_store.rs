//! Bounded staging for asynchronous Level Zero immediate lists.
//! Keep staging external so a failed wait never frees memory still reachable by the device.
use super::{CopyFn, Ptr, zeCommandListAppendMemoryCopy};
use crate::{Error, GROUP_BYTES, Group, Store, TOP_K};
use std::ffi::c_void;
use std::ptr::{NonNull, null_mut};

type WaitFn = unsafe extern "C" fn(Ptr, u64) -> u32;
unsafe extern "C" {
    fn zeCommandListHostSynchronize(list: Ptr, timeout: u64) -> u32;
}

/// External resources are borrowed by contract. No list, context or allocation is destroyed here.
pub struct AsyncStore {
    list: NonNull<c_void>,
    device: NonNull<c_void>,
    staging: NonNull<c_void>,
    count: usize,
    copy: CopyFn,
    wait: WaitFn,
    healthy: bool,
}
impl AsyncStore {
    /// Pinned bytes for the largest possible tile, excluding the device allocation.
    pub fn staging_bytes(device_bytes: usize) -> usize {
        (device_bytes / GROUP_BYTES).min(TOP_K) * GROUP_BYTES
    }
    /// # Safety
    /// Supply an exclusive asynchronous immediate copy list, dedicated device buffer and
    /// disjoint CPU-writable pinned staging allocation in one live context. Sizes must be
    /// accurate. Keep all three alive and exclusive until the store is dropped AND the
    /// queue is known idle. On any driver error quarantine them until independent recovery.
    /// All readers must finish inside the Pool::visit callback, before future slot reuse.
    pub unsafe fn new(
        list: Ptr,
        device: Ptr,
        bytes: usize,
        staging: Ptr,
        staging_bytes: usize,
    ) -> Result<Self, Error> {
        let count = bytes / GROUP_BYTES;
        let need = Self::staging_bytes(bytes);
        if count == 0
            || staging_bytes < need
            || !(device as usize).is_multiple_of(64)
            || !(staging as usize).is_multiple_of(64)
            || (device as usize).checked_add(bytes).is_none()
            || (staging as usize).checked_add(need).is_none()
        {
            return Err(Error::Budget);
        }
        Ok(Self {
            list: NonNull::new(list).ok_or(Error::Transfer)?,
            device: NonNull::new(device).ok_or(Error::Transfer)?,
            staging: NonNull::new(staging).ok_or(Error::Transfer)?,
            count,
            copy: zeCommandListAppendMemoryCopy,
            wait: zeCommandListHostSynchronize,
            healthy: true,
        })
    }
    pub fn address(&self, slot: usize) -> Result<Ptr, Error> {
        if !self.healthy {
            return Err(Error::Transfer);
        }
        if slot >= self.count {
            return Err(Error::Budget);
        }
        Ok(self.device.as_ptr().wrapping_byte_add(slot * GROUP_BYTES))
    }
}
impl Store for AsyncStore {
    fn capacity(&self) -> usize {
        self.count
    }
    fn ready(&self) -> bool {
        self.healthy
    }
    fn upload(&mut self, slot: usize, g: &Group) -> Result<(), Error> {
        self.upload_batch(&[(slot, g)])
    }
    fn upload_batch(&mut self, entries: &[(usize, &Group)]) -> Result<(), Error> {
        if !self.healthy {
            return Err(Error::Transfer);
        }
        let n = entries.len();
        if n == 0 {
            return Ok(());
        }
        if n > self.count.min(TOP_K) {
            return Err(Error::Budget);
        }
        // Sort indices only. The consumer's original attention order remains unchanged.
        let mut indices = [0usize; TOP_K];
        let order = &mut indices[..n];
        for (i, x) in order.iter_mut().enumerate() {
            *x = i;
        }
        order.sort_unstable_by_key(|&i| entries[i].0);
        if entries[order[n - 1]].0 >= self.count
            || order.windows(2).any(|p| entries[p[0]].0 == entries[p[1]].0)
        {
            return Err(Error::Budget);
        }
        for (i, &index) in order.iter().enumerate() {
            // SAFETY: exactly n disjoint staging blocks, available only when the prior wait succeeded.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    entries[index].1.bytes().as_ptr(),
                    self.staging.as_ptr().cast::<u8>().add(i * GROUP_BYTES),
                    GROUP_BYTES,
                );
            }
        }
        // Fail closed even if submission fails after one or more accepted commands.
        self.healthy = false;
        let mut first = 0;
        while first < n {
            let slot = entries[order[first]].0;
            let mut end = first + 1;
            while end < n && entries[order[end]].0 == slot + (end - first) {
                end += 1;
            }
            let dst = self.device.as_ptr().wrapping_byte_add(slot * GROUP_BYTES);
            let src = self.staging.as_ptr().wrapping_byte_add(first * GROUP_BYTES);
            // SAFETY: validated nonoverlapping spans. Staging stays live through all commands.
            let rc = unsafe {
                (self.copy)(
                    self.list.as_ptr(),
                    dst,
                    src,
                    (end - first) * GROUP_BYTES,
                    null_mut(),
                    0,
                    null_mut(),
                )
            };
            if rc != 0 {
                // SAFETY: the list remains live even on a partial submit. Always attempt to drain.
                unsafe {
                    (self.wait)(self.list.as_ptr(), u64::MAX);
                }
                return Err(Error::Transfer);
            }
            first = end;
        }
        // SAFETY: all queued copies share this dedicated immediate list.
        if unsafe { (self.wait)(self.list.as_ptr(), u64::MAX) } != 0 {
            return Err(Error::Transfer);
        }
        self.healthy = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DIM, Pool, Sequence, Token};
    #[derive(Default)]
    struct Fake {
        pending: Vec<(Ptr, *const c_void, usize)>,
        calls: usize,
        waits: usize,
        fail_at: usize,
        reject_wait: bool,
    }
    unsafe extern "C" fn submit(
        list: Ptr,
        dst: Ptr,
        src: *const c_void,
        size: usize,
        _: Ptr,
        _: u32,
        _: *mut Ptr,
    ) -> u32 {
        // SAFETY: test binds a unique live Fake to this command-list handle.
        let f = unsafe { &mut *list.cast::<Fake>() };
        f.calls += 1;
        if f.calls == f.fail_at {
            return 1;
        }
        f.pending.push((dst, src, size));
        0
    }
    unsafe extern "C" fn wait(list: Ptr, _: u64) -> u32 {
        // SAFETY: test binds a live Fake with allocation-backed source and destination ranges.
        let f = unsafe { &mut *list.cast::<Fake>() };
        f.waits += 1;
        if f.reject_wait {
            return 1;
        }
        for (d, s, n) in f.pending.drain(..) {
            // SAFETY: mock allocations are disjoint and sized by the adapter.
            unsafe {
                std::ptr::copy_nonoverlapping(s.cast::<u8>(), d.cast::<u8>(), n);
            }
        }
        0
    }
    // Borrow buffers and mock list only during the test closure.
    fn harness(mut f: Fake, run: impl FnOnce(AsyncStore)) -> (Fake, Vec<Group>) {
        let mut dest = vec![Group([0; GROUP_BYTES]); 4];
        let mut stage = dest.clone();
        let mut d = AsyncStore {
            list: NonNull::from(&mut f).cast(),
            device: NonNull::new(dest.as_mut_ptr().cast()).unwrap(),
            staging: NonNull::new(stage.as_mut_ptr().cast()).unwrap(),
            count: 4,
            copy: submit,
            wait,
            healthy: true,
        };
        assert_eq!(
            d.upload_batch(&[(0, &Group([1; GROUP_BYTES])), (0, &Group([1; GROUP_BYTES]))]),
            Err(Error::Budget)
        );
        assert_eq!(d.upload(4, &Group([0; GROUP_BYTES])), Err(Error::Budget));
        run(d);
        // Simulate independent teardown after a failed wait; never retain dangling requests.
        f.pending.clear();
        (f, dest)
    }
    #[test]
    fn full_selection_is_one_transfer() {
        let mut f = Fake::default();
        let mut dest = vec![Group([0; GROUP_BYTES]); TOP_K];
        let mut stage = dest.clone();
        let bytes = TOP_K * GROUP_BYTES;
        assert_eq!(AsyncStore::staging_bytes(usize::MAX), bytes);
        assert_eq!(AsyncStore::staging_bytes(GROUP_BYTES - 1), 0);
        // Dedicated test buffers outlive the mocked device queue.
        let store = AsyncStore {
            list: NonNull::from(&mut f).cast(),
            device: NonNull::new(dest.as_mut_ptr().cast()).unwrap(),
            staging: NonNull::new(stage.as_mut_ptr().cast()).unwrap(),
            count: TOP_K,
            copy: submit,
            wait,
            healthy: true,
        };
        let mut pool = Pool::new(store).unwrap();
        let mut s = Sequence::new(2048, usize::MAX, ()).unwrap();
        let mut batch = s.begin(s.generation(), 0, 2048).unwrap();
        for i in 0..2048 {
            let t = Token::encode(&[[i as f32; DIM]; 2], &[[1.; DIM]; 2]).unwrap();
            batch.append(3, i, &t).unwrap();
        }
        let ids: Vec<_> = (0..512).rev().collect();
        let v = batch.select(3, 2047, &ids).unwrap();
        for _ in 0..2 {
            pool.visit(&v, |d, slots| {
                for ((g, _, expected), slot) in v.groups().zip(slots) {
                    assert_eq!(g, slot.group);
                    // SAFETY: mock completed before callback, address points to one complete slot.
                    let actual = unsafe { &*d.address(slot.slot)?.cast::<Group>() };
                    assert_eq!(actual, expected);
                }
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(pool.stats().hits, 512);
        assert_eq!(pool.stats().uploads, 512);
        assert_eq!((f.calls, f.waits), (1, 1));
    }

    #[test]
    fn split_spans_one_wait() {
        let (f, d) = harness(Fake::default(), |mut store| {
            store
                .upload_batch(&[
                    (3, &Group([3; GROUP_BYTES])),
                    (1, &Group([1; GROUP_BYTES])),
                    (0, &Group([9; GROUP_BYTES])),
                ])
                .unwrap();
        });
        assert_eq!((f.calls, f.waits), (2, 1));
        for (g, value) in d.iter().zip([9, 1, 0, 3]) {
            assert_eq!(g.bytes(), &[value; GROUP_BYTES]);
        }
    }
    #[test]
    fn partial_submit_quarantines() {
        let (f, _) = harness(
            Fake {
                fail_at: 2,
                ..Fake::default()
            },
            |mut store| {
                assert_eq!(
                    store.upload_batch(&[
                        (0, &Group([9; GROUP_BYTES])),
                        (2, &Group([3; GROUP_BYTES]))
                    ]),
                    Err(Error::Transfer)
                );
                assert_eq!(
                    store.upload(1, &Group([1; GROUP_BYTES])),
                    Err(Error::Transfer)
                );
                assert!(!store.ready());
            },
        );
        assert_eq!((f.calls, f.waits), (2, 1));
    }
    #[test]
    fn failed_wait_blocks_all_reads() {
        let (f, _) = harness(
            Fake {
                reject_wait: true,
                ..Fake::default()
            },
            |store| {
                let mut pool = Pool::new(store).unwrap();
                let mut s = Sequence::new(16, usize::MAX, ()).unwrap();
                let mut b = s.begin(s.generation(), 0, 16).unwrap();
                let t = Token::encode(&[[0.; DIM]; 2], &[[1.; DIM]; 2]).unwrap();
                for pos in 0..16 {
                    b.append(3, pos, &t).unwrap();
                }
                let v = b.select(3, 15, &[2, 1, 3, 0]).unwrap();
                for _ in 0..2 {
                    assert_eq!(
                        pool.visit(&v, |_, _| panic!("premature publication")),
                        Err(Error::Transfer)
                    );
                }
            },
        );
        assert_eq!((f.calls, f.waits), (1, 1));
    }
}

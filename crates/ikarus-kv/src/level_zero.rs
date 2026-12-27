//! Synchronous Level Zero reference path. No context, list or allocation ownership.
use crate::{Error, GROUP_BYTES, Group, Store};
use std::{
    ffi::c_void,
    ptr::{NonNull, null_mut},
};

type Ptr = *mut c_void;
type CopyFn = unsafe extern "C" fn(Ptr, Ptr, *const c_void, usize, Ptr, u32, *mut Ptr) -> u32;

// ze_api.h: synchronous immediate list, no signal or wait events.
#[link(name = "ze_loader")]
unsafe extern "C" {
    fn zeCommandListAppendMemoryCopy(
        list: Ptr,
        dst: Ptr,
        src: *const c_void,
        len: usize,
        signal: Ptr,
        wait_count: u32,
        wait: *mut Ptr,
    ) -> u32;
}

/// Use an existing allocation in the shared device context, never initialize another device.
pub struct DeviceStore {
    list: NonNull<c_void>,
    base: NonNull<c_void>,
    count: usize,
    copy: CopyFn,
}
impl DeviceStore {
    /// # Safety
    /// The caller must provide a dedicated, **synchronous immediate** command list
    /// (ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS) and an exclusive device allocation of
    /// at least bytes bytes in the same context. Both must outlive this store.
    /// No other writer may use the allocation. All readers must finish before
    /// returning from Pool::visit's callback. The driver must support host pointers.
    pub unsafe fn new(list: Ptr, base: Ptr, bytes: usize) -> Result<Self, Error> {
        if bytes < GROUP_BYTES
            || !(base as usize).is_multiple_of(64)
            || (base as usize).checked_add(bytes).is_none()
        {
            return Err(Error::Budget);
        }
        Ok(Self {
            list: NonNull::new(list).ok_or(Error::Transfer)?,
            base: NonNull::new(base).ok_or(Error::Transfer)?,
            count: bytes / GROUP_BYTES,
            copy: zeCommandListAppendMemoryCopy,
        })
    }

    /// Device address for a selected slot. Do not retain after the callback.
    pub fn address(&self, slot: usize) -> Result<Ptr, Error> {
        if slot >= self.count {
            return Err(Error::Budget);
        }
        Ok(self.base.as_ptr().wrapping_byte_add(slot * GROUP_BYTES))
    }

    /// Read back one resident copy for parity checks. Do not expose an unwritten device slot.
    ///
    /// # Safety
    /// The slot must have been successfully uploaded and all prior writes completed.
    pub unsafe fn readback(&self, slot: usize) -> Result<Group, Error> {
        let mut group = Group([0; GROUP_BYTES]);
        let src = self.address(slot)?;
        // SAFETY: constructor contract, initialized slot, writable local block, synchronous return.
        unsafe {
            self.transfer(group.0.as_mut_ptr().cast(), src)?;
        }
        Ok(group)
    }

    unsafe fn transfer(&self, dst: Ptr, src: *const c_void) -> Result<(), Error> {
        // SAFETY: both ranges are live and non-overlapping for exactly GROUP_BYTES.
        let status = unsafe {
            (self.copy)(
                self.list.as_ptr(),
                dst,
                src,
                GROUP_BYTES,
                null_mut(),
                0,
                null_mut(),
            )
        };
        if status != 0 {
            return Err(Error::Transfer);
        }
        Ok(())
    }
}
impl Store for DeviceStore {
    fn capacity(&self) -> usize {
        self.count
    }
    fn upload(&mut self, slot: usize, group: &Group) -> Result<(), Error> {
        let dst = self.address(slot)?;
        // SAFETY: slot checked, exclusively borrowed destination, synchronous list.
        unsafe { self.transfer(dst, group.bytes().as_ptr().cast()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Mock the exact C signature. No driver call or GPU initialization.
    unsafe extern "C" fn copy(
        _: Ptr,
        dst: Ptr,
        src: *const c_void,
        n: usize,
        signal: Ptr,
        count: u32,
        wait: *mut Ptr,
    ) -> u32 {
        if n != GROUP_BYTES || !signal.is_null() || count != 0 || !wait.is_null() {
            return 1;
        }
        // SAFETY: mock storage and caller buffers are distinct live Group objects.
        unsafe {
            std::ptr::copy_nonoverlapping(src.cast::<u8>(), dst.cast::<u8>(), n);
        }
        0
    }

    #[test]
    fn synchronous_abi_and_guards() {
        let mut buf = [Group([7; GROUP_BYTES]), Group([9; GROUP_BYTES])];
        let mut d = DeviceStore {
            list: NonNull::dangling(),
            base: NonNull::new(buf.as_mut_ptr().cast()).unwrap(),
            count: 2,
            copy,
        };
        let g = Group([0x9a; GROUP_BYTES]);
        assert_eq!(d.upload(2, &g), Err(Error::Budget));
        d.upload(1, &g).unwrap();
        // SAFETY: the preceding mock upload initialized slot 1.
        let got = unsafe { d.readback(1) }.unwrap();
        assert_eq!(got, g);
        assert_eq!(buf[0].bytes(), &[7; GROUP_BYTES]);
        assert_eq!(buf[1], g);
    }
}

// The optional async path uses the same loader and context as the synchronous oracle.
#[path = "async_store.rs"]
mod async_store;
pub use async_store::AsyncStore;

//! Reserve the address range once, map only the live prefix.
use super::*;

pub struct Prefix<'d> {
    device: &'d Device,
    vm: VirtualMem,
    mapped: usize,
}

fn aligned(n: usize, page: usize) -> Result<usize> {
    n.checked_next_multiple_of(page).ok_or(ZeError {
        call: "prefix alignment",
        code: 1,
    })
}

impl<'d> Prefix<'d> {
    pub fn new(device: &'d Device, capacity: usize) -> Result<Self> {
        let mut page = 0;
        ze!(zeVirtualMemQueryPageSize(
            device.ctx, device.dev, capacity, &mut page
        ))?;
        if page == 0 || capacity == 0 {
            return Err(ZeError {
                call: "prefix page",
                code: 1,
            });
        }
        let size = aligned(capacity, page)?;
        let mut ptr = std::ptr::null_mut();
        ze!(zeVirtualMemReserve(
            device.ctx,
            std::ptr::null(),
            size,
            &mut ptr
        ))?;
        let vm = VirtualMem {
            ctx: device.ctx,
            ptr,
            size,
            page,
            maps: std::sync::Mutex::new(Vec::new()),
        };
        Ok(Self {
            device,
            vm,
            mapped: 0,
        })
    }
    pub fn ptr(&self) -> *mut c_void {
        self.vm.ptr
    }
    pub fn capacity(&self) -> usize {
        self.vm.size
    }
    pub fn mapped(&self) -> usize {
        self.mapped
    }
    pub fn additional(&self, n: usize) -> Result<usize> {
        if n > self.vm.size {
            return Err(ZeError {
                call: "prefix capacity",
                code: 1,
            });
        }
        Ok(aligned(n, self.vm.page)?.saturating_sub(self.mapped))
    }
    pub fn extend(&mut self, n: usize) -> Result<()> {
        let len = self.additional(n)?;
        if len == 0 {
            return Ok(());
        }
        let mut desc = ze_physical_mem_desc_t {
            stype: ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC,
            p_next: std::ptr::null(),
            flags: 0,
            size: len,
        };
        let mut phys = std::ptr::null_mut();
        ze!(zePhysicalMemCreate(
            self.device.ctx,
            self.device.dev,
            &mut desc,
            &mut phys
        ))?;
        let at = self.vm.ptr.wrapping_byte_add(self.mapped);
        if let Err(err) = ze!(zeVirtualMemMap(self.device.ctx, at, len, phys, 0, 1)) {
            unsafe {
                zePhysicalMemDestroy(self.device.ctx, phys);
            }
            return Err(err);
        }
        self.vm.maps.get_mut().unwrap().push(VmPart {
            off: self.mapped,
            len,
            phys,
            releasable: true,
        });
        self.mapped += len;
        Ok(())
    }
    /// # Safety
    /// All commands using the discarded suffix must have completed.
    pub unsafe fn trim(&mut self, keep: usize) -> Result<()> {
        if keep >= self.mapped {
            return Ok(());
        }
        let released = unsafe { self.vm.release(keep, self.mapped - keep)? };
        self.mapped -= released;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_pages() {
        for page in [65536, 2097152] {
            assert_eq!(aligned(0, page).unwrap(), 0);
            assert_eq!(aligned(page, page).unwrap(), page);
            assert_eq!(aligned(page + 1, page).unwrap(), 2 * page);
            assert!(aligned(usize::MAX, page).is_err());
        }
    }
}

//! Native modules on a caller-owned immediate list with explicit completion.
use std::{
    ffi::{CStr, c_char, c_void},
    ptr::{null, null_mut},
};
pub type Handle = *mut c_void;
#[derive(Debug, PartialEq, Eq)]
pub enum Failure {
    Range,
    Buffer(usize),
    Driver(&'static str, u32),
}
type Result<T> = std::result::Result<T, Failure>;

#[derive(Debug, Clone, Copy)]
pub struct Tile {
    first: u32,
    rows: u32,
    stride: u32,
}
impl Tile {
    pub fn new(first: u32, rows: u32) -> Result<Self> {
        if !(1..=32).contains(&rows) || first > crate::MAX_TOKENS as u32 - rows {
            return Err(Failure::Range);
        }
        Ok(Self {
            first,
            rows,
            stride: ((first + rows) / 4).next_multiple_of(16),
        })
    }
    /// Required bytes in order: keys, queries, scores, IDs, counts.
    pub fn bytes(self) -> [usize; 5] {
        let r = self.rows as usize;
        let s = self.stride as usize;
        if s <= 512 {
            [0, 0, 4, r * 512 * 4, r * 4]
        } else {
            [s * 128 * 4, r * 512 * 4, r * s * 4, r * 512 * 4, r * 4]
        }
    }
    fn check(self, b: &[(Handle, usize); 5]) -> Result<()> {
        let mut ranges = [0..0, 0..0, 0..0, 0..0, 0..0];
        for (i, n) in self.bytes().into_iter().enumerate() {
            if n == 0 {
                continue;
            }
            let start = b[i].0 as usize;
            let end = start.checked_add(n).ok_or(Failure::Buffer(i))?;
            if start == 0
                || !start.is_multiple_of(4)
                || b[i].1 < n
                || ranges[..i].iter().any(|r| start < r.end && r.start < end)
            {
                return Err(Failure::Buffer(i));
            }
            ranges[i] = start..end;
        }
        Ok(())
    }
}
#[repr(C)]
struct ModuleDesc {
    kind: u32,
    next: Handle,
    format: u32,
    size: usize,
    data: *const u8,
    flags: *const c_char,
    constants: Handle,
}
#[repr(C)]
struct KernelDesc {
    kind: u32,
    next: Handle,
    flags: u32,
    name: *const c_char,
}
#[cfg(not(test))]
#[link(name = "ze_loader")]
unsafe extern "C" {
    fn zeModuleCreate(
        c: Handle,
        d: Handle,
        desc: *const ModuleDesc,
        out: *mut Handle,
        log: *mut Handle,
    ) -> u32;
    fn zeModuleDestroy(m: Handle) -> u32;
    fn zeKernelCreate(m: Handle, desc: *const KernelDesc, out: *mut Handle) -> u32;
    fn zeKernelDestroy(k: Handle) -> u32;
    fn zeKernelSetGroupSize(k: Handle, x: u32, y: u32, z: u32) -> u32;
    fn zeKernelSetArgumentValue(k: Handle, i: u32, n: usize, value: *const c_void) -> u32;
    fn zeCommandListHostSynchronize(list: Handle, timeout: u64) -> u32;
    fn zeCommandListAppendLaunchKernel(
        list: Handle,
        k: Handle,
        groups: *const [u32; 3],
        signal: Handle,
        n: u32,
        wait: *mut Handle,
    ) -> u32;
}
#[cfg(test)]
mod mock;
#[cfg(test)]
use mock::*;
fn check(op: &'static str, status: u32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Failure::Driver(op, status))
    }
}
struct Kernel {
    module: Handle,
    k: Handle,
}
impl Drop for Kernel {
    fn drop(&mut self) {
        // SAFETY: only successfully created handles are retained, launches are synchronous.
        unsafe {
            if !self.k.is_null() {
                zeKernelDestroy(self.k);
            }
            if !self.module.is_null() {
                zeModuleDestroy(self.module);
            }
        }
    }
}
impl Kernel {
    unsafe fn load(c: Handle, d: Handle, bin: &'static [u8], name: &CStr) -> Result<Self> {
        let module = ModuleDesc {
            kind: 0x1b,
            next: null_mut(),
            format: 1,
            size: bin.len(),
            data: bin.as_ptr(),
            flags: null(),
            constants: null_mut(),
        };
        let kernel = KernelDesc {
            kind: 0x1d,
            next: null_mut(),
            flags: 0,
            name: name.as_ptr(),
        };
        let mut m = null_mut();
        let mut k = null_mut();
        // SAFETY: caller supplies live matching context and device. Descriptors live through each call.
        unsafe {
            check("module", zeModuleCreate(c, d, &module, &mut m, null_mut()))?;
            let mut owner = Self {
                module: m,
                k: null_mut(),
            };
            check("kernel", zeKernelCreate(m, &kernel, &mut k))?;
            owner.k = k;
            check(
                "size",
                zeKernelSetGroupSize(k, if name == c"prefill_gdn" { 128 } else { 16 }, 1, 1),
            )?;
            Ok(owner)
        }
    }
    unsafe fn launch(
        &mut self,
        list: Handle,
        ptrs: [Handle; 3],
        args: [u32; 2],
        groups: [u32; 3],
    ) -> Result<()> {
        // SAFETY: Level Zero copies each argument value. Buffers live through synchronous dispatch.
        unsafe {
            for (i, p) in ptrs.iter().enumerate() {
                check(
                    "pointer",
                    zeKernelSetArgumentValue(
                        self.k,
                        i as u32,
                        size_of::<Handle>(),
                        std::ptr::from_ref(p).cast(),
                    ),
                )?;
            }
            for (i, v) in args.iter().enumerate() {
                check(
                    "scalar",
                    zeKernelSetArgumentValue(self.k, 3 + i as u32, 4, std::ptr::from_ref(v).cast()),
                )?;
            }
            check(
                "launch",
                zeCommandListAppendLaunchKernel(list, self.k, &groups, null_mut(), 0, null_mut()),
            )?;
            // Shared ikarus-l0 lists are asynchronous. Never consume unfinished scores.
            check("sync", zeCommandListHostSynchronize(list, u64::MAX))
        }
    }
}
pub struct Index {
    scores: Kernel,
    topk: Kernel,
}
impl Index {
    /// # Safety
    /// The device and context must match and stay live until this object is dropped.
    pub unsafe fn load(context: Handle, device: Handle) -> Result<Self> {
        if context.is_null() || device.is_null() {
            return Err(Failure::Range);
        }
        // SAFETY: caller guarantees device and context lifetime.
        unsafe {
            Ok(Self {
                scores: Kernel::load(
                    context,
                    device,
                    include_bytes!(concat!(env!("OUT_DIR"), "/index.bin")),
                    c"index_scores",
                )?,
                topk: Kernel::load(
                    context,
                    device,
                    include_bytes!(concat!(env!("OUT_DIR"), "/topk.bin")),
                    c"index_topk",
                )?,
            })
        }
    }
    /// # Safety
    /// Use an exclusive idle immediate compute list in the same context.
    /// After a sync error, retire the list and keep resources alive until safe teardown.
    /// Provide live device buffers of the specified sizes in Tile::bytes order.
    /// Initialize K and Q including padding. No concurrent access during dispatch.
    /// On error discard all outputs. Validate every count before reading IDs.
    pub unsafe fn run(&mut self, list: Handle, t: Tile, b: [(Handle, usize); 5]) -> Result<()> {
        if list.is_null() {
            return Err(Failure::Range);
        }
        t.check(&b)?;
        // SAFETY: ranges checked and caller guarantees allocation and list validity.
        unsafe {
            if t.stride > 512 {
                self.scores.launch(
                    list,
                    [b[0].0, b[1].0, b[2].0],
                    [t.first, t.rows],
                    [t.stride / 16, t.rows.div_ceil(4), 1],
                )?;
            }
            self.topk.launch(
                list,
                [b[2].0, b[3].0, b[4].0],
                [t.first, t.stride],
                [t.rows, 1, 1],
            )
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Format {
    F32,
    Bf16,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    Iq4Xs,
    Iq1M,
    Iq2Xxs,
    Iq2Xs,
    Iq2S,
    Iq3Xxs,
    Iq3S,
}
impl Format {
    fn spec(self) -> (&'static CStr, usize, usize) {
        match self {
            Self::F32 => (c"prefill_fp32", 1, 4),
            Self::Bf16 => (c"prefill_bf16", 1, 2),
            Self::Q8_0 => (c"prefill_q8", 32, 34),
            Self::Q4K => (c"prefill_q4", 256, 144),
            Self::Q5K => (c"prefill_q5", 256, 176),
            Self::Q6K => (c"prefill_q6", 256, 210),
            Self::Iq1M => (c"prefill_iq1m", 256, 56),
            Self::Iq2Xxs => (c"prefill_iq2xxs", 256, 66),
            Self::Iq2Xs => (c"prefill_iq2xs", 256, 74),
            Self::Iq2S => (c"prefill_iq2s", 256, 82),
            Self::Iq3Xxs => (c"prefill_iq3xxs", 256, 98),
            Self::Iq3S => (c"prefill_iq3s", 256, 110),
            Self::Iq4Xs => (c"prefill_iq4", 256, 136),
        }
    }
    pub fn needs_tables(self) -> bool {
        matches!(
            self,
            Self::Iq1M | Self::Iq2Xxs | Self::Iq2Xs | Self::Iq2S | Self::Iq3Xxs | Self::Iq3S
        )
    }
    /// W[N,K] in GGUF storage, X[M,K] and Y[M,N] in FP32.
    pub fn bytes(self, m: u32, n: u32, k: u32) -> Result<[usize; 3]> {
        let (_, block, len) = self.spec();
        if !(1..=262144).contains(&m)
            || !(1..=248320).contains(&n)
            || !(1..=8192).contains(&k)
            || !(k as usize).is_multiple_of(block)
        {
            return Err(Failure::Range);
        }
        let (m, n, k) = (m as usize, n as usize, k as usize);
        Ok([n * (k / block) * len, m * k * 4, m * n * 4])
    }
}
pub struct Dense {
    format: Format,
    kernel: Kernel,
}
impl Dense {
    /// # Safety
    /// The matching device and context must remain live until drop.
    pub unsafe fn load(context: Handle, device: Handle, format: Format) -> Result<Self> {
        if context.is_null() || device.is_null() {
            return Err(Failure::Range);
        }
        let kernel = unsafe {
            Kernel::load(
                context,
                device,
                include_bytes!(concat!(env!("OUT_DIR"), "/dense.bin")),
                format.spec().0,
            )
        }?;
        Ok(Self { format, kernel })
    }
    /// # Safety
    /// Exclusive idle immediate compute list and three live device allocations in
    /// the same context, W and X initialized. Retire resources on sync failure.
    pub unsafe fn run(
        &mut self,
        list: Handle,
        m: u32,
        n: u32,
        k: u32,
        b: [(Handle, usize); 3],
    ) -> Result<()> {
        if self.format.needs_tables() {
            return Err(Failure::Buffer(3));
        }
        unsafe { self.dispatch(list, m, n, k, b) }
    }
    /// # Safety
    /// Same constraints as run. Buffer 3 must contain the immutable 33920-byte
    /// lookup table from ikarus_decode::pack_iq_tables_le in the same context.
    pub unsafe fn run_expert(
        &mut self,
        list: Handle,
        m: u32,
        n: u32,
        k: u32,
        b: [(Handle, usize); 4],
    ) -> Result<()> {
        if !self.format.needs_tables() {
            return Err(Failure::Range);
        }
        let (ptr, size) = b[3];
        let start = ptr as usize;
        let end = start.checked_add(33920).ok_or(Failure::Buffer(3))?;
        if ptr.is_null()
            || size < 33920
            || !start.is_multiple_of(4)
            || b[..3]
                .iter()
                .any(|&(p, len)| start < (p as usize).saturating_add(len) && (p as usize) < end)
        {
            return Err(Failure::Buffer(3));
        }
        unsafe {
            check(
                "lookup",
                zeKernelSetArgumentValue(
                    self.kernel.k,
                    5,
                    size_of::<Handle>(),
                    std::ptr::from_ref(&ptr).cast(),
                ),
            )?;
            self.dispatch(list, m, n, k, [b[0], b[1], b[2]])
        }
    }
    unsafe fn dispatch(
        &mut self,
        list: Handle,
        m: u32,
        n: u32,
        k: u32,
        b: [(Handle, usize); 3],
    ) -> Result<()> {
        if list.is_null() {
            return Err(Failure::Range);
        }
        let sizes = self.format.bytes(m, n, k)?;
        for (i, &(p, size)) in b.iter().enumerate() {
            let start = p as usize;
            let end = start.checked_add(sizes[i]).ok_or(Failure::Buffer(i))?;
            if p.is_null()
                || !start.is_multiple_of(4)
                || size < sizes[i]
                || (0..i).any(|j| start < b[j].0 as usize + sizes[j] && (b[j].0 as usize) < end)
            {
                return Err(Failure::Buffer(i));
            }
        }
        unsafe {
            self.kernel
                .launch(list, b.map(|v| v.0), [k, m], [n, m.div_ceil(8), 1])
        }
    }
}

pub struct Gdn(Kernel);
impl Gdn {
    /// # Safety
    /// Context and matching device must remain live until drop.
    pub unsafe fn load(context: Handle, device: Handle) -> Result<Self> {
        if context.is_null() || device.is_null() {
            return Err(Failure::Range);
        }
        Ok(Self(unsafe {
            Kernel::load(
                context,
                device,
                include_bytes!(concat!(env!("OUT_DIR"), "/gdn.bin")),
                c"prefill_gdn",
            )?
        }))
    }
    /// # Safety
    /// Exclusive, idle immediate compute list. Valid non-aliasing device buffers:
    /// mutable FP32 state, initialized packed rows, writable output. On error
    /// discard pending state and retire resources after completion.
    pub unsafe fn run(&mut self, list: Handle, rows: u32, b: [(Handle, usize); 3]) -> Result<()> {
        if list.is_null() || !(1..=32).contains(&rows) {
            return Err(Failure::Range);
        }
        let sizes = [
            524288 * 4,
            rows as usize * 8256 * 4,
            rows as usize * 4096 * 4,
        ];
        for (i, &(ptr, n)) in b.iter().enumerate() {
            let start = ptr as usize;
            let end = start.checked_add(sizes[i]).ok_or(Failure::Buffer(i))?;
            if ptr.is_null()
                || !start.is_multiple_of(4)
                || n < sizes[i]
                || (0..i).any(|j| start < b[j].0 as usize + sizes[j] && (b[j].0 as usize) < end)
            {
                return Err(Failure::Buffer(i));
            }
        }
        unsafe {
            self.0
                .launch(list, b.map(|p| p.0), [rows, 8256], [8, 32, 1])
        }
    }
}

pub struct Qsa(Kernel);
impl Qsa {
    /// # Safety
    /// Context and matching device must remain live until drop.
    pub unsafe fn load(context: Handle, device: Handle) -> Result<Self> {
        if context.is_null() || device.is_null() {
            return Err(Failure::Range);
        }
        Ok(Self(unsafe {
            Kernel::load(
                context,
                device,
                include_bytes!(concat!(env!("OUT_DIR"), "/qsa.bin")),
                c"prefill_qsa",
            )?
        }))
    }
    /// # Safety
    /// Exclusive, idle immediate compute list. Valid non-aliasing device buffers:
    /// FP32 query/gate, IKV4G401 rows with a u32 token count in 1..=(stride-4)/528, writable output. On error
    /// discard pending state and retire resources after completion.
    pub unsafe fn run(
        &mut self,
        list: Handle,
        rows: u32,
        stride: u32,
        b: [(Handle, usize); 3],
    ) -> Result<()> {
        if list.is_null()
            || !(1..=32).contains(&rows)
            || !(532..=4 + 2051 * 528).contains(&stride)
            || !(stride - 4).is_multiple_of(528)
        {
            return Err(Failure::Range);
        }
        let sizes = [
            rows as usize * 8192 * 4,
            rows as usize * stride as usize,
            rows as usize * 4096 * 4,
        ];
        for (i, &(ptr, n)) in b.iter().enumerate() {
            let start = ptr as usize;
            let end = start.checked_add(sizes[i]).ok_or(Failure::Buffer(i))?;
            if ptr.is_null()
                || !start.is_multiple_of(4)
                || n < sizes[i]
                || (0..i).any(|j| start < b[j].0 as usize + sizes[j] && (b[j].0 as usize) < end)
            {
                return Err(Failure::Buffer(i));
            }
        }
        unsafe {
            self.0
                .launch(list, b.map(|p| p.0), [rows, stride], [16, rows, 1])
        }
    }
}

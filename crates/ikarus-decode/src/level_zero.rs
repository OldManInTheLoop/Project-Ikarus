//! Level-Zero-Adapter für `ikarus-decode` (gemeinsamer Gerätekontext gemäß #26, 0 ms Runtime-JIT).
//!
//! Entwurfsprinzipien:
//! - Besitzt keinen eigenen Device-/Context-Handle, sondern borgt den gemeinsamen Kontext.
//! - Lädt `DECODE_OPS_ZEBIN` über `zeModuleCreate` (`ZE_MODULE_FORMAT_NATIVE = 1`).
//! - Unterstützt wiederverwendbare Command-Lists (Replay) **inklusive** kausaler QSA-Gruppenwahl,
//!   da alle variablen Parameter (Gruppen-IDs, `n_selected`, `n_tail`, Top-8-IDs) über feste
//!   Gerätepufferadressen laufen.
//! - Alle Level-Zero-Aufrufe laufen über eine austauschbare `ZeVtable`, sodass der gesamte
//!   Aufzeichnungs- und Replay-Ablauf deterministisch auf der CPU ohne GPU-Last getestet wird.

use crate::aot::{DECODE_OPS_ZEBIN, LaunchGeometry};
use std::ffi::{CString, c_char, c_void};
use std::ptr::{NonNull, null, null_mut};

pub type ZeHandle = *mut c_void;
pub type ZeResult = u32;
pub const ZE_RESULT_SUCCESS: ZeResult = 0;

const ZE_STRUCTURE_TYPE_MODULE_DESC: u32 = 0x16;
const ZE_STRUCTURE_TYPE_KERNEL_DESC: u32 = 0x17;
const ZE_MODULE_FORMAT_NATIVE: u32 = 1;

#[repr(C)]
pub struct ZeModuleDesc {
    pub stype: u32,
    pub pnext: *const c_void,
    pub format: u32,
    pub input_size: usize,
    pub p_input_module: *const u8,
    pub p_build_flags: *const c_char,
    pub p_constants: *const c_void,
}

#[repr(C)]
pub struct ZeKernelDesc {
    pub stype: u32,
    pub pnext: *const c_void,
    pub flags: u32,
    pub p_kernel_name: *const c_char,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeGroupCount {
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub group_count_z: u32,
}

#[link(name = "ze_loader")]
unsafe extern "C" {
    fn zeModuleCreate(
        h_context: ZeHandle,
        h_device: ZeHandle,
        desc: *const ZeModuleDesc,
        ph_module: *mut ZeHandle,
        ph_build_log: *mut ZeHandle,
    ) -> ZeResult;
    fn zeModuleDestroy(h_module: ZeHandle) -> ZeResult;
    fn zeKernelCreate(
        h_module: ZeHandle,
        desc: *const ZeKernelDesc,
        ph_kernel: *mut ZeHandle,
    ) -> ZeResult;
    fn zeKernelDestroy(h_kernel: ZeHandle) -> ZeResult;
    fn zeKernelSetGroupSize(h_kernel: ZeHandle, gx: u32, gy: u32, gz: u32) -> ZeResult;
    fn zeKernelSetArgumentValue(
        h_kernel: ZeHandle,
        arg_index: u32,
        arg_size: usize,
        p_arg_value: *const c_void,
    ) -> ZeResult;
    fn zeCommandListAppendLaunchKernel(
        h_cmd_list: ZeHandle,
        h_kernel: ZeHandle,
        p_launch_args: *const ZeGroupCount,
        h_signal_event: ZeHandle,
        num_wait_events: u32,
        ph_wait_events: *mut ZeHandle,
    ) -> ZeResult;
    fn zeCommandListAppendBarrier(
        h_cmd_list: ZeHandle,
        h_signal_event: ZeHandle,
        num_wait_events: u32,
        ph_wait_events: *mut ZeHandle,
    ) -> ZeResult;
    fn zeCommandListClose(h_cmd_list: ZeHandle) -> ZeResult;
    fn zeCommandQueueExecuteCommandLists(
        h_cmd_queue: ZeHandle,
        num_cmd_lists: u32,
        ph_cmd_lists: *mut ZeHandle,
        h_fence: ZeHandle,
    ) -> ZeResult;
}

/// Austauschbare Level-Zero-Funktionszeiger-Tabelle (Live `libze_loader` oder CPU-Mock).
#[derive(Clone, Copy)]
pub struct ZeVtable {
    pub module_create: unsafe extern "C" fn(
        ZeHandle,
        ZeHandle,
        *const ZeModuleDesc,
        *mut ZeHandle,
        *mut ZeHandle,
    ) -> ZeResult,
    pub module_destroy: unsafe extern "C" fn(ZeHandle) -> ZeResult,
    pub kernel_create:
        unsafe extern "C" fn(ZeHandle, *const ZeKernelDesc, *mut ZeHandle) -> ZeResult,
    pub kernel_destroy: unsafe extern "C" fn(ZeHandle) -> ZeResult,
    pub kernel_set_group_size: unsafe extern "C" fn(ZeHandle, u32, u32, u32) -> ZeResult,
    pub kernel_set_arg:
        unsafe extern "C" fn(ZeHandle, u32, usize, *const c_void) -> ZeResult,
    pub cmd_append_launch: unsafe extern "C" fn(
        ZeHandle,
        ZeHandle,
        *const ZeGroupCount,
        ZeHandle,
        u32,
        *mut ZeHandle,
    ) -> ZeResult,
    pub cmd_append_barrier:
        unsafe extern "C" fn(ZeHandle, ZeHandle, u32, *mut ZeHandle) -> ZeResult,
    pub cmd_close: unsafe extern "C" fn(ZeHandle) -> ZeResult,
    pub queue_execute:
        unsafe extern "C" fn(ZeHandle, u32, *mut ZeHandle, ZeHandle) -> ZeResult,
}

impl ZeVtable {
    /// Bindet an das echte System-`libze_loader`.
    pub fn live() -> Self {
        Self {
            module_create: zeModuleCreate,
            module_destroy: zeModuleDestroy,
            kernel_create: zeKernelCreate,
            kernel_destroy: zeKernelDestroy,
            kernel_set_group_size: zeKernelSetGroupSize,
            kernel_set_arg: zeKernelSetArgumentValue,
            cmd_append_launch: zeCommandListAppendLaunchKernel,
            cmd_append_barrier: zeCommandListAppendBarrier,
            cmd_close: zeCommandListClose,
            queue_execute: zeCommandQueueExecuteCommandLists,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZeError {
    NullHandle(&'static str),
    EmptyZebin,
    InvalidKernelName,
    Api { op: &'static str, code: ZeResult },
}

fn check(op: &'static str, code: ZeResult) -> Result<(), ZeError> {
    if code == ZE_RESULT_SUCCESS {
        Ok(())
    } else {
        Err(ZeError::Api { op, code })
    }
}

/// Geladenes AOT-Decode-Modul mit RAII-Freigabe.
pub struct DecodeModule {
    handle: NonNull<c_void>,
    vt: ZeVtable,
}

impl DecodeModule {
    /// Lädt `DECODE_OPS_ZEBIN` im geborgten Level-Zero-Kontext (0 ms JIT).
    ///
    /// # Safety
    /// `h_context` und `h_device` müssen gültige Level-Zero-Handles sein und länger leben als das Modul.
    pub unsafe fn load_embedded(
        h_context: ZeHandle,
        h_device: ZeHandle,
        vt: ZeVtable,
    ) -> Result<Self, ZeError> {
        // SAFETY: Delegation an `load_native` mit denselben Vorbedingungen.
        unsafe { Self::load_native(h_context, h_device, DECODE_OPS_ZEBIN, vt) }
    }

    /// # Safety
    /// `h_context` und `h_device` müssen gültige Level-Zero-Handles sein.
    pub unsafe fn load_native(
        h_context: ZeHandle,
        h_device: ZeHandle,
        zebin: &[u8],
        vt: ZeVtable,
    ) -> Result<Self, ZeError> {
        if h_context.is_null() {
            return Err(ZeError::NullHandle("context"));
        }
        if h_device.is_null() {
            return Err(ZeError::NullHandle("device"));
        }
        if zebin.is_empty() {
            return Err(ZeError::EmptyZebin);
        }
        let desc = ZeModuleDesc {
            stype: ZE_STRUCTURE_TYPE_MODULE_DESC,
            pnext: null(),
            format: ZE_MODULE_FORMAT_NATIVE,
            input_size: zebin.len(),
            p_input_module: zebin.as_ptr(),
            p_build_flags: null(),
            p_constants: null(),
        };
        let mut h_mod: ZeHandle = null_mut();
        // SAFETY: gültige Handles + gültiger ZeModuleDesc.
        check(
            "zeModuleCreate",
            unsafe { (vt.module_create)(h_context, h_device, &desc, &mut h_mod, null_mut()) },
        )?;
        let handle = NonNull::new(h_mod).ok_or(ZeError::NullHandle("module"))?;
        Ok(Self { handle, vt })
    }

    pub fn kernel(&self, name: &str) -> Result<DecodeKernel, ZeError> {
        let cname = CString::new(name).map_err(|_| ZeError::InvalidKernelName)?;
        let desc = ZeKernelDesc {
            stype: ZE_STRUCTURE_TYPE_KERNEL_DESC,
            pnext: null(),
            flags: 0,
            p_kernel_name: cname.as_ptr(),
        };
        let mut h_kern: ZeHandle = null_mut();
        // SAFETY: `self.handle` ist gültiges Modul-Handle, `cname` lebt für die Dauer des Aufrufs.
        check(
            "zeKernelCreate",
            unsafe { (self.vt.kernel_create)(self.handle.as_ptr(), &desc, &mut h_kern) },
        )?;
        let handle = NonNull::new(h_kern).ok_or(ZeError::NullHandle("kernel"))?;
        Ok(DecodeKernel {
            handle,
            vt: self.vt,
        })
    }
}

impl Drop for DecodeModule {
    fn drop(&mut self) {
        // SAFETY: `self.handle` wurde über `zeModuleCreate` erzeugt.
        unsafe {
            let _ = (self.vt.module_destroy)(self.handle.as_ptr());
        }
    }
}

/// Einzelner Level-Zero-Kernel mit RAII-Freigabe.
pub struct DecodeKernel {
    handle: NonNull<c_void>,
    vt: ZeVtable,
}

impl DecodeKernel {
    pub fn set_group_size(&self, g: LaunchGeometry) -> Result<(), ZeError> {
        // SAFETY: gültiges Kernel-Handle.
        check("zeKernelSetGroupSize", unsafe {
            (self.vt.kernel_set_group_size)(
                self.handle.as_ptr(),
                g.group_size[0],
                g.group_size[1],
                g.group_size[2],
            )
        })
    }

    pub fn set_arg_val<T: Copy>(&self, idx: u32, val: &T) -> Result<(), ZeError> {
        // SAFETY: `val` ist gültiger `Copy`-Wert für die Dauer des Aufrufs.
        check("zeKernelSetArgumentValue", unsafe {
            (self.vt.kernel_set_arg)(
                self.handle.as_ptr(),
                idx,
                std::mem::size_of::<T>(),
                (val as *const T).cast(),
            )
        })
    }

    pub fn set_arg_ptr(&self, idx: u32, dev_ptr: ZeHandle) -> Result<(), ZeError> {
        self.set_arg_val(idx, &dev_ptr)
    }

    /// Zeichnet den Kernel-Start in eine Command-List auf (für Immediate oder Replay-Graph).
    ///
    /// # Safety
    /// `cmd_list` muss eine offene Level-Zero-Command-List sein.
    pub unsafe fn append_launch(
        &self,
        cmd_list: ZeHandle,
        g: LaunchGeometry,
    ) -> Result<(), ZeError> {
        if cmd_list.is_null() {
            return Err(ZeError::NullHandle("cmd_list"));
        }
        self.set_group_size(g)?;
        let gc = ZeGroupCount {
            group_count_x: g.group_count[0],
            group_count_y: g.group_count[1],
            group_count_z: g.group_count[2],
        };
        // SAFETY: gültiges Kernel- und Command-List-Handle.
        check("zeCommandListAppendLaunchKernel", unsafe {
            (self.vt.cmd_append_launch)(
                cmd_list,
                self.handle.as_ptr(),
                &gc,
                null_mut(),
                0,
                null_mut(),
            )
        })
    }
}

impl Drop for DecodeKernel {
    fn drop(&mut self) {
        // SAFETY: `self.handle` wurde über `zeKernelCreate` erzeugt.
        unsafe {
            let _ = (self.vt.kernel_destroy)(self.handle.as_ptr());
        }
    }
}

/// Aufgezeichneter, beliebig oft wiederholbarer Decode-Graph (Command-List-Replay).
pub struct ReplayDecodeGraph {
    cmd_list: NonNull<c_void>,
    vt: ZeVtable,
    in_order: bool,
    closed: bool,
    launch_count: usize,
}

impl ReplayDecodeGraph {
    /// # Safety
    /// `cmd_list` muss eine offene reguläre Level-Zero-Command-List sein und länger leben als der Graph.
    pub unsafe fn begin(cmd_list: ZeHandle, vt: ZeVtable) -> Result<Self, ZeError> {
        let cmd_list = NonNull::new(cmd_list).ok_or(ZeError::NullHandle("cmd_list"))?;
        Ok(Self {
            cmd_list,
            vt,
            in_order: false,
            closed: false,
            launch_count: 0,
        })
    }

    /// Wie `begin`, aber für eine `ZE_COMMAND_LIST_FLAG_IN_ORDER`-Command-List:
    /// spart hunderte globale Pipeline-Barrieren durch leichtgewichtige Hardware-CS-Ordnung.
    ///
    /// # Safety
    /// `cmd_list` muss mit `ZE_COMMAND_LIST_FLAG_IN_ORDER` erzeugt worden sein.
    pub unsafe fn begin_in_order(cmd_list: ZeHandle, vt: ZeVtable) -> Result<Self, ZeError> {
        let cmd_list = NonNull::new(cmd_list).ok_or(ZeError::NullHandle("cmd_list"))?;
        Ok(Self {
            cmd_list,
            vt,
            in_order: true,
            closed: false,
            launch_count: 0,
        })
    }

    pub fn append_kernel(
        &mut self,
        kernel: &DecodeKernel,
        geom: LaunchGeometry,
    ) -> Result<(), ZeError> {
        // SAFETY: `self.cmd_list` ist offen bis `finish()`.
        unsafe { kernel.append_launch(self.cmd_list.as_ptr(), geom)? };
        self.launch_count += 1;
        Ok(())
    }

    pub fn append_barrier(&mut self) -> Result<(), ZeError> {
        if self.in_order {
            return Ok(());
        }
        // SAFETY: `self.cmd_list` ist gültige offene Command-List.
        check("zeCommandListAppendBarrier", unsafe {
            (self.vt.cmd_append_barrier)(self.cmd_list.as_ptr(), null_mut(), 0, null_mut())
        })
    }

    /// Schließt die Command-List ab; danach kann sie mit `replay()` beliebig oft ausgeführt werden.
    pub fn finish(&mut self) -> Result<(), ZeError> {
        if !self.closed {
            // SAFETY: gültige offene Command-List.
            check("zeCommandListClose", unsafe {
                (self.vt.cmd_close)(self.cmd_list.as_ptr())
            })?;
            self.closed = true;
        }
        Ok(())
    }

    /// Führt den geschlossenen Decode-Graph auf `cmd_queue` aus (0 Host-Arg-Overhead je Token).
    ///
    /// # Safety
    /// `cmd_queue` muss eine gültige Level-Zero-Command-Queue im selben Kontext sein.
    pub unsafe fn replay(&self, cmd_queue: ZeHandle) -> Result<(), ZeError> {
        if cmd_queue.is_null() {
            return Err(ZeError::NullHandle("cmd_queue"));
        }
        if !self.closed {
            return Err(ZeError::Api {
                op: "replay_before_close",
                code: 1,
            });
        }
        let mut h = self.cmd_list.as_ptr();
        // SAFETY: geschlossene Command-List + gültige Queue.
        check("zeCommandQueueExecuteCommandLists", unsafe {
            (self.vt.queue_execute)(cmd_queue, 1, &mut h, null_mut())
        })
    }

    pub fn launch_count(&self) -> usize {
        self.launch_count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot::{gdn_step_launch, rmsnorm_launch};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static LAUNCHES: AtomicUsize = AtomicUsize::new(0);
    static BARRIERS: AtomicUsize = AtomicUsize::new(0);
    static EXECUTES: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "C" fn mock_mod_create(
        _: ZeHandle,
        _: ZeHandle,
        _: *const ZeModuleDesc,
        ph: *mut ZeHandle,
        _: *mut ZeHandle,
    ) -> ZeResult {
        unsafe { *ph = 0x1000 as ZeHandle };
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn mock_ok1(_: ZeHandle) -> ZeResult {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn mock_kern_create(
        _: ZeHandle,
        _: *const ZeKernelDesc,
        ph: *mut ZeHandle,
    ) -> ZeResult {
        unsafe { *ph = 0x2000 as ZeHandle };
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn mock_set_gs(_: ZeHandle, _: u32, _: u32, _: u32) -> ZeResult {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn mock_set_arg(_: ZeHandle, _: u32, _: usize, _: *const c_void) -> ZeResult {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn mock_launch(
        _: ZeHandle,
        _: ZeHandle,
        _: *const ZeGroupCount,
        _: ZeHandle,
        _: u32,
        _: *mut ZeHandle,
    ) -> ZeResult {
        LAUNCHES.fetch_add(1, Ordering::Relaxed);
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn mock_barrier(
        _: ZeHandle,
        _: ZeHandle,
        _: u32,
        _: *mut ZeHandle,
    ) -> ZeResult {
        BARRIERS.fetch_add(1, Ordering::Relaxed);
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn mock_exec(
        _: ZeHandle,
        _: u32,
        _: *mut ZeHandle,
        _: ZeHandle,
    ) -> ZeResult {
        EXECUTES.fetch_add(1, Ordering::Relaxed);
        ZE_RESULT_SUCCESS
    }

    fn mock_vt() -> ZeVtable {
        ZeVtable {
            module_create: mock_mod_create,
            module_destroy: mock_ok1,
            kernel_create: mock_kern_create,
            kernel_destroy: mock_ok1,
            kernel_set_group_size: mock_set_gs,
            kernel_set_arg: mock_set_arg,
            cmd_append_launch: mock_launch,
            cmd_append_barrier: mock_barrier,
            cmd_close: mock_ok1,
            queue_execute: mock_exec,
        }
    }

    #[test]
    fn replay_graph_records_closes_and_replays_without_gpu() {
        LAUNCHES.store(0, Ordering::Relaxed);
        BARRIERS.store(0, Ordering::Relaxed);
        EXECUTES.store(0, Ordering::Relaxed);

        let vt = mock_vt();
        let fake_ctx = 0x100 as ZeHandle;
        let fake_dev = 0x200 as ZeHandle;
        let fake_list = 0x300 as ZeHandle;
        let fake_queue = 0x400 as ZeHandle;

        let module = unsafe { DecodeModule::load_native(fake_ctx, fake_dev, b"\x7fELF", vt) }.unwrap();
        let k_rms = module.kernel("decode_rmsnorm_f32").unwrap();
        let k_gdn = module.kernel("decode_gdn_step_fp32").unwrap();

        let mut graph = unsafe { ReplayDecodeGraph::begin(fake_list, vt) }.unwrap();
        graph.append_kernel(&k_rms, rmsnorm_launch(1)).unwrap();
        graph.append_barrier().unwrap();
        graph.append_kernel(&k_gdn, gdn_step_launch(128, 32, 1)).unwrap();

        // Replay vor finish() muss fehlschlagen.
        assert!(unsafe { graph.replay(fake_queue) }.is_err());

        graph.finish().unwrap();
        for _ in 0..5 {
            unsafe { graph.replay(fake_queue) }.unwrap();
        }

        assert_eq!(graph.launch_count(), 2);
        assert_eq!(LAUNCHES.load(Ordering::Relaxed), 2);
        assert_eq!(BARRIERS.load(Ordering::Relaxed), 1);
        assert_eq!(EXECUTES.load(Ordering::Relaxed), 5);
    }
}

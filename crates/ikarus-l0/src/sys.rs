//! Rohe Level-Zero-Schnittstelle. Layouts aus /usr/include/level_zero/ze_api.h (Loader 1.28.2).
#![allow(non_camel_case_types, dead_code)]
use std::ffi::c_void;

pub type ze_result_t = u32;
pub type Handle = *mut c_void;

pub const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES: u32 = 0x3;
pub const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2: u32 = 0x0002_0006;
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES: u32 = 0x6;
pub const ZE_STRUCTURE_TYPE_CONTEXT_DESC: u32 = 0xd;
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: u32 = 0xe;
pub const ZE_STRUCTURE_TYPE_EVENT_POOL_DESC: u32 = 0x10;
pub const ZE_STRUCTURE_TYPE_EVENT_DESC: u32 = 0x11;
pub const ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC: u32 = 0xf;
pub const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x15;
pub const ZE_STRUCTURE_TYPE_MODULE_DESC: u32 = 0x1b;
pub const ZE_STRUCTURE_TYPE_KERNEL_DESC: u32 = 0x1d;
pub const ZE_MODULE_FORMAT_NATIVE: u32 = 1;
pub const ZE_COMMAND_QUEUE_FLAG_IN_ORDER: u32 = 1 << 1;
pub const ZE_COMMAND_LIST_FLAG_IN_ORDER: u32 = 1 << 3;
pub const ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST: u32 = 1;
pub const ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE: u32 = 2;
pub const ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC: u32 = 0x16;

pub const ZE_INIT_FLAG_GPU_ONLY: u32 = 1;
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE: u32 = 1;
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY: u32 = 2;
pub const ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS: u32 = 2;
pub const ZE_EVENT_POOL_FLAG_HOST_VISIBLE: u32 = 1;
pub const ZE_EVENT_SCOPE_FLAG_HOST: u32 = 4;
pub const ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP: u32 = 1 << 2;

#[repr(C)]
pub struct ze_device_properties_t {
    pub stype: u32, pub p_next: *mut c_void, pub r#type: u32, pub vendor_id: u32, pub device_id: u32,
    pub flags: u32, pub subdevice_id: u32, pub core_clock_rate: u32, pub max_mem_alloc_size: u64,
    pub max_hardware_contexts: u32, pub max_command_queue_priority: u32, pub num_threads_per_eu: u32,
    pub physical_eu_simd_width: u32, pub num_eus_per_subslice: u32, pub num_subslices_per_slice: u32,
    pub num_slices: u32, pub timer_resolution: u64, pub timestamp_valid_bits: u32,
    pub kernel_timestamp_valid_bits: u32, pub uuid: [u8; 16], pub name: [u8; 256],
}
#[repr(C)]
pub struct ze_command_queue_group_properties_t {
    pub stype: u32, pub p_next: *mut c_void, pub flags: u32, pub max_memory_fill_pattern_size: usize, pub num_queues: u32,
}
#[repr(C)] pub struct ze_context_desc_t { pub stype: u32, pub p_next: *const c_void, pub flags: u32 }
#[repr(C)] pub struct ze_device_mem_alloc_desc_t { pub stype: u32, pub p_next: *const c_void, pub flags: u32, pub ordinal: u32 }
#[repr(C)] pub struct ze_host_mem_alloc_desc_t { pub stype: u32, pub p_next: *const c_void, pub flags: u32 }
#[repr(C)]
pub struct ze_command_queue_desc_t {
    pub stype: u32, pub p_next: *const c_void, pub ordinal: u32, pub index: u32, pub flags: u32, pub mode: u32, pub priority: u32,
}
#[repr(C)] pub struct ze_event_pool_desc_t { pub stype: u32, pub p_next: *const c_void, pub flags: u32, pub count: u32 }
#[repr(C)] pub struct ze_event_desc_t { pub stype: u32, pub p_next: *const c_void, pub index: u32, pub signal: u32, pub wait: u32 }

#[repr(C)] pub struct ze_command_list_desc_t { pub stype: u32, pub p_next: *const c_void, pub ordinal: u32, pub flags: u32 }
#[repr(C)]
pub struct ze_module_desc_t {
    pub stype: u32, pub p_next: *const c_void, pub format: u32, pub input_size: usize, pub input: *const u8,
    pub build_flags: *const std::ffi::c_char, pub constants: *const c_void,
}
#[repr(C)] pub struct ze_kernel_desc_t { pub stype: u32, pub p_next: *const c_void, pub flags: u32, pub name: *const std::ffi::c_char }
pub const ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC: u32 = 0x20;
#[repr(C)] pub struct ze_physical_mem_desc_t { pub stype: u32, pub p_next: *const c_void, pub flags: u32, pub size: usize }
#[repr(C)] #[derive(Clone, Copy, Debug)] pub struct ze_group_count_t { pub x: u32, pub y: u32, pub z: u32 }

#[repr(C)] #[derive(Clone, Copy, Default)] pub struct ze_kernel_timestamp_result_t { pub global: [u64; 2], pub context: [u64; 2] }

unsafe extern "C" {
    pub fn zeEventQueryKernelTimestamp(ev: Handle, out: *mut ze_kernel_timestamp_result_t) -> ze_result_t;
    pub fn zeDeviceGetGlobalTimestamps(dev: Handle, host: *mut u64, device: *mut u64) -> ze_result_t;
    pub fn zeModuleCreate(ctx: Handle, dev: Handle, desc: *const ze_module_desc_t, m: *mut Handle, log: *mut Handle) -> ze_result_t;
    pub fn zeModuleDestroy(m: Handle) -> ze_result_t;
    pub fn zeModuleBuildLogGetString(log: Handle, size: *mut usize, s: *mut std::ffi::c_char) -> ze_result_t;
    pub fn zeModuleBuildLogDestroy(log: Handle) -> ze_result_t;
    pub fn zeKernelCreate(m: Handle, desc: *const ze_kernel_desc_t, k: *mut Handle) -> ze_result_t;
    pub fn zeKernelDestroy(k: Handle) -> ze_result_t;
    pub fn zeKernelSetGroupSize(k: Handle, x: u32, y: u32, z: u32) -> ze_result_t;
    pub fn zeKernelSetArgumentValue(k: Handle, idx: u32, size: usize, val: *const c_void) -> ze_result_t;
    pub fn zeKernelSetIndirectAccess(k: Handle, flags: u32) -> ze_result_t;
    pub fn zeCommandListAppendLaunchKernel(list: Handle, k: Handle, g: *const ze_group_count_t, signal: Handle, n_wait: u32, wait: *mut Handle) -> ze_result_t;
    pub fn zeCommandListAppendBarrier(list: Handle, signal: Handle, n_wait: u32, wait: *mut Handle) -> ze_result_t;
    pub fn zeCommandListAppendMemoryFill(list: Handle, dst: *mut c_void, pattern: *const c_void, psize: usize, size: usize, signal: Handle, n_wait: u32, wait: *mut Handle) -> ze_result_t;
    pub fn zeCommandListCreate(ctx: Handle, dev: Handle, desc: *const ze_command_list_desc_t, list: *mut Handle) -> ze_result_t;
    pub fn zeCommandListClose(list: Handle) -> ze_result_t;
    pub fn zeCommandListReset(list: Handle) -> ze_result_t;
    pub fn zeCommandQueueCreate(ctx: Handle, dev: Handle, desc: *const ze_command_queue_desc_t, q: *mut Handle) -> ze_result_t;
    pub fn zeCommandQueueDestroy(q: Handle) -> ze_result_t;
    pub fn zeCommandQueueExecuteCommandLists(q: Handle, n: u32, lists: *mut Handle, fence: Handle) -> ze_result_t;
    pub fn zeCommandQueueSynchronize(q: Handle, timeout: u64) -> ze_result_t;

    pub fn zeVirtualMemReserve(ctx: Handle, start: *const c_void, size: usize, ptr: *mut *mut c_void) -> ze_result_t;
    pub fn zeVirtualMemFree(ctx: Handle, ptr: *const c_void, size: usize) -> ze_result_t;
    pub fn zeVirtualMemQueryPageSize(ctx: Handle, dev: Handle, size: usize, page: *mut usize) -> ze_result_t;
    pub fn zePhysicalMemCreate(ctx: Handle, dev: Handle, desc: *mut ze_physical_mem_desc_t, phys: *mut Handle) -> ze_result_t;
    pub fn zePhysicalMemDestroy(ctx: Handle, phys: Handle) -> ze_result_t;
    pub fn zeVirtualMemMap(ctx: Handle, ptr: *const c_void, size: usize, phys: Handle, offset: usize, access: u32) -> ze_result_t;
    pub fn zeVirtualMemUnmap(ctx: Handle, ptr: *const c_void, size: usize) -> ze_result_t;

    pub fn zeInit(flags: u32) -> ze_result_t;
    pub fn zeDriverGet(count: *mut u32, drivers: *mut Handle) -> ze_result_t;
    pub fn zeDeviceGet(driver: Handle, count: *mut u32, devices: *mut Handle) -> ze_result_t;
    pub fn zeDeviceGetProperties(dev: Handle, p: *mut ze_device_properties_t) -> ze_result_t;
    pub fn zeDeviceGetCommandQueueGroupProperties(dev: Handle, count: *mut u32, p: *mut ze_command_queue_group_properties_t) -> ze_result_t;
    pub fn zeContextCreate(driver: Handle, desc: *const ze_context_desc_t, ctx: *mut Handle) -> ze_result_t;
    pub fn zeContextDestroy(ctx: Handle) -> ze_result_t;
    pub fn zeMemAllocDevice(ctx: Handle, desc: *const ze_device_mem_alloc_desc_t, size: usize, align: usize, dev: Handle, ptr: *mut *mut c_void) -> ze_result_t;
    pub fn zeMemAllocHost(ctx: Handle, desc: *const ze_host_mem_alloc_desc_t, size: usize, align: usize, ptr: *mut *mut c_void) -> ze_result_t;
    pub fn zeMemFree(ctx: Handle, ptr: *mut c_void) -> ze_result_t;
    pub fn zeCommandListCreateImmediate(ctx: Handle, dev: Handle, desc: *const ze_command_queue_desc_t, list: *mut Handle) -> ze_result_t;
    pub fn zeCommandListDestroy(list: Handle) -> ze_result_t;
    pub fn zeCommandListAppendMemoryCopy(list: Handle, dst: *mut c_void, src: *const c_void, size: usize, signal: Handle, n_wait: u32, wait: *mut Handle) -> ze_result_t;
    pub fn zeCommandListHostSynchronize(list: Handle, timeout: u64) -> ze_result_t;
    pub fn zeEventPoolCreate(ctx: Handle, desc: *const ze_event_pool_desc_t, n_dev: u32, devs: *mut Handle, pool: *mut Handle) -> ze_result_t;
    pub fn zeEventPoolDestroy(pool: Handle) -> ze_result_t;
    pub fn zeEventCreate(pool: Handle, desc: *const ze_event_desc_t, ev: *mut Handle) -> ze_result_t;
    pub fn zeEventDestroy(ev: Handle) -> ze_result_t;
    pub fn zeEventHostSynchronize(ev: Handle, timeout: u64) -> ze_result_t;
    pub fn zeEventHostReset(ev: Handle) -> ze_result_t;
}

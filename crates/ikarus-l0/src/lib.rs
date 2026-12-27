//! Ikarus · gemeinsame Level-Zero-Schicht.
//! Ein Gerät, ein Kontext. Stand: Gerätewahl, Speicher (Gerät/Host), Copy-Engine-Listen, Ereignisse.
//! Kernel laden folgt mit Prefill/Decode.

pub mod sys;
use std::{cell::Cell, ffi::c_void};
use std::fmt;
use sys::*;

#[derive(Debug)]
pub struct ZeError { pub call: &'static str, pub code: u32 }
impl fmt::Display for ZeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "{} lieferte 0x{:08x}", self.call, self.code) }
}
impl std::error::Error for ZeError {}
pub type Result<T> = std::result::Result<T, ZeError>;

macro_rules! ze { ($f:ident ( $($a:expr),* )) => {{
    // SAFETY: Aufrufer stellt gültige Handles/Zeiger sicher.
    let r = unsafe { $f($($a),*) };
    if r != 0 { Err(ZeError { call: stringify!($f), code: r }) } else { Ok(()) }
}}}

pub mod trace;

#[derive(Clone, Debug)]
pub struct DeviceInfo { pub name: String, pub vendor_id: u32, pub device_id: u32, pub max_alloc: u64 }

#[derive(Clone, Copy, Debug)]
pub struct QueueGroup { pub ordinal: u32, pub num_queues: u32, pub compute: bool, pub copy: bool }

/// Höchste Wartezeit eines Syncs. Danach meldet Level Zero NOT_READY (0x1), statt den Arbeitsfaden für immer zu halten:
/// Die GPU-Arbeit gilt dann als unbestätigt, der Prozess muss neu starten. `IKARUS_GPU_TIMEOUT_S`, 0 = unbegrenzt.
fn wait_limit_ns() -> u64 {
    static LIMIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| parse_limit(std::env::var("IKARUS_GPU_TIMEOUT_S").ok().as_deref()))
}
fn parse_limit(v: Option<&str>) -> u64 {
    match v.map_or(Some(120), |s| s.trim().parse::<u64>().ok()).unwrap_or(120) {
        0 => u64::MAX,
        s => s.saturating_mul(1_000_000_000),
    }
}

/// Gerät und Kontext. Alle Sektionen teilen eine Instanz.
pub struct Device {
    pub driver: Handle,
    pub dev: Handle,
    pub ctx: Handle,
    pub info: DeviceInfo,
    pub groups: Vec<QueueGroup>,
}
// Level-Zero-Handles sind laut Spezifikation threadsicher, außer Command-Lists bei gleichzeitiger Nutzung.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

struct VmPart { off: usize, len: usize, phys: Handle, releasable: bool }

/// Virtueller Gerätebereich aus `Device::alloc_virtual`; gibt beim Drop alles frei.
pub struct VirtualMem {
    ctx: Handle,
    pub ptr: *mut c_void,
    pub size: usize,
    pub page: usize,
    maps: std::sync::Mutex<Vec<VmPart>>,
}
unsafe impl Send for VirtualMem {}
unsafe impl Sync for VirtualMem {}

impl VirtualMem {
    /// Gibt die freigebbaren Stücke frei, die ganz in [off, off+len) liegen. Liefert die frei gewordenen Bytes.
    /// # Safety
    /// Danach greift niemand mehr auf diesen Bereich zu (die Seiten sind nicht mehr abgebildet).
    pub unsafe fn release(&self, off: usize, len: usize) -> Result<usize> {
        let mut maps = self.maps.lock().unwrap();
        let mut freed = 0;
        let mut i = 0;
        while i < maps.len() {
            let p = &maps[i];
            if p.releasable && p.off >= off && p.off + p.len <= off + len {
                let at = unsafe { (self.ptr as *mut u8).add(p.off) } as *const c_void;
                ze!(zeVirtualMemUnmap(self.ctx, at, p.len))?;
                ze!(zePhysicalMemDestroy(self.ctx, p.phys))?;
                freed += p.len;
                maps.remove(i);
            } else { i += 1; }
        }
        Ok(freed)
    }
}

impl Drop for VirtualMem {
    fn drop(&mut self) {
        for p in self.maps.get_mut().unwrap().drain(..) {
            let at = unsafe { (self.ptr as *mut u8).add(p.off) } as *const c_void;
            unsafe { zeVirtualMemUnmap(self.ctx, at, p.len); zePhysicalMemDestroy(self.ctx, p.phys); }
        }
        unsafe { zeVirtualMemFree(self.ctx, self.ptr, self.size); }
    }
}

impl Device {
    /// Wählt das Gerät mit der PCI-Device-ID (B70 = 0xe223). Mehrdeutig oder fehlend ist ein Fehler.
    pub fn open(pci_device_id: u32) -> std::result::Result<Self, String> {
        ze!(zeInit(ZE_INIT_FLAG_GPU_ONLY)).map_err(|e| e.to_string())?;
        let mut n = 0u32;
        ze!(zeDriverGet(&mut n, std::ptr::null_mut())).map_err(|e| e.to_string())?;
        let mut drivers = vec![std::ptr::null_mut(); n as usize];
        ze!(zeDriverGet(&mut n, drivers.as_mut_ptr())).map_err(|e| e.to_string())?;
        let mut found = Vec::new();
        for &drv in &drivers {
            let mut nd = 0u32;
            ze!(zeDeviceGet(drv, &mut nd, std::ptr::null_mut())).map_err(|e| e.to_string())?;
            let mut devs = vec![std::ptr::null_mut(); nd as usize];
            ze!(zeDeviceGet(drv, &mut nd, devs.as_mut_ptr())).map_err(|e| e.to_string())?;
            for d in devs {
                let info = device_info(d).map_err(|e| e.to_string())?;
                if info.device_id == pci_device_id { found.push((drv, d, info)); }
            }
        }
        if found.len() != 1 { return Err(format!("{} Geräte mit PCI-ID 0x{pci_device_id:04x}, erwartet genau eines", found.len())); }
        let (driver, dev, info) = found.pop().unwrap();
        let desc = ze_context_desc_t { stype: ZE_STRUCTURE_TYPE_CONTEXT_DESC, p_next: std::ptr::null(), flags: 0 };
        let mut ctx = std::ptr::null_mut();
        ze!(zeContextCreate(driver, &desc, &mut ctx)).map_err(|e| e.to_string())?;
        let groups = queue_groups(dev).map_err(|e| e.to_string())?;
        Ok(Device { driver, dev, ctx, info, groups })
    }

    /// Reine Copy-Gruppe (Blitter) mit den meisten Engines, sonst eine Gruppe mit Copy.
    pub fn copy_group(&self) -> Option<QueueGroup> {
        self.groups.iter().filter(|g| g.copy && !g.compute).max_by_key(|g| g.num_queues).copied()
            .or_else(|| self.groups.iter().find(|g| g.copy).copied())
    }

    pub fn alloc_device(&self, size: usize, align: usize) -> Result<DevicePtr> {
        let d = ze_device_mem_alloc_desc_t { stype: ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, p_next: std::ptr::null(), flags: 0, ordinal: 0 };
        let mut p = std::ptr::null_mut();
        ze!(zeMemAllocDevice(self.ctx, &d, size, align, self.dev, &mut p))?;
        Ok(DevicePtr { ptr: p, size })
    }

    pub fn alloc_host(&self, size: usize, align: usize) -> Result<HostBuf> {
        let d = ze_host_mem_alloc_desc_t { stype: ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, p_next: std::ptr::null(), flags: 0 };
        let mut p = std::ptr::null_mut();
        ze!(zeMemAllocHost(self.ctx, &d, size, align, &mut p))?;
        Ok(HostBuf { ptr: p as *mut u8, size })
    }

    /// Gerätespeicher als zusammenhängender virtueller Bereich aus einzeln freigebbaren Stücken.
    /// `parts`: Bereiche (Versatz, Länge), die später mit `VirtualMem::release` frei werden sollen;
    /// jeder bekommt die ganz in ihm liegenden Seiten als eigenen physischen Speicher, der Rest dazwischen
    /// je ein Stück. Adressen bleiben wie bei einer gewöhnlichen Allokation.
    pub fn alloc_virtual(&self, size: usize, parts: &[(usize, usize)]) -> Result<VirtualMem> {
        let mut page = 0usize;
        ze!(zeVirtualMemQueryPageSize(self.ctx, self.dev, size, &mut page))?;
        let total = size.next_multiple_of(page);
        let mut ptr = std::ptr::null_mut();
        ze!(zeVirtualMemReserve(self.ctx, std::ptr::null(), total, &mut ptr))?;
        // Schnittpunkte: freigebbare Stücke [⌈a⌉, ⌊b⌋) auf Seitengrenzen.
        let mut cuts = vec![(0usize, false)];
        let mut sorted: Vec<_> = parts.to_vec();
        sorted.sort();
        let mut last = 0;
        for (a, l) in sorted {
            let (lo, hi) = (a.next_multiple_of(page).max(last), ((a + l) / page) * page);
            if hi > lo { cuts.push((lo, true)); cuts.push((hi, false)); last = hi; }
        }
        let mut vm = VirtualMem { ctx: self.ctx, ptr, size: total, page, maps: std::sync::Mutex::new(Vec::new()) };
        let mut segs = Vec::new();
        for (i, &(start, rel)) in cuts.iter().enumerate() {
            let end = cuts.get(i + 1).map_or(total, |c| c.0);
            if end > start { segs.push((start, end - start, rel)); }
        }
        for (off, len, rel) in segs {
            let mut d = ze_physical_mem_desc_t { stype: ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC, p_next: std::ptr::null(), flags: 0, size: len };
            let mut phys = std::ptr::null_mut();
            let at = unsafe { (ptr as *mut u8).add(off) } as *const c_void;
            // Erst nach erfolgreicher Abbildung eintragen: Der Drop löst sonst eine Abbildung, die es nie gab, und
            // zerstört ein Null-Handle. `vm` gibt beim `?` die bisherigen Stücke frei.
            ze!(zePhysicalMemCreate(self.ctx, self.dev, &mut d, &mut phys))?;
            if let Err(e) = ze!(zeVirtualMemMap(self.ctx, at, len, phys, 0, 1)) {
                unsafe { zePhysicalMemDestroy(self.ctx, phys); }
                return Err(e);
            }
            vm.maps.get_mut().unwrap().push(VmPart { off, len, phys, releasable: rel });
        }
        Ok(vm)
    }

    /// # Safety
    /// `p` stammt aus diesem Kontext und wird danach nicht mehr benutzt.
    pub unsafe fn free(&self, p: *mut c_void) -> Result<()> { ze!(zeMemFree(self.ctx, p)) }

    /// Asynchrone Immediate-Command-List auf (Gruppe, Engine-Index).
    pub fn immediate_list(&self, g: QueueGroup, index: u32) -> Result<CmdList> {
        let d = ze_command_queue_desc_t {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, p_next: std::ptr::null(), ordinal: g.ordinal,
            index: index % g.num_queues.max(1), flags: 0, mode: ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS, priority: 0,
        };
        let mut l = std::ptr::null_mut();
        ze!(zeCommandListCreateImmediate(self.ctx, self.dev, &d, &mut l))?;
        Ok(CmdList::new(l))
    }

    pub fn event_pool(&self, count: u32) -> Result<EventPool> { self.events(count, ZE_EVENT_POOL_FLAG_HOST_VISIBLE) }
    /// Wie `event_pool`, die Ereignisse tragen zusätzlich Zeitstempel für `trace`.
    pub fn timed_event_pool(&self, count: u32) -> Result<EventPool> { self.events(count, ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP) }
    fn events(&self, count: u32, flags: u32) -> Result<EventPool> {
        let d = ze_event_pool_desc_t { stype: ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, p_next: std::ptr::null(), flags, count };
        let mut p = std::ptr::null_mut();
        let mut dev = self.dev;
        ze!(zeEventPoolCreate(self.ctx, &d, 1, &mut dev, &mut p))?;
        Ok(EventPool { h: p })
    }
}

impl Drop for Device { fn drop(&mut self) { let _ = ze!(zeContextDestroy(self.ctx)); } }

fn device_info(d: Handle) -> Result<DeviceInfo> {
    // SAFETY: reine Datenstruktur, Nullbelegung gültig.
    let mut p: ze_device_properties_t = unsafe { std::mem::zeroed() };
    p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    ze!(zeDeviceGetProperties(d, &mut p))?;
    let end = p.name.iter().position(|&c| c == 0).unwrap_or(p.name.len());
    Ok(DeviceInfo { name: String::from_utf8_lossy(&p.name[..end]).into_owned(), vendor_id: p.vendor_id, device_id: p.device_id, max_alloc: p.max_mem_alloc_size })
}

fn queue_groups(d: Handle) -> Result<Vec<QueueGroup>> {
    let mut n = 0u32;
    ze!(zeDeviceGetCommandQueueGroupProperties(d, &mut n, std::ptr::null_mut()))?;
    let mut v: Vec<ze_command_queue_group_properties_t> = (0..n).map(|_| ze_command_queue_group_properties_t {
        stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES, p_next: std::ptr::null_mut(), flags: 0, max_memory_fill_pattern_size: 0, num_queues: 0 }).collect();
    ze!(zeDeviceGetCommandQueueGroupProperties(d, &mut n, v.as_mut_ptr()))?;
    Ok(v.iter().enumerate().map(|(i, g)| QueueGroup {
        ordinal: i as u32, num_queues: g.num_queues,
        compute: g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE != 0, copy: g.flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY != 0,
    }).collect())
}

/// Gerätespeicher. Freigabe ausdrücklich über `Device::free` (kein Drop: Lebensdauer am Kontext).
#[derive(Clone, Copy, Debug)]
pub struct DevicePtr { pub ptr: *mut c_void, pub size: usize }
unsafe impl Send for DevicePtr {}
unsafe impl Sync for DevicePtr {}

/// Gepinnter Host-Speicher (USM host), für die Copy-Engine direkt lesbar.
pub struct HostBuf { pub ptr: *mut u8, pub size: usize }
unsafe impl Send for HostBuf {}
impl HostBuf {
    pub fn as_mut_slice(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.ptr, self.size) } }
    pub fn as_slice(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.ptr, self.size) } }
}

/// So viele Ereignisse kann ein Befehl abwarten.
const WAITS: usize = 4;
pub struct CmdList {
    pub h: Handle,
    /// Für den nächsten Befehl, siehe `after` und `signal`.
    wait: Cell<[Handle; WAITS]>, signal: Cell<Handle>,
}
unsafe impl Send for CmdList {}
impl CmdList {
    fn new(h: Handle) -> Self { CmdList { h, wait: Cell::new([std::ptr::null_mut(); WAITS]), signal: Cell::new(std::ptr::null_mut()) } }
    /// Der nächste Befehl wartet zusätzlich auf `e`, höchstens auf `WAITS` Ereignisse. Die Karte hält dabei auch die später angehängten
    /// Befehle aller Listen derselben Engine an.
    ///
    /// # Safety
    /// `e` bleibt gültig und wird nicht zurückgesetzt, bis der Befehl begonnen hat.
    pub unsafe fn after(&self, e: &Event) {
        let mut w = self.wait.get();
        *w.iter_mut().find(|h| h.is_null()).expect("mehr Ereignisse als WAITS") = e.h;
        self.wait.set(w);
    }
    /// Der nächste Befehl setzt `e`, sobald er selbst fertig ist. Mit `trace` braucht `e` einen `timed_event_pool`.
    ///
    /// # Safety
    /// `e` bleibt gültig und wird nicht zurückgesetzt, bis der Befehl fertig ist.
    pub unsafe fn signal(&self, e: &Event) { self.signal.set(e.h); }
    /// Meldung, Zahl der Wartenden und Warteliste für einen Befehl.
    fn begin(&self, name: impl FnOnce() -> String) -> (Handle, u32, [Handle; WAITS]) {
        let none = std::ptr::null_mut();
        let w = self.wait.replace([none; WAITS]);
        (trace::signal(self.h, self.signal.replace(none), name), w.iter().filter(|h| !h.is_null()).count() as u32, w)
    }
    /// # Safety
    /// `dst`/`src` müssen für `size` Bytes gültig bleiben, bis `signal` gesetzt ist.
    pub unsafe fn copy(&self, dst: *mut c_void, src: *const c_void, size: usize, signal: Option<&Event>) -> Result<()> {
        if let Some(e) = signal { self.signal.set(e.h); }
        let (s, n, mut w) = self.begin(|| format!("kopie {size}"));
        ze!(zeCommandListAppendMemoryCopy(self.h, dst, src, size, s, n, if n == 0 { std::ptr::null_mut() } else { w.as_mut_ptr() }))
    }
    pub fn sync(&self) -> Result<()> { ze!(zeCommandListHostSynchronize(self.h, wait_limit_ns())) }
}
impl Drop for CmdList { fn drop(&mut self) { let _ = ze!(zeCommandListDestroy(self.h)); } }

pub struct EventPool { pub h: Handle }
unsafe impl Send for EventPool {}
unsafe impl Sync for EventPool {}
impl EventPool {
    pub fn event(&self, index: u32) -> Result<Event> {
        let d = ze_event_desc_t { stype: ZE_STRUCTURE_TYPE_EVENT_DESC, p_next: std::ptr::null(), index, signal: ZE_EVENT_SCOPE_FLAG_HOST, wait: ZE_EVENT_SCOPE_FLAG_HOST };
        let mut e = std::ptr::null_mut();
        ze!(zeEventCreate(self.h, &d, &mut e))?;
        Ok(Event { h: e })
    }
}
impl Drop for EventPool { fn drop(&mut self) { let _ = ze!(zeEventPoolDestroy(self.h)); } }

pub struct Event { pub h: Handle }
unsafe impl Send for Event {}
impl Event {
    pub fn wait(&self) -> Result<()> { ze!(zeEventHostSynchronize(self.h, wait_limit_ns())) }
    /// Schon gesetzt? Wartet nicht.
    pub fn ready(&self) -> Result<bool> {
        match ze!(zeEventHostSynchronize(self.h, 0)) { Ok(()) => Ok(true), Err(e) if e.code == 1 => Ok(false), Err(e) => Err(e) }
    }
    pub fn reset(&self) -> Result<()> { ze!(zeEventHostReset(self.h)) }
}
impl Drop for Event { fn drop(&mut self) { let _ = ze!(zeEventDestroy(self.h)); } }

// ---------------------------------------------------------------------------------------------
// Rechnen: Module, Kernel, Compute-Listen (In-Order), reguläre Listen mit Queue für Replay.

impl Device {
    /// Compute-Gruppe mit den meisten Engines.
    pub fn compute_group(&self) -> Option<QueueGroup> {
        self.groups.iter().filter(|g| g.compute).max_by_key(|g| g.num_queues).copied()
    }

    /// Lädt ein AOT-Zebin (`ocloc -device bmg-g31`). Der Build-Log steht im Fehlertext.
    pub fn module_native(&self, zebin: &[u8]) -> std::result::Result<Module, String> {
        let d = ze_module_desc_t {
            stype: ZE_STRUCTURE_TYPE_MODULE_DESC, p_next: std::ptr::null(), format: ZE_MODULE_FORMAT_NATIVE,
            input_size: zebin.len(), input: zebin.as_ptr(), build_flags: c"".as_ptr(), constants: std::ptr::null(),
        };
        let mut m = std::ptr::null_mut();
        let mut log = std::ptr::null_mut();
        let r = ze!(zeModuleCreate(self.ctx, self.dev, &d, &mut m, &mut log));
        let text = build_log(log);
        r.map_err(|e| format!("{e}: {text}"))?;
        Ok(Module { h: m })
    }

    /// Immediate-Liste auf der Compute-Gruppe; `in_order`: Befehle laufen ohne Barrieren der Reihe nach.
    pub fn compute_list(&self, in_order: bool) -> Result<CmdList> {
        let g = self.compute_group().ok_or(ZeError { call: "compute_group", code: 0x7800_0001 })?;
        let d = ze_command_queue_desc_t {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, p_next: std::ptr::null(), ordinal: g.ordinal, index: 0,
            flags: if in_order { ZE_COMMAND_QUEUE_FLAG_IN_ORDER } else { 0 }, mode: ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS, priority: 0,
        };
        let mut l = std::ptr::null_mut();
        ze!(zeCommandListCreateImmediate(self.ctx, self.dev, &d, &mut l))?;
        Ok(CmdList::new(l))
    }

    /// Queue auf der Compute-Gruppe für aufgezeichnete Listen.
    pub fn compute_queue(&self) -> Result<Queue> {
        let g = self.compute_group().ok_or(ZeError { call: "compute_group", code: 0x7800_0001 })?;
        let d = ze_command_queue_desc_t {
            stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, p_next: std::ptr::null(), ordinal: g.ordinal, index: 0,
            flags: 0, mode: ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS, priority: 0,
        };
        let mut q = std::ptr::null_mut();
        ze!(zeCommandQueueCreate(self.ctx, self.dev, &d, &mut q))?;
        Ok(Queue { h: q })
    }

    /// Reguläre Liste zum Aufzeichnen (einmal schließen, beliebig oft ausführen).
    pub fn recorded_list(&self, in_order: bool) -> Result<CmdList> {
        let g = self.compute_group().ok_or(ZeError { call: "compute_group", code: 0x7800_0001 })?;
        let d = ze_command_list_desc_t {
            stype: ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC, p_next: std::ptr::null(), ordinal: g.ordinal,
            flags: if in_order { ZE_COMMAND_LIST_FLAG_IN_ORDER } else { 0 },
        };
        let mut l = std::ptr::null_mut();
        ze!(zeCommandListCreate(self.ctx, self.dev, &d, &mut l))?;
        Ok(CmdList::new(l))
    }
}

fn build_log(log: Handle) -> String {
    if log.is_null() { return String::new(); }
    let mut n = 0usize;
    let mut s = String::new();
    if ze!(zeModuleBuildLogGetString(log, &mut n, std::ptr::null_mut())).is_ok() && n > 0 {
        let mut buf = vec![0u8; n];
        if ze!(zeModuleBuildLogGetString(log, &mut n, buf.as_mut_ptr() as *mut std::ffi::c_char)).is_ok() {
            s = String::from_utf8_lossy(&buf[..n.saturating_sub(1)]).into_owned();
        }
    }
    let _ = ze!(zeModuleBuildLogDestroy(log));
    s
}

pub struct Module { pub h: Handle }
unsafe impl Send for Module {}
unsafe impl Sync for Module {}
impl Module {
    pub fn kernel(&self, name: &str) -> std::result::Result<Kernel, String> {
        let c = std::ffi::CString::new(name).map_err(|e| e.to_string())?;
        let d = ze_kernel_desc_t { stype: ZE_STRUCTURE_TYPE_KERNEL_DESC, p_next: std::ptr::null(), flags: 0, name: c.as_ptr() };
        let mut k = std::ptr::null_mut();
        ze!(zeKernelCreate(self.h, &d, &mut k)).map_err(|e| format!("Kernel {name}: {e}"))?;
        Ok(Kernel { h: k, name: name.to_string() })
    }
}
impl Drop for Module { fn drop(&mut self) { let _ = ze!(zeModuleDestroy(self.h)); } }

/// Kernelobjekt. Argumente und Gruppengröße werden beim Anhängen an eine Liste übernommen,
/// dasselbe Objekt kann also mit anderen Argumenten erneut angehängt werden.
pub struct Kernel { pub h: Handle, pub name: String }
unsafe impl Send for Kernel {}
impl Kernel {
    pub fn group_size(&self, x: u32, y: u32, z: u32) -> Result<()> { ze!(zeKernelSetGroupSize(self.h, x, y, z)) }
    pub fn set_indirect_device(&self) -> Result<()> { ze!(zeKernelSetIndirectAccess(self.h, ZE_KERNEL_INDIRECT_ACCESS_FLAG_DEVICE)) }
    /// Skalares Argument (u32, f32, …) per Wert.
    pub fn arg<T: Copy>(&self, idx: u32, v: T) -> Result<()> {
        ze!(zeKernelSetArgumentValue(self.h, idx, std::mem::size_of::<T>(), &v as *const T as *const c_void))
    }
    /// Zeiger-Argument (USM-Gerätezeiger oder Host-USM).
    pub fn ptr(&self, idx: u32, p: *const c_void) -> Result<()> {
        ze!(zeKernelSetArgumentValue(self.h, idx, std::mem::size_of::<*const c_void>(), &p as *const *const c_void as *const c_void))
    }
    /// Lokaler Speicher von `bytes` für ein `__local`-Argument.
    pub fn local(&self, idx: u32, bytes: usize) -> Result<()> {
        ze!(zeKernelSetArgumentValue(self.h, idx, bytes, std::ptr::null()))
    }
}
impl Drop for Kernel { fn drop(&mut self) { let _ = ze!(zeKernelDestroy(self.h)); } }

impl CmdList {
    /// Hängt den Kernel mit seinen aktuellen Argumenten an.
    pub fn launch(&self, k: &Kernel, groups: [u32; 3]) -> Result<()> {
        let g = ze_group_count_t { x: groups[0], y: groups[1], z: groups[2] };
        let (s, n, mut w) = self.begin(|| format!("{} {}", k.name, groups[0] as u64 * groups[1] as u64 * groups[2] as u64));
        ze!(zeCommandListAppendLaunchKernel(self.h, k.h, &g, s, n, if n == 0 { std::ptr::null_mut() } else { w.as_mut_ptr() }))
    }
    pub fn barrier(&self) -> Result<()> { ze!(zeCommandListAppendBarrier(self.h, std::ptr::null_mut(), 0, std::ptr::null_mut())) }
    /// Barriere über Listen hinweg: wartet zusätzlich auf `wait` und setzt danach `signal`.
    ///
    /// # Safety
    /// Beide Ereignisse bleiben gültig und werden nicht zurückgesetzt, bis die Liste hier vorbei ist.
    pub unsafe fn barrier_on(&self, signal: Option<&Event>, wait: Option<&Event>) -> Result<()> {
        let s = signal.map_or(std::ptr::null_mut(), |e| e.h);
        let mut w = wait.map_or(std::ptr::null_mut(), |e| e.h);
        let list = if wait.is_some() { &mut w as *mut Handle } else { std::ptr::null_mut() };
        ze!(zeCommandListAppendBarrier(self.h, s, wait.is_some() as u32, list))
    }
    /// Barriere, die zusätzlich auf alle `wait` wartet: Danach geht es in dieser Liste weiter.
    ///
    /// # Safety
    /// Die Ereignisse bleiben gültig und werden nicht zurückgesetzt, bis die Liste hier vorbei ist.
    pub unsafe fn barrier_after(&self, wait: &[&Event]) -> Result<()> {
        let mut w: Vec<Handle> = wait.iter().map(|e| e.h).collect();
        ze!(zeCommandListAppendBarrier(self.h, std::ptr::null_mut(), w.len() as u32, w.as_mut_ptr()))
    }
    /// Füllt `size` Bytes mit Nullen.
    ///
    /// # Safety
    /// `dst` muss für `size` Bytes gültig sein.
    pub unsafe fn zero(&self, dst: *mut c_void, size: usize) -> Result<()> {
        let z = 0u32;
        ze!(zeCommandListAppendMemoryFill(self.h, dst, &z as *const u32 as *const c_void, 4, size, std::ptr::null_mut(), 0, std::ptr::null_mut()))
    }
    pub fn close(&self) -> Result<()> { ze!(zeCommandListClose(self.h)) }
    pub fn reset(&self) -> Result<()> { ze!(zeCommandListReset(self.h)) }
}

pub struct Queue { pub h: Handle }
unsafe impl Send for Queue {}
impl Queue {
    pub fn execute(&self, l: &CmdList) -> Result<()> {
        let mut h = l.h;
        ze!(zeCommandQueueExecuteCommandLists(self.h, 1, &mut h, std::ptr::null_mut()))
    }
    pub fn sync(&self) -> Result<()> { ze!(zeCommandQueueSynchronize(self.h, wait_limit_ns())) }
}
impl Drop for Queue { fn drop(&mut self) { let _ = ze!(zeCommandQueueDestroy(self.h)); } }
pub mod prefix;

#[cfg(test)]
mod wait_tests {
    use super::parse_limit;
    #[test]
    fn gpu_wait_is_bounded_by_default() {
        assert_eq!(parse_limit(None), 120_000_000_000);
        assert_eq!(parse_limit(Some("5")), 5_000_000_000);
        assert_eq!(parse_limit(Some("kaputt")), 120_000_000_000);
        assert_eq!(parse_limit(Some("0")), u64::MAX);
        assert_eq!(parse_limit(Some("99999999999999999999")), 120_000_000_000);
    }
}

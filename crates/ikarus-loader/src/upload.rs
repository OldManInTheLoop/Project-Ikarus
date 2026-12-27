//! Upload eines Shards bitgleich in den Gerätespeicher.
//!
//! Der Datenbereich der Datei wird 1:1 gespiegelt: Gerätebasis + Tensorversatz = Tensoradresse.
//! Kein Umordnen, keine Einzeltensor-Logik, reines Streamen:
//! Platte (gepuffertes pread, 64-MiB-Stücke) → gepinnter Host-Puffer → Copy-Engine → VRAM.
//! O_DIRECT direkt in USM-Host-Speicher scheitert mit EFAULT (geprüft 18.12.2026, xe-Treiber):
//! die Seiten lassen sich nicht per get_user_pages pinnen. Daher gepuffert.
//! Jeder Lesefaden besitzt einen Puffer und ein Ereignis; Lesen und Kopieren überlappen.

use crate::gguf::{Error, GgufFile, Result};
use ikarus_l0::{CmdList, Device, DevicePtr};
use std::fs::OpenOptions;
use std::os::unix::fs::FileExt;
use std::sync::Mutex;

const ALIGN: u64 = 4096;
pub const CHUNK: usize = 64 << 20;

fn ze(e: ikarus_l0::ZeError) -> Error { Error::Format(format!("Level Zero: {e}")) }

/// Ein gespiegelter Shard im VRAM.
pub struct DeviceShard {
    pub mem: DevicePtr,
    /// Bei `upload_shard_parts`: der virtuelle Bereich hinter `mem` (Drop gibt ihn frei, nicht `free`).
    pub vm: Option<ikarus_l0::VirtualMem>,
    /// Dateiversatz, der bei `mem.ptr` liegt (4-KiB-abgerundeter Datenbeginn).
    pub file_base: u64,
    pub data_start: u64,
    pub bytes: u64,
}

impl DeviceShard {
    /// Gibt die einzeln freigebbaren Stücke im Dateibereich [file_offset, +len) frei (nur nach
    /// `upload_shard_parts`). Liefert die frei gewordenen Bytes.
    /// # Safety
    /// Danach greift niemand mehr auf diesen Bereich zu.
    pub unsafe fn release(&self, file_offset: u64, len: u64) -> Result<usize> {
        match &self.vm {
            Some(vm) => unsafe { vm.release((file_offset - self.file_base) as usize, len as usize) }.map_err(ze),
            None => Ok(0),
        }
    }

    /// Geräteadresse eines Tensors (Versatz relativ zum Datenbeginn, wie im GGUF).
    pub fn tensor_ptr(&self, tensor_offset: u64) -> *mut std::ffi::c_void {
        unsafe { (self.mem.ptr as *mut u8).add((self.data_start - self.file_base + tensor_offset) as usize) as *mut _ }
    }
}

impl DeviceShard {
    /// Geräteadresse zu einem absoluten Dateiversatz (z. B. `catalog::Tensor::file_offset`).
    /// `None`, wenn der Versatz nicht im gespiegelten Bereich liegt.
    pub fn ptr_at_file_offset(&self, file_offset: u64, len: u64) -> Option<*mut std::ffi::c_void> {
        let rel = file_offset.checked_sub(self.file_base)?;
        if rel.checked_add(len)? > self.bytes { return None; }
        Some(unsafe { (self.mem.ptr as *mut u8).add(rel as usize) as *mut _ })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct UploadStats { pub bytes: u64, pub seconds: f64 }

/// Neon-2 (P1 R10): Sicheres Lifecycle-Guard für gepinnte Host-Puffer im Upload-/Verify-Pfad.
/// Gibt den Puffer bei Drop frei, ABER nur solange keine unbestätigte GPU-Kopie (`inflight`) darauf läuft.
struct HostBufGuard<F: FnMut(*mut std::ffi::c_void) -> Result<()>> {
    ptr: *mut std::ffi::c_void,
    inflight: bool,
    freed: bool,
    free_fn: F,
}

impl<F: FnMut(*mut std::ffi::c_void) -> Result<()>> HostBufGuard<F> {
    fn new(ptr: *mut std::ffi::c_void, free_fn: F) -> Self {
        Self { ptr, inflight: false, freed: false, free_fn }
    }
    fn set_inflight(&mut self, inflight: bool) { self.inflight = inflight; }
    fn finish(mut self) -> Result<()> {
        if self.inflight {
            return Err(Error::Format("Host-Puffer noch in laufender Gerätekopie".into()));
        }
        self.freed = true;
        (self.free_fn)(self.ptr)
    }
}

impl<F: FnMut(*mut std::ffi::c_void) -> Result<()>> Drop for HostBufGuard<F> {
    fn drop(&mut self) {
        // Nur freigeben, wenn keine unbestätigte Gerätekopie mehr aktiv ist (verhindert UAF bei Sync-/Wait-Fehler).
        if !self.freed && !self.inflight {
            let _ = (self.free_fn)(self.ptr);
            self.freed = true;
        }
    }
}

/// Neon-2 (P1 R10 / #1310): Interne Backend-Schnittstelle für deterministische CPU-Fehlerinjektion
/// direkt am realen Upload- und Verify-Kontrollfluss inkl. Event-, Pool- und List-Lebensdauer.
trait UploadOps: Sync {
    type List: Send;
    type Pool: Sync;
    type Event: Send;
    type HostBuf: Send;

    fn immediate_list(&self) -> Result<Self::List>;
    fn event_pool(&self, count: u32) -> Result<Self::Pool>;
    fn pool_event(&self, pool: &Self::Pool, index: u32) -> Result<Self::Event>;
    fn alloc_host(&self, size: usize) -> Result<Self::HostBuf>;
    fn host_ptr(buf: &Self::HostBuf) -> *mut std::ffi::c_void;
    fn host_slice_mut(buf: &mut Self::HostBuf, len: usize) -> &mut [u8];
    fn host_slice(buf: &Self::HostBuf, len: usize) -> &[u8];
    fn free_host(&self, ptr: *mut std::ffi::c_void) -> Result<()>;
    fn copy_h2d(&self, list: &Self::List, dst: usize, src: *const std::ffi::c_void, len: usize, ev: &Self::Event) -> Result<()>;
    fn copy_d2h(&self, list: &Self::List, dst: *mut std::ffi::c_void, src: usize, len: usize) -> Result<()>;
    fn event_wait(&self, ev: &Self::Event) -> Result<()>;
    fn event_reset(&self, ev: &Self::Event) -> Result<()>;
    fn list_sync(&self, list: &Self::List) -> Result<()>;
    fn read_chunk(&self, off: u64, dst: &mut [u8]) -> Result<usize>;
    fn read_exact_chunk(&self, off: u64, dst: &mut [u8]) -> Result<()>;
}

struct L0UploadOps<'a> {
    dev: &'a Device,
    copy_group: ikarus_l0::QueueGroup,
    file: &'a std::fs::File,
}

impl UploadOps for L0UploadOps<'_> {
    type List = CmdList;
    type Pool = ikarus_l0::EventPool;
    type Event = ikarus_l0::Event;
    type HostBuf = ikarus_l0::HostBuf;

    fn immediate_list(&self) -> Result<Self::List> { self.dev.immediate_list(self.copy_group, 0).map_err(ze) }
    fn event_pool(&self, count: u32) -> Result<Self::Pool> { self.dev.event_pool(count).map_err(ze) }
    fn pool_event(&self, pool: &Self::Pool, index: u32) -> Result<Self::Event> { pool.event(index).map_err(ze) }
    fn alloc_host(&self, size: usize) -> Result<Self::HostBuf> { self.dev.alloc_host(size, ALIGN as usize).map_err(ze) }
    fn host_ptr(buf: &Self::HostBuf) -> *mut std::ffi::c_void { buf.ptr as *mut _ }
    fn host_slice_mut(buf: &mut Self::HostBuf, len: usize) -> &mut [u8] { &mut buf.as_mut_slice()[..len] }
    fn host_slice(buf: &Self::HostBuf, len: usize) -> &[u8] { &buf.as_slice()[..len] }
    fn free_host(&self, ptr: *mut std::ffi::c_void) -> Result<()> { unsafe { self.dev.free(ptr) }.map_err(ze) }
    fn copy_h2d(&self, list: &Self::List, dst: usize, src: *const std::ffi::c_void, len: usize, ev: &Self::Event) -> Result<()> {
        unsafe { list.copy(dst as *mut _, src, len, Some(ev)) }.map_err(ze)
    }
    fn copy_d2h(&self, list: &Self::List, dst: *mut std::ffi::c_void, src: usize, len: usize) -> Result<()> {
        unsafe { list.copy(dst, src as *const _, len, None) }.map_err(ze)
    }
    fn event_wait(&self, ev: &Self::Event) -> Result<()> { ev.wait().map_err(ze) }
    fn event_reset(&self, ev: &Self::Event) -> Result<()> { ev.reset().map_err(ze) }
    fn list_sync(&self, list: &Self::List) -> Result<()> { list.sync().map_err(ze) }
    fn read_chunk(&self, off: u64, dst: &mut [u8]) -> Result<usize> { read_full(self.file, dst, off) }
    fn read_exact_chunk(&self, off: u64, dst: &mut [u8]) -> Result<()> { self.file.read_exact_at(dst, off).map_err(Into::into) }
}

/// Neon-2 (P1 R10 / #1310): Kern-Upload-Pfad über `UploadOps`.
/// Liefert `(Result<()>, device_unconfirmed)`: bei `device_unconfirmed == true` sind Event, Pool, Liste
/// und betroffene Host-Puffer bewusst per `mem::forget` zurückgehalten (kein `ze*Destroy` / `zeMemFree`
/// während unbestätigter Kopie), und der Aufrufer hält auch das Ziel-Device-`mem` zurück.
fn run_upload_core<O: UploadOps>(
    ops: &O,
    dst_base: usize,
    file_base: u64,
    bytes: u64,
    chunk_size: usize,
    threads: usize,
) -> (Result<()>, bool) {
    let list = match ops.immediate_list() {
        Ok(l) => Mutex::new(l),
        Err(e) => return (Err(e), false),
    };
    let pool = match ops.event_pool(threads as u32) {
        Ok(p) => p,
        Err(e) => return (Err(e), false),
    };
    let n_chunks = bytes.div_ceil(chunk_size as u64);
    let any_copy_submitted = std::sync::atomic::AtomicBool::new(false);
    // Unbestätigte Events/Host-Puffer werden bis nach dem finalen `list_sync()` festgehalten:
    // gelingt `list_sync()`, werden sie sauber abgebaut; scheitert `list_sync()`, bleiben sie per `forget` lebendig.
    let deferred_events: Mutex<Vec<O::Event>> = Mutex::new(Vec::new());
    let deferred_hosts: Mutex<Vec<usize>> = Mutex::new(Vec::new());

    let res: Result<()> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads).map(|t| {
            let (list, pool, any_copy_submitted, deferred_events, deferred_hosts) =
                (&list, &pool, &any_copy_submitted, &deferred_events, &deferred_hosts);
            s.spawn(move || -> Result<()> {
                let mut buf = ops.alloc_host(chunk_size)?;
                let buf_ptr = O::host_ptr(&buf);
                let mut guard = HostBufGuard::new(buf_ptr, |p| ops.free_host(p));
                let ev = ops.pool_event(pool, t as u32)?;
                let mut k = t as u64;
                while k < n_chunks {
                    if guard.inflight {
                        if let Err(e) = ops.event_wait(&ev) {
                            // Kopie unbestätigt: Event & Host-Puffer NICHT im Worker zerstören, an finalen list_sync übergeben!
                            deferred_events.lock().unwrap().push(ev);
                            deferred_hosts.lock().unwrap().push(buf_ptr as usize);
                            return Err(e);
                        }
                        guard.set_inflight(false);
                        ops.event_reset(&ev)?;
                    }
                    let off = k * chunk_size as u64;
                    let len = (bytes - off).min(chunk_size as u64) as usize;
                    let got = ops.read_chunk(file_base + off, O::host_slice_mut(&mut buf, len))?;
                    if got < len {
                        return Err(Error::Format(format!("kurzer Lesevorgang bei {}", file_base + off)));
                    }
                    let l = list.lock().unwrap();
                    ops.copy_h2d(&l, dst_base + off as usize, buf_ptr as *const _, len, &ev)?;
                    drop(l);
                    any_copy_submitted.store(true, std::sync::atomic::Ordering::Release);
                    guard.set_inflight(true);
                    k += threads as u64;
                }
                if guard.inflight {
                    if let Err(e) = ops.event_wait(&ev) {
                        deferred_events.lock().unwrap().push(ev);
                        deferred_hosts.lock().unwrap().push(buf_ptr as usize);
                        return Err(e);
                    }
                    guard.set_inflight(false);
                }
                guard.finish()
            })
        }).collect();
        let mut first_err: Option<Error> = None;
        for h in hs {
            if let Err(e) = h.join().expect("Upload-Faden")
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        if let Some(e) = first_err { Err(e) } else { Ok(()) }
    });

    // Immer `list_sync()` ausführen, sobald mindestens eine Kopie eingereicht wurde (auch nach `ev.wait`-Fehler!).
    let submitted = any_copy_submitted.load(std::sync::atomic::Ordering::Acquire);
    let sync_res = if submitted || res.is_ok() {
        ops.list_sync(&list.lock().unwrap())
    } else {
        Ok(())
    };

    if let Err(sync_err) = sync_res {
        // Gerätearbeit bleibt unbestätigt: Event, Host-Puffer, Pool und Liste NICHT zerstören (kein UAF!).
        let evs = std::mem::take(&mut *deferred_events.lock().unwrap());
        std::mem::forget(evs);
        let _ = std::mem::take(&mut *deferred_hosts.lock().unwrap());
        std::mem::forget(pool);
        std::mem::forget(list);
        return (Err(res.err().unwrap_or(sync_err)), true);
    }

    // `list_sync()` war erfolgreich -> Gerät ist nachweislich ruhig, zurückgehaltene Host-Puffer & Events sicher freigeben!
    for ptr in deferred_hosts.into_inner().unwrap() {
        let _ = ops.free_host(ptr as *mut _);
    }
    drop(deferred_events);
    drop(pool);
    drop(list);
    (res, false)
}

/// Neon-2 (P1 R10 / #1310): Kern-Verify-Pfad über `UploadOps`.
/// Bei `list_sync`-Fehler während laufender D2H-Kopie werden Host-Puffer UND Liste per `mem::forget`
/// zurückgehalten (kein vorzeitiges `zeMemFree` / `zeCommandListDestroy`).
fn run_verify_core<O: UploadOps>(
    ops: &O,
    src_base: usize,
    file_base: u64,
    bytes: u64,
    chunk_size: usize,
) -> Result<()> {
    let list = ops.immediate_list()?;
    let host = ops.alloc_host(chunk_size)?;
    let host_ptr = O::host_ptr(&host);
    let mut guard = HostBufGuard::new(host_ptr, |p| ops.free_host(p));
    let mut want = vec![0u8; chunk_size];
    let mut off = 0u64;
    while off < bytes {
        let len = (bytes - off).min(chunk_size as u64) as usize;
        ops.copy_d2h(&list, host_ptr, src_base + off as usize, len)?;
        guard.set_inflight(true);
        if let Err(e) = ops.list_sync(&list) {
            // D2H-Kopie unbestätigt: Liste & Host-Puffer nicht zerstören; Aufrufer darf `ds` nicht vorzeitig freigeben.
            std::mem::forget(list);
            return Err(e);
        }
        guard.set_inflight(false);
        ops.read_exact_chunk(file_base + off, &mut want[..len])?;
        let got = O::host_slice(&host, len);
        if got != &want[..len] {
            let i = got.iter().zip(&want[..len]).position(|(a, b)| a != b).unwrap();
            return Err(Error::Format(format!("VRAM weicht ab bei Dateiversatz {}", file_base + off + i as u64)));
        }
        off += len as u64;
    }
    guard.finish()
}

/// Lädt `[data_start, data_start + limit)` des Shards (ohne `limit`: bis zum Ende der Tensordaten).
pub fn upload_shard(dev: &Device, g: &GgufFile, threads: usize, limit: Option<u64>) -> Result<(DeviceShard, UploadStats)> {
    upload_shard_parts(dev, g, threads, limit, &[])
}

/// File span actually uploaded, including leading alignment padding.
pub fn shard_bytes(g: &GgufFile) -> u64 {
    let end = g.tensors.iter().map(|t| g.data_start + t.offset + t.bytes).max().unwrap_or(g.data_start);
    end - g.data_start / ALIGN * ALIGN
}

/// Wie `upload_shard`; `parts` (Dateiversatz, Länge) liegen in einzeln freigebbaren Stücken
/// (`DeviceShard::release`), Adressen bleiben 1:1 wie im GGUF.
pub fn upload_shard_parts(dev: &Device, g: &GgufFile, threads: usize, limit: Option<u64>, parts: &[(u64, u64)])
    -> Result<(DeviceShard, UploadStats)> {
    let file_base = g.data_start / ALIGN * ALIGN;
    let data_end = file_base + shard_bytes(g);
    let end = limit.map_or(data_end, |l| (g.data_start + l).min(data_end));
    let bytes = end - file_base;
    let copy = dev.copy_group().ok_or_else(|| Error::Format("keine Copy-Engine".into()))?;
    let file_base_ = file_base;
    let (mem, vm) = if parts.is_empty() {
        (dev.alloc_device(bytes as usize, 1 << 21).map_err(ze)?, None)
    } else {
        let rel: Vec<(usize, usize)> = parts.iter().map(|&(o, l)| ((o - file_base_) as usize, l as usize)).collect();
        let vm = dev.alloc_virtual(bytes as usize, &rel).map_err(ze)?;
        (DevicePtr { ptr: vm.ptr, size: bytes as usize }, Some(vm))
    };
    let free_mem = |vm: Option<ikarus_l0::VirtualMem>, device_unconfirmed: bool| {
        if device_unconfirmed {
            // Unbestätigte Gerätekopie auf `mem`: nicht vorzeitig freigeben (UAF vermeiden).
            if let Some(v) = vm { std::mem::forget(v); }
            return;
        }
        if vm.is_none() { let _ = unsafe { dev.free(mem.ptr) }; }
    };
    let file = match OpenOptions::new().read(true).open(&g.path) {
        Ok(f) => f,
        Err(e) => { free_mem(vm, false); return Err(e.into()); }
    };
    let t0 = std::time::Instant::now();
    let ops = L0UploadOps { dev, copy_group: copy, file: &file };
    let (res, unconfirmed) = run_upload_core(&ops, mem.ptr as usize, file_base, bytes, CHUNK, threads);
    if let Err(e) = res {
        free_mem(vm, unconfirmed);
        return Err(e);
    }
    let seconds = t0.elapsed().as_secs_f64();
    Ok((DeviceShard { mem, vm, file_base, data_start: g.data_start, bytes }, UploadStats { bytes, seconds }))
}

fn read_full(f: &std::fs::File, buf: &mut [u8], mut off: u64) -> Result<usize> {
    let mut done = 0;
    while done < buf.len() {
        let n = f.read_at(&mut buf[done..], off)?;
        if n == 0 { break; }
        done += n;
        off += n as u64;
    }
    Ok(done)
}

/// Liest den Gerätespeicher zurück und vergleicht ihn Byte für Byte mit der Datei.
/// Hinweis (#1310): Scheitert `list.sync()` nach eingereichter D2H-Kopie, bleiben Liste und Ziel-Host-Puffer
/// unzerstört; der Aufrufer darf den Quell-Shard `ds` nach einem solchen Sync-Fehler nicht vorzeitig freigeben.
pub fn verify_shard(dev: &Device, g: &GgufFile, ds: &DeviceShard) -> Result<()> {
    let copy = dev.copy_group().ok_or_else(|| Error::Format("keine Copy-Engine".into()))?;
    let f = std::fs::File::open(&g.path)?;
    let ops = L0UploadOps { dev, copy_group: copy, file: &f };
    run_verify_core(&ops, ds.mem.ptr as usize, ds.file_base, ds.bytes, CHUNK)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[derive(Default)]
    struct SimState {
        host_allocs: usize,
        host_frees: usize,
        list_creates: usize,
        list_destroys: usize,
        pool_creates: usize,
        pool_destroys: usize,
        event_creates: usize,
        event_destroys: usize,
        sync_calls: usize,
        inflight_copies: usize,
        active_hosts: std::collections::HashSet<usize>,
        active_events: std::collections::HashSet<u32>,
        premature_destroys: usize,
    }

    struct SimList(Arc<Mutex<SimState>>);
    impl Drop for SimList {
        fn drop(&mut self) {
            let mut s = self.0.lock().unwrap();
            if s.inflight_copies > 0 { s.premature_destroys += 1; }
            s.list_destroys += 1;
        }
    }
    struct SimPool(Arc<Mutex<SimState>>);
    impl Drop for SimPool {
        fn drop(&mut self) {
            let mut s = self.0.lock().unwrap();
            if s.inflight_copies > 0 { s.premature_destroys += 1; }
            s.pool_destroys += 1;
        }
    }
    struct SimEvent {
        id: u32,
        host_ptr: Mutex<Option<usize>>,
        st: Arc<Mutex<SimState>>,
    }
    impl Drop for SimEvent {
        fn drop(&mut self) {
            let mut s = self.st.lock().unwrap();
            if s.active_events.contains(&self.id) { s.premature_destroys += 1; }
            s.event_destroys += 1;
        }
    }
    struct SimHostBuf(Vec<u8>);

    #[derive(Default)]
    struct SimFaults {
        fail_list: bool,
        fail_pool: bool,
        fail_event: bool,
        fail_read_at: Option<u64>,
        short_read_at: Option<u64>,
        fail_copy_at: Option<u64>,
        fail_wait_at: Option<usize>,
        fail_reset_at: Option<usize>,
        fail_sync: bool,
        corrupt_d2h: bool,
    }

    struct SimOps {
        st: Arc<Mutex<SimState>>,
        faults: SimFaults,
        data: Vec<u8>,
        wait_calls: std::sync::atomic::AtomicUsize,
        reset_calls: std::sync::atomic::AtomicUsize,
    }

    impl SimOps {
        fn new(bytes: usize, faults: SimFaults) -> Self {
            let data: Vec<u8> = (0..bytes).map(|i| ((i * 13 + 7) & 0xff) as u8).collect();
            Self {
                st: Arc::new(Mutex::new(SimState::default())),
                faults,
                data,
                wait_calls: std::sync::atomic::AtomicUsize::new(0),
                reset_calls: std::sync::atomic::AtomicUsize::new(0),
            }
        }
    }

    impl UploadOps for SimOps {
        type List = SimList;
        type Pool = SimPool;
        type Event = SimEvent;
        type HostBuf = SimHostBuf;

        fn immediate_list(&self) -> Result<Self::List> {
            if self.faults.fail_list { return Err(Error::Format("sim list fail".into())); }
            self.st.lock().unwrap().list_creates += 1;
            Ok(SimList(self.st.clone()))
        }
        fn event_pool(&self, _count: u32) -> Result<Self::Pool> {
            if self.faults.fail_pool { return Err(Error::Format("sim pool fail".into())); }
            self.st.lock().unwrap().pool_creates += 1;
            Ok(SimPool(self.st.clone()))
        }
        fn pool_event(&self, _pool: &Self::Pool, index: u32) -> Result<Self::Event> {
            if self.faults.fail_event { return Err(Error::Format("sim event fail".into())); }
            self.st.lock().unwrap().event_creates += 1;
            Ok(SimEvent { id: index, host_ptr: Mutex::new(None), st: self.st.clone() })
        }
        fn alloc_host(&self, size: usize) -> Result<Self::HostBuf> {
            self.st.lock().unwrap().host_allocs += 1;
            Ok(SimHostBuf(vec![0u8; size]))
        }
        fn host_ptr(buf: &Self::HostBuf) -> *mut std::ffi::c_void { buf.0.as_ptr() as *mut _ }
        fn host_slice_mut(buf: &mut Self::HostBuf, len: usize) -> &mut [u8] { &mut buf.0[..len] }
        fn host_slice(buf: &Self::HostBuf, len: usize) -> &[u8] { &buf.0[..len] }
        fn free_host(&self, ptr: *mut std::ffi::c_void) -> Result<()> {
            let mut s = self.st.lock().unwrap();
            if s.active_hosts.contains(&(ptr as usize)) { s.premature_destroys += 1; }
            s.host_frees += 1;
            Ok(())
        }
        fn copy_h2d(&self, _list: &Self::List, _dst: usize, src: *const std::ffi::c_void, _len: usize, ev: &Self::Event) -> Result<()> {
            if self.faults.fail_copy_at == Some(_dst as u64) { return Err(Error::Format("sim copy fail".into())); }
            *ev.host_ptr.lock().unwrap() = Some(src as usize);
            let mut s = self.st.lock().unwrap();
            s.inflight_copies += 1;
            s.active_hosts.insert(src as usize);
            s.active_events.insert(ev.id);
            Ok(())
        }
        fn copy_d2h(&self, _list: &Self::List, dst: *mut std::ffi::c_void, src: usize, len: usize) -> Result<()> {
            if self.faults.fail_copy_at == Some(src as u64) { return Err(Error::Format("sim d2h fail".into())); }
            {
                let mut s = self.st.lock().unwrap();
                s.inflight_copies += 1;
                s.active_hosts.insert(dst as usize);
            }
            unsafe {
                std::ptr::copy_nonoverlapping(self.data.as_ptr().add(src), dst as *mut u8, len);
                if self.faults.corrupt_d2h && len > 0 { *(dst as *mut u8) ^= 0xff; }
            }
            Ok(())
        }
        fn event_wait(&self, ev: &Self::Event) -> Result<()> {
            let n = self.wait_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.faults.fail_wait_at == Some(n) { return Err(Error::Format("sim wait fail".into())); }
            let mut s = self.st.lock().unwrap();
            s.inflight_copies = s.inflight_copies.saturating_sub(1);
            s.active_events.remove(&ev.id);
            if let Some(hp) = ev.host_ptr.lock().unwrap().take() {
                s.active_hosts.remove(&hp);
            }
            Ok(())
        }
        fn event_reset(&self, _ev: &Self::Event) -> Result<()> {
            let n = self.reset_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if self.faults.fail_reset_at == Some(n) { return Err(Error::Format("sim reset fail".into())); }
            Ok(())
        }
        fn list_sync(&self, _list: &Self::List) -> Result<()> {
            let mut s = self.st.lock().unwrap();
            s.sync_calls += 1;
            if self.faults.fail_sync { return Err(Error::Format("sim sync fail".into())); }
            s.inflight_copies = 0;
            s.active_hosts.clear();
            s.active_events.clear();
            Ok(())
        }
        fn read_chunk(&self, off: u64, dst: &mut [u8]) -> Result<usize> {
            if self.faults.fail_read_at == Some(off) { return Err(Error::Format("sim read fail".into())); }
            let len = dst.len();
            if self.faults.short_read_at == Some(off) {
                dst[..len / 2].copy_from_slice(&self.data[off as usize..off as usize + len / 2]);
                return Ok(len / 2);
            }
            dst.copy_from_slice(&self.data[off as usize..off as usize + len]);
            Ok(len)
        }
        fn read_exact_chunk(&self, off: u64, dst: &mut [u8]) -> Result<()> {
            if self.faults.fail_read_at == Some(off) { return Err(Error::Format("sim read_exact fail".into())); }
            dst.copy_from_slice(&self.data[off as usize..off as usize + dst.len()]);
            Ok(())
        }
    }

    #[test]
    fn r10_real_upload_and_verify_error_paths_and_handle_lifetimes() {
        let bytes = 4096u64;
        let chunk = 1024usize;

        // 1. Happy path Upload (2 Worker, 4 Chunks): exakte Bilanz, 0 premature_destroys, unconfirmed=false
        {
            let ops = SimOps::new(bytes as usize, SimFaults::default());
            let (res, unconfirmed) = run_upload_core(&ops, 0, 0, bytes, chunk, 2);
            assert!(res.is_ok());
            assert!(!unconfirmed);
            let s = ops.st.lock().unwrap();
            assert_eq!((s.host_allocs, s.host_frees), (2, 2));
            assert_eq!((s.list_creates, s.list_destroys), (1, 1));
            assert_eq!((s.pool_creates, s.pool_destroys), (1, 1));
            assert_eq!((s.event_creates, s.event_destroys), (2, 2));
            assert_eq!(s.premature_destroys, 0);
        }

        // 2. Upload-Fehler mit bestätigtem list_sync (event, read, short_read, copy, reset, AND wait-Fehler mit erfolgreichem list_sync!):
        //    MUSS alles sauber freigeben/zerstören, 0 Leaks, 0 premature_destroys, unconfirmed=false!
        for faults in [
            SimFaults { fail_list: true, ..Default::default() },
            SimFaults { fail_pool: true, ..Default::default() },
            SimFaults { fail_event: true, ..Default::default() },
            SimFaults { fail_read_at: Some(0), ..Default::default() },
            SimFaults { short_read_at: Some(1024), ..Default::default() },
            SimFaults { fail_copy_at: Some(0), ..Default::default() },
            SimFaults { fail_reset_at: Some(0), ..Default::default() },
            // Wait-Fehler, aber list_sync() gelingt danach -> Gerät bestätigt ruhig, alles sauber abgebaut!
            SimFaults { fail_wait_at: Some(0), fail_sync: false, ..Default::default() },
        ] {
            let ops = SimOps::new(bytes as usize, faults);
            let (res, unconfirmed) = run_upload_core(&ops, 0, 0, bytes, chunk, 2);
            assert!(res.is_err());
            assert!(!unconfirmed);
            let s = ops.st.lock().unwrap();
            assert_eq!(s.host_allocs, s.host_frees, "host leak");
            assert_eq!(s.list_creates, s.list_destroys, "list leak");
            assert_eq!(s.pool_creates, s.pool_destroys, "pool leak");
            assert_eq!(s.event_creates, s.event_destroys, "event leak");
            assert_eq!(s.premature_destroys, 0, "premature destroy");
        }

        // 3. Upload Wait-Fehler UND list_sync-Fehler (Kopie bleibt unbestätigt!):
        //    list_sync WIRD versucht, unconfirmed=true, und KEIN Event/Pool/List/HostBuf wird vorzeitig zerstört (0 premature_destroys)!
        {
            let ops = SimOps::new(bytes as usize, SimFaults { fail_wait_at: Some(0), fail_sync: true, ..Default::default() });
            let (res, unconfirmed) = run_upload_core(&ops, 0, 0, bytes, chunk, 1);
            assert!(res.is_err());
            assert!(unconfirmed, "device must remain unconfirmed");
            let s = ops.st.lock().unwrap();
            assert_eq!(s.sync_calls, 1, "list_sync must be attempted even after ev.wait error");
            assert_eq!(s.premature_destroys, 0, "no handle or host buf may be destroyed while copy is inflight");
            assert_eq!(s.host_frees, 0);
            assert_eq!(s.event_destroys, 0);
            assert_eq!(s.pool_destroys, 0);
            assert_eq!(s.list_destroys, 0);
        }

        // 4. Verify Happy Path + Fehler ohne laufende Kopie (copy, read_exact, mismatch) -> 100% Bilanz, 0 premature_destroys
        for (faults, expect_ok) in [
            (SimFaults::default(), true),
            (SimFaults { fail_copy_at: Some(0), ..Default::default() }, false),
            (SimFaults { fail_read_at: Some(1024), ..Default::default() }, false),
            (SimFaults { corrupt_d2h: true, ..Default::default() }, false),
        ] {
            let ops = SimOps::new(bytes as usize, faults);
            let r = run_verify_core(&ops, 0, 0, bytes, chunk);
            assert_eq!(r.is_ok(), expect_ok);
            let s = ops.st.lock().unwrap();
            assert_eq!((s.host_allocs, s.host_frees), (1, 1));
            assert_eq!((s.list_creates, s.list_destroys), (1, 1));
            assert_eq!(s.premature_destroys, 0);
        }

        // 5. Verify Sync-Fehler während D2H-Kopie -> Host-Puffer UND Liste bleiben am Leben (0 premature_destroys!)
        {
            let ops = SimOps::new(bytes as usize, SimFaults { fail_sync: true, ..Default::default() });
            assert!(run_verify_core(&ops, 0, 0, bytes, chunk).is_err());
            let s = ops.st.lock().unwrap();
            assert_eq!(s.premature_destroys, 0);
            assert_eq!(s.host_frees, 0);
            assert_eq!(s.list_destroys, 0);
        }
    }
}

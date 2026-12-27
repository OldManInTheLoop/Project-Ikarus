//! Ein Aufruf lädt das ganze Modell: Gerät, Gewichte bitgleich im VRAM, Katalog,
//! PLE-Zugriff auf der SSD (immer O_DIRECT: PLE bleibt auf der SSD) und Sprachfix.

use crate::catalog::{Catalog, Tensor};
use crate::dataset::Dataset;
use crate::gguf::{Error, Result};
use crate::langfix::Langfix;
use crate::ple::{PleHash, PleTable};
use crate::upload::{self, DeviceShard};
use ikarus_l0::Device;
use std::path::PathBuf;
use std::time::Instant;

/// PCI-Device-ID der Intel Arc Pro B70.
pub const B70: u32 = 0xe223;

#[derive(Clone, Debug)]
pub struct LoadOptions {
    /// Erster Shard (`…-00001-of-00002.gguf`).
    pub gguf: PathBuf,
    pub langfix: Option<PathBuf>,
    pub pci_device_id: u32,
    pub upload_threads: usize,
    /// Nach dem Upload alles zurücklesen und mit der Datei vergleichen (dauert etwa doppelt so lang).
    pub verify_readback: bool,
    /// Routed-Experten in einzeln freigebbarem VRAM (für Umpacken und Freigeben, `Model::release`).
    pub releasable_experts: bool,
    /// Ordner mit dem MTP-Kopf, wenn das Modell keinen mitbringt (Flash-Next).
    pub mtp_head: Option<PathBuf>,
}

impl LoadOptions {
    pub fn new(gguf: impl Into<PathBuf>) -> Self {
        LoadOptions { gguf: gguf.into(), langfix: None, pci_device_id: B70, upload_threads: 8, verify_readback: false, releasable_experts: false, mtp_head: None }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LoadReport {
    pub header_s: f64,
    pub catalog_s: f64,
    pub device_s: f64,
    pub upload_s: f64,
    pub verify_s: f64,
    pub upload_bytes: u64,
    pub total_s: f64,
}

pub struct Model {
    pub dataset: Dataset,
    pub catalog: Catalog,
    pub weights: DeviceShard,
    pub ple: PleTable,
    pub ple_hash: PleHash,
    pub langfix: Option<Langfix>,
    pub report: LoadReport,
    pub expert_use: ExpertUse,
    /// Dichte Gewichte und Expertenarena, wenn die Experten nicht in den VRAM passen. `weights` ist dann leer.
    pub offload: Option<crate::offload::Offload>,
    /// Zuletzt, damit der Kontext nach dem Freigeben der Gewichte zerstört wird.
    pub device: Device,
}

/// Zählt lebende Engines und merkt sich, ob GGUF-Experten freigegeben wurden. Freigegebene Seiten sind nicht mehr
/// abgebildet: Jeder spätere Zugriff ist ein Seitenfehler (CAT-Fehler, DEVICE_LOST 0x70000001).
#[derive(Default)]
pub struct ExpertUse { state: std::sync::Mutex<(usize, bool)> }

/// Anspruch einer Engine auf die GGUF-Gewichte; endet mit dem Drop.
pub struct ExpertLease<'m> { owner: &'m ExpertUse }

impl ExpertUse {
    fn lock(&self) -> std::sync::MutexGuard<'_, (usize, bool)> { self.state.lock().unwrap_or_else(|e| e.into_inner()) }
    /// Vor dem ersten Gerätezugriff einer Engine. Fehler, wenn die Experten schon freigegeben sind.
    pub fn lease(&self) -> Result<ExpertLease<'_>> {
        let mut s = self.lock();
        if s.1 { return Err(Error::Format("GGUF-Experten dieses Modells sind schon freigegeben; Modell für eine weitere Engine neu laden".into())); }
        s.0 += 1;
        Ok(ExpertLease { owner: self })
    }
}

impl ExpertLease<'_> {
    /// Vor der ersten Freigabe. Fehler, solange eine andere Engine am selben Modell lebt. Wiederholbar.
    pub fn begin_release(&self) -> Result<()> {
        let mut s = self.owner.lock();
        if s.0 != 1 { return Err(Error::Format(format!("GGUF-Experten nicht freigebbar: {} Engines nutzen das Modell", s.0))); }
        s.1 = true;
        Ok(())
    }
}

impl Drop for ExpertLease<'_> { fn drop(&mut self) { self.owner.lock().0 -= 1; } }

fn ze(e: impl std::fmt::Display) -> Error { Error::Format(format!("Level Zero: {e}")) }

impl Model {
    pub fn load(o: &LoadOptions) -> Result<Self> {
        let t = Instant::now();
        let mut r = LoadReport::default();
        let dataset = Dataset::open(&o.gguf)?;
        r.header_s = t.elapsed().as_secs_f64();
        let mut catalog = Catalog::build(&dataset)?;
        catalog.config.check_engine_form()?;
        let ple_hash = PleHash::from_dataset(&dataset)?;
        let ple = PleTable::open(&dataset, true)?;
        let langfix = match &o.langfix {
            Some(p) => { let l = Langfix::open(p)?; l.check_model(catalog.config.n_embd, catalog.config.n_vocab)?; Some(l) }
            None => None,
        };
        r.catalog_s = t.elapsed().as_secs_f64() - r.header_s;
        let t1 = Instant::now();
        let device = Device::open(o.pci_device_id).map_err(ze)?;
        r.device_s = t1.elapsed().as_secs_f64();
        if catalog.config.is_flash_next() {
            if o.verify_readback { return Err(Error::Format("Rücklesen ist mit ausgelagerten Experten nicht möglich".into())); }
            let t2 = Instant::now();
            let off = crate::offload::Offload::load(&device, &mut catalog, &dataset.shards[0].path, o.upload_threads, o.mtp_head.as_deref())?;
            r.upload_s = t2.elapsed().as_secs_f64();
            r.upload_bytes = off.dense_bytes() as u64;
            r.total_s = t.elapsed().as_secs_f64();
            let weights = DeviceShard { mem: ikarus_l0::DevicePtr { ptr: std::ptr::null_mut(), size: 0 }, vm: None, file_base: 0, data_start: 0, bytes: 0 };
            return Ok(Model { dataset, catalog, weights, ple, ple_hash, langfix, report: r, expert_use: ExpertUse::default(), offload: Some(off), device });
        }
        // Alle Gerätetensoren liegen in Shard 0; die PLE-Tabelle (Shard 1) bleibt auf der SSD.
        if let Some(t) = catalog.device_tensors(true).iter().find(|t| t.shard != 0) {
            return Err(Error::Format(format!("{} liegt nicht in Shard 0", t.name)));
        }
        let parts: Vec<(u64, u64)> = if o.releasable_experts {
            catalog.layers.iter().flat_map(|l| [&l.moe.gate_exps, &l.moe.up_exps, &l.moe.down_exps])
                .map(|t| (t.file_offset, t.bytes)).collect()
        } else { Vec::new() };
        let (weights, st) = upload::upload_shard_parts(&device, &dataset.shards[0], o.upload_threads, None, &parts)?;
        r.upload_s = st.seconds;
        r.upload_bytes = st.bytes;
        let m = Model { dataset, catalog, weights, ple, ple_hash, langfix, report: r, expert_use: ExpertUse::default(), offload: None, device };
        if o.verify_readback {
            let t2 = Instant::now();
            upload::verify_shard(&m.device, &m.dataset.shards[0], &m.weights)?;
            let mut m = m;
            m.report.verify_s = t2.elapsed().as_secs_f64();
            m.report.total_s = t.elapsed().as_secs_f64();
            return Ok(m);
        }
        let mut m = m;
        m.report.total_s = t.elapsed().as_secs_f64();
        Ok(m)
    }

    /// Geräteadresse eines Katalogtensors. `None` für die PLE-Tabelle (bleibt auf der SSD).
    pub fn device_ptr(&self, t: &Tensor) -> Option<*mut std::ffi::c_void> {
        if t.shard != 0 { return None; }
        if let Some(o) = &self.offload { return o.device_ptr(t); }
        self.weights.ptr_at_file_offset(t.file_offset, t.bytes)
    }
}

impl Model {
    /// Gibt den VRAM eines Tensors frei (nur mit `releasable_experts`, nur Routed-Experten).
    /// Liefert die frei gewordenen Bytes; danach ist `device_ptr(t)` ungültig.
    /// # Safety
    /// Danach liest kein Kernel mehr aus diesem Tensor.
    pub unsafe fn release(&self, t: &Tensor) -> Result<usize> { unsafe { self.weights.release(t.file_offset, t.bytes) } }
}

impl Drop for Model {
    fn drop(&mut self) {
        if let Some(o) = &mut self.offload { o.free(&self.device); return; }
        if self.weights.vm.take().is_some() { return; }
        // SAFETY: Gewichte stammen aus diesem Kontext; danach nutzt sie niemand mehr.
        let _ = unsafe { self.device.free(self.weights.mem.ptr) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_engine_after_expert_release() {
        let u = ExpertUse::default();
        let a = u.lease().unwrap();
        a.begin_release().unwrap();
        a.begin_release().unwrap(); // gestaffelte Freigabe
        assert!(u.lease().is_err(), "zweite Engine neben der freigebenden");
        drop(a);
        assert!(u.lease().is_err(), "Seiten bleiben auch nach dem Drop der ersten Engine weg");
    }

    #[test]
    fn no_release_under_a_living_engine() {
        let u = ExpertUse::default();
        let exact = u.lease().unwrap();
        let fast = u.lease().unwrap();
        assert!(fast.begin_release().is_err());
        assert!(u.lease().is_ok(), "abgelehnte Freigabe sperrt nichts");
        drop(exact);
        fast.begin_release().unwrap();
    }
}

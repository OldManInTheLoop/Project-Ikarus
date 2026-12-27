//! Startup planning only. Never resize a running sequence or change its precision.
use ikarus_loader::{Dataset, catalog::Catalog, model::LoadOptions, upload};
use std::{
    fs,
    os::fd::AsRawFd,
    path::{Path, PathBuf},
};
const MIB: usize = 1 << 20;
const HOST_GUARD: usize = 512 * MIB;

fn names(dir: &Path, prefix: &str) -> Result<Vec<PathBuf>, String> {
    let mut out = vec![];
    for entry in fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| e.to_string())?;
        if entry
            .file_name()
            .to_string_lossy()
            .strip_prefix(prefix)
            .is_some_and(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
        {
            out.push(entry.path());
        }
    }
    Ok(out)
}

fn display(card: &Path) -> bool {
    let Ok(entries) = fs::read_dir(card) else {
        return true;
    };
    let mut seen = false;
    for entry in entries {
        let Ok(e) = entry else { return true };
        if !e.file_name().to_string_lossy().starts_with("card") {
            continue;
        }
        seen = true;
        if !fs::read_to_string(e.path().join("status")).is_ok_and(|s| s.trim() == "disconnected") {
            return true;
        }
    }
    !seen // unavailable connector state gets the desktop reserve
}

// Linux xe_drm.h, DRM_IOCTL_XE_DEVICE_QUERY on x86_64.
#[repr(C)]
#[derive(Default)]
struct Query {
    extensions: u64,
    query: u32,
    size: u32,
    data: u64,
    reserved: [u64; 2],
}
fn vram(data: &[u64]) -> Result<usize, String> {
    let Some((&n, rows)) = data.split_first() else {
        return Err("empty Xe reply".into());
    };
    if rows.len() % 11 != 0 || n as usize != rows.len() / 11 {
        return Err("bad Xe region table".into());
    }
    let mut free = 0usize;
    let mut found = false;
    for region in rows.chunks_exact(11).filter(|r| r[0] as u16 == 1) {
        let (total, used) = (region[1], region[2]);
        if used == 0 || used > total {
            return Err("Xe VRAM usage unavailable or inconsistent".into());
        }
        found = true;
        free = free
            .checked_add((total - used) as usize)
            .ok_or("Xe size overflow")?;
    }
    found.then_some(free).ok_or("no Xe VRAM".into())
}
fn free(node: &Path) -> Result<usize, String> {
    unsafe extern "C" {
        fn ioctl(fd: i32, request: std::ffi::c_ulong, ...) -> i32;
    }
    let f = fs::File::open(node).map_err(|e| format!("{}: {e}", node.display()))?;
    let query = |q: &mut Query| {
        // SAFETY: first call is size-only. Second uses aligned storage of exactly q.size bytes.
        if unsafe { ioctl(f.as_raw_fd(), 0xc028_6440, q as *mut Query) } != 0 {
            return Err(format!(
                "Xe memory query: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(())
    };
    let mut q = Query {
        query: 1,
        ..Default::default()
    };
    query(&mut q)?;
    if q.size == 0 || q.size > 65536 || q.size % 8 != 0 {
        return Err("invalid Xe reply size".into());
    }
    let mut data = vec![0u64; q.size as usize / 8];
    q.data = data.as_mut_ptr() as u64;
    query(&mut q)?;
    if q.size as usize != data.len() * 8 {
        return Err("Xe region table changed".into());
    }
    vram(&data)
}

#[derive(Clone)]
pub struct Plan {
    card: PathBuf,
    node: PathBuf,
    base: usize,
    desktop: usize,
    /// Experts in RAM, the pool takes the rest of the VRAM.
    pub offload: bool,
}
fn mib(key: &str, default: usize) -> Result<usize, String> {
    match std::env::var(key) {
        Err(std::env::VarError::NotPresent) => Ok(default * MIB),
        v => v
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .and_then(|v| v.checked_mul(MIB))
            .ok_or(format!("invalid {key}")),
    }
}
fn host() -> Result<usize, String> {
    ikarus_adapter::available_ram()
        .ok_or("RAM availability unknown")?
        .checked_sub(HOST_GUARD)
        .ok_or("insufficient RAM reserve".into())
}
fn choose(
    max: usize,
    ram: usize,
    gpu: usize,
    need: impl Fn(usize) -> (usize, usize),
) -> Result<usize, String> {
    (1..=max)
        .rev()
        .find(|&n| {
            let (h, d) = need(n);
            h <= ram && d <= gpu
        })
        .ok_or_else(|| {
            format!(
                "memory budget too small: host={ram}, device={gpu}, minimum={:?}",
                need(1)
            )
        })
}
impl Plan {
    fn locate(root: &Path, id: u32) -> Result<(PathBuf, PathBuf), String> {
        let cards = names(root, "card")?
            .into_iter()
            .filter(|c| {
                let read =
                    |k: &str| fs::read_to_string(c.join("device").join(k)).unwrap_or_default();
                read("vendor").trim() == "0x8086" && read("device").trim() == format!("0x{id:04x}")
            })
            .collect::<Vec<_>>();
        let [card] = cards.as_slice() else {
            return Err(format!("expected one Intel DRM card for {id:#x}"));
        };
        let nodes = names(&card.join("device/drm"), "renderD")?;
        let [node] = nodes.as_slice() else {
            return Err("ambiguous DRM render node".into());
        };
        Ok((
            card.clone(),
            Path::new("/dev/dri").join(node.file_name().unwrap()),
        ))
    }
    /// Room the vision encoder takes while it reads a picture. The expert pool lends its own, other models must keep it free.
    pub fn reserve(&mut self, bytes: usize) { self.base = self.base.saturating_add(bytes); }
    pub fn budget(&self) -> Result<usize, String> { self.remaining(false) }
    // A concurrent user can consume the guard after startup. Refuse new pages only.
    pub fn remaining(&self, running: bool) -> Result<usize, String> {
        let gpu = free(&self.node)?;
        let monitor = display(&self.card);
        let guard = self
            .base
            .saturating_add(if monitor { self.desktop } else { 0 });
        eprintln!(
            "memory {:?} {:?} free={gpu} display_or_unknown={monitor} reserve={guard}",
            self.card, self.node
        );
        if running { return Ok(gpu.saturating_sub(guard)); }
        gpu.checked_sub(guard)
            .ok_or("insufficient VRAM reserve".into())
    }
    /// The card's free VRAM above the reserves.
    pub fn card(id: u32, offload: bool) -> Result<Self, String> {
        let (card, node) = Self::locate(Path::new("/sys/class/drm"), id)?;
        Ok(Self { offload, card, node, base: mib("IKARUS_VRAM_RESERVE_MIB", 512)?, desktop: mib("IKARUS_DISPLAY_RESERVE_MIB", 1024)? })
    }
    pub fn begin(lo: &mut LoadOptions) -> Result<Option<Self>, String> {
        let ds = Dataset::open(&lo.gguf).map_err(|e| e.to_string())?;
        let offload = Catalog::build(&ds).map_err(|e| e.to_string())?.config.is_flash_next();
        match std::env::var("IKARUS_MEMORY_AUTO").as_deref() {
            // The expert pool always takes what is left of the VRAM.
            _ if offload => (),
            Ok("0") | Err(std::env::VarError::NotPresent) => return Ok(None),
            Ok("1") => (),
            _ => return Err("IKARUS_MEMORY_AUTO must be 0 or 1".into()),
        }
        let plan = Self::card(lo.pci_device_id, offload)?;
        if offload { plan.budget()?; return Ok(Some(plan)); } // `Offload::load` checks the RAM
        let weights = upload::shard_bytes(&ds.shards[0]) as usize;
        let ram = host()?;
        lo.upload_threads = choose(lo.upload_threads, ram, plan.budget()?, |n| {
            (n * upload::CHUNK, weights)
        })?;
        eprintln!(
            "memory architecture={:?} weights={weights} host_budget={ram} upload_threads={}",
            ds.architecture(),
            lo.upload_threads
        );
        Ok(Some(plan))
    }
    pub fn slots(
        &self,
        max: usize,
        engine: &ikarus_engine::engine::Engine<'_>,
    ) -> Result<usize, String> {
        let ram = host()?;
        let gpu = self.budget()?;
        let need = |n| engine.extra_resident_bytes(n);
        let slots = choose(max, ram, gpu, need)?;
        eprintln!(
            "memory slots={slots}/{max} extra(host,device)={:?} host_budget={ram}",
            need(slots)
        );
        Ok(slots)
    }
    pub fn check(&self) -> Result<(), String> {
        self.budget()?;
        host()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_and_inconsistent_usage_are_not_free() {
        let mut rows = [0u64; 23];
        rows[0] = 2;
        rows[2] = 999;
        rows[3] = 1;
        rows[12] = 1;
        rows[13] = 100;
        assert!(vram(&rows).is_err());
        rows[14] = 101;
        assert!(vram(&rows).is_err());
        rows[14] = 100;
        assert_eq!(vram(&rows), Ok(0));
        rows[14] = 42;
        assert_eq!(vram(&rows), Ok(58));
        assert!(vram(&rows[..22]).is_err());
        rows[1] = 1;
        assert_eq!(vram(&rows), Ok(1056));
    }
    #[test]
    fn b1_b8_exact_fit_and_pressure() {
        let need = |n: usize| (n * 4, (n - 1) * 100);
        assert_eq!(choose(1, 4, 0, need), Ok(1));
        assert_eq!(choose(8, 32, 700, need), Ok(8));
        assert_eq!(choose(8, 32, 699, need), Ok(7));
        assert_eq!(choose(8, 8, 700, need), Ok(2));
        assert_eq!(choose(8, 32, 0, need), Ok(1));
        assert!(choose(8, 3, 700, need).is_err());
        assert!(choose(8, 32, 699, |n| (n, 700)).is_err());
    }
    #[test]
    fn only_selected_display_counts() {
        let root = std::env::temp_dir().join(format!("ikarus-display-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        for (i, id, status) in [(0, "0xe222", "connected"), (1, "0xe223", "disconnected")] {
            let card = root.join(format!("card{i}"));
            fs::create_dir_all(card.join(format!("device/drm/renderD{}", 129 - i))).unwrap();
            fs::write(card.join("device/vendor"), "0x8086").unwrap();
            fs::write(card.join("device/device"), id).unwrap();
            fs::create_dir(card.join(format!("card{i}-DP-1"))).unwrap();
            fs::write(card.join(format!("card{i}-DP-1/status")), status).unwrap();
        }
        let (card, node) = Plan::locate(&root, 0xe223).unwrap();
        assert_eq!(node, Path::new("/dev/dri/renderD128"));
        assert!(!display(&card));
        fs::write(card.join("card1-DP-1/status"), "connected").unwrap();
        assert!(display(&card));
        fs::remove_file(card.join("card1-DP-1/status")).unwrap();
        assert!(display(&card));
        fs::write(root.join("card0/device/device"), "0xe223").unwrap();
        assert!(Plan::locate(&root, 0xe223).is_err());
        fs::remove_dir_all(root).unwrap();
    }
    #[test]
    #[ignore = "read-only local Xe DRM and GGUF metadata"]
    fn local_plan() {
        let mut lo = LoadOptions::new(std::env::var("IKARUS_TEST_GGUF").unwrap());
        let plan = Plan::begin(&mut lo).unwrap().unwrap();
        assert!(lo.upload_threads > 0);
        eprintln!(
            "device={:?}",
            fs::canonicalize(plan.card.join("device")).unwrap()
        );
    }
}

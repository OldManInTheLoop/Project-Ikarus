//! Read-only hardware and host telemetry for the local monitor (`/api/monitor`, `/metrics`).
//!
//! Reads Linux Xe DRM (`DRM_IOCTL_XE_DEVICE_QUERY`), the selected card's sysfs/hwmon
//! (never "the first card with an energy counter", see ERR-2026-10-30-09), `/proc/meminfo`,
//! `/proc/self/status`, and `/proc/stat`. Zero external crates, no GPU compute load.

use serde_json::{Value, json};
use std::{
    fs,
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    time::Instant,
};

/// Human-readable Intel Arc Pro card name from PCI device ID.
pub fn card_name(pci_device_id: u32) -> &'static str {
    match pci_device_id {
        0xe223 => "Intel Arc Pro B70",
        0xe211 => "Intel Arc Pro B60",
        _ => "Intel Arc GPU",
    }
}

/// Static sysfs/DRM paths for the selected Intel Xe card.
#[derive(Debug, Clone)]
struct CardPaths {
    pci_device_id: u32,
    pci_addr: String,
    card_dir: PathBuf,
    render_node: PathBuf,
    energy_card_path: Option<PathBuf>,
    temp_gpu_path: Option<PathBuf>,
    temp_vram_path: Option<PathBuf>,
    power_cap_path: Option<PathBuf>,
    fan_path: Option<PathBuf>,
}

fn numeric_entries(dir: &Path, prefix: &str) -> Vec<PathBuf> {
    let Ok(rd) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in rd.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s.strip_prefix(prefix)
            .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
        {
            out.push(entry.path());
        }
    }
    out.sort();
    out
}

/// Find the matching `*_input` file inside `hwmon_dir` whose `*_label` equals `want_label`.
fn hwmon_labeled(hwmon_dir: &Path, prefix: &str, want_label: &str) -> Option<PathBuf> {
    let rd = fs::read_dir(hwmon_dir).ok()?;
    for entry in rd.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        let Some(rest) = s.strip_prefix(prefix).and_then(|r| r.strip_suffix("_label")) else {
            continue;
        };
        if !rest.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        if fs::read_to_string(entry.path())
            .is_ok_and(|lbl| lbl.trim().eq_ignore_ascii_case(want_label))
        {
            let input = hwmon_dir.join(format!("{prefix}{rest}_input"));
            if input.exists() {
                return Some(input);
            }
        }
    }
    None
}

impl CardPaths {
    /// Locate the Intel DRM card matching `pci_device_id` under `drm_root` (usually `/sys/class/drm`).
    fn locate(drm_root: &Path, pci_device_id: u32) -> Option<Self> {
        let want_dev = format!("0x{pci_device_id:04x}");
        let mut matches = numeric_entries(drm_root, "card").into_iter().filter(|c| {
            let rd = |k: &str| fs::read_to_string(c.join("device").join(k)).unwrap_or_default();
            rd("vendor").trim().eq_ignore_ascii_case("0x8086")
                && rd("device").trim().eq_ignore_ascii_case(&want_dev)
        });
        let card_dir = matches.next()?;
        if matches.next().is_some() {
            // Ambiguous card match; avoid reporting the wrong GPU's telemetry.
            return None;
        }
        let render = numeric_entries(&card_dir.join("device/drm"), "renderD")
            .into_iter()
            .next()?;
        let render_node = Path::new("/dev/dri").join(render.file_name()?);
        let pci_addr = fs::canonicalize(card_dir.join("device"))
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_default();
        let hwmon_dir = numeric_entries(&card_dir.join("device/hwmon"), "hwmon")
            .into_iter()
            .next();
        let energy_card_path = hwmon_dir.as_ref().and_then(|h| {
            hwmon_labeled(h, "energy", "card").or_else(|| {
                let p = h.join("energy1_input");
                p.exists().then_some(p)
            })
        });
        let temp_gpu_path = hwmon_dir
            .as_ref()
            .and_then(|h| hwmon_labeled(h, "temp", "pkg"));
        let temp_vram_path = hwmon_dir
            .as_ref()
            .and_then(|h| hwmon_labeled(h, "temp", "vram"));
        let power_cap_path = hwmon_dir
            .as_ref()
            .map(|h| h.join("power1_cap"))
            .filter(|p| p.exists());
        let fan_path = hwmon_dir
            .as_ref()
            .map(|h| h.join("fan1_input"))
            .filter(|p| p.exists());
        Some(Self {
            pci_device_id,
            pci_addr,
            card_dir,
            render_node,
            energy_card_path,
            temp_gpu_path,
            temp_vram_path,
            power_cap_path,
            fan_path,
        })
    }
}

// Linux xe_drm.h, DRM_IOCTL_XE_DEVICE_QUERY on x86_64 (same layout as main/memory.rs).
#[repr(C)]
#[derive(Default)]
struct XeQuery {
    extensions: u64,
    query: u32,
    size: u32,
    data: u64,
    reserved: [u64; 2],
}

/// Extract `(used_bytes, total_bytes)` from the Xe `MEM_REGIONS` reply (`mem_class == 1` = VRAM).
fn parse_vram_regions(data: &[u64]) -> Option<(u64, u64)> {
    let (&n, rows) = data.split_first()?;
    if rows.len() % 11 != 0 || n as usize != rows.len() / 11 {
        return None;
    }
    let mut used = 0u64;
    let mut total = 0u64;
    let mut found = false;
    for region in rows.chunks_exact(11).filter(|r| r[0] as u16 == 1) {
        let (t, u) = (region[1], region[2]);
        if t == 0 || u > t {
            return None;
        }
        found = true;
        total = total.checked_add(t)?;
        used = used.checked_add(u)?;
    }
    found.then_some((used, total))
}

fn read_xe_vram(render_node: &Path) -> Option<(u64, u64)> {
    unsafe extern "C" {
        fn ioctl(fd: i32, request: std::ffi::c_ulong, ...) -> i32;
    }
    let f = fs::File::open(render_node).ok()?;
    let run = |q: &mut XeQuery| -> bool {
        // SAFETY: First call queries size only; second passes aligned u64 storage of q.size bytes.
        unsafe { ioctl(f.as_raw_fd(), 0xc028_6440, q as *mut XeQuery) == 0 }
    };
    let mut q = XeQuery {
        query: 1,
        ..Default::default()
    };
    if !run(&mut q) || q.size == 0 || q.size > 65536 || q.size % 8 != 0 {
        return None;
    }
    let mut data = vec![0u64; q.size as usize / 8];
    q.data = data.as_mut_ptr() as u64;
    if !run(&mut q) || q.size as usize != data.len() * 8 {
        return None;
    }
    parse_vram_regions(&data)
}

fn read_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

/// Host memory and current process RSS/thread count.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SysMem {
    pub ram_used_bytes: u64,
    pub ram_available_bytes: u64,
    pub ram_total_bytes: u64,
    pub swap_used_bytes: u64,
    pub swap_total_bytes: u64,
    pub process_rss_bytes: u64,
    pub process_threads: u32,
}

fn parse_kib_field(line: &str, key: &str) -> Option<u64> {
    let rest = line.strip_prefix(key)?.trim();
    let val = rest.split_whitespace().next()?.parse::<u64>().ok()?;
    Some(val.saturating_mul(1024))
}

fn parse_meminfo(text: &str) -> (u64, u64, u64, u64) {
    let (mut total, mut avail, mut swap_total, mut swap_free) = (0u64, 0u64, 0u64, 0u64);
    for line in text.lines() {
        if let Some(v) = parse_kib_field(line, "MemTotal:") {
            total = v;
        } else if let Some(v) = parse_kib_field(line, "MemAvailable:") {
            avail = v;
        } else if let Some(v) = parse_kib_field(line, "SwapTotal:") {
            swap_total = v;
        } else if let Some(v) = parse_kib_field(line, "SwapFree:") {
            swap_free = v;
        }
    }
    (total, avail, swap_total, swap_free)
}

fn parse_proc_status(text: &str) -> (u64, u32) {
    let (mut rss, mut threads) = (0u64, 0u32);
    for line in text.lines() {
        if let Some(v) = parse_kib_field(line, "VmRSS:") {
            rss = v;
        } else if let Some(rest) = line.strip_prefix("Threads:") {
            if let Ok(n) = rest.trim().parse::<u32>() {
                threads = n;
            }
        }
    }
    (rss, threads)
}

fn parse_cpu_stat(text: &str) -> Option<(u64, u64)> {
    let first = text.lines().next()?.strip_prefix("cpu ")?;
    let mut vals = first
        .split_whitespace()
        .filter_map(|s| s.parse::<u64>().ok());
    let user = vals.next()?;
    let nice = vals.next()?;
    let system = vals.next()?;
    let idle = vals.next()?;
    let iowait = vals.next().unwrap_or(0);
    let irq = vals.next().unwrap_or(0);
    let softirq = vals.next().unwrap_or(0);
    let steal = vals.next().unwrap_or(0);
    let idle_all = idle.saturating_add(iowait);
    let total = user
        .saturating_add(nice)
        .saturating_add(system)
        .saturating_add(idle_all)
        .saturating_add(irq)
        .saturating_add(softirq)
        .saturating_add(steal);
    Some((idle_all, total))
}

pub fn read_sys_mem() -> SysMem {
    let (ram_total_bytes, ram_available_bytes, swap_total_bytes, swap_free) =
        fs::read_to_string("/proc/meminfo")
            .map(|s| parse_meminfo(&s))
            .unwrap_or_default();
    let (process_rss_bytes, process_threads) = fs::read_to_string("/proc/self/status")
        .map(|s| parse_proc_status(&s))
        .unwrap_or_default();
    SysMem {
        ram_used_bytes: ram_total_bytes.saturating_sub(ram_available_bytes),
        ram_available_bytes,
        ram_total_bytes,
        swap_used_bytes: swap_total_bytes.saturating_sub(swap_free),
        swap_total_bytes,
        process_rss_bytes,
        process_threads,
    }
}

/// Stateful sampler for card power (energy delta), CPU utilization delta, and fast energy reads.
pub struct HwSampler {
    card: Option<CardPaths>,
    last_energy: Option<(Instant, u64)>,
    last_power_w: Option<f64>,
    last_cpu: Option<(u64, u64)>,
    last_cpu_pct: Option<f64>,
    host_threads: usize,
}

impl HwSampler {
    /// Create a sampler for `pci_device_id` (`Some(0xe223)` for B70, `None` for CPU/test backends).
    pub fn new(pci_device_id: Option<u32>) -> Self {
        let card = pci_device_id.and_then(|id| CardPaths::locate(Path::new("/sys/class/drm"), id));
        let now = Instant::now();
        let last_energy = card
            .as_ref()
            .and_then(|c| c.energy_card_path.as_deref().and_then(read_u64))
            .map(|e| (now, e));
        let last_cpu = fs::read_to_string("/proc/stat")
            .ok()
            .and_then(|s| parse_cpu_stat(&s));
        let host_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Self {
            card,
            last_energy,
            last_power_w: None,
            last_cpu,
            last_cpu_pct: None,
            host_threads,
        }
    }

    /// Fast single-file read of the card's cumulative energy counter in microjoules (`µJ`).
    pub fn energy_uj(&self) -> Option<u64> {
        let p = self.card.as_ref()?.energy_card_path.as_deref()?;
        read_u64(p)
    }

    /// Sample GPU card stats, host System RAM, and host CPU utilization as JSON.
    pub fn sample(&mut self) -> Value {
        let now = Instant::now();
        let mem = read_sys_mem();
        if let Some(cur) = fs::read_to_string("/proc/stat")
            .ok()
            .and_then(|s| parse_cpu_stat(&s))
        {
            if let Some((prev_idle, prev_total)) = self.last_cpu {
                let dt = cur.1.saturating_sub(prev_total);
                if dt > 0 {
                    let di = cur.0.saturating_sub(prev_idle);
                    let busy = dt.saturating_sub(di) as f64;
                    self.last_cpu_pct = Some(100.0 * busy / dt as f64);
                    self.last_cpu = Some(cur);
                }
            } else {
                self.last_cpu = Some(cur);
            }
        }

        let gpu = if let Some(c) = &self.card {
            let vram = read_xe_vram(&c.render_node);
            let energy_now = c.energy_card_path.as_deref().and_then(read_u64);
            if let Some(e_now) = energy_now {
                if let Some((t_prev, e_prev)) = self.last_energy {
                    let dt = now.duration_since(t_prev).as_secs_f64();
                    if dt >= 0.1 {
                        if let Some(de) = e_now.checked_sub(e_prev) {
                            self.last_power_w = Some(de as f64 / (dt * 1e6));
                        }
                        self.last_energy = Some((now, e_now));
                    }
                } else {
                    self.last_energy = Some((now, e_now));
                }
            }
            let power_cap_w = c
                .power_cap_path
                .as_deref()
                .and_then(read_u64)
                .map(|uw| uw as f64 / 1e6);
            let temp_gpu_c = c
                .temp_gpu_path
                .as_deref()
                .and_then(read_u64)
                .map(|mc| mc as f64 / 1000.0);
            let temp_vram_c = c
                .temp_vram_path
                .as_deref()
                .and_then(read_u64)
                .map(|mc| mc as f64 / 1000.0);
            let fan_rpm = c.fan_path.as_deref().and_then(read_u64);
            let freq_base = c.card_dir.join("device/tile0/gt0/freq0");
            let freq_mhz = read_u64(&freq_base.join("act_freq"));
            let freq_max_mhz = read_u64(&freq_base.join("rp0_freq"))
                .or_else(|| read_u64(&freq_base.join("max_freq")));
            json!({
                "name": card_name(c.pci_device_id),
                "pci_id": format!("0x{:04x}", c.pci_device_id),
                "pci_addr": c.pci_addr,
                "vram_used_bytes": vram.map(|v| v.0),
                "vram_total_bytes": vram.map(|v| v.1),
                "power_w": self.last_power_w,
                "power_cap_w": power_cap_w,
                "temp_gpu_c": temp_gpu_c,
                "temp_vram_c": temp_vram_c,
                "freq_mhz": freq_mhz,
                "freq_max_mhz": freq_max_mhz,
                "fan_rpm": fan_rpm,
                "energy_uj": energy_now,
            })
        } else {
            Value::Null
        };

        json!({
            "gpu": gpu,
            "sys_ram": {
                "used_bytes": mem.ram_used_bytes,
                "available_bytes": mem.ram_available_bytes,
                "total_bytes": mem.ram_total_bytes,
                "swap_used_bytes": mem.swap_used_bytes,
                "swap_total_bytes": mem.swap_total_bytes,
                "process_rss_bytes": mem.process_rss_bytes,
            },
            "cpu": {
                "util_pct": self.last_cpu_pct,
                "host_threads": self.host_threads,
                "process_threads": mem.process_threads,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_meminfo_and_status() {
        let meminfo = "MemTotal:       131072000 kB\nMemFree:        10000000 kB\nMemAvailable:   65536000 kB\nSwapTotal:      8388608 kB\nSwapFree:       7340032 kB\n";
        let (total, avail, sw_t, sw_f) = parse_meminfo(meminfo);
        assert_eq!(total, 131_072_000 * 1024);
        assert_eq!(avail, 65_536_000 * 1024);
        assert_eq!(total - avail, 65_536_000 * 1024);
        assert_eq!(sw_t - sw_f, 1_048_576 * 1024);

        let status = "Name:\tikarus-server\nVmRSS:\t  2097152 kB\nThreads:\t12\n";
        let (rss, threads) = parse_proc_status(status);
        assert_eq!(rss, 2_097_152 * 1024);
        assert_eq!(threads, 12);
    }

    #[test]
    fn parses_vram_regions() {
        let mut rows = [0u64; 23];
        rows[0] = 2;
        // Region 0: system memory (class 0), ignored.
        rows[1] = 0;
        rows[2] = 999;
        rows[3] = 500;
        // Region 1: VRAM (class 1).
        rows[12] = 1;
        rows[13] = 34_000_000_000;
        rows[14] = 20_000_000_000;
        assert_eq!(
            parse_vram_regions(&rows),
            Some((20_000_000_000, 34_000_000_000))
        );
        // Inconsistent (used > total) rejected.
        rows[14] = 35_000_000_000;
        assert_eq!(parse_vram_regions(&rows), None);
    }

    #[test]
    fn locates_only_selected_intel_card_and_hwmon() {
        let root = std::env::temp_dir().join(format!("ikarus-hw-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        for (i, dev, energy) in [(0, "0xe211", "111"), (1, "0xe223", "222")] {
            let card = root.join(format!("card{i}"));
            fs::create_dir_all(card.join(format!("device/drm/renderD{}", 128 + i))).unwrap();
            let hw = card.join(format!("device/hwmon/hwmon{i}"));
            fs::create_dir_all(&hw).unwrap();
            fs::write(card.join("device/vendor"), "0x8086\n").unwrap();
            fs::write(card.join("device/device"), format!("{dev}\n")).unwrap();
            fs::write(hw.join("energy1_label"), "card\n").unwrap();
            fs::write(hw.join("energy1_input"), format!("{energy}\n")).unwrap();
            fs::write(hw.join("temp2_label"), "pkg\n").unwrap();
            fs::write(hw.join("temp2_input"), "68000\n").unwrap();
            fs::write(hw.join("temp3_label"), "vram\n").unwrap();
            fs::write(hw.join("temp3_input"), "72000\n").unwrap();
            fs::write(hw.join("power1_cap"), "230000000\n").unwrap();
            fs::write(hw.join("fan1_input"), "1850\n").unwrap();
        }
        let b70 = CardPaths::locate(&root, 0xe223).unwrap();
        assert_eq!(b70.render_node, Path::new("/dev/dri/renderD129"));
        assert_eq!(
            b70.energy_card_path.as_deref().and_then(read_u64),
            Some(222)
        );
        assert_eq!(
            b70.temp_gpu_path.as_deref().and_then(read_u64),
            Some(68000)
        );
        assert_eq!(
            b70.temp_vram_path.as_deref().and_then(read_u64),
            Some(72000)
        );
        let b60 = CardPaths::locate(&root, 0xe211).unwrap();
        assert_eq!(
            b60.energy_card_path.as_deref().and_then(read_u64),
            Some(111)
        );
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    #[ignore = "read-only local B70 sysfs/DRM probe"]
    fn local_b70_readonly_probe() {
        let mut s = HwSampler::new(Some(0xe223));
        std::thread::sleep(std::time::Duration::from_millis(150));
        let v = s.sample();
        eprintln!("{}", serde_json::to_string_pretty(&v).unwrap());
        assert_eq!(v["gpu"]["pci_id"], "0x0e223".replace("0x0", "0x"));
        assert!(v["gpu"]["vram_total_bytes"].as_u64().unwrap_or(0) > 0);
        assert!(v["sys_ram"]["total_bytes"].as_u64().unwrap_or(0) > 0);
    }
}

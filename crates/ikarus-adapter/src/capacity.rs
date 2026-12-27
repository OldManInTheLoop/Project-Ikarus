//! Optional RAM guard for parked snapshots. Units are bytes, not process RSS.
use std::time::{Duration, Instant};

const MIB: usize = 1 << 20;
const MAX: usize = 8192 * MIB;
/// How long a load peak keeps its images.
pub(super) const MEMORY: Duration = Duration::from_secs(30);

fn host_free(info: &str) -> Option<usize> { host_value(info, "MemAvailable:") }
fn host_value(info: &str, key: &str) -> Option<usize> {
    info.lines().find_map(|line| {
        let mut cols = line.strip_prefix(key)?.split_whitespace();
        let kib: usize = cols.next()?.parse().ok()?;
        (cols.next()? == "kB").then_some(kib)?.checked_mul(1024)
    })
}

/// What spilling leaves free on the host. A configured RAM limit already is that reserve.
pub(super) fn margin() -> usize { if std::env::var_os("IKARUS_RAM_LIMIT_GB").is_some() { 0 } else { 4 << 30 } }

/// With IKARUS_RAM_LIMIT_GB (10^9 bytes in use on the whole machine) only the part below that limit counts as free.
fn under_limit(free: usize, total: usize, limit: Option<&str>) -> usize {
    match limit.and_then(|v| v.parse::<usize>().ok()) {
        Some(gb) => free.saturating_sub(total.saturating_sub(gb.saturating_mul(1_000_000_000))),
        None => free,
    }
}
#[test]
fn limit_counts_use_of_the_whole_machine() {
    const GB: usize = 1_000_000_000;
    assert_eq!(under_limit(37 * GB, 129 * GB, Some("100")), 8 * GB);
    assert_eq!(under_limit(20 * GB, 129 * GB, Some("100")), 0);
    assert_eq!((under_limit(5, 9, None), under_limit(5, 9, Some("100"))), (5, 5));
}

pub fn available() -> Option<usize> {
    use std::fs::read_to_string;
    let info = read_to_string("/proc/meminfo").ok()?;
    let mut free = under_limit(host_free(&info)?, host_value(&info, "MemTotal:")?, std::env::var("IKARUS_RAM_LIMIT_GB").ok().as_deref());
    let membership = read_to_string("/proc/self/cgroup").ok()?;
    if let Some(path) = membership.lines().find_map(|l| l.strip_prefix("0::/")) {
        let root = std::path::Path::new("/sys/fs/cgroup");
        let mut dir = root.join(path);
        if !dir.is_dir() {
            return None;
        }
        while dir != root {
            for name in ["memory.max", "memory.high"] {
                let Ok(limit) = read_to_string(dir.join(name)) else {
                    continue;
                };
                if limit.trim() == "max" {
                    continue;
                }
                let limit: usize = limit.trim().parse().ok()?;
                let used: usize = read_to_string(dir.join("memory.current"))
                    .ok()?
                    .trim()
                    .parse()
                    .ok()?;
                free = free.min(limit.saturating_sub(used));
            }
            if !dir.pop() {
                return None;
            }
        }
    }
    Some(free)
}

pub(super) struct Capacity {
    pub fixed_count: Option<usize>,
    peak: usize,
    seen: Instant,
    sampled: Option<Instant>,
    pub budget: usize,
    #[cfg(test)]
    pub mock_free: Option<usize>,
}

impl Capacity {
    pub fn new() -> Self {
        Self {
            fixed_count: None,
            peak: 0,
            seen: Instant::now(),
            sampled: None,
            budget: 0,
            #[cfg(test)]
            mock_free: None,
        }
    }
    pub fn update(&mut self, outstanding: usize, held: usize) -> usize {
        #[cfg(test)]
        if let Some(free) = self.mock_free {
            return self.adjust(outstanding, held, Instant::now(), || Some(free));
        }
        self.adjust(outstanding, held, Instant::now(), available)
    }
    fn adjust(
        &mut self,
        outstanding: usize,
        held: usize,
        now: Instant,
        sample: impl FnOnce() -> Option<usize>,
    ) -> usize {
        // Don't discard a branch while clients execute tools between requests.
        if outstanding >= self.peak || now.duration_since(self.seen) >= MEMORY {
            self.peak = outstanding;
            self.seen = now;
        }
        if self
            .sampled
            .is_none_or(|t| now.duration_since(t) >= Duration::from_secs(1))
        {
            self.sampled = Some(now);
            // Include our own images once to avoid feedback from their allocations.
            // Keep 512 MiB free and use at most 1/8 of the remaining headroom.
            self.budget = sample().map_or(0, |free| {
                (free.saturating_add(held).saturating_sub(512 * MIB) / 8).min(MAX)
            });
        }
        self.fixed_count.unwrap_or_else(|| self.peak.saturating_mul(2).clamp(2, 64))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_count_still_obeys_byte_budget() {
        let mut cap = Capacity::new();
        cap.fixed_count = Some(16);
        cap.mock_free = Some(512 * MIB);
        assert_eq!(cap.update(1, 0), 16);
        assert_eq!(cap.budget, 0);
        assert_eq!(cap.update(64, 0), 16);
    }

    #[test]
    fn pressure_and_concurrency() {
        assert_eq!(host_free("MemAvailable: 512 kB"), Some(524288));
        assert_eq!(host_free("MemFree: 512 kB"), None);
        let mut c = Capacity::new();
        let t = Instant::now();
        let time = |s| t + Duration::from_secs(s);
        assert_eq!(c.adjust(1, 0, t, || Some(100_000 * MIB)), 2);
        assert_eq!(c.budget, MAX);
        assert_eq!(c.adjust(8, 0, t, || panic!()), 16);
        assert_eq!(c.adjust(2, 512 * MIB, time(1), || Some(8192 * MIB)), 16);
        assert_eq!(c.budget, 1024 * MIB);
        assert_eq!(c.adjust(1, 0, time(31), || Some(400 * MIB)), 2);
        assert_eq!(c.budget, 0);
        assert_eq!(c.adjust(100, 0, time(32), || None), 64);
        assert_eq!(c.budget, 0);
    }
}

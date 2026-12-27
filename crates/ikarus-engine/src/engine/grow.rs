//! Per-sequence growth. The submitted graph never observes a change of address.
use super::*;

pub(super) const FLOOR: usize = 4096;
pub(super) type Budget = Box<dyn Fn() -> Result<usize, String> + Send + Sync>;

// Only this rejection is safe to retry. Device and mapping errors stay fatal.
#[derive(Debug)]
pub(super) struct NoRoom;
impl std::fmt::Display for NoRoom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("KV growth exceeds VRAM budget")
    }
}
impl std::error::Error for NoRoom {}

// ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY, ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY
pub(super) fn out_of_memory(code: u32) -> bool {
    matches!(code, 0x7000_0002 | 0x7000_0003)
}

fn target(limit: usize, need: usize) -> Result<usize, E> {
    if need > limit {
        return Err("KV request exceeds context limit".into());
    }
    Ok(need
        .max(1)
        .checked_next_multiple_of(FLOOR)
        .ok_or("KV size overflow")?
        .min(limit))
}

pub(super) fn index_bytes(n: usize) -> usize {
    (n / 4).max(1).next_multiple_of(16) * INDEX_KEY_BYTES
}

pub(super) fn buffer<'m>(
    d: &'m Device,
    limit: usize,
    bytes: impl Fn(usize) -> usize,
    grow: bool,
) -> Result<Buf<'m>, E> {
    if grow {
        Buf::prefix(d, bytes(limit), bytes(limit.min(FLOOR)))
    } else {
        Buf::try_new(d, bytes(limit))
    }
}

impl Engine<'_> {
    /// Growing to `need` tokens exceeds the free VRAM.
    pub(super) fn kv_lacks(&self, need: usize) -> Result<bool, E> {
        let Some(room) = &self.kv_budget else { return Ok(false) };
        let (n, s) = (target(self.ctx_max, need)?, &self.st);
        let mtp = self.mtp.iter().flat_map(|t| [(&t.kv_tokens, n * KV_TOKEN), (&t.kv_status, n * 4)]);
        let mut add = 0;
        for (b, bytes) in s.kv_tokens.iter().map(|b| (b, n * KV_TOKEN)).chain(s.kv_status.iter().map(|b| (b, n * 4))).chain(s.index_keys.iter().map(|b| (b, index_bytes(n)))).chain(mtp) {
            add += b.vm.as_ref().ok_or("KV mapping missing")?.additional(bytes)?;
        }
        self.l.sync()?;
        Ok(add > room()?)
    }
    pub(super) fn fit_kv(&mut self, need: usize, replace: bool) -> Result<(), E> {
        let Some(room) = &self.kv_budget else {
            return Ok(());
        };
        // Während einer Leihe bleibt der Pool, wie er ist.
        let lent = self.lent();
        let old = self.st.kv_tokens[0].p.size / KV_TOKEN;
        if need <= old && !replace {
            return Ok(());
        }
        let n = target(self.ctx_max, need)?;
        if n == old {
            return Ok(());
        }
        if self.verify_open() {
            return Err("KV resize during verify".into());
        }
        let s = &mut self.st;
        let mut bufs: Vec<_> = s
            .kv_tokens
            .iter_mut()
            .map(|b| (b, n * KV_TOKEN))
            .chain(s.kv_status.iter_mut().map(|b| (b, n * 4)))
            .chain(s.index_keys.iter_mut().map(|b| (b, index_bytes(n))))
            .collect();
        if let Some(t) = &mut self.mtp {
            bufs.extend([(&mut t.kv_tokens, n * KV_TOKEN), (&mut t.kv_status, n * 4)]);
        }
        let mut add = 0usize;
        for (b, bytes) in &bufs {
            let vm = b.vm.as_ref().ok_or("KV mapping missing")?;
            add = add
                .checked_add(vm.additional(*bytes)?)
                .ok_or("KV budget overflow")?;
        }
        self.l.sync()?;
        if add > 0 {
            let free = room()?;
            // Der Expertenpool gibt Plätze ab, solange er über seiner Untergrenze bleibt.
            let given = match &mut self.pool {
                Some(p) if add > free && !lent => {
                    let (n, now) = ((add - free).div_ceil(p.slots.stride()) + 1, p.slots.per_layer());
                    let fits = now >= p.least + n;
                    if fits {
                        p.resize(&self.l, now - n)?;
                        eprintln!("expert pool {now} -> {} places per layer for KV", now - n);
                    }
                    fits
                }
                _ => false,
            };
            if add > free && !given {
                eprintln!("KV growth needs {add} bytes, budget {free}");
                return Err(NoRoom.into());
            }
        }
        // Publish only after every mapping succeeds. No GPU command is issued
        // until rollback is no longer needed.
        let before: Vec<_> = bufs
            .iter()
            .map(|(b, _)| b.vm.as_ref().unwrap().mapped())
            .collect();
        for (b, bytes) in &mut bufs {
            if let Err(err) = b.vm.as_mut().unwrap().extend(*bytes) {
                for ((b, _), size) in bufs.iter_mut().zip(before) {
                    unsafe { b.vm.as_mut().unwrap().trim(size)? }
                }
                // Another process can take the pages between the query and this call. Every
                // mapping is back at its old size, so this is an ordinary shortage.
                if out_of_memory(err.code) {
                    eprintln!("KV growth of {add} bytes failed: {err}");
                    return Err(NoRoom.into());
                }
                return Err(err.into());
            }
        }
        let mut freed = 0;
        for (b, bytes) in &mut bufs {
            if *bytes < b.p.size {
                // A reset or complete restore owns this slot. Its previous
                // sequence has already been evicted and its commands fenced.
                let vm = b.vm.as_mut().unwrap();
                let was = vm.mapped();
                unsafe { vm.trim(*bytes)? }
                freed += was - vm.mapped();
            } else if *bytes > b.p.size {
                unsafe {
                    self.l
                        .zero(b.p.ptr.wrapping_byte_add(b.p.size), *bytes - b.p.size)?
                }
            }
        }
        self.l.sync()?;
        for (b, bytes) in bufs {
            b.p.size = bytes
        }
        // Frei gewordener KV geht zurück an den Expertenpool. Misslingt das, bleibt er nur kleiner.
        if let Some(p) = self.pool.as_mut().filter(|p| freed > 0 && !lent && p.slots.per_layer() < p.most) {
            let now = p.slots.per_layer();
            let n = (now + room()? / p.slots.stride()).min(p.most);
            if n > now + 1 {
                p.resize(&self.l, n - 1)?;
                eprintln!("expert pool {now} -> {} places per layer", n - 1);
            }
        }
        eprintln!("KV resize old={old} new={n} need={need} add={add} freed={freed}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_shortage_is_retryable() {
        assert!(out_of_memory(0x7000_0002) && out_of_memory(0x7000_0003));
        // Device lost, invalid argument
        assert!(!out_of_memory(0x7000_0001) && !out_of_memory(0x7800_0004));
    }
    #[test]
    fn limits_and_index_tiles() {
        for limit in [1, 63, 64, 4095, 4096, 4097, 8193, 262144] {
            for need in 0..=limit {
                let n = target(limit, need).unwrap();
                assert!(n >= need && n <= limit && n >= limit.min(FLOOR));
                assert!(n == limit || n % FLOOR == 0);
                assert!(index_bytes(n) >= index_bytes(need));
            }
            assert!(target(limit, limit + 1).is_err());
        }
    }
}

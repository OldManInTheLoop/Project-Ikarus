//! FP16-Produkte, `hc_up` mit Mix und Expertenkacheln für den Prefill von Flash-Next: `kernels/esimd_gemm.cpp`.
use ikarus_l0::{CmdList, Device, Kernel, Module};
use ikarus_loader::ggml::GgmlType as Ty;
use std::ffi::c_void;

type P = *const c_void;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Threads je Gruppe (Kacheln der ersten, der zweiten Richtung): Nachbarn teilen sich Eingaben im L1.
const GROUP: (u32, u32) = (4, 4);
const MIX_GROUP: (u32, u32) = (4, 4);
/// Gemessen bei k = 2560: 10240 Spalten und 14624 Zeilen 8,1 statt 13,1 ms. Bei k = 6144 kosten Blöcke 10 %.
const BLOCK: (usize, usize) = (2600 << 10, 3300 << 10);
const BLOCK_K: u32 = 2560;
/// Bis hier lohnt der direkte Weg (alle dichten Produkte: 16 Zeilen 26 statt 63 ms, 128 39 statt 75, 512 98 statt 119).
const DIRECT_ROWS: u32 = 512;
/// So viele Threads laufen zugleich (32 Kerne, 8 EUs, 4 Threads mit 256 Registern).
const THREADS: u32 = 1024;

pub struct FlashGemm { mm: Kernel, up_mix: Kernel, pub group: (u32, u32), pub mix_group: (u32, u32),
    /// Bytes der Eingabe, die beim Durchlauf über die andere im L2 bleiben soll: Gewichte, Zeilen (wenn `n > rows`).
    pub block: (usize, usize),
    /// Tabellen der IQ-Formate auf der Karte (`RowExperts::table`).
    pub table: P, _m: Module,
    /// `kernels/esimd_tiles.cpp`: gate/up, down; Kacheln bis `TILE_ROWS` Zeilen.
    gu: Vec<(Ty, Kernel)>, dn: Vec<(Ty, Kernel)>, _t: Module, hc: (Kernel, Module),
    /// `kernels/esimd_direct.cpp`: Produkte aus den GGUF-Gewichten bis `direct_rows` Zeilen, `direct_group` Threads je Gruppe, 0: nach Zeilen.
    direct: Vec<(Ty, Kernel)>, _d: Module, pub direct_rows: u32, pub direct_group: u32,
    /// 8er-Kacheln je Thread, 0: nach Zahl der Threads.
    pub direct_tiles: u32 }

impl FlashGemm {
    pub fn load(d: &Device) -> Result<Self> {
        let m = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_gemm.bin")))?;
        let one = |n: &str| m.kernel(&format!("_ZTS{}{n}", n.len()));
        let t = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_tiles.bin")))?;
        let tile = |list: &[(Ty, &str)]| list.iter().map(|&(ty, n)| Ok((ty, t.kernel(&format!("_ZTS{}{n}", n.len()))?))).collect::<Result<Vec<_>>>();
        let gu = tile(&[(Ty::IQ2XXS, "ik_fx_gu_iq2xxs"), (Ty::IQ2XS, "ik_fx_gu_iq2xs"), (Ty::IQ2S, "ik_fx_gu_iq2s"), (Ty::IQ3XXS, "ik_fx_gu_iq3xxs"), (Ty::IQ3S, "ik_fx_gu_iq3s")])?;
        let dn = tile(&[(Ty::Q2_0, "ik_fx_dn_q2"), (Ty::IQ4NL, "ik_fx_dn_iq4nl")])?;
        let m_hc = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_hc.bin")))?;
        let md = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_direct.bin")))?;
        let direct = [(Ty::Q6K, "ik_fd_q6"), (Ty::Q5K, "ik_fd_q5"), (Ty::Q4K, "ik_fd_q4"), (Ty::IQ4XS, "ik_fd_xs4"), (Ty::IQ3S, "ik_fd_s3"), (Ty::BF16, "ik_fd_bf16")]
            .into_iter().map(|(ty, n)| Ok((ty, md.kernel(&format!("_ZTS{}{n}", n.len()))?))).collect::<Result<Vec<_>>>()?;
        Ok(FlashGemm { direct, _d: md, direct_rows: DIRECT_ROWS, direct_group: 0, direct_tiles: 0, hc: (m_hc.kernel("_ZTS7ik_hc48")?, m_hc), _t: t, gu, dn, table: std::ptr::null(), mm: one("ik_fg_mm")?, up_mix: one("ik_fg_up_mix")?, group: GROUP, mix_group: MIX_GROUP, block: BLOCK, _m: m })
    }

    /// `out` [rows][n] = `a` · `b`; `a` und `b` gepackt wie für `prefill_gemm_f16_128`, bitgleich dazu.
    /// # Safety
    /// Alle Zeiger gelten bis zum Ende des Starts. `out` liegt auf 64 Bytes, `n` ist durch 4 teilbar.
    pub unsafe fn mm(&self, l: &CmdList, a: P, b: P, out: P, rows: u32, k: u32, n: u32) -> Result<()> {
        if !(out as usize).is_multiple_of(64) || !n.is_multiple_of(4) || n < 16 || !k.is_multiple_of(16) { return Err("flash_gemm: Form".into()); }
        let kr = &self.mm;
        for (i, p) in [a, b, out].into_iter().enumerate() { kr.ptr(i as u32, p)?; }
        // Die größere Eingabe bleibt im L2 liegen, die kleinere läuft schnell durch.
        let swap = u32::from(n > rows);
        for (i, v) in [rows, k, n, swap].into_iter().enumerate() { kr.arg(3 + i as u32, v)?; }
        let (m, c, (gx, gy)) = (rows.div_ceil(32), n.div_ceil(64), self.group);
        let (fast, slow) = if swap == 1 { (m, c) } else { (c, m) };
        let (gx, gy) = (gx.min(fast), gy.min(slow));
        let tile = k as usize * 2 * if swap == 1 { 32 } else { 64 };
        let keep = if k > BLOCK_K { usize::MAX } else if swap == 1 { self.block.1 } else { self.block.0 };
        let block = ((keep / tile).min(fast as usize + gx as usize) as u32 / gx * gx).clamp(gx, fast.next_multiple_of(gx));
        kr.arg(7, block)?;
        kr.group_size(gx, gy, 1)?;
        l.launch(kr, [block / gx, slow.div_ceil(gy), fast.div_ceil(block)])?;
        Ok(())
    }

    /// Gibt es für diese Form den direkten Weg?
    pub fn has_direct(&self, ty: Ty, rows: u32, k: u32, n: u32) -> bool {
        let unit = if ty == Ty::BF16 { 64 } else { 256 };
        // Jede Zeile der Gewichte muss auf 4 Bytes beginnen.
        rows <= self.direct_rows && n >= 16 && n.is_multiple_of(4) && k.is_multiple_of(unit) && (ty != Ty::IQ3S || k.is_multiple_of(512)) && self.direct.iter().any(|d| d.0 == ty)
    }

    /// Wie `mm`, aber mit den Gewichten `w` aus der GGUF-Datei: Jeder Thread entpackt seine 16 Spalten in die Register. Bitgleich zu `mm`.
    /// # Safety
    /// Wie `mm`; `has_direct` gilt, `w` liegt auf 4 Bytes.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn direct(&self, l: &CmdList, ty: Ty, a: P, w: P, out: P, rows: u32, k: u32, n: u32) -> Result<()> {
        if self.table.is_null() || !(out as usize).is_multiple_of(64) || !(w as usize).is_multiple_of(4) || !self.has_direct(ty, rows, k, n) { return Err("flash_gemm: direkt".into()); }
        let kr = &self.direct.iter().find(|d| d.0 == ty).ok_or("flash_gemm: Format")?.1;
        for (i, p) in [a, w, out, self.table].into_iter().enumerate() { kr.ptr(i as u32, p)?; }
        for (i, v) in [rows, k, n].into_iter().enumerate() { kr.arg(4 + i as u32, v)?; }
        let (cols, m) = (n.div_ceil(16), rows.div_ceil(8));
        let tiles = if self.direct_tiles > 0 { self.direct_tiles } else { [2, 4].into_iter().find(|t| cols * m.div_ceil(*t) <= THREADS).unwrap_or(8) };
        kr.arg(7, tiles)?;
        let g = (if self.direct_group > 0 { self.direct_group } else if rows > 64 { 8 } else { 4 }).min(cols);
        kr.group_size(g, 1, 1)?;
        Ok(l.launch(kr, [cols.div_ceil(g), m.div_ceil(tiles), 1])?)
    }

    /// HC-Schritt über `rows` Zeilen, Zeiger und `flags` wie in `kernels/esimd_hc.cpp`.
    /// # Safety
    /// Wie `mm`; was `flags` nicht braucht, darf 0 sein.
    pub unsafe fn hc_step(&self, l: &CmdList, p: [P; 11], flags: u32, rows: u32) -> Result<()> {
        let k = &self.hc.0;
        for (i, p) in p.into_iter().enumerate() { k.ptr(i as u32, p)?; }
        k.arg(11, flags)?;
        k.group_size(4, 1, 1)?;
        Ok(l.launch(k, [1, rows, 1])?)
    }

    /// x[r][i] = 0,25 · Σ_s xn[r][s][i] · σ(up · lo)[r][s][i]; `lo` und `up` gepackt wie bei `mm`, `xn` wie `hc_step` es schreibt.
    /// Schreibt x nach `x` (FP32), `xa` (Eingabe von `mm`) und `xr` (FP16 zeilenweise), wo der Zeiger nicht 0 ist.
    /// # Safety
    /// Wie `mm`; `xn` ist auf ganze 8 Zeilen lesbar.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn up_mix(&self, l: &CmdList, lo: P, up: P, xn: P, [x, xa, xr]: [P; 3], rows: u32, rank: u32, h: u32) -> Result<()> {
        if !(x as usize).is_multiple_of(64) || !h.is_multiple_of(16) || !rank.is_multiple_of(16) { return Err("flash_gemm: Mix".into()); }
        let kr = &self.up_mix;
        for (i, p) in [lo, up, xn, x].into_iter().enumerate() { kr.ptr(i as u32, p)?; }
        for (i, v) in [rows, rank, h].into_iter().enumerate() { kr.arg(4 + i as u32, v)?; }
        kr.ptr(7, xa)?;
        kr.ptr(8, xr)?;
        let (c, m, (gx, gy)) = (h / 16, rows.div_ceil(32), self.mix_group);
        let gy = gy.min(m);
        kr.group_size(gx, gy, 1)?;
        l.launch(kr, [c.div_ceil(gx), m.div_ceil(gy), 1])?;
        Ok(())
    }

    /// gate, up und down der Kacheln `tiles` (Aufbau wie in `flash_experts.cl`), `a` x [Zeilen][h] in FP16, `mid` Zwischenspeicher.
    /// # Safety
    /// `half`: `out` in FP16. Alle Zeiger gelten bis zum Ende der Starts, die Kacheln zeigen auf belegte Plätze, hinter `w` sind `OVERREAD` Bytes lesbar.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts(&self, l: &CmdList, ty: (Ty, Ty), a: P, w: [P; 3], mid: P, out: P, tiles: P, count: u32, slot: P, h: u32, ff: u32, half: bool) -> Result<()> {
        if self.table.is_null() || h != 2560 || ff != 640 { return Err("flash_gemm: Experten".into()); }
        let find = |v: &'_ [(Ty, Kernel)], ty| v.iter().position(|k| k.0 == ty).ok_or(format!("Expertenkacheln: Format {ty:?}"));
        let (gu, dn) = (&self.gu[find(&self.gu, ty.0)?].1, &self.dn[find(&self.dn, ty.1)?].1);
        for (i, p) in [a, w[0], w[1], mid, tiles, self.table, slot].into_iter().enumerate() { gu.ptr(i as u32, p)?; }
        gu.group_size(16, 1, 1)?;
        l.launch(gu, [5, count, 1])?;
        for (i, p) in [mid, w[2], out, tiles, slot].into_iter().enumerate() { dn.ptr(i as u32, p)?; }
        dn.arg(5, u32::from(half))?;
        dn.group_size(16, 1, 1)?;
        Ok(l.launch(dn, [10, count, 1])?)
    }
}

/// Zeilen je Kachel: So viele rechnet ein Thread mit einmal entpackten Gewichten.
pub const TILE_ROWS: usize = 128;

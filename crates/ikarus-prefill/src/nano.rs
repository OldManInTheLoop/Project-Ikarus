//! Prefill von Mistral 5 Nano: Expertenkacheln, Zustand des DeltaProducts und Attention, `kernels/esimd_nano.cpp`.
use ikarus_l0::{CmdList, Device, Kernel, Module};
use std::ffi::c_void;

type P = *const c_void;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Zeilen einer Kachel: So viele rechnet ein Thread mit einmal entpackten Gewichten.
pub const TILE_ROWS: usize = 64;

pub struct NanoKernels { up: Kernel, down: Kernel, dp: Kernel, attn: Kernel, _m: Module }

impl NanoKernels {
    /// `i4`: KV in vier Bit, sonst FP32. `columns`: down der Experten liegt spaltenweise.
    pub fn load(d: &Device, i4: bool, columns: bool) -> Result<Self> {
        let m = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_nano.bin")))?;
        let one = |n: &str| m.kernel(&format!("_ZTS{}{n}", n.len()));
        Ok(NanoKernels { up: one("ik_nano_up")?, down: one(if columns { "ik_nano_down_columns" } else { "ik_nano_down" })?, dp: one("ik_nano_dp")?, attn: one(if i4 { "ik_nano_attn_i4" } else { "ik_nano_attn_f32" })?, _m: m })
    }

    /// `count` Kacheln: `a` durch up, ReLU² und down nach `out`. `off`: Beginn von down im Experten.
    /// # Safety
    /// Alle Zeiger gelten bis zum Ende der Starts, die Kacheln zeigen auf belegte Plätze.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn experts(&self, l: &CmdList, a: P, pool: P, tiles: P, slot: P, mid: P, out: P, off: usize, count: usize) -> Result<()> {
        for (k, a, out, groups, wide) in [(&self.up, a, mid, 4, 32), (&self.down, mid, out, 1, 24)] {
            for (i, p) in [a, pool, tiles, slot, out].into_iter().enumerate() { k.ptr(i as u32, p)?; }
            if wide == 24 { k.arg(5, off as u32)?; }
            k.group_size(wide, 1, 1)?;
            l.launch(k, [groups, count as u32, 1])?;
        }
        Ok(())
    }

    /// Zustand über `rows` Zeilen: `co` gefaltete Eingänge, `pr` Projektionen, `out` [rows][1536].
    /// # Safety
    /// Wie `experts`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn state(&self, l: &CmdList, state: P, co: P, pr: P, dt: P, decay: P, out: P, rows: usize) -> Result<()> {
        let k = &self.dp;
        for (i, p) in [state, co, pr, dt, decay, out].into_iter().enumerate() { k.ptr(i as u32, p)?; }
        k.arg(6, rows as u32)?;
        k.group_size(16, 1, 1)?;
        Ok(l.launch(k, [24, 1, 1])?)
    }

    /// Attention für `rows` Zeilen ab Position `pos`: `ids` [rows][2048] gilt, wo mehr Positionen da sind. Ausgabe in `a` ab Zeile `row`.
    /// # Safety
    /// Wie `experts`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attention(&self, l: &CmdList, pr: P, ks: P, vs: P, ids: P, a: P, pos: usize, row: usize, rows: usize) -> Result<()> {
        let k = &self.attn;
        for (i, p) in [pr, ks, vs, ids, a].into_iter().enumerate() { k.ptr(i as u32, p)?; }
        k.arg(5, pos as u32)?;
        k.arg(6, row as u32)?;
        k.group_size(32, 1, 1)?;
        Ok(l.launch(k, [1, rows as u32, 1])?)
    }
}

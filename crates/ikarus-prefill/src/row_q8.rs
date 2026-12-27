//! Q8_0-Zeilenkernel für den Decode von Qwen4, 1 bis 8 Zeilen je Start: HC up und Shared Expert (`kernels/esimd_q8.hpp`).
//! Feste Formen: h 2048, vier Ströme, lo 256, Shared Expert 512.
use ikarus_l0::{CmdList, Device, Kernel, Module};
use std::ffi::c_void;

type P = *const c_void;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub const ROWS: u32 = 8;
const FEW: u32 = 4;

/// Je Rechnung ein Kernel für 1 bis 8 Zeilen und die Zahl der Gruppen.
struct Op { k: Vec<Kernel>, groups: u32 }

pub struct RowQ8 { up: Op, gate_up: Op, down: Op, _m: [Module; 2] }

impl RowQ8 {
    pub fn load(d: &Device) -> Result<Self> {
        let few = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_q8_rows.bin")))?;
        let many = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_q8_eight.bin")))?;
        let op = |name: &str, groups: u32, local: u32| -> Result<Op> {
            let k = (1..=ROWS).map(|t| {
                let n = format!("ik_q8_{name}_t{t}");
                let k = if t <= FEW { &few } else { &many }.kernel(&format!("_ZTS{}{n}", n.len()))?;
                k.group_size(local, 1, 1)?;
                Ok(k)
            }).collect::<Result<Vec<_>>>()?;
            Ok(Op { k, groups })
        };
        Ok(RowQ8 { up: op("hcu", 1024, 1)?, gate_up: op("gu", 512, 2)?, down: op("dn", 1024, 1)?, _m: [few, many] })
    }

    /// `args`: Zeiger mit Abstand je Zeile in Bytes (0 für Gewichte).
    unsafe fn go(&self, l: &CmdList, o: &Op, args: &[(P, usize)], rows: u32) -> Result<()> {
        let mut r = 0;
        while r < rows {
            let t = (rows - r).min(ROWS);
            let k = &o.k[t as usize - 1];
            for (i, (p, step)) in args.iter().enumerate() { k.ptr(i as u32, p.wrapping_byte_add(r as usize * step))?; }
            l.launch(k, [o.groups, 1, 1])?;
            r += t;
        }
        Ok(())
    }

    /// out [rows][2048] = ¼ Σ_s xn[s] · σ(W[s] · lo), W [4·2048][256], lo [rows][256], xn [rows][4][2048].
    /// # Safety
    /// Alle Zeiger gelten bis zum Ende der Starts.
    pub unsafe fn hc_up(&self, l: &CmdList, w: P, lo: P, xn: P, out: P, rows: u32) -> Result<()> {
        unsafe { self.go(l, &self.up, &[(w, 0), (lo, 256 * 4), (xn, 8192 * 4), (out, 2048 * 4)], rows) }
    }
    /// out [rows][512] = silu(gate · x) · (up · x), x [rows][2048].
    /// # Safety
    /// Wie `hc_up`.
    pub unsafe fn gate_up(&self, l: &CmdList, gate: P, up: P, x: P, out: P, rows: u32) -> Result<()> {
        unsafe { self.go(l, &self.gate_up, &[(gate, 0), (up, 0), (x, 2048 * 4), (out, 512 * 4)], rows) }
    }
    /// out [rows][2048] = W · x, W [2048][512].
    /// # Safety
    /// Wie `hc_up`.
    pub unsafe fn down(&self, l: &CmdList, w: P, x: P, out: P, rows: u32) -> Result<()> {
        unsafe { self.go(l, &self.down, &[(w, 0), (x, 512 * 4), (out, 2048 * 4)], rows) }
    }
}

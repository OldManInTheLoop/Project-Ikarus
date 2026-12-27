//! Experten von Flash-Next für wenige Zeilen (Decode, Prüfschritt des MTP): `kernels/esimd_experts.cpp`.
use ikarus_l0::{CmdList, Device, DevicePtr, Kernel, Module};
use ikarus_loader::ggml::GgmlType as Ty;
use std::ffi::c_void;

type P = *const c_void;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const TOP: u32 = 10;
/// So weit lesen die Kernel höchstens hinter einen Experten.
pub const OVERREAD: usize = 256;

/// Tabellen der Kernel, Aufbau wie `GRID` und `HGRID` in `kernels/esimd_iq.hpp`; `iq` aus `ikarus_decode::pack_iq_tables_le`.
pub fn tables(iq: &[u8]) -> Vec<u8> {
    let mut t = iq[128..14464].to_vec(); // Raster von IQ2_XXS, IQ2_XS, IQ2_S
    for (at, n) in [(14464, 256), (15488, 512)] {
        // Raster von IQ3_XXS und IQ3_S, je Vorzeichenmuster einmal.
        for sign in 0..16 {
            for (i, v) in iq[at..at + n * 4].iter().enumerate() { t.push(if sign >> (i & 3) & 1 == 1 { v.wrapping_neg() } else { *v }); }
        }
    }
    // Beträge als FP16: IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS und IQ3_S (Vorzeichenmuster 0).
    for i in (0..14336 + 1024).chain(30720..30720 + 2048) { let h = small_half(t[i]); t.extend(h.to_le_bytes()); }
    t
}

/// Kleine ganze Zahl als FP16, exakt.
fn small_half(v: u8) -> u16 {
    if v == 0 { return 0; }
    let e = v.ilog2() as u16;
    (e + 15) << 10 | (v as u16) << (10 - e) & 1023
}

fn upload(d: &Device, t: &[u8]) -> Result<DevicePtr> {
    let mut h = d.alloc_host(t.len(), 64)?;
    h.as_mut_slice().copy_from_slice(t);
    let p = d.alloc_device(t.len(), 64)?;
    let l = d.compute_list(true)?;
    unsafe { l.copy(p.ptr, h.ptr as P, t.len(), None)? };
    l.sync()?;
    unsafe { d.free(h.ptr as *mut c_void)? };
    Ok(p)
}

pub struct RowExperts<'d> { d: &'d Device, table: DevicePtr, gate_up: Vec<(Ty, Kernel)>, down: Vec<(Ty, Kernel)>, _m: Module }

impl Drop for RowExperts<'_> { fn drop(&mut self) { let _ = unsafe { self.d.free(self.table.ptr) }; } }

impl<'d> RowExperts<'d> {
    /// `iq`: die Tabellen von `ikarus_decode::pack_iq_tables_le`.
    pub fn load(d: &'d Device, iq: &[u8]) -> Result<Self> {
        let m = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_experts.bin")))?;
        let k = |n: &str| -> Result<Kernel> {
            let k = m.kernel(&format!("_ZTS{}{n}", n.len()))?;
            k.group_size(1, 1, 1)?;
            Ok(k)
        };
        let gate_up = vec![(Ty::IQ2XXS, k("ik_fn_gu_iq2xxs")?), (Ty::IQ2XS, k("ik_fn_gu_iq2xs")?), (Ty::IQ2S, k("ik_fn_gu_iq2s")?),
            (Ty::IQ3XXS, k("ik_fn_gu_iq3xxs")?), (Ty::IQ3S, k("ik_fn_gu_iq3s")?)];
        let down = vec![(Ty::Q2_0, k("ik_fn_dn_q2")?), (Ty::IQ4NL, k("ik_fn_dn_iq4nl")?)];
        let table = upload(d, &tables(iq))?;
        Ok(RowExperts { d, table, gate_up, down, _m: m })
    }

    /// Tabellen der IQ-Formate, auch für `FlashGemm`.
    pub fn table(&self) -> P { self.table.ptr as P }

    pub fn supports(&self, gate: Ty, up: Ty, down: Ty) -> bool {
        gate == up && self.gate_up.iter().any(|k| k.0 == gate) && self.down.iter().any(|k| k.0 == down)
    }

    /// `mid` [rows][10][640] = silu(gate)·up. Experte = `pool` + route·64 Bytes, darin ab `at` gate und up; `x` [rows][2560] f32.
    /// # Safety
    /// Alle Zeiger gelten bis zum Ende des Starts, der Pool hat `OVERREAD` Bytes Rand.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gate_up(&self, l: &CmdList, ty: Ty, pool: P, at: [u32; 2], x: P, route: P, mid: P, rows: u32) -> Result<()> {
        let k = &self.gate_up.iter().find(|k| k.0 == ty).ok_or("gate/up: Typ")?.1;
        k.ptr(0, pool)?; k.arg(1, at[0])?; k.arg(2, at[1])?; k.ptr(3, x)?; k.ptr(4, route)?; k.ptr(5, self.table.ptr)?; k.ptr(6, mid)?;
        k.arg(7, 640u32)?; k.arg(8, 2560u32)?;
        // Eine Zeile füllt die Karte mit 320 Threads je Experte ungleich, 160 sind dort schneller. Ab zwei Zeilen
        // schadet es, außer bei IQ3_S mit vier.
        let threads = if rows == 1 || (ty == Ty::IQ3S && rows == 4) { 160 } else { 320 };
        l.launch(k, [threads, TOP, rows])?;
        Ok(())
    }

    /// `out` [rows][10][2560] aus `mid`.
    /// # Safety
    /// Wie `gate_up`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn down(&self, l: &CmdList, ty: Ty, pool: P, at: u32, mid: P, route: P, out: P, rows: u32) -> Result<()> {
        let k = &self.down.iter().find(|k| k.0 == ty).ok_or("down: Typ")?.1;
        k.ptr(0, pool)?; k.arg(1, at)?; k.ptr(2, mid)?; k.ptr(3, route)?; k.ptr(4, out)?; k.arg(5, 2560u32)?;
        l.launch(k, [160, TOP, rows])?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn table_offsets_match_the_kernel() {
        let mut iq = vec![1u8; 17536];
        iq[14456..14464].fill(43);
        let t = super::tables(&iq);
        assert_eq!(t.len(), 30720 + 32768 + 2 * (14336 + 1024 + 2048));
        // FP16-Raster: 43 am Ende von IQ2_S, 1 am Anfang von IQ3_XXS.
        assert_eq!(t[92158..92162], [0x60, 0x51, 0, 0x3C]);
        // IQ3_S liegt dahinter, `HGRID[4]` in `kernels/esimd_tiles.cpp`.
        assert_eq!((t[94208..94210].to_vec(), t.len() - 94208), (vec![0, 0x3C], 4096));
        assert_eq!([1u8, 8, 25, 43, 127].map(super::small_half), [0x3C00, 0x4800, 0x4E40, 0x5160, 0x57F0]);
        assert_eq!(t[14328..14336], [43; 8]);
        // Vorzeichenmuster 5 dreht das erste und dritte Gewicht.
        assert_eq!(t[14336 + 5 * 1024..][..4], [255, 1, 255, 1]);
        assert_eq!(t[30720 + 5 * 2048..][..4], [255, 1, 255, 1]);
    }

    /// Das FP16-Polynom des Kernels liefert die 16 Werte von IQ4_NL exakt, ob `mad` einmal oder zweimal rundet.
    #[test]
    fn iq4nl_polynomial_is_exact() {
        const VALUES: [i32; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
        // Auf 11 Bit Mantisse runden, zur geraden Ziffer; alle Werte hier sind im normalen Bereich.
        let half = |v: f64| if v == 0.0 { v } else { let u = 2f64.powi(v.abs().log2().floor() as i32 - 10); (v / u).round_ties_even() * u };
        for (n, w) in VALUES.into_iter().enumerate() {
            let x = n as f64 - 7.265625;
            for fused in [false, true] {
                let mad = |y: f64, c: f64| if fused { half(y * x + c) } else { half(half(y * x) + c) };
                let y = [0.0775146484375, -0.1900634765625, 11.578125, 1529.0].into_iter().fold(0.001552581787109375, mad);
                assert_eq!(y - 1536.0, w as f64, "Code {n}, fused {fused}");
            }
        }
    }
}

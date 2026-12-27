//! Dichte Projektionen von Flash-Next für wenige Zeilen (Decode, Prüfschritt des MTP):
//! `kernels/esimd_dense_rows.cpp` und `esimd_dense_wave.cpp` für 1 bis 4 Zeilen, `esimd_dense_eight.cpp` für 5 bis 8.
use ikarus_l0::{CmdList, Device, Kernel, Module};
use ikarus_loader::ggml::GgmlType as Ty;
use std::ffi::c_void;

type P = *const c_void;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// Zeilen je Start höchstens. Acht Slots lesen die Gewichte so einmal statt zweimal.
const ROWS: u32 = 8;
/// Bis zu so vielen Zeilen rechnen die Kernel aus `esimd_dense_rows` und `esimd_dense_wave`.
const FEW: u32 = 4;
/// So weit lesen die Kernel höchstens hinter einen Tensor.
pub const OVERREAD: usize = 128;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape { Fine, Four, Wide, Shared, Wave, Pair }

/// Threads für `Shape::Wave`: jeder rechnet gleich viele Ausgaben, zusammen füllen sie die Karte höchstens einmal.
fn wave(n: u32) -> u32 { n.div_ceil(n.div_ceil(2048) * 2) }
/// Ausgabezeilen je Thread: eine bei wenigen Ausgaben, damit genug Threads arbeiten.
fn shape(ty: Ty, n: u32, k: u32) -> Option<Shape> {
    if n < 128 || k == 0 { return None; }
    match ty {
        Ty::BF16 if k == 10240 && n.is_multiple_of(4) => Some(Shape::Wide),
        Ty::BF16 if k.is_multiple_of(64) && n >= 1024 && n.is_multiple_of(4) => Some(Shape::Four),
        Ty::BF16 if k.is_multiple_of(256) && n >= 512 => Some(Shape::Fine),
        Ty::Q6K | Ty::Q5K | Ty::Q4K | Ty::IQ4XS | Ty::IQ3S if k.is_multiple_of(512) && n >= 512 => Some(if n >= 6144 && n.is_multiple_of(2) { Shape::Wave } else if n == 2560 && k >= 5120 && k.is_multiple_of(1024) { Shape::Pair } else { Shape::Fine }),
        Ty::Q2_0 | Ty::IQ4NL if k == 640 && n.is_multiple_of(4) => Some(Shape::Shared),
        _ => None,
    }
}

pub struct RowDense { route: Kernel, k: Vec<(Ty, Shape, Vec<Kernel>)>, rows: u32, _m: [Module; 3] }

impl RowDense {
    pub fn load(d: &Device) -> Result<Self> {
        let m = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_dense_rows.bin")))?;
        let mw = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_dense_wave.bin")))?;
        let me = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_dense_eight.bin")))?;
        // `many`: Name der Fassung für mehr als `FEW` Zeilen.
        let from = |m: &Module, pre: &str, many: &str, name: &str, tail: &str, wg: u32| (1..=ROWS).map(|t| {
            let few = t <= FEW;
            let n = if few { format!("ik_{pre}_{name}_t{t}{tail}") } else { format!("ik_{many}_{name}_t{t}") };
            let k = if few { m } else { &me }.kernel(&format!("_ZTS{}{n}", n.len()))?;
            k.group_size(wg, 1, 1)?;
            Ok(k)
        }).collect::<Result<Vec<_>>>();
        let kernels = |name: &str, tail: &str, wg: u32| from(&m, "dr", if tail == "_r4" { "df" } else { "de" }, name, tail, wg);
        let mut k = Vec::new();
        for (ty, name) in [(Ty::Q6K, "Q6K"), (Ty::Q5K, "Q5K"), (Ty::Q4K, "Q4K"), (Ty::IQ4XS, "XS4"), (Ty::IQ3S, "S3"), (Ty::BF16, "BF16")] {
            k.push((ty, Shape::Fine, kernels(name, "_r1", 1)?));
            k.push(if ty == Ty::BF16 { (ty, Shape::Four, kernels(name, "_r4", 1)?) } else { (ty, Shape::Wave, from(&mw, "dw", "dw", name, "", 1)?) });
            if ty != Ty::BF16 { k.push((ty, Shape::Pair, from(&mw, "dp", "dp", name, "", 2)?)); }
        }
        k.push((Ty::BF16, Shape::Wide, kernels("wide", "", 16)?));
        k.push((Ty::Q2_0, Shape::Shared, kernels("Q2", "", 1)?));
        k.push((Ty::IQ4NL, Shape::Shared, kernels("NL4", "", 1)?));
        let one = |n: &str| -> Result<Kernel> { let k = m.kernel(&format!("_ZTS{}{n}", n.len()))?; k.group_size(1, 1, 1)?; Ok(k) };
        Ok(RowDense { route: one("ik_dr_route")?, k, rows: ROWS, _m: [m, mw, me] })
    }

    /// Router: Top 10 von 512 Logits je Zeile mit Softmax (absteigend) und das Gewicht des Shared Expert, σ(⟨w_sh, x⟩), x [rows][2560].
    /// # Safety
    /// Alle Zeiger gelten bis zum Ende des Starts.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn route(&self, l: &CmdList, logits: P, x: P, w_sh: P, ids: P, top: P, shared: P, rows: u32) -> Result<()> {
        for (i, p) in [logits, x, w_sh, ids, top, shared].into_iter().enumerate() { self.route.ptr(i as u32, p)?; }
        l.launch(&self.route, [2, rows, 1])?;
        Ok(())
    }

    /// Zeilen je Start höchstens, für den Vergleich im Prüfstand.
    pub fn limit(&mut self, rows: u32) { self.rows = rows.clamp(1, ROWS); }

    pub fn supports(ty: Ty, n: u32, k: u32) -> bool { shape(ty, n, k).is_some() }

    /// `out` [rows][n] = `w` [n][k] · `x` [rows][k], FP32. `lut`: `pack_iq_tables_le` auf dem Gerät. Liefert die Zahl der Starts.
    /// # Safety
    /// Alle Zeiger gelten bis zum Ende der Starts, hinter `w` sind `OVERREAD` Bytes lesbar.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mm(&self, l: &CmdList, ty: Ty, w: P, x: P, out: P, lut: P, rows: u32, n: u32, k: u32) -> Result<usize> {
        let s = shape(ty, n, k).ok_or("Zeilenkernel: Form")?;
        let ks = &self.k.iter().find(|e| e.0 == ty && e.1 == s).ok_or("Zeilenkernel: Typ")?.2;
        let (mut r, mut starts) = (0, 0);
        while r < rows {
            let t = (rows - r).min(self.rows);
            let kr = &ks[t as usize - 1];
            kr.ptr(0, w)?;
            kr.ptr(1, x.wrapping_byte_add((r * k) as usize * 4))?;
            kr.ptr(2, out.wrapping_byte_add((r * n) as usize * 4))?;
            kr.arg(3, n)?;
            if s != Shape::Shared { kr.arg(4, k)?; }
            // Nur dieses Format liest eine Tabelle, bei den anderen gibt es das Argument nicht.
            if ty == Ty::IQ3S { kr.ptr(5, lut)?; }
            l.launch(kr, [match s { Shape::Fine => n, Shape::Wave => wave(n), Shape::Pair => n / 5, _ => n / 4 }, 1, 1])?;
            (r, starts) = (r + t, starts + 1);
        }
        Ok(starts)
    }
}

//! Board #81/82. All calls append only, without synchronization. Use an
//! in-order command list or insert dependencies between producer and consumer.
use ikarus_l0::sys::Handle;
use ikarus_l0::{CmdList, Device, DevicePtr, Kernel, Module};
use ikarus_loader::GgmlType as Ty;
use std::ffi::c_void;
type P = *const c_void;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub const ZEBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/all.bin"));
pub const ZEBIN_FLASH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/all_flash.bin"));
// Neon-2: Native Level-Zero-ESIMD-zebin für Load-Time-4-Bit-DPAS-B-Experten (367 TOPS INT8-DPAS, 0 SYCL-Runtime).
pub const ESIMD_W4A8_ZEBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/esimd_w4a8.bin"));
// Neon-2: Native Level-Zero-ESIMD-zebin für Load-Time-8-Bit-DPAS-B-Dense-GEMM (367 TOPS INT8-DPAS, 0 SYCL-Runtime).
pub const ESIMD_W8A8_ZEBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/esimd_w8a8.bin"));
// Neon-2: Native Level-Zero-ESIMD-zebin für Multi-Row-Q FlashAttention-DPAS (16Q/WG, 16 KB SLM, GRF=256).
pub const ESIMD_QSA_ZEBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/esimd_qsa.bin"));
/// Dieselbe Quelle für 24 Query-Köpfe; gültig sind darin nur `dense` und `sparse_mrq`.
const ESIMD_QSA_FLASH_ZEBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/esimd_qsa_flash.bin"));
pub const ESIMD_GDN_ZEBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/esimd_gdn.bin"));
/// Dieselben Kernel mit niedrigen FP16-Hälften in allen Produkten (`IKARUS_GDN_CK32=2`, Vorgabe für Qwen4; `0` schaltet ab).
const ESIMD_GDN_HL_ZEBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/esimd_gdn_hl.bin"));

/// Gruppenwahl beim Einlesen in einem Zug, `kernels/esimd_index.cpp`.
pub const ESIMD_INDEX_ZEBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/esimd_index.bin"));

/// So viele Logits je Zeile liefert `top_rows`.
pub const TOP: usize = 64;
const TOP_MOST: usize = 128;
const TOP_SECTION: u32 = 16_384;
/// Platz im Host-Speicher für `Xmx::logits_top`.
pub fn top_bytes(rows: usize, vocab: usize) -> usize { rows * vocab.div_ceil(TOP_SECTION as usize) * (4 + TOP_MOST * 8) }
/// Je Zeile die `TOP` höchsten Logits, fallend, bei Gleichstand die kleinere Nummer zuerst. None: Ein Wert ist nicht endlich, oder zu
/// viele gleiche liegen an der Schwelle eines Abschnitts. Dann braucht es alle.
pub fn top_rows(back: &[u8], rows: usize, vocab: usize) -> Option<Vec<Vec<(u32, f32)>>> {
    let parts = vocab.div_ceil(TOP_SECTION as usize);
    let (counts, found) = back[..top_bytes(rows, vocab)].split_at(rows * parts * 4);
    let word = |b: &[u8], i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    (0..rows).map(|r| {
        let mut v = Vec::with_capacity(parts * TOP_MOST);
        for part in r * parts..(r + 1) * parts {
            let n = word(counts, part * 4) as usize;
            if !(TOP..=TOP_MOST).contains(&n) { return None; }
            v.extend(found[part * TOP_MOST * 8..][..n * 8].as_chunks::<8>().0.iter().map(|b| (word(b, 0), f32::from_bits(word(b, 4)))));
        }
        let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        v.select_nth_unstable_by(TOP - 1, order);
        v.truncate(TOP);
        v.sort_unstable_by(order);
        Some(v)
    }).collect()
}

/// Neon-2: B70-natives 8-Bit-DPAS-B-Dense-Gewicht (erzeugt via `Xmx::repack_dense_w8`).
#[derive(Clone, Copy)]
pub struct W8DenseWeight {
    pub w8: P,
    pub sc: P,
    pub n: u32,
    pub k: u32,
}

/// Berechnet die benötigten Byte-Größen `(w8_bytes, sc_bytes)` für `[n, k]` im 8-Bit-DPAS-B-Layout (sc=128).
pub fn w8_dense_sizes(n: u32, k: u32) -> (usize, usize) {
    let n_tiles = (n as usize).div_ceil(16);
    (n_tiles * (k as usize / 32) * 512, n_tiles * (k as usize / 128) * 32)
}

/// Berechnet `(w8_bytes, sc_bytes)` für verlustfreies per-32 `Q8_0` (z. B. `hc_down_inject`).
pub fn w8_dense_sc32_sizes(n: u32, k: u32) -> (usize, usize) {
    let tiles = (n as usize).div_ceil(16) * (k as usize / 32);
    (tiles * 512, tiles * 32)
}

/// Neon: 0.000%-Gewichtsfehler Exact-Integer DPAS-B Dense-Gewicht (`IQ4_XS`, `Q4_K`, `Q5_K`).
#[derive(Clone, Copy)]
pub struct W8ExactWeight {
    pub w8: P,
    pub sc: P,
    pub min: P,
    pub n: u32,
    pub k: u32,
}

/// Berechnet `(w8_bytes, sc_bytes, min_bytes)` für Exact-Integer `sc32` (`float` Scales & Mins).
pub fn w8_exact_sizes(n: u32, k: u32) -> (usize, usize, usize) {
    let tiles = (n as usize).div_ceil(16) * (k as usize / 32);
    (tiles * 512, tiles * 64, tiles * 64)
}

/// Neon-2: B70-natives 4-Bit-DPAS-B-Expertengewicht (erzeugt via `Xmx::repack_expert_w4`).
#[derive(Clone, Copy)]
pub struct W4ExpertWeight {
    pub w4: P,
    pub sc: P,
    pub odd4: bool,
    pub n: u32,
    pub k: u32,
}

/// Berechnet die benötigten Byte-Größen `(w4_bytes, sc_bytes)` für `[e, n, k]` im 4-Bit-DPAS-B-Layout.
pub fn w4_expert_sizes(e: u32, n: u32, k: u32) -> (usize, usize) {
    let tiles = (e as usize) * (n as usize / 16) * (k as usize / 32);
    (tiles * 256, tiles * 32)
}

/// Liefert `Some(true)` für `odd4` (`2q-15`), `Some(false)` für `s4` (`q-8`), `None` für nicht unterstützte Typen.
pub fn w4_expert_is_odd4(ty: Ty) -> Option<bool> {
    match ty {
        Ty::IQ3S | Ty::IQ3XXS | Ty::IQ2S | Ty::IQ2XS | Ty::IQ2XXS => Some(true),
        Ty::IQ1M => Some(false),
        _ => None,
    }
}
/// Zeilen je Kachel der Expertenkernel, wie `FN_TILE_ROWS` in `flash_experts.cl`.
pub const TILE_ROWS: u32 = 256;
/// Eingabe von `Xmx::product`: FP32, dieselbe wie im vorigen Aufruf (liegt noch gepackt im Puffer) oder schon im A-Format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input { Plain, Held, Packed }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Path {
    F16,
    I8,
    /// Expert-only control using FP32 subgroup reductions.
    F32,
}
#[derive(Clone, Copy)]
pub struct Routes {
    pub rows: u32,
    pub perm: P,
    pub offset: P,
}
#[derive(Clone, Copy)]
pub struct Product {
    pub ty: Ty,
    pub w: P,
    pub x: P,
    pub out: P,
    pub n: u32,
    pub k: u32,
}
pub struct Xmx {
    // Opt-in for the measured 32..=63 row FP16 path, read once at load.
    /// Ab so vielen Zeilen (bis 63) getrennt entpacken und per FP16-DPAS rechnen. Darunter entpackt der
    /// alte Kernel die Gewichte je Gruppe neu (24 Zeilen: 155 statt 74 ms). `IKARUS_SHORT_FP16`: 0 = aus, sonst Grenze.
    short_f16: u32,
    /// Zeilen eines Prompts: W8A8 auch bis acht Zeilen mit dem Kernel langer Abschnitte. Der für acht Zeilen rundet anders.
    pub wide: bool,
    group: Kernel,
    sequence: [Kernel; 3],
    /// GDN-Wertköpfe und Query-Köpfe (Qwen4 32/16, Flash-Next 48/24).
    gdn_v: u32,
    /// `kernels/esimd_gdn48.cpp` für Flash-Next: Vorbereitung, Scan.
    gdn48: Option<(Kernel, Kernel, Module)>,
    pub gdn48_on: bool,
    /// `kernels/esimd_qsa_rows.cpp` für Flash-Next: Attention über gewählte Gruppen.
    qsa_rows: Option<(Kernel, [Kernel; 2], Module)>,
    pub qsa_rows_on: bool,
    /// Decode-Attention desselben Quelltexts für Qwen4, für eine Folge und für mehrere. Rechnet in FP16, der OpenCL-Kernel in FP32.
    split16: Option<([Kernel; 2], Module)>,
    /// `IKARUS_QSA_SPLIT=0`: wieder der OpenCL-Kernel.
    pub split16_on: bool,
    q_heads: u32,
    kernels: Vec<(Ty, Path, Op, Kernel)>,
    // Neon-2: 2-Step Pre-Packed DPAS Dequant (k=256 Superblock) + Pure FP16 XMX GEMM (64 MiB W_packed + 64 MiB X_f16).
    pack_a_f16: Kernel,
    pair_hc_f16: Kernel,
    gemm_f16_64: Kernel,
    gemm_f16_64_out_f16: Kernel,
    gemm_f16_128: Kernel,
    gemm_f16_128_out_f16: Kernel,
    dequant: Vec<(Ty, Kernel)>,
    /// Nur Flash-Next (`flash_experts.cl`): Eingabe packen, gate+up, down.
    tiles: Option<(Kernel, Vec<(Ty, Kernel)>, Vec<(Ty, Kernel)>)>,
    /// Nur Flash-Next (`esimd_gemm.cpp`).
    pub flash: Option<crate::flash_gemm::FlashGemm>,
    /// `pack_iq_tables_le` auf der Karte, für die Kernel mit Tabelle.
    pub lut: P,
    // Neon-2: Fused 128x64 A-Prepacked + On-The-Fly B_slm/U_slm + SLM-LUT MoE Experts + Multi-Row-Q FlashAttention-DPAS.
    pack_expert_a_f16: Kernel,
    expert_fused_gu: Vec<(Ty, Kernel)>,
    expert_fused_dn: Vec<(Ty, Kernel)>,
    expert_fused_dn_f16: Vec<(Ty, Kernel)>,
    gdn_wy_prep: Kernel,
    gdn_wy_scan: Kernel,
    esimd_gdn_prep_ck32: Kernel,
    esimd_gdn_scan_ck32: Kernel,
    esimd_gdn_scan_norm_ck32: Option<Kernel>,
    gdn_ck32_on: bool,
    /// Nur für Vergleiche (`IKARUS_GDN_CK32=fp32`): die Rekurrenz immer in FP32.
    gdn_fp32: bool,
    // Neon-2: Load-Time 4-Bit-DPAS-B Repacker + INT8-A-Packer + native ESIMD-W4A8-Expertenkernel.
    pack_expert_a_i8: Kernel,
    quant_x_w4a8: Kernel,
    gather_expert_a_w4a8: Kernel,
    /// Experten-Eingabe einmal je Zeile quantisieren (`IKARUS_QUANT_ONCE=0`: je Experte, zum Vergleich).
    pub quant_once: bool,
    repack_w4: Vec<(Ty, Kernel)>,
    esimd_gu_odd4: Kernel,
    esimd_gu_s4: Kernel,
    esimd_dn_odd4_f16: Kernel,
    esimd_dn_odd4_f32: Kernel,
    esimd_dn_s4_f16: Kernel,
    esimd_dn_s4_f32: Kernel,
    esimd_dn_odd4_y: Kernel,
    esimd_dn_s4_y: Kernel,
    esimd_gu_odd4_m32: Kernel,
    esimd_gu_s4_m32: Kernel,
    esimd_dn_odd4_f16_m32: Kernel,
    esimd_dn_s4_f16_m32: Kernel,
    moe_m32_on: bool,
    moe_dn_m32_on: bool,
    // Neon-2: Load-Time 8-Bit-DPAS-B Repacker + Dense-INT8-A-Packer + native ESIMD-W8A8-Dense-GEMM.
    pack_dense_a_i8: Kernel,
    pack_dense_a_i8_sc32: Kernel,
    pack_dense_a_i8_sc32_sum: Kernel,
    pack_dense_a_f16_k32: Kernel,
    repack_w8: Vec<(Ty, Kernel)>,
    repack_w8_sc32: Vec<(Ty, Kernel)>,
    repack_w8_exact: Vec<(Ty, Kernel)>,
    repack_w8_q8_sc32: Kernel,
    decode_w8_exact: Kernel,
    esimd_dense_f32: Kernel,
    esimd_dense_f16: Kernel,
    hc_pair: Kernel,
    esimd_dense_sc32_f32: Kernel,
    /// hc_down in 48er Kacheln (eine Welle), bitgleich. `IKARUS_HC_DOWN48=0` schaltet zum Vergleich ab.
    hc_down48: Option<Kernel>,
    esimd_dense_sc32_f16: Kernel,
    esimd_hc_down_pre_sc32: Kernel,
    esimd_dense_m8_f32: Kernel,
    esimd_dense_m8_sc32_f32: Kernel,
    esimd_dense_w8a8_exact_f32: Kernel,
    esimd_dense_w8a16_exact_f32: Kernel,
    esimd_hc_up_mix_w8a8: Kernel,
    esimd_hc_up_mix_w8a8_bf16: Kernel,
    esimd_hc_up_mix_w8a8_f16: Kernel,
    esimd_hc_up_mix_w8a8_xn8: Kernel,
    esimd_hc_up_mix_w8a8_xn16: Kernel,
    esimd_hc_up_mix_w8a8_m16: Kernel,
    hc_up_m16_on: bool,
    wg_l1_on: bool,
    moe_wg8_on: bool,
    esimd_shexp_gu_swiglu_i8: Kernel,
    // Neon-2: Decode-GEMV auf W4-DPAS-B-Experten (Option B, #169 -> Freigabe Roh-GGUF-Experten).
    decode_w4_gemv_odd4: Kernel,
    decode_w4_gemv_s4: Kernel,
    decode_w4_gu_swiglu_odd4: Kernel,
    decode_w4_gu_swiglu_s4: Kernel,
    decode_w4_gu_swiglu_b4_odd4: Kernel,
    decode_w4_gu_swiglu_b4_s4: Kernel,
    decode_w4_pair_routes: Kernel,
    decode_w4_gu_swiglu_paired_odd4: Kernel,
    decode_w4_gu_swiglu_paired_s4: Kernel,
    w4_pair_on: bool,
    decode_w4_down_combine_odd4: Kernel,
    decode_w4_down_combine_s4: Kernel,
    decode_w8_gemv_sc128: Kernel,
    decode_w8_gemv_sc32: Kernel,
    argmax_stage1: Kernel,
    argmax_stage2: Kernel,
    logits_top: Kernel,
    pool_decode_split: Kernel,
    pool_decode_split_fast: Kernel,
    pool_decode_split_batch: Kernel,
    pool_decode_split_batch_fast: Kernel,
    pool_decode_reduce: Kernel,
    pool_decode_reduce_fast: Kernel,
    p1_qsa: bool,
    p1_qsa_splits_b1: u32,
    gdn_decode_prep_fused: Kernel,
    gdn_decode_prep_fused_batch: Kernel,
    gdn_decode_step1: Kernel,
    gdn_decode_step1_batch: Kernel,
    gdn_io: Kernel,
    // Neon-2: Nativer ESIMD Multi-Row-Q FlashAttention-DPAS (16Q/WG, 17 KB SLM) für Dense (<2048) & Sparse (>=2048).
    qsa_union_mrq: Kernel,
    qsa_union_4q: Kernel,
    esimd_pool_dpas_dense: Kernel,
    esimd_pool_dpas_sparse_mrq: Kernel,
    esimd_pool_dpas_sparse_mrq_i8: Kernel,
    esimd_pool_dpas_sparse_1q: Kernel,
    esimd_pool_dpas_sparse_4q: Kernel,
    esimd_pool_decode_split_dpas: Kernel,
    esimd_pool_decode_split_s_dpas: Kernel,
    pub qsa_dpas_on: bool,
    qsa_dpas_splits: u32,
    qsa_sparse_1q_on: bool,
    qsa_sparse_4q_on: bool,
    qsa_int8_on: bool,
    w_packed: DevicePtr,
    x_f16: DevicePtr,
    a_exp_packed: DevicePtr,
    // Neon-2: Merkt sich (mid_ptr, rows, offset, perm) aus gate_up -> down spart pack_expert_a_f16!
    last_gu_mid: Option<(P, u32, P, P)>,
    ctx: Handle,
    _module: Module,
    _esimd_module: Module,
    _esimd_dense_module: Module,
    _esimd_qsa_module: Module,
    _esimd_gdn_module: Module,
}
impl Drop for Xmx {
    fn drop(&mut self) {
        // Neon-2: Alle 288 MiB Scratch-Puffer sauber über Level Zero freigeben (Fix Review #150).
        for p in [self.w_packed.ptr, self.x_f16.ptr, self.a_exp_packed.ptr] {
            if !p.is_null() {
                unsafe {
                    let _ = ikarus_l0::sys::zeMemFree(self.ctx, p);
                }
            }
        }
    }
}
#[derive(Clone, Copy, PartialEq)]
enum Op {
    Gate,
    Down,
    Dense,
}
fn ptrs(k: &Kernel, p: &[P]) -> Result<()> {
    for (i, &v) in p.iter().enumerate() {
        if v.is_null() {
            return Err("missing XMX buffer".into());
        }
        k.ptr(i as u32, v)?;
    }
    Ok(())
}
impl Xmx {
    pub fn load(d: &Device) -> Result<Self> { Self::load_for(d, false) }

    /// `flash`: Maße von Qwen3.8-Flash-Next. Dann rechnen nur die OpenCL-Wege für GDN und QSA (FP32), die ESIMD-Kernel
    /// sind auf Qwen4 zugeschnitten.
    pub fn load_for(d: &Device, flash: bool) -> Result<Self> {
        use Ty::*;
        let m = d.module_native(if flash { ZEBIN_FLASH } else { ZEBIN })?;
        let q_heads = if flash { 24 } else { 16 };
        let group = m.kernel("prefill_group")?;
        group.group_size(256, 1, 1)?;
        let mut kernels = Vec::new();
        for (ty, name) in [
            (IQ3S, "iq3s"),
            (IQ2XXS, "iq2xxs"),
            (IQ2S, "iq2s"),
            (IQ2XS, "iq2xs"),
            (IQ3XXS, "iq3xxs"),
            (IQ1M, "iq1m"),
            (Q8_0, "q8"),
            (Q5K, "q5"),
            (Q4K, "q4"),
            (Q6K, "q6"),
            (IQ4XS, "iq4"),
            (BF16, "bf16"),
            (F32, "fp32"),
        ] {
            for (path, suffix) in [(Path::F16, ""), (Path::I8, "_i8"), (Path::F32, "_f32")] {
                if path == Path::I8 && !matches!(ty, IQ3S | IQ2XXS | Q8_0) {
                    continue;
                }
                for (op, kind) in [(Op::Gate, "gu"), (Op::Down, "dn"), (Op::Dense, "mm")] {
                    if (op == Op::Dense)
                        == matches!(ty, IQ3S | IQ2XXS | IQ2S | IQ2XS | IQ3XXS | IQ1M)
                    {
                        continue;
                    }
                    if path == Path::F32 && op == Op::Dense {
                        continue;
                    }
                    let k = m.kernel(&format!("prefill_{kind}_{name}{suffix}"))?;
                    k.group_size(128, 1, 1)?;
                    kernels.push((ty, path, op, k));
                }
            }
        }
        let sequence = [
            m.kernel("prefill_gdn")?,
            m.kernel("prefill_scan")?,
            m.kernel("prefill_pool")?,
        ];
        for (k, size) in sequence.iter().zip([128, 128, 8 * q_heads]) {
            k.group_size(size, 1, 1)?;
        }
        let pack_a_f16 = m.kernel("prefill_pack_a_f16")?;
        pack_a_f16.group_size(128, 1, 1)?;
        let pair_hc_f16 = m.kernel("prefill_pair_8x16")?;
        pair_hc_f16.group_size(16, 1, 1)?;
        let gemm_f16_64 = m.kernel("prefill_gemm_f16_64")?;
        gemm_f16_64.group_size(128, 1, 1)?;
        let gemm_f16_64_out_f16 = m.kernel("prefill_gemm_f16_64_out_f16")?;
        gemm_f16_64_out_f16.group_size(128, 1, 1)?;
        let gemm_f16_128 = m.kernel("prefill_gemm_f16_128")?;
        gemm_f16_128.group_size(128, 1, 1)?;
        let gemm_f16_128_out_f16 = m.kernel("prefill_gemm_f16_128_out_f16")?;
        gemm_f16_128_out_f16.group_size(128, 1, 1)?;
        let mut dequant = Vec::new();
        for (ty, name) in [
            (Q8_0, "q8"),
            (Q5K, "q5"),
            (Q4K, "q4"),
            (Q6K, "q6"),
            (IQ4XS, "iq4"),
            (BF16, "bf16"),
            (F32, "fp32"),
        ] {
            let k = m.kernel(&format!("prefill_dequant_{name}"))?;
            k.group_size(128, 1, 1)?;
            dequant.push((ty, k));
        }
        let tiles = if flash {
            let get = |name: &str, wg| -> Result<Kernel> { let k = m.kernel(name)?; k.group_size(wg, 1, 1)?; Ok(k) };
            for (ty, name) in [(IQ3S, "iq3s"), (IQ4NL, "iq4nl"), (Q2_0, "q2_0")] { dequant.push((ty, get(&format!("prefill_dequant_{name}"), 128)?)); }
            let mut gu = Vec::new();
            for (ty, name) in [(IQ3S, "iq3s"), (IQ2XXS, "iq2xxs"), (IQ2S, "iq2s"), (IQ2XS, "iq2xs"), (IQ3XXS, "iq3xxs")] { gu.push((ty, get(&format!("prefill_tiles_gu_{name}"), 2 * TILE_ROWS)?)); }
            let mut dn = Vec::new();
            for (ty, name) in [(IQ4NL, "iq4nl"), (Q2_0, "q2_0")] { dn.push((ty, get(&format!("prefill_tiles_dn_{name}"), 2 * TILE_ROWS)?)); }
            Some((get("prefill_pack_tiles", 128)?, gu, dn))
        } else { None };
        let pack_expert_a_f16 = m.kernel("prefill_pack_expert_a_f16")?;
        pack_expert_a_f16.group_size(128, 1, 1)?;
        // Befund 13: ungenutzte Kernel prefill_pool_dpas / prefill_pool_dpas_dense entfernt.
        let gdn_wy_prep = m.kernel("prefill_gdn_wy_prep")?;
        gdn_wy_prep.group_size(128, 1, 1)?;
        let gdn_wy_scan = m.kernel("prefill_gdn_wy_scan")?;
        gdn_wy_scan.group_size(128, 1, 1)?;
        let mut expert_fused_gu = Vec::new();
        let mut expert_fused_dn = Vec::new();
        let mut expert_fused_dn_f16 = Vec::new();
        for (ty, name) in [
            (IQ3S, "iq3s"),
            (IQ2XXS, "iq2xxs"),
            (IQ2S, "iq2s"),
            (IQ2XS, "iq2xs"),
            (IQ3XXS, "iq3xxs"),
            (IQ1M, "iq1m"),
        ] {
            let k_gu = m.kernel(&format!("prefill_expert_fused_gu_{name}"))?;
            k_gu.group_size(256, 1, 1)?;
            expert_fused_gu.push((ty, k_gu));
            let k_dn = m.kernel(&format!("prefill_expert_fused_dn_{name}"))?;
            k_dn.group_size(256, 1, 1)?;
            expert_fused_dn.push((ty, k_dn));
            let k_dn_f16 = m.kernel(&format!("prefill_expert_fused_dn_f16_{name}"))?;
            k_dn_f16.group_size(256, 1, 1)?;
            expert_fused_dn_f16.push((ty, k_dn_f16));
        }
        // Neon-2: Load-Time W4-DPAS-B Repacker + A-i8-Packer (OpenCL) + native ESIMD-W4A8-Module.
        let pack_expert_a_i8 = m.kernel("prefill_pack_expert_a_w4a8")?;
        pack_expert_a_i8.group_size(256, 1, 1)?;
        let quant_x_w4a8 = m.kernel("prefill_quant_x_w4a8")?;
        quant_x_w4a8.group_size(128, 1, 1)?;
        let gather_expert_a_w4a8 = m.kernel("prefill_gather_expert_a_w4a8")?;
        gather_expert_a_w4a8.group_size(128, 1, 1)?;
        let mut repack_w4 = Vec::new();
        for (ty, name) in [
            (IQ3S, "iq3s"),
            (IQ3XXS, "iq3xxs"),
            (IQ2S, "iq2s"),
            (IQ2XS, "iq2xs"),
            (IQ2XXS, "iq2xxs"),
            (IQ1M, "iq1m"),
        ] {
            let kr = m.kernel(&format!("prefill_repack_w4_dpasb_{name}"))?;
            kr.group_size(16, 1, 1)?;
            repack_w4.push((ty, kr));
        }
        let wg_l1_on = crate::fast_switch("IKARUS_WG_L1");
        let moe_wg8_on = std::env::var("IKARUS_MOE_WG8").is_ok_and(|v| v == "1");
        let (moe_lx, moe_ly) = if moe_wg8_on { (4u32, 8u32) } else if wg_l1_on { (4u32, 4u32) } else { (1u32, 1u32) };
        let em = d.module_native(ESIMD_W4A8_ZEBIN)?;
        let esimd_gu_odd4 = em.kernel("_ZTS20ik_esimd_exp_gu_odd4")?;
        esimd_gu_odd4.group_size(moe_lx, moe_ly, 1)?;
        let esimd_gu_s4 = em.kernel("_ZTS18ik_esimd_exp_gu_s4")?;
        esimd_gu_s4.group_size(moe_lx, moe_ly, 1)?;
        let esimd_dn_odd4_f16 = em.kernel("_ZTS24ik_esimd_exp_dn_odd4_f16")?;
        esimd_dn_odd4_f16.group_size(moe_lx, moe_ly, 1)?;
        let esimd_dn_odd4_f32 = em.kernel("_ZTS24ik_esimd_exp_dn_odd4_f32")?;
        esimd_dn_odd4_f32.group_size(moe_lx, moe_ly, 1)?;
        let esimd_dn_s4_f16 = em.kernel("_ZTS22ik_esimd_exp_dn_s4_f16")?;
        esimd_dn_s4_f16.group_size(moe_lx, moe_ly, 1)?;
        let esimd_dn_s4_f32 = em.kernel("_ZTS22ik_esimd_exp_dn_s4_f32")?;
        esimd_dn_s4_f32.group_size(moe_lx, moe_ly, 1)?;
        let esimd_dn_odd4_y = em.kernel("_ZTS22ik_esimd_exp_dn_odd4_y")?;
        esimd_dn_odd4_y.group_size(moe_lx, moe_ly, 1)?;
        let esimd_dn_s4_y = em.kernel("_ZTS20ik_esimd_exp_dn_s4_y")?;
        esimd_dn_s4_y.group_size(moe_lx, moe_ly, 1)?;
        let esimd_gu_odd4_m32 = em.kernel("_ZTS24ik_esimd_exp_gu_odd4_m32")?;
        esimd_gu_odd4_m32.group_size(moe_lx, moe_ly, 1)?;
        let esimd_gu_s4_m32 = em.kernel("_ZTS22ik_esimd_exp_gu_s4_m32")?;
        esimd_gu_s4_m32.group_size(moe_lx, moe_ly, 1)?;
        let esimd_dn_odd4_f16_m32 = em.kernel("_ZTS28ik_esimd_exp_dn_odd4_f16_m32")?;
        esimd_dn_odd4_f16_m32.group_size(moe_lx, moe_ly, 1)?;
        let esimd_dn_s4_f16_m32 = em.kernel("_ZTS26ik_esimd_exp_dn_s4_f16_m32")?;
        esimd_dn_s4_f16_m32.group_size(moe_lx, moe_ly, 1)?;
        let moe_m32_on = std::env::var("IKARUS_MOE_M32").is_ok_and(|v| v == "1");
        let moe_dn_m32_on = std::env::var("IKARUS_MOE_DN_M32").is_ok_and(|v| v == "1");
        // Neon-2: Dense W8-DPAS-B Repacker + A-i8-Packer (OpenCL) + native ESIMD-W8A8-Module.
        let pack_dense_a_i8 = m.kernel("prefill_pack_dense_a_w8a8")?;
        pack_dense_a_i8.group_size(128, 1, 1)?;
        let pack_dense_a_i8_sc32 = m.kernel("prefill_pack_dense_a_w8a8_sc32")?;
        pack_dense_a_i8_sc32.group_size(16, 1, 1)?;
        let pack_dense_a_i8_sc32_sum = m.kernel("prefill_pack_dense_a_w8a8_sc32_sum")?;
        pack_dense_a_i8_sc32_sum.group_size(16, 1, 1)?;
        let pack_dense_a_f16_k32 = m.kernel("prefill_pack_dense_a_f16_k32")?;
        pack_dense_a_f16_k32.group_size(16, 1, 1)?;
        let decode_w8_exact = m.kernel("prefill_decode_w8_exact")?;
        decode_w8_exact.group_size(16, 1, 1)?;
        let mut repack_w8_exact = Vec::new();
        for (ty, name) in [(IQ4XS, "iq4"), (Q4K, "q4"), (Q5K, "q5")] {
            let ke = m.kernel(&format!("prefill_repack_w8_dpasb_exact_{name}"))?;
            ke.group_size(16, 1, 1)?;
            repack_w8_exact.push((ty, ke));
        }
        let repack_w8_q8_sc32 = m.kernel("prefill_repack_w8_dpasb_q8_sc32")?;
        repack_w8_q8_sc32.group_size(16, 1, 1)?;
        let mut repack_w8 = Vec::new();
        let mut repack_w8_sc32 = Vec::new();
        for (ty, name) in [
            (Q8_0, "q8"),
            (Q4K, "q4"),
            (Q5K, "q5"),
            (Q6K, "q6"),
            (IQ4XS, "iq4"),
            (BF16, "bf16"),
            (F32, "fp32"),
        ] {
            let kr = m.kernel(&format!("prefill_repack_w8_dpasb_{name}"))?;
            kr.group_size(16, 1, 1)?;
            repack_w8.push((ty, kr));
            if ty != Q8_0 {
                let kr32 = m.kernel(&format!("prefill_repack_w8_dpasb_sc32_{name}"))?;
                kr32.group_size(16, 1, 1)?;
                repack_w8_sc32.push((ty, kr32));
            }
        }
        let (dense_lx, dense_ly) = if wg_l1_on { (4u32, 4u32) } else { (1u32, 1u32) };
        let sc32_ly = if wg_l1_on { 8u32 } else { 1u32 };
        let hcup_ly = if wg_l1_on { 8u32 } else { 1u32 };
        let edm = d.module_native(ESIMD_W8A8_ZEBIN)?;
        let esimd_dense_f32 = edm.kernel("_ZTS23ik_esimd_dense_w8a8_f32")?;
        esimd_dense_f32.group_size(dense_lx, dense_ly, 1)?;
        let esimd_dense_f16 = edm.kernel("_ZTS23ik_esimd_dense_w8a8_f16")?;
        esimd_dense_f16.group_size(dense_lx, dense_ly, 1)?;
        let hc_pair = edm.kernel("_ZTS6ik_hc8")?;
        hc_pair.group_size(1, 1, 1)?;
        let esimd_dense_sc32_f32 = edm.kernel("_ZTS28ik_esimd_dense_w8a8_sc32_f32")?;
        esimd_dense_sc32_f32.group_size(1, sc32_ly, 1)?;
        let hc_down48 = if std::env::var("IKARUS_HC_DOWN48").is_ok_and(|v| v == "0") { None } else {
            let k = edm.kernel("_ZTS22ik_esimd_hc_down48_f32")?;
            k.group_size(1, 8, 1)?;
            Some(k)
        };
        let esimd_dense_sc32_f16 = edm.kernel("_ZTS28ik_esimd_dense_w8a8_sc32_f16")?;
        esimd_dense_sc32_f16.group_size(1, sc32_ly, 1)?;
        let esimd_hc_down_pre_sc32 = edm.kernel("_ZTS25ik_esimd_hc_down_pre_sc32")?;
        esimd_hc_down_pre_sc32.group_size(1, sc32_ly, 1)?;
        let esimd_dense_m8_f32 = edm.kernel("_ZTS26ik_esimd_dense_w8a8_m8_f32")?;
        esimd_dense_m8_f32.group_size(1, 4, 1)?;
        let esimd_dense_m8_sc32_f32 = edm.kernel("_ZTS31ik_esimd_dense_w8a8_m8_sc32_f32")?;
        esimd_dense_m8_sc32_f32.group_size(1, 4, 1)?;
        let esimd_dense_w8a8_exact_f32 = edm.kernel("_ZTS29ik_esimd_dense_w8a8_exact_f32")?;
        esimd_dense_w8a8_exact_f32.group_size(1, 1, 1)?;
        let esimd_dense_w8a16_exact_f32 = edm.kernel("_ZTS30ik_esimd_dense_w8a16_exact_f32")?;
        esimd_dense_w8a16_exact_f32.group_size(1, 1, 1)?;
        let esimd_hc_up_mix_w8a8 = edm.kernel("_ZTS23ik_esimd_hc_up_mix_w8a8")?;
        esimd_hc_up_mix_w8a8.group_size(1, hcup_ly, 1)?;
        let esimd_hc_up_mix_w8a8_bf16 = edm.kernel("_ZTS28ik_esimd_hc_up_mix_w8a8_bf16")?;
        esimd_hc_up_mix_w8a8_bf16.group_size(1, hcup_ly, 1)?;
        let esimd_hc_up_mix_w8a8_f16 = edm.kernel("_ZTS27ik_esimd_hc_up_mix_w8a8_f16")?;
        esimd_hc_up_mix_w8a8_f16.group_size(1, hcup_ly, 1)?;
        let esimd_hc_up_mix_w8a8_xn8 = edm.kernel("_ZTS27ik_esimd_hc_up_mix_w8a8_xn8")?;
        esimd_hc_up_mix_w8a8_xn8.group_size(1, hcup_ly, 1)?;
        let esimd_hc_up_mix_w8a8_xn16 = edm.kernel("_ZTS28ik_esimd_hc_up_mix_w8a8_xn16")?;
        esimd_hc_up_mix_w8a8_xn16.group_size(1, hcup_ly, 1)?;
        let esimd_hc_up_mix_w8a8_m16 = edm.kernel("_ZTS27ik_esimd_hc_up_mix_w8a8_m16")?;
        esimd_hc_up_mix_w8a8_m16.group_size(1, 1, 1)?;
        let hc_up_m16_on = std::env::var("IKARUS_HC_UP_M16").is_ok_and(|v| v == "1");
        let esimd_shexp_gu_swiglu_i8 = edm.kernel("_ZTS27ik_esimd_shexp_gu_swiglu_i8")?;
        esimd_shexp_gu_swiglu_i8.group_size(1, 1, 1)?;
        let decode_w4_gemv_odd4 = m.kernel("prefill_decode_w4_gemv_odd4")?;
        decode_w4_gemv_odd4.group_size(16, 1, 1)?;
        let decode_w4_gemv_s4 = m.kernel("prefill_decode_w4_gemv_s4")?;
        decode_w4_gemv_s4.group_size(16, 1, 1)?;
        let decode_w4_gu_swiglu_odd4 = m.kernel("prefill_decode_w4_gu_swiglu_odd4")?;
        decode_w4_gu_swiglu_odd4.group_size(16, 4, 1)?;
        let decode_w4_gu_swiglu_s4 = m.kernel("prefill_decode_w4_gu_swiglu_s4")?;
        decode_w4_gu_swiglu_s4.group_size(16, 4, 1)?;
        let decode_w4_gu_swiglu_b4_odd4 = m.kernel("prefill_decode_w4_gu_swiglu_b4_odd4")?;
        decode_w4_gu_swiglu_b4_odd4.group_size(16, 1, 1)?;
        let decode_w4_gu_swiglu_b4_s4 = m.kernel("prefill_decode_w4_gu_swiglu_b4_s4")?;
        decode_w4_gu_swiglu_b4_s4.group_size(16, 1, 1)?;
        let decode_w4_pair_routes = m.kernel("prefill_decode_w4_pair_routes")?;
        decode_w4_pair_routes.group_size(16, 1, 1)?;
        let decode_w4_gu_swiglu_paired_odd4 = m.kernel("prefill_decode_w4_gu_swiglu_paired_odd4")?;
        decode_w4_gu_swiglu_paired_odd4.group_size(16, 1, 1)?;
        let decode_w4_gu_swiglu_paired_s4 = m.kernel("prefill_decode_w4_gu_swiglu_paired_s4")?;
        decode_w4_gu_swiglu_paired_s4.group_size(16, 1, 1)?;
        let w4_pair_on = std::env::var("IKARUS_W4_PAIR").is_ok_and(|v| v == "1");
        let decode_w4_down_combine_odd4 = m.kernel("prefill_decode_w4_down_combine_odd4")?;
        decode_w4_down_combine_odd4.group_size(16, 8, 1)?;
        let decode_w4_down_combine_s4 = m.kernel("prefill_decode_w4_down_combine_s4")?;
        decode_w4_down_combine_s4.group_size(16, 8, 1)?;
        let decode_w8_gemv_sc128 = m.kernel("prefill_decode_w8_gemv_sc128")?;
        decode_w8_gemv_sc128.group_size(16, 8, 1)?;
        let decode_w8_gemv_sc32 = m.kernel("prefill_decode_w8_gemv_sc32")?;
        decode_w8_gemv_sc32.group_size(16, 8, 1)?;
        let argmax_stage1 = m.kernel("prefill_argmax_stage1")?;
        argmax_stage1.group_size(256, 1, 1)?;
        let argmax_stage2 = m.kernel("prefill_argmax_stage2")?;
        argmax_stage2.group_size(256, 1, 1)?;
        let logits_top = m.kernel("prefill_logits_top")?;
        logits_top.group_size(256, 1, 1)?;
        let pool_decode_split = m.kernel("prefill_pool_decode_split")?;
        pool_decode_split.group_size(8 * q_heads, 1, 1)?;
        let pool_decode_split_fast = m.kernel("prefill_pool_decode_split_fast")?;
        pool_decode_split_fast.group_size(128, 1, 1)?;
        let pool_decode_split_batch = m.kernel("prefill_pool_decode_split_batch")?;
        pool_decode_split_batch.group_size(8 * q_heads, 1, 1)?;
        let pool_decode_split_batch_fast = m.kernel("prefill_pool_decode_split_batch_fast")?;
        pool_decode_split_batch_fast.group_size(128, 1, 1)?;
        let pool_decode_reduce = m.kernel("prefill_pool_decode_reduce")?;
        pool_decode_reduce.group_size(16, 1, 1)?;
        let pool_decode_reduce_fast = m.kernel("prefill_pool_decode_reduce_fast")?;
        pool_decode_reduce_fast.group_size(64, 1, 1)?;
        let p1_qsa = !flash && crate::decode_switch("IKARUS_P1_QSA");
        let p1_qsa_splits_b1 = std::env::var("IKARUS_P1_QSA_SPLITS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(16)
            .clamp(16, 128);
        let gdn_decode_prep_fused = m.kernel("prefill_gdn_decode_prep_fused")?;
        gdn_decode_prep_fused.group_size(16, 1, 1)?;
        let gdn_decode_prep_fused_batch = m.kernel("prefill_gdn_decode_prep_fused_batch")?;
        gdn_decode_prep_fused_batch.group_size(16, 1, 1)?;
        let gdn_decode_step1 = m.kernel("prefill_gdn_decode_step1")?;
        gdn_decode_step1.group_size(128, 1, 1)?;
        let gdn_decode_step1_batch = m.kernel("prefill_gdn_decode_step1_batch")?;
        gdn_decode_step1_batch.group_size(128, 1, 1)?;
        let gdn_io = m.kernel("prefill_gdn_io")?;
        gdn_io.group_size(128, 1, 1)?;
        let qsa_union_mrq = m.kernel("prefill_qsa_union_mrq")?;
        qsa_union_mrq.group_size(16, 1, 1)?;
        let qsa_union_4q = m.kernel("prefill_qsa_union_4q")?;
        qsa_union_4q.group_size(16, 1, 1)?;
        // Qwen4: feine Fassung als Vorgabe (NLL und 180 Aufgaben bestanden). Flash-Next bleibt beim bisherigen Weg.
        let gdn_ck32 = std::env::var("IKARUS_GDN_CK32").unwrap_or_else(|_| if flash { "0" } else { "2" }.into());
        let egm = d.module_native(if gdn_ck32 == "2" { ESIMD_GDN_HL_ZEBIN } else { ESIMD_GDN_ZEBIN })?;
        let esimd_gdn_prep_ck32 = egm.kernel("_ZTS22ik_esimd_gdn_prep_ck32")?;
        esimd_gdn_prep_ck32.group_size(4, 1, 1)?;
        let esimd_gdn_scan_ck32 = egm.kernel("_ZTS22ik_esimd_gdn_scan_ck32")?;
        esimd_gdn_scan_ck32.group_size(32, 1, 1)?;
        // Scan samt Norm, Gate und INT8-Packen (nur in der feinen Fassung). `IKARUS_GDN_NORM=0` schaltet ab.
        let esimd_gdn_scan_norm_ck32 = if gdn_ck32 == "2" && std::env::var("IKARUS_GDN_NORM").map_or(true, |v| v != "0") {
            let k = egm.kernel("_ZTS27ik_esimd_gdn_scan_norm_ck32")?;
            k.group_size(32, 1, 1)?;
            Some(k)
        } else { None };
        let gdn_ck32_on = matches!(gdn_ck32.as_str(), "1" | "2");
        let eqm = d.module_native(if flash { ESIMD_QSA_FLASH_ZEBIN } else { ESIMD_QSA_ZEBIN })?;
        let esimd_pool_dpas_dense = eqm.kernel("_ZTS24ik_esimd_pool_dpas_dense")?;
        esimd_pool_dpas_dense.group_size(16, 1, 1)?;
        let esimd_pool_dpas_sparse_mrq = eqm.kernel("_ZTS29ik_esimd_pool_dpas_sparse_mrq")?;
        esimd_pool_dpas_sparse_mrq.group_size(16, 1, 1)?;
        let esimd_pool_dpas_sparse_mrq_i8 = eqm.kernel("_ZTS32ik_esimd_pool_dpas_sparse_mrq_i8")?;
        esimd_pool_dpas_sparse_mrq_i8.group_size(16, 1, 1)?;
        let esimd_pool_dpas_sparse_1q = eqm.kernel("_ZTS28ik_esimd_pool_dpas_sparse_1q")?;
        esimd_pool_dpas_sparse_1q.group_size(16, 1, 1)?;
        let esimd_pool_dpas_sparse_4q = eqm.kernel("_ZTS28ik_esimd_pool_dpas_sparse_4q")?;
        esimd_pool_dpas_sparse_4q.group_size(16, 1, 1)?;
        let esimd_pool_decode_split_dpas = eqm.kernel("_ZTS31ik_esimd_pool_decode_split_dpas")?;
        esimd_pool_decode_split_dpas.group_size(8, 1, 1)?;
        esimd_pool_decode_split_dpas.set_indirect_device()?;
        let esimd_pool_decode_split_s_dpas = eqm.kernel("_ZTS33ik_esimd_pool_decode_split_s_dpas")?;
        esimd_pool_decode_split_s_dpas.group_size(8, 1, 1)?;
        let qsa_dpas_on = !flash && std::env::var("IKARUS_QSA_DPAS").is_ok_and(|v| v == "1");
        let qsa_dpas_splits = std::env::var("IKARUS_QSA_DPAS_SPLITS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&s| (1..=32).contains(&s))
            .unwrap_or(16);
        let qsa_sparse_1q_on = std::env::var("IKARUS_QSA_SPARSE_1Q").is_ok_and(|v| v == "1");
        let qsa_sparse_4q_on = std::env::var("IKARUS_QSA_SPARSE_4Q").is_ok_and(|v| v == "1");
        let qsa_int8_on = std::env::var("IKARUS_QSA_INT8").is_ok_and(|v| v == "1");
        // 304 MiB Scratch gesamt: 64 MiB Dense-B, 80 MiB Dense-A (reicht bis 8K x 8192!), dazu 180 MiB Experten-A (siehe unten).
        let w_packed = d.alloc_device(64 * 1024 * 1024, 64)?;
        let x_f16 = d.alloc_device(80 * 1024 * 1024, 64)?;
        // Neon-2: 180 MiB für 8192 Zeilen mit float[16] (a_sc + a_sum für natives u4x8 DPAS):
        // a_i8 = 138 MiB, a_sc+sum = 34,6 MiB -> 172,6 MiB < 180 MiB!
        let a_exp_packed = d.alloc_device(180 * 1024 * 1024, 64)?;
        Ok(Self {
            // Use the tested 64-row FP16 tile by default. Allow diagnostic fallback.
            wide: false,
            short_f16: match std::env::var("IKARUS_SHORT_FP16").ok().and_then(|v| v.parse().ok()) {
                Some(0) => 64,
                Some(n) => n,
                None => 1,
            },
            group,
            sequence,
            gdn_v: if flash { 48 } else { 32 },
            gdn48: if flash {
                let m = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_gdn48.bin")))?;
                Some((m.kernel("_ZTS13ik_gdn48_prep")?, m.kernel("_ZTS13ik_gdn48_scan")?, m))
            } else { None },
            gdn48_on: true,
            qsa_rows: if flash {
                let m = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_qsa_rows.bin")))?;
                let split = [m.kernel("_ZTS12ik_qsa_split")?, m.kernel("_ZTS18ik_qsa_split_slots")?];
                for k in &split { k.group_size(1, 1, 1)?; }
                Some((m.kernel("_ZTS11ik_qsa_rows")?, split, m))
            } else { None },
            qsa_rows_on: true,
            split16: if flash { None } else {
                let m = d.module_native(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_qsa_rows.bin")))?;
                let k = [m.kernel("_ZTS14ik_qsa_split16")?, m.kernel("_ZTS20ik_qsa_split16_slots")?];
                for k in &k { k.group_size(1, 1, 1)?; }
                k[1].set_indirect_device()?;
                Some((k, m))
            },
            // Befund 22: IKARUS_QSA_DPAS=1 hat Vorrang vor der Standard-ESIMD-Teilung split16_on.
            split16_on: !qsa_dpas_on && std::env::var("IKARUS_QSA_SPLIT").map_or(true, |v| v != "0"),
            q_heads,
            kernels,
            pack_a_f16,
            pair_hc_f16,
            gemm_f16_64,
            gemm_f16_64_out_f16,
            gemm_f16_128,
            gemm_f16_128_out_f16,
            dequant,
            tiles,
            flash: if flash { Some(crate::flash_gemm::FlashGemm::load(d)?) } else { None },
            lut: std::ptr::null(),
            pack_expert_a_f16,
            expert_fused_gu,
            expert_fused_dn,
            expert_fused_dn_f16,
            gdn_wy_prep,
            gdn_wy_scan,
            esimd_gdn_prep_ck32,
            esimd_gdn_scan_ck32,
            esimd_gdn_scan_norm_ck32,
            gdn_ck32_on,
            gdn_fp32: gdn_ck32 == "fp32",
            pack_expert_a_i8,
            quant_x_w4a8,
            gather_expert_a_w4a8,
            quant_once: std::env::var("IKARUS_QUANT_ONCE").map_or(true, |v| v != "0"),
            repack_w4,
            esimd_gu_odd4,
            esimd_gu_s4,
            esimd_dn_odd4_f16,
            esimd_dn_odd4_f32,
            esimd_dn_s4_f16,
            esimd_dn_s4_f32,
            esimd_dn_odd4_y,
            esimd_dn_s4_y,
            esimd_gu_odd4_m32,
            esimd_gu_s4_m32,
            esimd_dn_odd4_f16_m32,
            esimd_dn_s4_f16_m32,
            moe_m32_on,
            moe_dn_m32_on,
            pack_dense_a_i8,
            pack_dense_a_i8_sc32,
            pack_dense_a_i8_sc32_sum,
            pack_dense_a_f16_k32,
            repack_w8,
            repack_w8_sc32,
            repack_w8_exact,
            repack_w8_q8_sc32,
            decode_w8_exact,
            esimd_dense_f32,
            esimd_dense_f16,
            hc_pair,
            esimd_dense_sc32_f32,
            hc_down48,
            esimd_dense_sc32_f16,
            esimd_hc_down_pre_sc32,
            esimd_dense_m8_f32,
            esimd_dense_m8_sc32_f32,
            esimd_dense_w8a8_exact_f32,
            esimd_dense_w8a16_exact_f32,
            esimd_hc_up_mix_w8a8,
            esimd_hc_up_mix_w8a8_bf16,
            esimd_hc_up_mix_w8a8_f16,
            esimd_hc_up_mix_w8a8_xn8,
            esimd_hc_up_mix_w8a8_xn16,
            esimd_hc_up_mix_w8a8_m16,
            hc_up_m16_on,
            wg_l1_on,
            moe_wg8_on,
            esimd_shexp_gu_swiglu_i8,
            decode_w4_gemv_odd4,
            decode_w4_gemv_s4,
            decode_w4_gu_swiglu_odd4,
            decode_w4_gu_swiglu_s4,
            decode_w4_gu_swiglu_b4_odd4,
            decode_w4_gu_swiglu_b4_s4,
            decode_w4_pair_routes,
            decode_w4_gu_swiglu_paired_odd4,
            decode_w4_gu_swiglu_paired_s4,
            w4_pair_on,
            decode_w4_down_combine_odd4,
            decode_w4_down_combine_s4,
            decode_w8_gemv_sc128,
            decode_w8_gemv_sc32,
            argmax_stage1,
            argmax_stage2,
            logits_top,
            pool_decode_split,
            pool_decode_split_fast,
            pool_decode_split_batch,
            pool_decode_split_batch_fast,
            pool_decode_reduce,
            pool_decode_reduce_fast,
            p1_qsa,
            p1_qsa_splits_b1,
            gdn_decode_prep_fused,
            gdn_decode_prep_fused_batch,
            gdn_decode_step1,
            gdn_decode_step1_batch,
            gdn_io,
            qsa_union_mrq,
            qsa_union_4q,
            esimd_pool_dpas_dense,
            esimd_pool_dpas_sparse_mrq,
            esimd_pool_dpas_sparse_mrq_i8,
            esimd_pool_dpas_sparse_1q,
            esimd_pool_dpas_sparse_4q,
            esimd_pool_decode_split_dpas,
            esimd_pool_decode_split_s_dpas,
            qsa_dpas_on,
            qsa_dpas_splits,
            qsa_sparse_1q_on,
            qsa_sparse_4q_on,
            qsa_int8_on,
            w_packed,
            x_f16,
            a_exp_packed,
            last_gu_mid: None,
            ctx: d.ctx,
            _module: m,
            _esimd_module: em,
            _esimd_dense_module: edm,
            _esimd_qsa_module: eqm,
            _esimd_gdn_module: egm,
        })
    }
    /// # Safety
    /// Supply nonaliasing live USM buffers through completion. ids[rows][8]
    /// contains expert IDs below 256. perm[8*rows] and offset[257] are writable u32.
    pub unsafe fn group(&mut self, l: &CmdList, ids: P, r: Routes) -> Result<()> {
        if !(1..=8192).contains(&r.rows) {
            return Err("rows".into());
        }
        ptrs(&self.group, &[ids, r.perm, r.offset])?;
        self.group.arg(3, r.rows)?;
        l.launch(&self.group, [1, 1, 1])?;
        Ok(())
    }
    /// # Safety
    /// All pointers refer to live device buffers through execution. W is the
    /// native GGUF [n,k] matrix. X[rows,k], out[rows,n] are disjoint f32.
    pub unsafe fn mm(&mut self, l: &CmdList, path: Path, rows: u32, p: Product) -> Result<()> {
        unsafe { self.mm_layout(l, path, rows, p, false) }
    }

    /// Prefer 64-row groups for the dense FP16 products of a tool pair.
    /// Layout selection does not change the arithmetic path or the weights.
    /// # Safety
    /// The buffers and lifetimes must meet the same requirements as [Self::mm].
    pub unsafe fn mm_layout(
        &mut self,
        l: &CmdList,
        path: Path,
        rows: u32,
        p: Product,
        pair64: bool,
    ) -> Result<()> {
        self.last_gu_mid = None;
        if p.k == 0
            || p.k > 10240
            || !p.k.is_multiple_of(16.max(p.ty.block().0 as u32))
            || !(1..=248320).contains(&p.n)
        {
            return Err("shape".into());
        }
        // Separate weight decoding and FP16 GEMM for matrices fitting the scratch buffers.
        let n_tiles = p.n.div_ceil(16) as usize;
        let k_tiles = (p.k / 16) as usize;
        let packed_bytes = n_tiles * k_tiles * 128 * 4;
        let m_tiles = rows.div_ceil(8) as usize;
        let x_bytes = m_tiles * k_tiles * 128 * 2;
        // Keep short tool suffixes in FP16. Only switch the execution layout:
        // pack activations and weights separately, then use the existing K16 DPAS.
        let short = (self.short_f16..64).contains(&rows);
        if path == Path::F16
            && (rows >= 64 || short)
            && packed_bytes <= self.w_packed.size
            && x_bytes <= self.x_f16.size
            && let Some((_, dq)) = self.dequant.iter().find(|(ty, _)| *ty == p.ty)
        {
            ptrs(&self.pack_a_f16, &[p.x, self.x_f16.ptr as P])?;
            self.pack_a_f16.arg(2, rows)?;
            self.pack_a_f16.arg(3, p.k)?;
            l.launch(&self.pack_a_f16, [k_tiles as u32, rows.div_ceil(64), 1])?;

            ptrs(dq, &[p.w, self.w_packed.ptr as P])?;
            dq.arg(2, p.n)?;
            dq.arg(3, p.k)?;
            if matches!(p.ty, Ty::IQ3S | Ty::IQ4NL | Ty::Q2_0) { dq.ptr(4, self.lut)?; }
            // Neon-2: k=256 Superblock-WG (8x weniger WGs, 1x Superblock im L1-Cache).
            l.launch(dq, [n_tiles as u32, p.k.div_ceil(256), 1])?;

            // The 64-row tile also covers a short suffix in one tile.
            // A pair of 32..63-token suffixes keeps its FP16 path. Only the
            // narrow HC projection changes geometry, never the K reduction.
            let narrow = short_pair_hc(pair64, rows, p.n, p.k);
            let (gk, bm) = if narrow {
                (&self.pair_hc_f16, 8u32)
            } else if short || pair64 || p.n <= 512 {
                (&self.gemm_f16_64, 64u32)
            } else {
                (&self.gemm_f16_128, 128u32)
            };
            ptrs(gk, &[self.x_f16.ptr as P, self.w_packed.ptr as P, p.out])?;
            gk.arg(3, rows)?;
            gk.arg(4, p.k)?;
            gk.arg(5, p.n)?;
            // Neon-2: Adaptiver L2-Swizzle — M-fast wenn B > A (n > rows), sonst N-fast (hält A im L2).
            let grid = if narrow {
                [rows.div_ceil(8), p.n.div_ceil(16), 1]
            } else if p.n > rows {
                [rows.div_ceil(bm), p.n.div_ceil(64), 1]
            } else {
                [p.n.div_ceil(64), rows.div_ceil(bm), 1]
            };
            l.launch(gk, grid)?;
            return Ok(());
        }
        self.append(
            l,
            path,
            Op::Dense,
            Routes {
                rows,
                perm: p.x,
                offset: p.x,
            },
            p,
            p.w,
            p.w,
        )
    }
    /// Flash-Next: Produkt für beliebig viele Zeilen. Die Gewichte werden einmal entpackt, die Zeilen laufen in Teilen, so groß wie
    /// der Eingabepuffer. Bitgleich zu `mm(Path::F16)`.
    /// # Safety
    /// Wie `mm`.
    pub unsafe fn product(&mut self, l: &CmdList, rows: u32, p: Product, input: Input) -> Result<()> {
        self.last_gu_mid = None;
        let f = self.flash.as_ref().ok_or("product: nur Flash-Next")?;
        // Wenige Zeilen: Die Gewichte erst in den Speicher zu entpacken, kostet mehr als das Produkt.
        let direct = f.has_direct(p.ty, rows, p.k, p.n) && !f.table.is_null();
        if !direct { unsafe { self.unpack(l, &p)?; }; }
        let part = if input == Input::Packed { rows } else { (self.x_f16.size as u32 / (p.k * 2)) & !127 };
        let held = input == Input::Held && rows <= part;
        for at in (0..rows).step_by(part as usize) {
            let r = (rows - at).min(part);
            let a = if input == Input::Packed { p.x } else if held { self.x_f16.ptr as P } else { unsafe { self.pack_rows(l, p.x.wrapping_byte_add((at * p.k) as usize * 4), r, p.k)? } };
            let out = p.out.wrapping_byte_add(at as usize * p.n as usize * 4);
            unsafe { if direct { f.direct(l, p.ty, a, p.w, out, r, p.k, p.n)? } else { f.mm(l, a, self.w_packed.ptr as P, out, r, p.k, p.n)? } };
        }
        Ok(())
    }

    /// Flash-Next: Platz für x in FP16, als Kacheln (Eingabe von `product`) und zeilenweise (Eingabe von `flash_tiles`). Der
    /// GDN-Scan und die Attention benutzen ihn auch, bis dahin sind alle Leser von x durch.
    pub fn flash_x(&self, rows: u32, h: u32) -> Result<[P; 2]> {
        let one = rows.next_multiple_of(64) as usize * h as usize * 2;
        if 2 * one > self.a_exp_packed.size { return Err("flash_x: Zeilen".into()); }
        let a = self.a_exp_packed.ptr as P;
        Ok([a, a.wrapping_byte_add(one)])
    }

    /// Flash-Next: `hc_up` und Mix in einem Start. `lo` [rows][rank] FP32, `up` [4h][rank].
    /// # Safety
    /// Wie `FlashGemm::hc_step`.
    pub unsafe fn hc_step(&self, l: &CmdList, p: [P; 11], flags: u32, rows: u32) -> Result<()> { unsafe { self.flash.as_ref().ok_or("hc_step: nur Flash-Next")?.hc_step(l, p, flags, rows) } }

    /// # Safety
    /// Wie `FlashGemm::up_mix`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_mix(&mut self, l: &CmdList, rows: u32, lo: P, up: Product, xn: P, x: [P; 3]) -> Result<()> {
        self.last_gu_mid = None;
        let f = self.flash.as_ref().ok_or("hc_up_mix: nur Flash-Next")?;
        unsafe {
            self.unpack(l, &up)?;
            let a = self.pack_rows(l, lo, rows, up.k)?;
            f.up_mix(l, a, self.w_packed.ptr as P, xn, x, rows, up.k, up.n / 4)
        }
    }

    pub unsafe fn unpack(&self, l: &CmdList, p: &Product) -> Result<()> {
        if p.n.div_ceil(16) as usize * p.k as usize * 32 > self.w_packed.size { return Err("Gewichte passen nicht in den Puffer".into()); }
        let (_, dq) = self.dequant.iter().find(|(ty, _)| *ty == p.ty).ok_or("Format der Gewichte")?;
        ptrs(dq, &[p.w, self.w_packed.ptr as P])?;
        dq.arg(2, p.n)?;
        dq.arg(3, p.k)?;
        if matches!(p.ty, Ty::IQ3S | Ty::IQ4NL | Ty::Q2_0) { dq.ptr(4, self.lut)?; }
        l.launch(dq, [p.n.div_ceil(16), p.k.div_ceil(256), 1])?;
        Ok(())
    }

    pub unsafe fn pack_rows(&self, l: &CmdList, x: P, rows: u32, k: u32) -> Result<P> {
        if rows.next_multiple_of(8) as usize * k as usize * 2 > self.x_f16.size { return Err("Zeilen passen nicht in den Puffer".into()); }
        ptrs(&self.pack_a_f16, &[x, self.x_f16.ptr as P])?;
        self.pack_a_f16.arg(2, rows)?;
        self.pack_a_f16.arg(3, k)?;
        l.launch(&self.pack_a_f16, [k / 16, rows.div_ceil(64), 1])?;
        Ok(self.x_f16.ptr as P)
    }

    /// # Safety
    /// Wie `mm` (Fast/F16), aber `p.x` liegt bereits gepackt im DPAS-A-Layout
    /// `[rows.div_ceil(8), p.k / 16, 8, 16]` als `u16` (`half`, Zeile `row >= rows`
    /// auf 0 gepaddet, identisch zu `prefill_pack_a_f16`). Spart `pack_a_f16` komplett.
    pub unsafe fn mm_packed_f16(&mut self, l: &CmdList, rows: u32, p: Product) -> Result<()> {
        self.last_gu_mid = None;
        if !(1..=4096).contains(&rows)
            || p.k == 0
            || p.k > 10240
            || !p.k.is_multiple_of(16.max(p.ty.block().0 as u32))
            || !(1..=248320).contains(&p.n)
        {
            return Err("shape".into());
        }
        let n_tiles = p.n.div_ceil(16) as usize;
        let k_tiles = (p.k / 16) as usize;
        let packed_bytes = n_tiles * k_tiles * 128 * 4;
        if packed_bytes > self.w_packed.size {
            return Err("packed weights exceed w_packed scratch".into());
        }
        let (_, dq) = self
            .dequant
            .iter()
            .find(|(ty, _)| *ty == p.ty)
            .ok_or("unsupported packed_f16 weight type")?;

        ptrs(dq, &[p.w, self.w_packed.ptr as P])?;
        dq.arg(2, p.n)?;
        dq.arg(3, p.k)?;
        if matches!(p.ty, Ty::IQ3S | Ty::IQ4NL | Ty::Q2_0) { dq.ptr(4, self.lut)?; }
        l.launch(dq, [n_tiles as u32, p.k.div_ceil(256), 1])?;

        let (gk, bm) = if p.n <= 512 {
            (&self.gemm_f16_64, 64u32)
        } else {
            (&self.gemm_f16_128, 128u32)
        };
        ptrs(gk, &[p.x, self.w_packed.ptr as P, p.out])?;
        gk.arg(3, rows)?;
        gk.arg(4, p.k)?;
        gk.arg(5, p.n)?;
        let grid = if p.n > rows {
            [rows.div_ceil(bm), p.n.div_ceil(64), 1]
        } else {
            [p.n.div_ceil(64), rows.div_ceil(bm), 1]
        };
        l.launch(gk, grid)?;
        Ok(())
    }
    /// # Safety
    /// Wie `mm` (Fast/F16), `p.x` ist FP32 `[rows, k]`, aber `p.out` ist `[rows, n]`
    /// `half` (`u16`, RTE) statt FP32 (spart 64 MiB bei `hc_up`, siehe #159).
    pub unsafe fn mm_out_f16(&mut self, l: &CmdList, rows: u32, p: Product) -> Result<()> {
        self.last_gu_mid = None;
        if !(1..=4096).contains(&rows)
            || p.k == 0
            || p.k > 8192
            || !p.k.is_multiple_of(16.max(p.ty.block().0 as u32))
            || !(1..=248320).contains(&p.n)
        {
            return Err("shape".into());
        }
        let n_tiles = p.n.div_ceil(16) as usize;
        let k_tiles = (p.k / 16) as usize;
        let packed_bytes = n_tiles * k_tiles * 128 * 4;
        let m_tiles = rows.div_ceil(8) as usize;
        let x_bytes = m_tiles * k_tiles * 128 * 2;
        if packed_bytes > self.w_packed.size || x_bytes > self.x_f16.size {
            return Err("scratch exceeded in mm_out_f16".into());
        }
        let (_, dq) = self
            .dequant
            .iter()
            .find(|(ty, _)| *ty == p.ty)
            .ok_or("unsupported mm_out_f16 weight type")?;

        ptrs(&self.pack_a_f16, &[p.x, self.x_f16.ptr as P])?;
        self.pack_a_f16.arg(2, rows)?;
        self.pack_a_f16.arg(3, p.k)?;
        l.launch(&self.pack_a_f16, [k_tiles as u32, rows.div_ceil(64), 1])?;

        ptrs(dq, &[p.w, self.w_packed.ptr as P])?;
        dq.arg(2, p.n)?;
        dq.arg(3, p.k)?;
        l.launch(dq, [n_tiles as u32, p.k.div_ceil(256), 1])?;

        let (gk, bm) = if p.n <= 512 {
            (&self.gemm_f16_64_out_f16, 64u32)
        } else {
            (&self.gemm_f16_128_out_f16, 128u32)
        };
        ptrs(gk, &[self.x_f16.ptr as P, self.w_packed.ptr as P, p.out])?;
        gk.arg(3, rows)?;
        gk.arg(4, p.k)?;
        gk.arg(5, p.n)?;
        let grid = if p.n > rows {
            [rows.div_ceil(bm), p.n.div_ceil(64), 1]
        } else {
            [p.n.div_ceil(64), rows.div_ceil(bm), 1]
        };
        l.launch(gk, grid)?;
        Ok(())
    }
    /// # Safety
    /// Wie `mm_packed_f16`, aber `p.out` ist `[rows, n]` `half` (`u16`, RTE).
    pub unsafe fn mm_packed_f16_out_f16(
        &mut self,
        l: &CmdList,
        rows: u32,
        p: Product,
    ) -> Result<()> {
        self.last_gu_mid = None;
        if !(1..=4096).contains(&rows)
            || p.k == 0
            || p.k > 8192
            || !p.k.is_multiple_of(16.max(p.ty.block().0 as u32))
            || !(1..=248320).contains(&p.n)
        {
            return Err("shape".into());
        }
        let n_tiles = p.n.div_ceil(16) as usize;
        let k_tiles = (p.k / 16) as usize;
        let packed_bytes = n_tiles * k_tiles * 128 * 4;
        if packed_bytes > self.w_packed.size {
            return Err("packed weights exceed w_packed scratch".into());
        }
        let (_, dq) = self
            .dequant
            .iter()
            .find(|(ty, _)| *ty == p.ty)
            .ok_or("unsupported mm_packed_f16_out_f16 weight type")?;

        ptrs(dq, &[p.w, self.w_packed.ptr as P])?;
        dq.arg(2, p.n)?;
        dq.arg(3, p.k)?;
        l.launch(dq, [n_tiles as u32, p.k.div_ceil(256), 1])?;

        let (gk, bm) = if p.n <= 512 {
            (&self.gemm_f16_64_out_f16, 64u32)
        } else {
            (&self.gemm_f16_128_out_f16, 128u32)
        };
        ptrs(gk, &[p.x, self.w_packed.ptr as P, p.out])?;
        gk.arg(3, rows)?;
        gk.arg(4, p.k)?;
        gk.arg(5, p.n)?;
        let grid = if p.n > rows {
            [rows.div_ceil(bm), p.n.div_ceil(64), 1]
        } else {
            [p.n.div_ceil(64), rows.div_ceil(bm), 1]
        };
        l.launch(gk, grid)?;
        Ok(())
    }
    /// Höchstzahl 8er-Blöcke je Start von `flash_tiles`.
    pub fn tile_blocks(&self, h: u32, ff: u32) -> usize { debug_assert!(h > 0); self.w_packed.size / (ff as usize * 16) }

    /// Experten aus wechselnden Pool-Plätzen (Flash-Next): out[Zeile * top + Rang][h] = down · (silu(gate · x) · up · x).
    /// `w`: gate, up, down ab Platz 0; `tiles` und `slot` wie in `flash_experts.cl`, `blocks` 8er-Blöcke insgesamt.
    /// # Safety
    /// Alle Zeiger gelten bis zum Ende der Ausführung. Die Kacheln zeigen nur auf belegte Plätze.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_tiles(&mut self, l: &CmdList, ty: (Ty, Ty), w: [P; 3], x: P, out: P, (tiles, n_tiles): (P, u32), (slot, blocks): (P, u32), (h, ff): (u32, u32)) -> Result<()> {
        if n_tiles == 0 || blocks as usize > self.tile_blocks(h, ff).min(self.a_exp_packed.size / (h as usize * 16)) || self.lut.is_null() { return Err("moe_tiles: Größe".into()); }
        self.last_gu_mid = None;
        let (pack, gu, dn) = self.tiles.as_ref().ok_or("moe_tiles: nur Flash-Next")?;
        let find = |v: &'_ Vec<(Ty, Kernel)>, ty| v.iter().position(|k| k.0 == ty).ok_or(format!("moe_tiles: Format {ty:?}"));
        let (gu, dn) = (&gu[find(gu, ty.0)?].1, &dn[find(dn, ty.1)?].1);
        let (a, mid) = (self.a_exp_packed.ptr as P, self.w_packed.ptr as P);
        ptrs(pack, &[x, a, slot])?;
        pack.arg(3, h)?;
        pack.arg(4, blocks)?;
        l.launch(pack, [h / 16, blocks.div_ceil(8), 1])?;
        ptrs(gu, &[a, w[0], w[1], mid, tiles, self.lut])?;
        gu.arg(6, h)?;
        gu.arg(7, ff)?;
        l.launch(gu, [ff / 64, n_tiles, 1])?;
        ptrs(dn, &[mid, w[2], out, tiles, slot])?;
        dn.arg(5, ff)?;
        dn.arg(6, h)?;
        l.launch(dn, [h / 64, n_tiles, 1])?;
        Ok(())
    }

    /// Wie `moe_tiles` über ESIMD; Kacheln bis `flash_gemm::TILE_ROWS` Zeilen.
    /// # Safety
    /// Wie `moe_tiles`, aber `x` liegt in FP16 vor.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn flash_tiles(&mut self, l: &CmdList, ty: (Ty, Ty), w: [P; 3], x: P, out: P, (tiles, count): (P, u32), (slot, blocks): (P, u32), (h, ff): (u32, u32), half: bool) -> Result<()> {
        if count == 0 || blocks as usize > self.tile_blocks(h, ff) { return Err("flash_tiles: Größe".into()); }
        self.last_gu_mid = None;
        let mid = self.w_packed.ptr as P;
        unsafe { self.flash.as_ref().ok_or("flash_tiles: nur Flash-Next")?.experts(l, ty, x, w, mid, out, tiles, count, slot, h, ff, half) }
    }

    /// # Safety
    /// Use the same valid Routes as group, with a dependency after grouping.
    /// W and up are [256,512,2048] of the same type, X[rows,2048], output
    /// [8*rows,512] f32 in permutation order. lut is pack_iq_tables_le.
    /// Keep all buffers live and disjoint through completion.
    pub unsafe fn gate_up(
        &mut self,
        l: &CmdList,
        path: Path,
        r: Routes,
        p: Product,
        up: P,
        lut: P,
    ) -> Result<()> {
        if (p.k, p.n) != (2048, 512) {
            return Err("gate shape".into());
        }
        // Neon-2: Ab rows >= 256 Fused 128x64 A-Prepacked + On-The-Fly B_slm/U_slm + SLM-LUT Gate+Up (0 Experten-B-VRAM!).
        // Schreibt zusätzlich direkt ins gepackte mid_packed (w_packed), damit down pack_expert_a_f16 komplett spart!
        let total_t8 = r.rows + 255;
        let a_exp_bytes = (total_t8 as usize) * (p.k as usize / 16) * 256;
        let mid_packed_bytes = (total_t8 as usize) * (p.n as usize / 16) * 256;
        if path == Path::F16
            && r.rows >= 256
            && a_exp_bytes <= self.a_exp_packed.size
            && mid_packed_bytes <= self.w_packed.size
            && let Some((_, ek)) = self.expert_fused_gu.iter().find(|(ty, _)| *ty == p.ty)
        {
            ptrs(
                &self.pack_expert_a_f16,
                &[p.x, self.a_exp_packed.ptr as P, r.offset, r.perm],
            )?;
            self.pack_expert_a_f16.arg(4, p.k)?;
            self.pack_expert_a_f16.arg(5, total_t8)?;
            self.pack_expert_a_f16.arg(6, 1u32)?;
            l.launch(&self.pack_expert_a_f16, [p.k / 16, total_t8.div_ceil(8), 1])?;

            ptrs(
                ek,
                &[
                    self.a_exp_packed.ptr as P,
                    p.w,
                    up,
                    p.out,
                    self.w_packed.ptr as P,
                    r.offset,
                    r.perm,
                    lut,
                ],
            )?;
            ek.arg(8, p.k)?;
            ek.arg(9, p.n)?;
            ek.arg(10, 1u32)?;
            let y = (8 * r.rows).div_ceil(128) + 255;
            l.launch(ek, [p.n / 64, y, 1])?;
            self.last_gu_mid = Some((p.out, r.rows, r.offset, r.perm));
            return Ok(());
        }
        self.last_gu_mid = None;
        self.append(l, path, Op::Gate, r, p, up, lut)
    }
    /// # Safety
    /// Wie `gate_up` + `down` in einem Aufruf, aber ohne FP32-Zwischenpuffer `mid`
    /// (`write_f32 = 0`): `gate_up` schreibt direkt ins gepackte `w_packed`, `down` liest daraus.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_ffn(
        &mut self,
        l: &CmdList,
        path: Path,
        r: Routes,
        gate: Product,
        up: P,
        down: Product,
        lut: P,
    ) -> Result<()> {
        if (gate.k, gate.n) != (2048, 512) || (down.k, down.n) != (512, 2048) {
            return Err("moe_ffn shape".into());
        }
        let total_t8 = r.rows + 255;
        let a_exp_bytes = (total_t8 as usize) * (gate.k as usize / 16) * 256;
        let mid_packed_bytes = (total_t8 as usize) * (gate.n as usize / 16) * 256;
        if path == Path::F16
            && r.rows >= 256
            && a_exp_bytes <= self.a_exp_packed.size
            && mid_packed_bytes <= self.w_packed.size
            && let Some((_, ek_gu)) = self.expert_fused_gu.iter().find(|(ty, _)| *ty == gate.ty)
            && let Some((_, ek_dn)) = self.expert_fused_dn.iter().find(|(ty, _)| *ty == down.ty)
        {
            self.last_gu_mid = None;
            ptrs(
                &self.pack_expert_a_f16,
                &[gate.x, self.a_exp_packed.ptr as P, r.offset, r.perm],
            )?;
            self.pack_expert_a_f16.arg(4, gate.k)?;
            self.pack_expert_a_f16.arg(5, total_t8)?;
            self.pack_expert_a_f16.arg(6, 1u32)?;
            l.launch(&self.pack_expert_a_f16, [gate.k / 16, total_t8.div_ceil(8), 1])?;

            ptrs(
                ek_gu,
                &[
                    self.a_exp_packed.ptr as P,
                    gate.w,
                    up,
                    down.out, // ungenutzt da write_f32 = 0
                    self.w_packed.ptr as P,
                    r.offset,
                    r.perm,
                    lut,
                ],
            )?;
            ek_gu.arg(8, gate.k)?;
            ek_gu.arg(9, gate.n)?;
            ek_gu.arg(10, 0u32)?;
            let y = (8 * r.rows).div_ceil(128) + 255;
            l.launch(ek_gu, [gate.n / 64, y, 1])?;

            ptrs(
                ek_dn,
                &[
                    self.w_packed.ptr as P,
                    down.w,
                    down.w,
                    down.out,
                    r.offset,
                    r.perm,
                    lut,
                ],
            )?;
            ek_dn.arg(7, down.k)?;
            ek_dn.arg(8, down.n)?;
            l.launch(ek_dn, [down.n / 64, y, 1])?;
            return Ok(());
        }
        unsafe {
            self.gate_up(l, path, r, gate, up, lut)?;
            self.down(l, path, r, down, lut)
        }
    }
    /// # Safety
    /// Wie `moe_ffn`, aber `down.out` (`eo`) ist deterministisches `[rows, 8, 2048]` `half` (`u16`, RTE)
    /// statt FP32 (halbiert `eo`-Bandbreite 134 -> 67 MiB, ab `rows >= 256`, siehe #159).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_ffn_out_f16(
        &mut self,
        l: &CmdList,
        r: Routes,
        gate: Product,
        up: P,
        down: Product,
        lut: P,
    ) -> Result<()> {
        if (gate.k, gate.n) != (2048, 512) || (down.k, down.n) != (512, 2048) {
            return Err("moe_ffn_out_f16 shape".into());
        }
        let total_t8 = r.rows + 255;
        let a_exp_bytes = (total_t8 as usize) * (gate.k as usize / 16) * 256;
        let mid_packed_bytes = (total_t8 as usize) * (gate.n as usize / 16) * 256;
        if a_exp_bytes > self.a_exp_packed.size || mid_packed_bytes > self.w_packed.size {
            return Err("moe_ffn_out_f16 scratch exceeded".into());
        }
        let (_, ek_gu) = self
            .expert_fused_gu
            .iter()
            .find(|(ty, _)| *ty == gate.ty)
            .ok_or("unsupported moe_ffn_out_f16 gate type")?;
        let (_, ek_dn) = self
            .expert_fused_dn_f16
            .iter()
            .find(|(ty, _)| *ty == down.ty)
            .ok_or("unsupported moe_ffn_out_f16 down type")?;

        self.last_gu_mid = None;
        ptrs(
            &self.pack_expert_a_f16,
            &[gate.x, self.a_exp_packed.ptr as P, r.offset, r.perm],
        )?;
        self.pack_expert_a_f16.arg(4, gate.k)?;
        self.pack_expert_a_f16.arg(5, total_t8)?;
        self.pack_expert_a_f16.arg(6, 1u32)?;
        l.launch(&self.pack_expert_a_f16, [gate.k / 16, total_t8.div_ceil(8), 1])?;

        ptrs(
            ek_gu,
            &[
                self.a_exp_packed.ptr as P,
                gate.w,
                up,
                down.out,
                self.w_packed.ptr as P,
                r.offset,
                r.perm,
                lut,
            ],
        )?;
        ek_gu.arg(8, gate.k)?;
        ek_gu.arg(9, gate.n)?;
        ek_gu.arg(10, 0u32)?;
        let y = (8 * r.rows).div_ceil(128) + 255;
        l.launch(ek_gu, [gate.n / 64, y, 1])?;

        ptrs(
            ek_dn,
            &[
                self.w_packed.ptr as P,
                down.w,
                down.w,
                down.out,
                r.offset,
                r.perm,
                lut,
            ],
        )?;
        ek_dn.arg(7, down.k)?;
        ek_dn.arg(8, down.n)?;
        l.launch(ek_dn, [down.n / 64, y, 1])?;
        Ok(())
    }
    /// # Safety
    /// Same lifetime and dependency rules as gate_up. W[256,2048,512],
    /// X[8*rows,512], output[rows,8,2048] f32, unweighted in original rank order.
    pub unsafe fn down(
        &mut self,
        l: &CmdList,
        path: Path,
        r: Routes,
        p: Product,
        lut: P,
    ) -> Result<()> {
        if (p.k, p.n) != (512, 2048) {
            return Err("down shape".into());
        }
        // Neon-2: Ab rows >= 256 Fused 128x64 A-Prepacked + On-The-Fly B_slm + SLM-LUT Down (0 Experten-B-VRAM!).
        // Wenn gate_up gerade mid_packed in w_packed geschrieben hat, überspringen wir pack_expert_a_f16 komplett!
        let total_t8 = r.rows + 255;
        let a_exp_bytes = (total_t8 as usize) * (p.k as usize / 16) * 256;
        let hit_mid = self.last_gu_mid.take() == Some((p.x, r.rows, r.offset, r.perm));
        if path == Path::F16
            && r.rows >= 256
            && a_exp_bytes <= self.a_exp_packed.size
            && let Some((_, ek)) = self.expert_fused_dn.iter().find(|(ty, _)| *ty == p.ty)
        {
            let a_ptr = if hit_mid {
                self.w_packed.ptr as P
            } else {
                ptrs(
                    &self.pack_expert_a_f16,
                    &[p.x, self.a_exp_packed.ptr as P, r.offset, r.perm],
                )?;
                self.pack_expert_a_f16.arg(4, p.k)?;
                self.pack_expert_a_f16.arg(5, total_t8)?;
                self.pack_expert_a_f16.arg(6, 0u32)?;
                l.launch(&self.pack_expert_a_f16, [p.k / 16, total_t8.div_ceil(8), 1])?;
                self.a_exp_packed.ptr as P
            };

            ptrs(ek, &[a_ptr, p.w, p.w, p.out, r.offset, r.perm, lut])?;
            ek.arg(7, p.k)?;
            ek.arg(8, p.n)?;
            let y = (8 * r.rows).div_ceil(128) + 255;
            l.launch(ek, [p.n / 64, y, 1])?;
            return Ok(());
        }
        self.append(l, path, Op::Down, r, p, p.w, lut)
    }
    #[allow(clippy::too_many_arguments)]
    fn append(
        &mut self,
        l: &CmdList,
        path: Path,
        op: Op,
        r: Routes,
        p: Product,
        up: P,
        lut: P,
    ) -> Result<()> {
        if !(1..=4096).contains(&r.rows) {
            return Err("rows".into());
        }
        let (_, _, _, k) = self
            .kernels
            .iter()
            .find(|(ty, mode, which, _)| (*ty, *mode, *which) == (p.ty, path, op))
            .ok_or("unsupported XMX operation")?;
        ptrs(k, &[p.w, up, p.x, p.out, r.offset, r.perm, lut])?;
        k.arg(7, r.rows)?;
        k.arg(8, p.k)?;
        k.arg(9, p.n)?;
        // Neon-2: Dense FP16 Fallback = 64x64x32 SLM; Grouped Experts FP16 = 32x64x32 SLM.
        let (cols, y) = if op == Op::Dense && path == Path::F16 {
            (64u32, r.rows.div_ceil(64))
        } else if op == Op::Dense {
            (128u32, r.rows.div_ceil(16))
        } else if path == Path::F16 {
            (64u32, (8 * r.rows).div_ceil(32) + 255)
        } else {
            (
                if path == Path::F32 { 8u32 } else { 128u32 },
                (8 * r.rows).div_ceil(16) + 255,
            )
        };
        l.launch(k, [p.n.div_ceil(cols), y, 1])?;
        Ok(())
    }
}

/// One contiguous IKV4G401 layer. All offsets are absolute within this slot.
pub struct Pool {
    pub tokens: P,
    pub status: P,
    pub groups: P,
    pub counts: P,
}
impl Xmx {
    /// Gibt es für `rows` Zeilen den Scan, der die Eingabe von ssm_out gleich mitschreibt (`gdn_norm`)?
    pub fn has_gdn_norm(&self, rows: u32) -> bool {
        self.esimd_gdn_scan_norm_ck32.is_some() && self.gdn_v == 32 && (crate::FAST_PROFILE_FROM..=4096).contains(&rows)
    }

    /// Wie `gdn` mit CK=32 fein, danach `ik_norm_gate_i8`, in einem Start: (`a8`, `asc`) wie `dense_a_scratch`. Bitgleich.
    /// # Safety
    /// Wie `gdn`; `gate` [rows][gate_row] FP32, `wn` [128] FP32. Nur wenn `has_gdn_norm(rows)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_norm(&mut self, l: &CmdList, rows: u32, state: P, packed: P, wn: P, gate: P, gate_row: u32) -> Result<(P, P)> {
        self.last_gu_mid = None;
        let (a8, asc) = self.dense_a_scratch();
        let k = self.esimd_gdn_scan_norm_ck32.as_ref().ok_or("gdn_norm")?;
        let tp = self.w_packed.ptr as P;
        let sc = (self.w_packed.ptr as *const u8).wrapping_add(32 * 1024 * 1024) as P;
        ptrs(&self.esimd_gdn_prep_ck32, &[packed, tp, sc])?;
        self.esimd_gdn_prep_ck32.arg(3, rows)?;
        l.launch(&self.esimd_gdn_prep_ck32, [rows.div_ceil(32) * 16, 1, 1])?;
        ptrs(k, &[state, packed, tp, sc, wn, gate, a8, asc])?;
        k.arg(8, rows)?;
        k.arg(9, gate_row)?;
        l.launch(k, [32, 1, 1])?;
        Ok((a8, asc))
    }

    /// # Safety
    /// Disjoint live USM f32 arrays: mutable state[32][128][128],
    /// packed[rows][8256], out[rows][4096]. Keep state on device between calls.
    /// scan=true selects the approximate eight-row FP16 DPAS projection.
    pub unsafe fn gdn(
        &mut self,
        l: &CmdList,
        scan: bool,
        rows: u32,
        state: P,
        packed: P,
        out: P,
    ) -> Result<()> {
        if !(1..=16384).contains(&rows) {
            return Err("rows".into());
        }
        self.last_gu_mid = None;
        let packed_row = 4096 + 130 * self.gdn_v;
        // Neon-2: Für rows > 4096 (z. B. 8K-Chunks) in 4096er-Teilabschnitten laufen -> 0 extra Scratch-VRAM!
        // 48 Köpfe (Flash-Next) brauchen je Zeile mehr Zwischenspeicher: 2048. Alle Grenzen sind Vielfache von 16, das Ergebnis bleibt gleich.
        let part = if self.gdn_v > 32 { 2048 } else { 4096 };
        if rows > part {
            let mut off = 0u32;
            while off < rows {
                let chunk_rows = (rows - off).min(part);
                let p_sub = (packed as *const f32).wrapping_add((off * packed_row) as usize) as P;
                let o_sub = (out as *const f32).wrapping_add((off * 128 * self.gdn_v) as usize) as P;
                unsafe { self.gdn(l, scan, chunk_rows, state, p_sub, o_sub)? };
                off += chunk_rows;
            }
            return Ok(());
        }
        // `prefill_scan` (unter 32 Zeilen) gibt es nur für 32 Köpfe, auch ein kurzer Rest rechnet dann exakt.
        let scan = scan && !self.gdn_fp32 && (rows >= 32 || self.gdn_v == 32);
        // Ein Teilstück ab 64 Zeilen in einem Prompt-Durchgang rechnet wie der ganze Prompt, sonst hinge das Ergebnis vom Schnitt ab.
        if scan && rows >= if self.wide { 64 } else { crate::FAST_PROFILE_FROM } && self.gdn_ck32_on && self.gdn_v == 32 {
            // Neon Rang 3: XeStrata-style CK=32 ESIMD DPAS Prep (4 threads/WG) + 4-Quarter Scan (32 threads/WG).
            // Nutzt nur 25,5 MiB Scratch in w_packed (statt 168 MiB bei CK=16!).
            let nch = rows.div_ceil(32);
            let tp = self.w_packed.ptr as P;
            let sc = (self.w_packed.ptr as *const u8).wrapping_add(32 * 1024 * 1024) as P;
            ptrs(&self.esimd_gdn_prep_ck32, &[packed, tp, sc])?;
            self.esimd_gdn_prep_ck32.arg(3, rows)?;
            l.launch(&self.esimd_gdn_prep_ck32, [nch * 16, 1, 1])?;

            ptrs(&self.esimd_gdn_scan_ck32, &[state, packed, tp, sc, out])?;
            self.esimd_gdn_scan_ck32.arg(5, rows)?;
            l.launch(&self.esimd_gdn_scan_ck32, [32, 1, 1])?;
            return Ok(());
        }
        if let Some((prep, run, _)) = self.gdn48.as_ref().filter(|_| scan && self.gdn48_on) {
            let pre = self.w_packed.ptr as P;
            ptrs(prep, &[packed, pre])?;
            prep.arg(2, rows)?;
            prep.group_size(1, 1, 1)?;
            l.launch(prep, [16, rows.div_ceil(16), 1])?;
            ptrs(run, &[state, packed, pre, out])?;
            run.arg(4, rows)?;
            run.group_size(24, 1, 1)?;
            l.launch(run, [32, 1, 1])?;
            return Ok(());
        }
        // Neon-2: Für scan=true ab rows >= 32 2-Phasen-WY-Parallel-GDN-Scan (0 Zusatz-VRAM, nutzt inaktive Scratch-Puffer).
        if scan && rows >= 32 {
            let chunks = rows.div_ceil(16);
            let w_buf = self.w_packed.ptr as P;
            let q_sc_buf = (self.w_packed.ptr as *const u8).wrapping_add(32 * 1024 * 1024) as P;
            let u_buf = self.x_f16.ptr as P;
            let k_sc_buf = self.a_exp_packed.ptr as P;
            let mqk_buf = (self.a_exp_packed.ptr as *const u8).wrapping_add(32 * 1024 * 1024) as P;
            let d_prod_buf =
                (self.a_exp_packed.ptr as *const u8).wrapping_add(40 * 1024 * 1024) as P;

            ptrs(
                &self.gdn_wy_prep,
                &[packed, w_buf, q_sc_buf, u_buf, k_sc_buf, mqk_buf, d_prod_buf],
            )?;
            self.gdn_wy_prep.arg(7, rows)?;
            self.gdn_wy_prep.arg(8, packed_row)?;
            l.launch(&self.gdn_wy_prep, [self.gdn_v, chunks, 1])?;

            ptrs(
                &self.gdn_wy_scan,
                &[state, w_buf, q_sc_buf, u_buf, k_sc_buf, mqk_buf, d_prod_buf, out],
            )?;
            self.gdn_wy_scan.arg(8, rows)?;
            l.launch(&self.gdn_wy_scan, [8, self.gdn_v, 1])?;
            return Ok(());
        }
        if rows == 1 {
            ptrs(&self.gdn_decode_step1, &[state, packed, out])?;
            l.launch(&self.gdn_decode_step1, [8, self.gdn_v, 1])?;
            return Ok(());
        }
        let k = &self.sequence[usize::from(scan)];
        ptrs(k, &[state, packed, out])?;
        k.arg(3, rows)?;
        k.arg(4, packed_row)?;
        l.launch(k, [8, self.gdn_v, 1])?;
        Ok(())
    }
    /// # Safety
    /// Live disjoint buffers until completion. qg[rows][8192], out[rows][4096]
    /// are f32. Pool from absolute token zero through first+rows: 528 bytes
    /// plus 4 status bytes in separate arrays per token. Groups u32[rows][512],
    /// counts u32[rows]. Reject any nonfinite row and failed pack before commit.
    pub unsafe fn attention(
        &mut self,
        l: &CmdList,
        first: u32,
        rows: u32,
        qg: P,
        out: P,
        pool: Pool,
    ) -> Result<()> {
        let (q, gx) = (self.q_heads as usize, if self.q_heads == 24 { 4 } else { 2 });
        if q != 16 && (self.qsa_sparse_4q_on || self.qsa_sparse_1q_on || self.qsa_int8_on) { return Err("attention: dieser Weg gilt nur für 16 Query-Köpfe".into()); }
        if !(1..=8192).contains(&rows) || first > 262144 - rows {
            return Err("position".into());
        }
        // Neon-2: Für rows >= 32 Multi-Row-Q FlashAttention-DPAS im dichten kausalen Präfix (first < 2048),
        // danach 16Q-Union FlashAttention-DPAS (sparse > 2048); für rows < 32 exaktes FP32 (engine_check exact).
        // Flash-Next: immer diese Kernel. `prefill_pool` braucht bei 16 Zeilen 1 ms je Schicht statt 0,1 und rundet anders.
        if rows >= 32 || self.qsa_rows.is_some() {
            let dense_rows = if first < 2048 {
                rows.min(2048 - first)
            } else {
                0
            };
            if dense_rows > 0 {
                let k = &self.esimd_pool_dpas_dense;
                ptrs(k, &[qg, pool.tokens, out])?;
                k.arg(3, dense_rows)?;
                k.arg(4, first)?;
                for (i, p) in [pool.groups, pool.counts, pool.status]
                    .into_iter()
                    .enumerate()
                {
                    if p.is_null() {
                        return Err("missing pool buffer".into());
                    }
                    k.ptr(5 + i as u32, p)?;
                }
                l.launch(k, [gx, dense_rows.div_ceil(16), 1])?;
            }
            // #536: MRQ preserves the reference routing on long prefixes. Keep 1Q benchmark-only.
            if dense_rows < rows {
                let rem = rows - dense_rows;
                let off = dense_rows as usize;
                let qg_rem = (qg as *const f32).wrapping_add(off * q * 512) as P;
                let out_rem = (out as *const f32).wrapping_add(off * q * 256) as P;
                let grp_rem = (pool.groups as *const u32).wrapping_add(off * 512) as P;
                let cnt_rem = (pool.counts as *const u32).wrapping_add(off) as P;
                if pool.groups.is_null() || pool.counts.is_null() || pool.status.is_null() {
                    return Err("missing pool buffer".into());
                }
                if let Some((k, ..)) = self.qsa_rows.as_ref().filter(|_| self.qsa_rows_on) {
                    ptrs(k, &[qg_rem, pool.tokens, out_rem, grp_rem, cnt_rem, pool.status])?;
                    k.arg(6, first + dense_rows)?;
                    k.group_size(16, 1, 1)?;
                    return Ok(l.launch(k, [2, rem, 1])?);
                }
                if self.qsa_sparse_4q_on {
                    // Neon: 4Q-Union + 4Q ESIMD Sparse FlashAttention-DPAS (128 GRF, 0 Spills, XeStrata-Mittelweg).
                    // Scratch: max 2048 4Q-Blöcke * 2048 uints * 4 B = 16 MiB + 16 KiB Metadaten < 64 MiB in w_packed!
                    let union_entries = self.w_packed.ptr as P;
                    let union_len = (self.w_packed.ptr as *const u8).wrapping_add(16 * 1024 * 1024) as P;
                    let row_valid = (self.w_packed.ptr as *const u8).wrapping_add(16 * 1024 * 1024 + 8192) as P;
                    let ku = &self.qsa_union_4q;
                    ptrs(ku, &[grp_rem, cnt_rem, union_entries, union_len, row_valid])?;
                    ku.arg(5, rem)?;
                    ku.arg(6, first + dense_rows)?;
                    l.launch(ku, [rem.div_ceil(16), 1, 1])?;

                    let k = &self.esimd_pool_dpas_sparse_4q;
                    ptrs(k, &[qg_rem, pool.tokens, out_rem])?;
                    k.arg(3, rem)?;
                    k.arg(4, first + dense_rows)?;
                    k.ptr(5, union_entries)?;
                    k.ptr(6, union_len)?;
                    k.ptr(7, row_valid)?;
                    k.ptr(8, pool.status)?;
                    l.launch(k, [2, rem.div_ceil(4), 1])?;
                } else if self.qsa_sparse_1q_on {
                    // Neon: 1Q Sparse ESIMD FlashAttention-DPAS (128 GRF, 0 Spills, 0 Union-Explosion!).
                    let k = &self.esimd_pool_dpas_sparse_1q;
                    ptrs(k, &[qg_rem, pool.tokens, out_rem])?;
                    k.arg(3, rem)?;
                    k.arg(4, first + dense_rows)?;
                    k.ptr(5, grp_rem)?;
                    k.ptr(6, cnt_rem)?;
                    k.ptr(7, pool.status)?;
                    l.launch(k, [2, rem, 1])?;
                } else {
                    // Neon-2 (Codex #244): 1-SG16 Zero-Barrier-Union einmal pro Layer im inaktiven w_packed-Scratch
                    // (max 16 MiB @ 8K Zeilen + 16 KiB Metadaten < 64 MiB -> 0 Zusatz-VRAM!).
                    let union_entries = self.w_packed.ptr as P;
                    let union_len = (self.w_packed.ptr as *const u8).wrapping_add(16 * 1024 * 1024) as P;
                    let row_valid = (self.w_packed.ptr as *const u8).wrapping_add(16 * 1024 * 1024 + 4096) as P;
                    let ku = &self.qsa_union_mrq;
                    ptrs(ku, &[grp_rem, cnt_rem, union_entries, union_len, row_valid])?;
                    ku.arg(5, rem)?;
                    ku.arg(6, first + dense_rows)?;
                    l.launch(ku, [rem.div_ceil(16), 1, 1])?;

                    let k = if self.qsa_int8_on {
                        &self.esimd_pool_dpas_sparse_mrq_i8
                    } else {
                        &self.esimd_pool_dpas_sparse_mrq
                    };
                    ptrs(k, &[qg_rem, pool.tokens, out_rem])?;
                    k.arg(3, rem)?;
                    k.arg(4, first + dense_rows)?;
                    k.ptr(5, union_entries)?;
                    k.ptr(6, union_len)?;
                    k.ptr(7, row_valid)?;
                    k.ptr(8, pool.status)?;
                    l.launch(k, [gx, rem.div_ceil(16), 1])?;
                }
            }
            return Ok(());
        }
        let k = &self.sequence[2];
        ptrs(k, &[qg, pool.tokens, out])?;
        k.arg(3, rows)?;
        k.arg(4, first)?;
        for (i, p) in [pool.groups, pool.counts, pool.status]
            .into_iter()
            .enumerate()
        {
            if p.is_null() {
                return Err("missing pool buffer".into());
            }
            k.ptr(5 + i as u32, p)?;
        }
        // Neon-2: prefill_pool nutzt 8 SG16 je KV-Kopf (8:1 GQA-SLM-Teilung) -> 2 KV-Gruppen je Zeile.
        l.launch(k, [2, rows, 1])?;
        Ok(())
    }
    /// # Safety
    /// Konvertiert ein GGUF-Expertengewicht `[e, n, k]` einmalig auf der GPU ins B70-native
    /// 4-Bit-DPAS-B-VNNI-Layout (`b_w4`, `b_sc`). Puffergrößen via `w4_expert_sizes(e, n, k)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn repack_expert_w4(
        &self,
        l: &CmdList,
        ty: Ty,
        e: u32,
        n: u32,
        k: u32,
        w_gguf: P,
        lut: P,
        b_w4: P,
        b_sc: P,
    ) -> Result<()> {
        if e == 0 || n == 0 || !n.is_multiple_of(16) || k == 0 || !k.is_multiple_of(256) {
            return Err("repack_expert_w4 shape".into());
        }
        let kr = &self
            .repack_w4
            .iter()
            .find(|(t, _)| *t == ty)
            .ok_or("unsupported W4 repack type")?
            .1;
        ptrs(kr, &[w_gguf, lut, b_w4, b_sc])?;
        kr.arg(4, n)?;
        kr.arg(5, k)?;
        // Skalen nach kleinstem Fehler: 115 statt 106 von 120 Summen richtig, nur das Laden dauert 1,5 s länger. 0 = Größtwert.
        kr.arg(6, u32::from(std::env::var("IKARUS_W4_SUCHE").map_or(true, |v| v != "0")))?;
        l.launch(kr, [k / 32, n / 16, e])?;
        Ok(())
    }
    /// Aktivierungen je Experte einpacken: DPAS-A-INT8 mit Scale und Quersumme je 32 Werte.
    /// Bis 4096 Zeilen wird jede Zeile einmal quantisiert und dann verteilt (bitgleich, `quant_once`), sonst je Experte neu.
    unsafe fn pack_experts_w4a8(&self, l: &CmdList, r: Routes, x: P, a_i8: P, a_sc: P, k: u32) -> Result<()> {
        let tiles = 256 + r.rows;
        if self.quant_once && k == 2048 && (64..=4096).contains(&r.rows) {
            // a_i8 belegt hier höchstens 68 MiB, a_sc beginnt bei 140 MiB: dazwischen liegen xq (8 MiB) und xs (2 MiB).
            let at = |mib: usize| (self.a_exp_packed.ptr as *const u8).wrapping_add(mib << 20) as P;
            let (xq, xs) = (at(100), at(108));
            let kq = &self.quant_x_w4a8;
            ptrs(kq, &[x, xq, xs])?;
            kq.arg(3, k)?;
            l.launch(kq, [1, r.rows, 1])?;
            let kg = &self.gather_expert_a_w4a8;
            ptrs(kg, &[xq, xs, a_i8, a_sc, r.offset, r.perm])?;
            kg.arg(6, k)?;
            return Ok(l.launch(kg, [1, tiles, 1])?);
        }
        let kp = &self.pack_expert_a_i8;
        ptrs(kp, &[x, a_i8, a_sc, r.offset, r.perm])?;
        kp.arg(5, k)?;
        Ok(l.launch(kp, [(k / 32).div_ceil(16), tiles, 1])?)
    }
    /// # Safety
    /// Kompletter MoE-FFN-Pfad (A-INT8-Pack + ESIMD Gate+Up+SiLU->mid_i8 + ESIMD Down) auf
    /// 4-Bit-DPAS-B-Expertengewichten (367 TOPS INT8-DPAS, ohne FP32/FP16-`mid`-Puffer).
    /// `out` ist `[r.rows, 8, down.n]` in `half` (`out_f16 = true`) oder `f32` (`out_f16 = false`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_ffn_w4a8(
        &mut self,
        l: &CmdList,
        r: Routes,
        x: P,
        gate: W4ExpertWeight,
        up: W4ExpertWeight,
        down: W4ExpertWeight,
        out: P,
        out_f16: bool,
    ) -> Result<()> {
        self.last_gu_mid = None;
        if !(1..=8192).contains(&r.rows)
            || gate.n != up.n
            || gate.k != up.k
            || gate.odd4 != up.odd4
            || down.k != gate.n
            || !gate.n.is_multiple_of(32)
            || !gate.k.is_multiple_of(32)
            || !down.n.is_multiple_of(32)
        {
            return Err("moe_ffn_w4a8 shape".into());
        }
        let total_t16 = 256 + (r.rows * 8) / 16;
        let a_i8 = self.a_exp_packed.ptr as P;
        // Neon-2: Offset 140 MiB reicht exakt bis 8192 Zeilen (a_i8 = 132 MiB, a_sc = 16,5 MiB, Puffer 180 MiB).
        let a_sc = (self.a_exp_packed.ptr as *const u8).wrapping_add(140 * 1024 * 1024) as P;
        let mid_i8 = self.w_packed.ptr as P;
        let mid_sc = (self.w_packed.ptr as *const u8).wrapping_add(48 * 1024 * 1024) as P;

        // 1. Aktivierungen x[rows, k] -> DPAS-A int8 + per-32 float Scales
        unsafe { self.pack_experts_w4a8(l, r, x, a_i8, a_sc, gate.k)? };

        // 2. Fused Gate+Up+SiLU + Online-Quantisierung -> mid_i8 + mid_sc (L2-resident!)
        let use_m32 = self.moe_m32_on && out_f16 && r.rows >= 64;
        let total_t32 = 256 + (r.rows * 8) / 32;
        let (kgu, gu_tiles) = if use_m32 {
            (
                if gate.odd4 { &self.esimd_gu_odd4_m32 } else { &self.esimd_gu_s4_m32 },
                total_t32,
            )
        } else {
            (
                if gate.odd4 { &self.esimd_gu_odd4 } else { &self.esimd_gu_s4 },
                total_t16,
            )
        };
        ptrs(
            kgu,
            &[
                a_i8, a_sc, gate.w4, gate.sc, up.w4, up.sc, mid_i8, mid_sc, r.offset,
            ],
        )?;
        kgu.arg(9, gate.k)?;
        kgu.arg(10, gate.n)?;
        let (mlx, mly) = if self.moe_wg8_on { (4u32, 8u32) } else if self.wg_l1_on { (4u32, 4u32) } else { (1u32, 1u32) };
        l.launch(kgu, [(gate.n / 32).div_ceil(mlx), gu_tiles.div_ceil(mly), 1])?;

        // 3. Down -> deterministisches [rows, 8, down.n] in half oder f32
        let use_dn_m32 = (self.moe_m32_on || self.moe_dn_m32_on) && out_f16 && r.rows >= 64;
        let (kdn, dn_tiles) = if use_dn_m32 {
            (
                if down.odd4 { &self.esimd_dn_odd4_f16_m32 } else { &self.esimd_dn_s4_f16_m32 },
                total_t32,
            )
        } else {
            (
                match (down.odd4, out_f16) {
                    (true, true) => &self.esimd_dn_odd4_f16,
                    (true, false) => &self.esimd_dn_odd4_f32,
                    (false, true) => &self.esimd_dn_s4_f16,
                    (false, false) => &self.esimd_dn_s4_f32,
                },
                total_t16,
            )
        };
        ptrs(
            kdn,
            &[mid_i8, mid_sc, down.w4, down.sc, out, r.offset, r.perm],
        )?;
        kdn.arg(7, down.k)?;
        kdn.arg(8, down.n)?;
        l.launch(kdn, [(down.n / 32).div_ceil(mlx), dn_tiles.div_ceil(mly), 1])?;
        Ok(())
    }
    /// Neon Rang 1 Teil 2: Wie `moe_ffn_w4a8`, aber Down akkumuliert gewichtet (`top_w`) direkt per
    /// Hardware-L2-FP32-Atomic in `y_out [rows, down.n]` (spart `eo [rows, 8, down.n]` = 39–78 GiB @ 16K).
    /// # Safety
    /// Alle Zeiger müssen gültige Gerätepuffer passender Größe sein.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_ffn_w4a8_atomic(
        &mut self,
        l: &CmdList,
        r: Routes,
        x: P,
        gate: W4ExpertWeight,
        up: W4ExpertWeight,
        down: W4ExpertWeight,
        y_out: P,
        top_w: P,
    ) -> Result<()> {
        self.last_gu_mid = None;
        if !(1..=8192).contains(&r.rows)
            || gate.n != up.n
            || gate.k != up.k
            || gate.odd4 != up.odd4
            || down.k != gate.n
            || !gate.n.is_multiple_of(32)
            || !gate.k.is_multiple_of(32)
            || !down.n.is_multiple_of(32)
        {
            return Err("moe_ffn_w4a8_atomic shape".into());
        }
        let total_t16 = 256 + (r.rows * 8) / 16;
        let a_i8 = self.a_exp_packed.ptr as P;
        let a_sc = (self.a_exp_packed.ptr as *const u8).wrapping_add(140 * 1024 * 1024) as P;
        let mid_i8 = self.w_packed.ptr as P;
        let mid_sc = (self.w_packed.ptr as *const u8).wrapping_add(48 * 1024 * 1024) as P;

        // 0. y_out [rows, down.n] f32 nullen
        unsafe { l.zero(y_out as *mut std::ffi::c_void, r.rows as usize * down.n as usize * 4)? };

        // 1. Aktivierungen x[rows, k] -> DPAS-A int8 + per-32 float Scales
        unsafe { self.pack_experts_w4a8(l, r, x, a_i8, a_sc, gate.k)? };

        // 2. Fused Gate+Up+SiLU + Online-Quantisierung -> mid_i8 + mid_sc
        let kgu = if gate.odd4 { &self.esimd_gu_odd4 } else { &self.esimd_gu_s4 };
        ptrs(kgu, &[a_i8, a_sc, gate.w4, gate.sc, up.w4, up.sc, mid_i8, mid_sc, r.offset])?;
        kgu.arg(9, gate.k)?;
        kgu.arg(10, gate.n)?;
        let (mlx, mly) = if self.moe_wg8_on { (4u32, 8u32) } else if self.wg_l1_on { (4u32, 4u32) } else { (1u32, 1u32) };
        l.launch(kgu, [(gate.n / 32).div_ceil(mlx), total_t16.div_ceil(mly), 1])?;

        // 3. Down + gewichtetes FP32-Atomic-Combine -> y_out [rows, down.n]
        let kdn = if down.odd4 { &self.esimd_dn_odd4_y } else { &self.esimd_dn_s4_y };
        ptrs(kdn, &[mid_i8, mid_sc, down.w4, down.sc, y_out, top_w, r.offset, r.perm])?;
        kdn.arg(8, down.k)?;
        kdn.arg(9, down.n)?;
        l.launch(kdn, [(down.n / 32).div_ceil(mlx), total_t16.div_ceil(mly), 1])?;
        Ok(())
    }
    /// # Safety
    /// Konvertiert ein dichtes GGUF-Gewicht `[n, k]` einmalig auf der GPU ins B70-native
    /// 8-Bit-DPAS-B-VNNI-Layout (`b_w8`, `b_sc`). Puffergrößen via `w8_dense_sizes(n, k)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn repack_dense_w8(
        &self,
        l: &CmdList,
        ty: Ty,
        n: u32,
        k: u32,
        w_gguf: P,
        b_w8: P,
        b_sc: P,
    ) -> Result<()> {
        let block = 128.max(ty.block().0 as u32);
        if n == 0 || k == 0 || !k.is_multiple_of(block) {
            return Err("repack_dense_w8 shape".into());
        }
        let kr = &self
            .repack_w8
            .iter()
            .find(|(t, _)| *t == ty)
            .ok_or("unsupported W8 repack type")?
            .1;
        ptrs(kr, &[w_gguf, b_w8, b_sc])?;
        kr.arg(3, n)?;
        kr.arg(4, k)?;
        l.launch(kr, [k / 128, n.div_ceil(16), 1])?;
        Ok(())
    }
    /// # Safety
    /// Führt eine dichte Projektion `out[rows, w.n] = x[rows, w.k] * W^T` per nativem
    /// Level-Zero-ESIMD-W8A8-INT8-DPAS (367 TOPS) aus. Unterstützt beliebige `rows <= 4096`
    /// und beliebige `w.n` (inkl. `N=260` für `hc_down_inject`), FP32- oder FP16-Ausgabe.
    pub unsafe fn mm_w8a8(
        &mut self,
        l: &CmdList,
        rows: u32,
        x: P,
        w: W8DenseWeight,
        out: P,
        out_f16: bool,
    ) -> Result<()> {
        self.last_gu_mid = None;
        if !(1..=8192).contains(&rows) || w.n == 0 || w.k == 0 || w.k > 8192 || !w.k.is_multiple_of(128)
        {
            return Err("mm_w8a8 shape".into());
        }
        let m_tiles = rows.div_ceil(8);
        let a_i8 = self.x_f16.ptr as P;
        // Neon-2: Offset 64 MiB im 80-MiB-x_f16-Scratch reicht exakt bis 8192 Zeilen x K=8192!
        let a_sc = (self.x_f16.ptr as *const u8).wrapping_add(64 * 1024 * 1024) as P;

        // 1. Aktivierungen x[rows, k] -> DPAS-A int8 + per-128 float Scales (vload4, im x_f16-Scratch)
        let kp = &self.pack_dense_a_i8;
        ptrs(kp, &[x, a_i8, a_sc])?;
        kp.arg(3, rows)?;
        kp.arg(4, w.k)?;
        l.launch(kp, [(w.k / 128).div_ceil(8), m_tiles, 1])?;

        // 2. Nativer ESIMD W8A8 DPAS-B GEMM v2 (32x32-Tile, sc=128, GRF=256, 2D L2-Swizzle)
        let (dlx, dly) = if self.wg_l1_on { (4u32, 4u32) } else { (1u32, 1u32) };
        let (km, grid) = if rows <= 8 && !out_f16 && !self.wide {
            (&self.esimd_dense_m8_f32, [w.n.div_ceil(16), 1, 1])
        } else {
            let k = if out_f16 { &self.esimd_dense_f16 } else { &self.esimd_dense_f32 };
            (k, [w.n.div_ceil(32).div_ceil(dlx), rows.div_ceil(32).div_ceil(dly), 1])
        };
        ptrs(km, &[a_i8, a_sc, w.w8, w.sc, out])?;
        km.arg(5, rows)?;
        km.arg(6, w.n)?;
        km.arg(7, w.k)?;
        l.launch(km, grid)?;
        Ok(())
    }
    /// Neon Rang 1: Fusioniertes `hc_up (W8A8, K=256, N=8192) + ik_hc_mix_inv8` in 1 ESIMD-Start.
    /// Spart `pack_dense_a_w8a8(lo)` (−320 Starts), `g [R][8192]` DRAM (−39,5 GiB) und `ik_hc_mix_inv8` (−320 Starts).
    /// # Safety
    /// Alle Zeiger müssen gültige Gerätepuffer passender Größe sein (`x8_out`/`x8sc_out` dürfen null sein).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_up_mix_w8a8(
        &mut self,
        l: &CmdList,
        rows: u32,
        lo: P,
        w: W8DenseWeight,
        hc: P,
        nw: P,
        inv: P,
        x_out: P,
        x8_out: P,
        x8sc_out: P,
        x16_out: P,
        hc_fmt: u8,
    ) -> Result<()> {
        self.last_gu_mid = None;
        if !(1..=8192).contains(&rows) || w.n != 8192 || w.k != 256 {
            return Err("hc_up_mix_w8a8 shape".into());
        }
        if self.hc_up_m16_on && rows >= 16 && hc_fmt == 0 && x16_out.is_null() {
            let km = &self.esimd_hc_up_mix_w8a8_m16;
            ptrs(km, &[lo, w.w8, w.sc, hc, nw, inv])?;
            km.ptr(6, x_out)?;
            km.ptr(7, x8_out)?;
            km.ptr(8, x8sc_out)?;
            km.arg(9, rows)?;
            l.launch(km, [16, rows.div_ceil(16), 1])?;
        } else {
            let km = match hc_fmt {
                4 => &self.esimd_hc_up_mix_w8a8_xn16,
                3 => &self.esimd_hc_up_mix_w8a8_xn8,
                2 => &self.esimd_hc_up_mix_w8a8_f16,
                1 => &self.esimd_hc_up_mix_w8a8_bf16,
                _ => &self.esimd_hc_up_mix_w8a8,
            };
            ptrs(km, &[lo, w.w8, w.sc, hc, nw, inv])?;
            km.ptr(6, x_out)?;
            km.ptr(7, x8_out)?;
            km.ptr(8, x8sc_out)?;
            km.arg(9, rows)?;
            km.ptr(10, x16_out)?;
            let hly = if self.wg_l1_on { 8u32 } else { 1u32 };
            l.launch(km, [16, rows.div_ceil(8).div_ceil(hly), 1])?;
        }
        Ok(())
    }

    /// # Safety
    /// Neon /goal 7500: Fusionierte Shared-Expert Gate+Up+SiLU + Inline-W8A8-A-Pack direkt nach `out_i8`/`out_sc`.
    /// Spart `up_sh` + `ik_swiglu` + `pack_dense_a_w8a8` (`-960` Starts & `-10,2 GiB` DRAM @ 32K!).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn shexp_gu_swiglu_i8(
        &mut self,
        l: &CmdList,
        rows: u32,
        x8_i8: P,
        x8_sc: P,
        gate: W8DenseWeight,
        up: W8DenseWeight,
        out_i8: P,
        out_sc: P,
    ) -> Result<()> {
        self.last_gu_mid = None;
        if !(1..=8192).contains(&rows) || gate.n != 512 || gate.k != 2048 || up.n != 512 || up.k != 2048 {
            return Err("shexp_gu_swiglu_i8 shape".into());
        }
        let ks = &self.esimd_shexp_gu_swiglu_i8;
        ptrs(ks, &[x8_i8, x8_sc, gate.w8, gate.sc, up.w8, up.sc, out_i8, out_sc])?;
        ks.arg(8, rows)?;
        l.launch(ks, [4, rows.div_ceil(8), 1])?;
        Ok(())
    }

    /// Neon-2: Gibt den bestehenden W8A8-A-Scratch (`a_i8` ab 0, `a_sc` ab 64 MiB in `x_f16`)
    /// für direkte 0-ULP-Inline-Pack-Producer (`ik_norm_gate_i8`) zurück.
    pub fn dense_a_scratch(&self) -> (P, P) {
        let a_i8 = self.x_f16.ptr as P;
        let a_sc = (self.x_f16.ptr as *const u8).wrapping_add(64 * 1024 * 1024) as P;
        (a_i8, a_sc)
    }
    /// # Safety
    /// Wie `mm_w8a8` (sc=128), überspringt aber `pack_dense_a_w8a8` (für Opus #221/#223):
    /// `a_i8` liegt bereits im DPAS-A-Layout `[ceil(rows/8), k/32, 8, 32]` (`i8`, 256 B pro 8×32-Tile,
    /// Padding-Zeilen `>= rows` auf 0), `a_sc` im Layout `[ceil(rows/8), k/128, 8]` (`f32`,
    /// `maxabs / 127` über je 128 K-Elemente wie `prefill_pack_dense_a_w8a8` in `xmx.cl`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mm_w8a8_packed(
        &mut self,
        l: &CmdList,
        rows: u32,
        a_i8: P,
        a_sc: P,
        w: W8DenseWeight,
        out: P,
        out_f16: bool,
    ) -> Result<()> {
        self.last_gu_mid = None;
        if !(1..=8192).contains(&rows) || w.n == 0 || w.k == 0 || w.k > 8192 || !w.k.is_multiple_of(128)
        {
            return Err("mm_w8a8_packed shape".into());
        }
        let (dlx, dly) = if self.wg_l1_on { (4u32, 4u32) } else { (1u32, 1u32) };
        let (km, grid) = if rows <= 8 && !out_f16 && !self.wide {
            (&self.esimd_dense_m8_f32, [w.n.div_ceil(16), 1, 1])
        } else {
            let k = if out_f16 { &self.esimd_dense_f16 } else { &self.esimd_dense_f32 };
            (k, [w.n.div_ceil(32).div_ceil(dlx), rows.div_ceil(32).div_ceil(dly), 1])
        };
        ptrs(km, &[a_i8, a_sc, w.w8, w.sc, out])?;
        km.arg(5, rows)?;
        km.arg(6, w.n)?;
        km.arg(7, w.k)?;
        l.launch(km, grid)?;
        Ok(())
    }
    /// # Safety
    /// Verlustfreies per-32 `Q8_0`-Repacking (0 Gewichtsfehler, für `hc_down_inject`, #179).
    /// Puffergrößen via `w8_dense_sc32_sizes(n, k)`.
    pub unsafe fn repack_dense_w8_q8_sc32(
        &self,
        l: &CmdList,
        n: u32,
        k: u32,
        w_gguf: P,
        b_w8: P,
        b_sc: P,
    ) -> Result<()> {
        if n == 0 || k == 0 || !k.is_multiple_of(32) {
            return Err("repack_dense_w8_q8_sc32 shape".into());
        }
        let kr = &self.repack_w8_q8_sc32;
        ptrs(kr, &[w_gguf, b_w8, b_sc])?;
        kr.arg(3, n)?;
        kr.arg(4, k)?;
        l.launch(kr, [k / 32, n.div_ceil(16), 1])?;
        Ok(())
    }
    /// # Safety
    /// Per-32 `sc32` W8-DPAS-B-Repacking für beliebige unterstützte GGUF-Typen
    /// (`Q8_0` verlustfrei, `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS`/`BF16`/`F32` ohne 128er-Ausreißer-Übersprechen).
    /// Puffergrößen via `w8_dense_sc32_sizes(n, k)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn repack_dense_w8_sc32(
        &self,
        l: &CmdList,
        ty: Ty,
        n: u32,
        k: u32,
        w_gguf: P,
        b_w8: P,
        b_sc: P,
    ) -> Result<()> {
        if ty == Ty::Q8_0 {
            return unsafe { self.repack_dense_w8_q8_sc32(l, n, k, w_gguf, b_w8, b_sc) };
        }
        if n == 0 || k == 0 || !k.is_multiple_of(32) {
            return Err("repack_dense_w8_sc32 shape".into());
        }
        let (_, kr) = self
            .repack_w8_sc32
            .iter()
            .find(|(t, _)| *t == ty)
            .ok_or("repack_dense_w8_sc32 unsupported type")?;
        ptrs(kr, &[w_gguf, b_w8, b_sc])?;
        kr.arg(3, n)?;
        kr.arg(4, k)?;
        l.launch(kr, [k / 32, n.div_ceil(16), 1])?;
        Ok(())
    }
    /// # Safety
    /// Verlustfreies per-32 ESIMD-W8A8-Dense-GEMM (`32×32`, GRF=256) für `Q8_0` (`hc_down_inject`).
    pub unsafe fn mm_w8a8_sc32(
        &mut self,
        l: &CmdList,
        rows: u32,
        x: P,
        w: W8DenseWeight,
        out: P,
        out_f16: bool,
    ) -> Result<()> {
        unsafe { self.mm_w8a8_sc32_layout(l, rows, x, w, out, out_f16, false) }
    }

    /// Use the narrow HC tile only during a two-suffix submission.
    /// # Safety
    /// The same live device buffers and layouts as in [`Self::mm_w8a8_sc32`] are required.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mm_w8a8_sc32_layout(
        &mut self,
        l: &CmdList,
        rows: u32,
        x: P,
        w: W8DenseWeight,
        out: P,
        out_f16: bool,
        joint_pair: bool,
    ) -> Result<()> {
        self.last_gu_mid = None;
        if !(1..=8192).contains(&rows) || w.n == 0 || w.k == 0 || w.k > 8192 || !w.k.is_multiple_of(32)
        {
            return Err("mm_w8a8_sc32 shape".into());
        }
        let m_tiles = rows.div_ceil(8);
        let a_i8 = self.x_f16.ptr as P;
        let a_sc = (self.x_f16.ptr as *const u8).wrapping_add(64 * 1024 * 1024) as P;
        let kp = &self.pack_dense_a_i8_sc32;
        ptrs(kp, &[x, a_i8, a_sc])?;
        kp.arg(3, rows)?;
        kp.arg(4, w.k)?;
        l.launch(kp, [w.k / 32, m_tiles, 1])?;

        unsafe { self.mm_w8a8_sc32_packed_layout(l, rows, a_i8, a_sc, w, out, out_f16, joint_pair) }
    }
    /// # Safety
    /// Verlustfreies 0.000%-Gewichtsfehler Exact-Integer Repacking für `IQ4_XS`, `Q4_K`, `Q5_K`.
    /// Puffergrößen via `w8_exact_sizes(n, k)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn repack_dense_w8_exact(
        &self,
        l: &CmdList,
        ty: Ty,
        n: u32,
        k: u32,
        w_gguf: P,
        b_w8: P,
        b_sc: P,
        b_min: P,
    ) -> Result<()> {
        if n == 0 || k == 0 || !k.is_multiple_of(256) {
            return Err("repack_dense_w8_exact shape".into());
        }
        let (_, kr) = self
            .repack_w8_exact
            .iter()
            .find(|(t, _)| *t == ty)
            .ok_or("repack_dense_w8_exact unsupported type")?;
        ptrs(kr, &[w_gguf, b_w8, b_sc, b_min])?;
        kr.arg(4, n)?;
        kr.arg(5, k)?;
        l.launch(kr, [k / 32, n.div_ceil(16), 1])?;
        Ok(())
    }
    /// # Safety
    /// Exakter Gewichtstest (FP32-Aktivierungen) für `W8ExactWeight` (prüft 0.000% Gewichtsfehler).
    pub unsafe fn mm_decode_w8_exact(
        &self,
        l: &CmdList,
        w: W8ExactWeight,
        x: P,
        out: P,
        rows: u32,
    ) -> Result<()> {
        if rows == 0 || w.n == 0 || w.k == 0 || !w.k.is_multiple_of(32) {
            return Err("mm_decode_w8_exact shape".into());
        }
        let kd = &self.decode_w8_exact;
        ptrs(kd, &[w.w8, w.sc, w.min, x, out])?;
        kd.arg(5, w.n)?;
        kd.arg(6, w.k)?;
        l.launch(kd, [w.n.div_ceil(16), rows, 1])?;
        Ok(())
    }
    /// # Safety
    /// 0.000%-Gewichtsfehler Exact-Integer W8A8 ESIMD-DPAS (`32×32`, `sc=32`, asymmetrisch `-min*sum_x`).
    pub unsafe fn mm_w8a8_exact(
        &mut self,
        l: &CmdList,
        rows: u32,
        x: P,
        w: W8ExactWeight,
        out: P,
    ) -> Result<()> {
        self.last_gu_mid = None;
        if !(1..=8192).contains(&rows) || w.n == 0 || w.k == 0 || w.k > 8192 || !w.k.is_multiple_of(32)
        {
            return Err("mm_w8a8_exact shape".into());
        }
        let m_tiles = rows.div_ceil(8);
        let a_i8 = self.x_f16.ptr as P;
        let a_sc = (self.x_f16.ptr as *const u8).wrapping_add(64 * 1024 * 1024) as P;
        let kp = &self.pack_dense_a_i8_sc32_sum;
        ptrs(kp, &[x, a_i8, a_sc])?;
        kp.arg(3, rows)?;
        kp.arg(4, w.k)?;
        l.launch(kp, [w.k / 32, m_tiles, 1])?;

        let km = &self.esimd_dense_w8a8_exact_f32;
        ptrs(km, &[a_i8, a_sc, w.w8, w.sc, w.min, out])?;
        km.arg(6, rows)?;
        km.arg(7, w.n)?;
        km.arg(8, w.k)?;
        l.launch(km, [w.n.div_ceil(32), rows.div_ceil(32), 1])?;
        Ok(())
    }
    /// # Safety
    /// 0.000%-Gewichtsfehler Exact-Integer W8A16 ESIMD-DPAS (`32×32`, in-register `int8->half` + FP16 XMX).
    pub unsafe fn mm_w8a16_exact(
        &mut self,
        l: &CmdList,
        rows: u32,
        x: P,
        w: W8ExactWeight,
        out: P,
    ) -> Result<()> {
        self.last_gu_mid = None;
        if !(1..=4096).contains(&rows) || w.n == 0 || w.k == 0 || w.k > 8192 || !w.k.is_multiple_of(32)
        {
            return Err("mm_w8a16_exact shape".into());
        }
        let m_tiles = rows.div_ceil(8);
        let a_f16 = self.x_f16.ptr as P;
        let kp = &self.pack_dense_a_f16_k32;
        ptrs(kp, &[x, a_f16])?;
        kp.arg(2, rows)?;
        kp.arg(3, w.k)?;
        l.launch(kp, [w.k / 32, m_tiles, 1])?;

        let km = &self.esimd_dense_w8a16_exact_f32;
        ptrs(km, &[a_f16, w.w8, w.sc, w.min, out])?;
        km.arg(5, rows)?;
        km.arg(6, w.n)?;
        km.arg(7, w.k)?;
        l.launch(km, [w.n.div_ceil(32), rows.div_ceil(32), 1])?;
        Ok(())
    }
    /// # Safety
    /// Wie `mm_w8a8_sc32`, überspringt aber `pack_dense_a_w8a8_sc32` (für Opus' `ik_hc_update`, #189):
    /// `a_i8` liegt bereits im DPAS-A-Layout `[ceil(rows/8), k/32, 8, 32]` (`i8`, 256 B pro 8×32-Tile,
    /// Padding-Zeilen `>= rows` auf 0), `a_sc` im Layout `[ceil(rows/8), k/32, 8]` (`f32`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mm_w8a8_sc32_packed(
        &mut self,
        l: &CmdList,
        rows: u32,
        a_i8: P,
        a_sc: P,
        w: W8DenseWeight,
        out: P,
        out_f16: bool,
    ) -> Result<()> {
        unsafe { self.mm_w8a8_sc32_packed_layout(l, rows, a_i8, a_sc, w, out, out_f16, false) }
    }

    /// Use the narrow HC tile only during a two-suffix submission.
    /// # Safety
    /// The same live device buffers and layouts as in [`Self::mm_w8a8_sc32_packed`] are required.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mm_w8a8_sc32_packed_layout(
        &mut self,
        l: &CmdList,
        rows: u32,
        a_i8: P,
        a_sc: P,
        w: W8DenseWeight,
        out: P,
        out_f16: bool,
        joint_pair: bool,
    ) -> Result<()> {
        self.last_gu_mid = None;
        if !(1..=8192).contains(&rows) || w.n == 0 || w.k == 0 || w.k > 8192 || !w.k.is_multiple_of(32)
        {
            return Err("mm_w8a8_sc32_packed shape".into());
        }
        let (km, grid) = if rows <= 8 && !out_f16 && !self.wide {
            (&self.esimd_dense_m8_sc32_f32, [w.n.div_ceil(16), 1, 1])
        } else if hc_pair_tile(joint_pair, rows, w.n, w.k, out_f16) {
            (&self.hc_pair, [w.n.div_ceil(16), rows.div_ceil(8), 1])
        } else if let (Some(k), 260, false, true) = (&self.hc_down48, w.n, out_f16, rows.div_ceil(32) * 9 > 1024) {
            // Nur wenn die 32er Kachel (9 Fäden je 32 Zeilen) nicht in eine Welle passt, darunter ist sie schneller.
            (k, [w.n.div_ceil(48), rows.div_ceil(32).div_ceil(8), 1])
        } else {
            let sc32_ly = if self.wg_l1_on { 8u32 } else { 1u32 };
            let k = if out_f16 { &self.esimd_dense_sc32_f16 } else { &self.esimd_dense_sc32_f32 };
            (k, [w.n.div_ceil(32), rows.div_ceil(32).div_ceil(sc32_ly), 1])
        };
        ptrs(km, &[a_i8, a_sc, w.w8, w.sc, out])?;
        km.arg(5, rows)?;
        km.arg(6, w.n)?;
        km.arg(7, w.k)?;
        l.launch(km, grid)?;
        Ok(())
    }
    /// # Safety
    /// Neon /goal 7500: Fusioniertes `hc_down (sc=32, N=260, K=8192) + ik_hc_pre` in 1 ESIMD-Start
    /// (`-640` Starts & `-5,4 GiB` DRAM @ 32K!).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hc_down_pre_sc32_packed(
        &mut self,
        l: &CmdList,
        rows: u32,
        a_i8: P,
        a_sc: P,
        w: W8DenseWeight,
        lo_out: P,
        inj_out: P,
    ) -> Result<()> {
        self.last_gu_mid = None;
        if !(9..=8192).contains(&rows) || w.n != 260 || w.k == 0 || w.k > 8192 || !w.k.is_multiple_of(32) {
            return Err("hc_down_pre_sc32_packed shape".into());
        }
        let sc32_ly = if self.wg_l1_on { 8u32 } else { 1u32 };
        let km = &self.esimd_hc_down_pre_sc32;
        ptrs(km, &[a_i8, a_sc, w.w8, w.sc, lo_out, inj_out])?;
        km.arg(6, rows)?;
        km.arg(7, w.n)?;
        km.arg(8, w.k)?;
        l.launch(km, [w.n.div_ceil(32), rows.div_ceil(32).div_ceil(sc32_ly), 1])?;
        Ok(())
    }
    /// # Safety
    /// Decode-/Kleinstbatch-GEMV auf B70-nativem `W4ExpertWeight`-Layout (Option B, #169):
    /// Ausgabe `out[rows][8][w.n]` f32 in Slot-Reihenfolge (1:1 wie `Proj::experts`).
    /// `act_per_expert = false`: `x` ist `[rows][w.k]` (Gate/Up); `true`: `[rows*8][w.k]` (Down).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_gemv_w4(
        &self,
        l: &CmdList,
        w: W4ExpertWeight,
        x: P,
        top_ids: P,
        out: P,
        rows: u32,
        act_per_expert: bool,
    ) -> Result<()> {
        if rows == 0 || w.n == 0 || !w.n.is_multiple_of(16) || w.k == 0 || !w.k.is_multiple_of(32) {
            return Err("moe_gemv_w4 shape".into());
        }
        let kg = if w.odd4 {
            &self.decode_w4_gemv_odd4
        } else {
            &self.decode_w4_gemv_s4
        };
        ptrs(kg, &[w.w4, w.sc, x, top_ids, out])?;
        kg.arg(5, w.n)?;
        kg.arg(6, w.k)?;
        kg.arg(7, act_per_expert as u32)?;
        l.launch(kg, [w.n / 16, 8, rows])?;
        Ok(())
    }
    /// # Safety
    /// Fusionierter Decode-GDN-Prep (ersetzt `ik_conv4_silu_d1` + `ik_conv_state_d1` + `ik_gdn_prep`):
    /// 3 Starts -> 1 Start (-60 Starts/Schritt über 30 GDN-Schichten), bit-exakt für `rows = 1..=64`.
    /// `qkvz[rows][12288]`, `conv_state[3][8192]` (in/out), `conv_w[8192][4]` (f32/bf16),
    /// `ab[rows][64]`, `a[32]`, `dt_bias[32]`, `packed[rows][8256]`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_decode_prep(
        &self,
        l: &CmdList,
        qkvz: P,
        conv_state: P,
        conv_w: P,
        conv_w_bf16: bool,
        ab: P,
        a: P,
        dt_bias: P,
        packed: P,
        rows: u32,
    ) -> Result<()> {
        if !(1..=64).contains(&rows) {
            return Err("gdn_decode_prep rows".into());
        }
        let k = &self.gdn_decode_prep_fused;
        k.ptr(0, qkvz)?;
        k.ptr(1, conv_state)?;
        k.ptr(2, conv_w)?;
        k.arg(3, u32::from(conv_w_bf16))?;
        k.ptr(4, ab)?;
        k.ptr(5, a)?;
        k.ptr(6, dt_bias)?;
        k.ptr(7, packed)?;
        k.arg(8, rows)?;
        l.launch(k, [33 + self.gdn_v, 1, 1])?;
        Ok(())
    }
    /// # Safety
    /// Batched Multi-Slot GDN-Decode-Prep (Hebel #553-3):
    /// Rechnet `rows` unabhängige Slots (je 1 Token mit eigener `conv_state_ptrs[r]`) in 1 Start je Schicht,
    /// 0 ULP bitgleich zu `conv4_silu (rows=1)` + `gdn_prep`.
    /// `conv_state_ptrs`: `[rows]` u64-Gerätezeiger je Slot auf `[3][8192]` (ab beliebigem Schicht-Offset).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gdn_decode_prep_batch(
        &self,
        l: &CmdList,
        qkvz: P,
        conv_state_ptrs: P,
        conv_w: P,
        conv_w_bf16: bool,
        ab: P,
        a: P,
        dt_bias: P,
        packed: P,
        rows: u32,
    ) -> Result<()> {
        if !(1..=64).contains(&rows) {
            return Err("gdn_decode_prep_batch rows".into());
        }
        let k = &self.gdn_decode_prep_fused_batch;
        k.ptr(0, qkvz)?;
        k.ptr(1, conv_state_ptrs)?;
        k.ptr(2, conv_w)?;
        k.arg(3, u32::from(conv_w_bf16))?;
        k.ptr(4, ab)?;
        k.ptr(5, a)?;
        k.ptr(6, dt_bias)?;
        k.ptr(7, packed)?;
        k.arg(8, rows)?;
        l.launch(k, [33 + self.gdn_v, rows, 1])?;
        Ok(())
    }
    /// # Safety
    /// Batched Multi-Slot GDN-Decode-Rekurrenz (Hebel #553-3):
    /// Rechnet `rows` unabhängige Slots (je 1 Token, `state_in_ptrs[r]` -> `state_out_ptrs[r]`,
    /// in-place wenn identisch) in 1 Start je Schicht, 0 ULP bitgleich zu `prefill_gdn_decode_step1`.
    pub unsafe fn gdn_decode_step1_batch(
        &self,
        l: &CmdList,
        rows: u32,
        state_in_ptrs: P,
        state_out_ptrs: P,
        packed: P,
        out: P,
    ) -> Result<()> {
        if !(1..=64).contains(&rows) {
            return Err("gdn_decode_step1_batch rows".into());
        }
        let k = &self.gdn_decode_step1_batch;
        ptrs(k, &[state_in_ptrs, state_out_ptrs, packed, out])?;
        k.arg(4, rows)?;
        l.launch(k, [8, self.gdn_v, rows])?;
        Ok(())
    }
    /// # Safety
    /// Wie `gdn(..., scan = false, ...)`, aber mit getrenntem Ein- und Ausgangszustand
    /// (`state_in[32][128][128]` -> `state_out[32][128][128]`), 100 % bit-identisch zu `prefill_gdn`.
    /// Erspart bei M2 MTP `verify`/`accept` (#370) die 30×2-MB-Sicherungskopien.
    /// `state_in` und `state_out` dürfen identisch (in-place) oder disjunkt sein.
    pub unsafe fn gdn_io(
        &self,
        l: &CmdList,
        rows: u32,
        state_in: P,
        state_out: P,
        packed: P,
        out: P,
    ) -> Result<()> {
        if !(1..=8192).contains(&rows) {
            return Err("gdn_io rows".into());
        }
        ptrs(&self.gdn_io, &[state_in, state_out, packed, out])?;
        self.gdn_io.arg(4, rows)?;
        self.gdn_io.arg(5, 4096 + 130 * self.gdn_v)?;
        l.launch(&self.gdn_io, [8, self.gdn_v, 1])?;
        Ok(())
    }
    /// # Safety
    /// Fusioniertes Decode-MoE Gate+Up+SwiGLU auf `W4ExpertWeight` (Option B):
    /// 3 Starts (`gate` + `up` + `swiglu`) -> 1 Start (-80 Starts/Schritt), liest `x` 1x.
    /// Ausgabe `mid[rows][8][w_gate.n]` f32 = `silu(gate) * up`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_gemv_w4_gu_swiglu(
        &self,
        l: &CmdList,
        w_gate: W4ExpertWeight,
        w_up: W4ExpertWeight,
        x: P,
        top_ids: P,
        mid: P,
        rows: u32,
    ) -> Result<()> {
        if rows == 0
            || w_gate.n == 0
            || !w_gate.n.is_multiple_of(16)
            || w_gate.k == 0
            || !w_gate.k.is_multiple_of(32)
            || w_gate.n != w_up.n
            || w_gate.k != w_up.k
            || w_gate.odd4 != w_up.odd4
        {
            return Err("moe_gemv_w4_gu_swiglu shape".into());
        }
        if self.w4_pair_on && (2..=16).contains(&rows) {
            let pair_buf = self.w_packed.ptr as P;
            ptrs(&self.decode_w4_pair_routes, &[top_ids, pair_buf])?;
            self.decode_w4_pair_routes.arg(2, rows)?;
            l.launch(&self.decode_w4_pair_routes, [1, 1, 1])?;
            let kp = if w_gate.odd4 {
                &self.decode_w4_gu_swiglu_paired_odd4
            } else {
                &self.decode_w4_gu_swiglu_paired_s4
            };
            ptrs(kp, &[w_gate.w4, w_gate.sc, w_up.w4, w_up.sc, x, pair_buf, mid])?;
            kp.arg(7, w_gate.n)?;
            kp.arg(8, w_gate.k)?;
            l.launch(kp, [w_gate.n / 16, 8 * rows, 1])?;
            return Ok(());
        }
        let k = if rows >= 4 {
            if w_gate.odd4 {
                &self.decode_w4_gu_swiglu_b4_odd4
            } else {
                &self.decode_w4_gu_swiglu_b4_s4
            }
        } else if w_gate.odd4 {
            &self.decode_w4_gu_swiglu_odd4
        } else {
            &self.decode_w4_gu_swiglu_s4
        };
        ptrs(k, &[w_gate.w4, w_gate.sc, w_up.w4, w_up.sc, x, top_ids, mid])?;
        k.arg(7, w_gate.n)?;
        k.arg(8, w_gate.k)?;
        l.launch(k, [w_gate.n / 16, 8, rows])?;
        Ok(())
    }
    /// # Safety
    /// Fusioniertes Decode-MoE Down+Combine auf `W4ExpertWeight` (Option B):
    /// 2 Starts (`down` + `moe_combine`) -> 1 Start (-40 Starts/Schritt), 0 DRAM-Zwischenpuffer `eo`.
    /// `so` und `shared_w` dürfen null sein, falls der Shared-Expert später addiert wird.
    /// Ausgabe `y[rows][w_down.n]` f32 = `(shared_w*so) + sum_{s=0..7} top_w[s] * down_s`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn moe_gemv_w4_down_combine(
        &self,
        l: &CmdList,
        w_down: W4ExpertWeight,
        mid: P,
        top_ids: P,
        top_w: P,
        so: P,
        shared_w: P,
        y: P,
        rows: u32,
    ) -> Result<()> {
        if rows == 0
            || w_down.n == 0
            || !w_down.n.is_multiple_of(16)
            || w_down.k == 0
            || !w_down.k.is_multiple_of(32)
        {
            return Err("moe_gemv_w4_down_combine shape".into());
        }
        let k = if w_down.odd4 {
            &self.decode_w4_down_combine_odd4
        } else {
            &self.decode_w4_down_combine_s4
        };
        if w_down.w4.is_null()
            || w_down.sc.is_null()
            || mid.is_null()
            || top_ids.is_null()
            || top_w.is_null()
            || y.is_null()
        {
            return Err("missing XMX buffer".into());
        }
        k.ptr(0, w_down.w4)?;
        k.ptr(1, w_down.sc)?;
        k.ptr(2, mid)?;
        k.ptr(3, top_ids)?;
        k.ptr(4, top_w)?;
        k.ptr(5, so)?;
        k.ptr(6, shared_w)?;
        k.ptr(7, y)?;
        k.arg(8, w_down.n)?;
        k.arg(9, w_down.k)?;
        l.launch(k, [w_down.n / 16, rows, 1])?;
        Ok(())
    }
    /// # Safety
    /// 64-B-koalesziertes Decode-GEMV (8-SG16 K-Split, 0 `split_sum`-Starts) auf bereits
    /// residentem `W8DenseWeight` (`sc32 = true` für verlustfreies `Q8_0` wie `hc_down`,
    /// `sc32 = false` für `sc128` wie `hc_up`/`shexp`). `x[rows][w.k]`, `out[rows][w.n]` f32.
    pub unsafe fn mm_decode_w8(
        &self,
        l: &CmdList,
        w: W8DenseWeight,
        sc32: bool,
        x: P,
        out: P,
        rows: u32,
    ) -> Result<()> {
        if rows == 0 || w.n == 0 || w.k == 0 || !w.k.is_multiple_of(if sc32 { 32 } else { 128 }) {
            return Err("mm_decode_w8 shape".into());
        }
        let k = if sc32 {
            &self.decode_w8_gemv_sc32
        } else {
            &self.decode_w8_gemv_sc128
        };
        ptrs(k, &[w.w8, w.sc, x, out])?;
        k.arg(4, w.n)?;
        k.arg(5, w.k)?;
        k.arg(6, rows)?;
        let row_groups = if rows == 1 {
            1
        } else if rows <= 4 {
            rows.div_ceil(4)
        } else {
            rows.div_ceil(8)
        };
        l.launch(k, [w.n.div_ceil(16), row_groups, 1])?;
        Ok(())
    }
    /// # Safety
    /// Die höchsten Logits je Zeile von `logits[rows][vocab]`, nach `back` im Host-Speicher (`top_bytes` lang). Nach dem Sync liest
    /// `top_rows` sie. Zwischenspeicher ist der Anfang von `w_packed`.
    pub unsafe fn logits_top(&self, l: &CmdList, logits: P, back: *mut c_void, rows: u32, vocab: u32) -> Result<()> {
        let (parts, bytes) = (vocab.div_ceil(TOP_SECTION), top_bytes(rows as usize, vocab as usize));
        if rows == 0 || vocab == 0 || logits.is_null() || bytes > self.w_packed.size { return Err("logits_top shape".into()); }
        let count = self.w_packed.ptr as P;
        ptrs(&self.logits_top, &[logits, count, count.wrapping_byte_add((rows * parts) as usize * 4)])?;
        for (i, v) in [vocab, TOP as u32, TOP_MOST as u32].into_iter().enumerate() { self.logits_top.arg(3 + i as u32, v)?; }
        l.launch(&self.logits_top, [parts, rows, 1])?;
        unsafe { l.copy(back, count, bytes, None)? };
        Ok(())
    }
    /// # Safety
    /// GPU-Argmax über `logits[rows][vocab]` f32 -> `out_ids[rows]` u32 (+ optional `out_vals[rows]` f32).
    /// Exakter Tie-Break: größerer Wert, bei Gleichstand kleinere Token-ID.
    /// Nutzt 2 × rows × 256 × 4 B am Anfang von `w_packed` (0 Zusatz-VRAM).
    pub unsafe fn argmax_f32(
        &self,
        l: &CmdList,
        logits: P,
        out_ids: P,
        out_vals: P,
        rows: u32,
        vocab: u32,
    ) -> Result<()> {
        if rows == 0 || vocab == 0 || (rows as usize) * 256 * 8 > self.w_packed.size {
            return Err("argmax_f32 shape".into());
        }
        if logits.is_null() || out_ids.is_null() {
            return Err("missing XMX buffer".into());
        }
        let chunks = 256u32;
        let pv = self.w_packed.ptr as P;
        let pi = (self.w_packed.ptr as *const u8).wrapping_add((rows as usize) * (chunks as usize) * 4) as P;
        ptrs(&self.argmax_stage1, &[logits, pv, pi])?;
        self.argmax_stage1.arg(3, vocab)?;
        l.launch(&self.argmax_stage1, [chunks, rows, 1])?;

        self.argmax_stage2.ptr(0, pv)?;
        self.argmax_stage2.ptr(1, pi)?;
        self.argmax_stage2.ptr(2, out_ids)?;
        self.argmax_stage2.ptr(3, out_vals)?;
        self.argmax_stage2.arg(4, chunks)?;
        l.launch(&self.argmax_stage2, [1, rows, 1])?;
        Ok(())
    }
    /// ESIMD-Kernel der Decode-Attention, falls an: 32 Teile, je Zeile und Teil vier Threads.
    fn decode_split(&self, slots: bool) -> Option<&Kernel> {
        let flash = self.qsa_rows.as_ref().filter(|_| self.qsa_rows_on).map(|(_, k, _)| k);
        flash.or(self.split16.as_ref().filter(|_| self.split16_on).map(|(k, _)| k)).map(|k| &k[usize::from(slots)])
    }
    /// # Safety
    /// Langkontext-Decode Split-KV Attention (32K..256K): verteilt bis zu 512 aktive 4er-Gruppen
    /// auf `splits = 16` Workgroups je KV-Kopf (32 WGs bei B1 statt 2 WGs!).
    /// Nutzt `rows * 16 * 16 * 258 * 4 B` in `w_packed` (0 Zusatz-VRAM, bis `rows <= 64`).
    pub unsafe fn attention_decode_split(
        &self,
        l: &CmdList,
        first: u32,
        rows: u32,
        qg: P,
        out: P,
        pool: Pool,
    ) -> Result<()> {
        if self.q_heads != 16 && (self.qsa_dpas_on || self.p1_qsa) { return Err("attention: schnelle Teilung nur für 16 Query-Köpfe".into()); }
        // Match the reference reduction partitions at every width. Larger
        // solo splits are an explicit experiment and can change greedy tokens.
        let esimd = self.decode_split(false);
        let splits = if esimd.is_some() {
            32
        } else if self.qsa_dpas_on && rows <= 32 {
            self.qsa_dpas_splits
        } else if self.p1_qsa && rows == 1 {
            self.p1_qsa_splits_b1
        } else {
            16
        };
        if !(1..=64).contains(&rows) || first > 262144 - rows {
            return Err("attention_decode_split shape".into());
        }
        if qg.is_null()
            || out.is_null()
            || pool.tokens.is_null()
            || pool.groups.is_null()
            || pool.counts.is_null()
            || pool.status.is_null()
        {
            return Err("missing pool buffer".into());
        }
        let partial = self.w_packed.ptr as P;
        let kern = if self.qsa_dpas_on {
            &self.esimd_pool_decode_split_s_dpas
        } else if self.p1_qsa {
            &self.pool_decode_split_fast
        } else {
            &self.pool_decode_split
        };
        if let Some(k) = esimd {
            ptrs(k, &[qg, pool.tokens, partial, pool.groups, pool.counts, pool.status])?;
            k.arg(6, first)?;
            l.launch(k, [splits, rows, 4])?;
        } else {
            ptrs(kern, &[qg, pool.tokens, partial])?;
            kern.arg(3, rows)?;
            kern.arg(4, first)?;
            kern.ptr(5, pool.groups)?;
            kern.ptr(6, pool.counts)?;
            kern.ptr(7, pool.status)?;
            kern.arg(8, splits)?;
            l.launch(kern, [2, rows, splits])?;
        }

        let red = if self.p1_qsa { &self.pool_decode_reduce_fast } else { &self.pool_decode_reduce };
        ptrs(red, &[qg, partial, out])?;
        red.arg(3, rows)?;
        red.arg(4, splits)?;
        l.launch(red, [self.q_heads, rows, 1])?;
        Ok(())
    }
    /// # Safety
    /// Batched Multi-Slot Split-KV-Decode (Stufe 3, #515/#517):
    /// Rechnet `rows` unabhängige Slots (je 1 Token an Position `firsts[r]`, eigene KV-History
    /// `history_ptrs[r]` und Status `status_ptrs[r]`) in 1 Split-Start + 1 Reduce-Start,
    /// 0 ULP bitgleich zu `rows` Einzelaufrufen von `attention_decode_split`.
    /// Nutzt `rows * 16 * 16 * 258 * 4 B` in `w_packed` (0 Zusatz-VRAM, bis `rows <= 64`).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attention_decode_split_batch(
        &self,
        l: &CmdList,
        rows: u32,
        qg: P,
        out: P,
        history_ptrs: P,
        firsts: P,
        groups: P,
        counts: P,
        status_ptrs: P,
    ) -> Result<()> {
        if self.q_heads != 16 && (self.qsa_dpas_on || self.p1_qsa) { return Err("attention: schnelle Teilung nur für 16 Query-Köpfe".into()); }
        let esimd = self.decode_split(true);
        let splits = if esimd.is_some() {
            32
        } else if self.qsa_dpas_on && rows <= 32 {
            self.qsa_dpas_splits
        } else {
            16
        };
        if !(1..=64).contains(&rows) {
            return Err("attention_decode_split_batch rows".into());
        }
        if qg.is_null()
            || out.is_null()
            || history_ptrs.is_null()
            || firsts.is_null()
            || groups.is_null()
            || counts.is_null()
            || status_ptrs.is_null()
        {
            return Err("missing batch pool buffer".into());
        }
        let partial = self.w_packed.ptr as P;
        let kern = if self.qsa_dpas_on {
            &self.esimd_pool_decode_split_dpas
        } else if self.p1_qsa {
            &self.pool_decode_split_batch_fast
        } else {
            &self.pool_decode_split_batch
        };
        if let Some(k) = esimd {
            ptrs(k, &[qg, history_ptrs, partial, groups, counts, status_ptrs, firsts])?;
            l.launch(k, [splits, rows, 4])?;
        } else {
            ptrs(kern, &[qg, history_ptrs, partial])?;
            kern.arg(3, rows)?;
            kern.ptr(4, firsts)?;
            kern.ptr(5, groups)?;
            kern.ptr(6, counts)?;
            kern.ptr(7, status_ptrs)?;
            kern.arg(8, splits)?;
            l.launch(kern, [2, rows, splits])?;
        }

        let red = if self.p1_qsa { &self.pool_decode_reduce_fast } else { &self.pool_decode_reduce };
        ptrs(red, &[qg, partial, out])?;
        red.arg(3, rows)?;
        red.arg(4, splits)?;
        l.launch(red, [self.q_heads, rows, 1])?;
        Ok(())
    }
    /// # Safety
    /// Wie `attention`, erzwingt aber unabhängig von `rows` den exakten FP32-Kernel
    /// `prefill_pool` (für Exact/Decode-Gegenprobe ab >= 32 Zeilen, siehe #154).
    pub unsafe fn attention_f32(
        &mut self,
        l: &CmdList,
        first: u32,
        rows: u32,
        qg: P,
        out: P,
        pool: Pool,
    ) -> Result<()> {
        if !(1..=8192).contains(&rows) || first > 262144 - rows {
            return Err("position".into());
        }
        let k = &self.sequence[2];
        ptrs(k, &[qg, pool.tokens, out])?;
        k.arg(3, rows)?;
        k.arg(4, first)?;
        for (i, p) in [pool.groups, pool.counts, pool.status]
            .into_iter()
            .enumerate()
        {
            if p.is_null() {
                return Err("missing pool buffer".into());
            }
            k.ptr(5 + i as u32, p)?;
        }
        l.launch(k, [2, rows, 1])?;
        Ok(())
    }
}

// These are the measured long-pair shapes. Ordinary blocks can have identical dimensions.
fn hc_pair_tile(pair: bool, rows: u32, n: u32, k: u32, out_f16: bool) -> bool {
    pair && !out_f16 && n == 260 && k == 8192 && (193..=384).contains(&rows)
}

#[test]
fn narrow_hc_requires_pair_and_compatible_layout() {
    for rows in 1..=4096 {
        assert!(!hc_pair_tile(false, rows, 260, 8192, false));
        assert_eq!(hc_pair_tile(true, rows, 260, 8192, false), (193..=384).contains(&rows));
    }
    assert!(!hc_pair_tile(true, 284, 260, 8192, true));
    assert!(!hc_pair_tile(true, 284, 256, 8192, false));
    assert!(!hc_pair_tile(true, 284, 260, 4096, false));
}

fn short_pair_hc(pair: bool, rows: u32, n: u32, k: u32) -> bool {
    pair && (64..=126).contains(&rows) && n == 260 && k == 8192
}

#[test]
fn fp16_hc_only_for_short_pairs() {
    for rows in 1..=4096 {
        assert!(!short_pair_hc(false, rows, 260, 8192));
        assert_eq!(short_pair_hc(true, rows, 260, 8192), (64..=126).contains(&rows));
    }
    assert!(!short_pair_hc(true, 113, 256, 8192));
    assert!(!short_pair_hc(true, 113, 260, 4096));
}

/// Jeder Scratch-Bereich gegen die Strides der Kernel, für alle Zeilenzahlen, die die Prüfungen in diesem Modul zulassen.
#[test]
fn scratch_regions_fit_and_do_not_overlap() {
    const M: usize = 1024 * 1024;
    // Größen wie in `Xmx::load`.
    let (w, x, a) = (64 * M, 80 * M, 180 * M);
    // Teilergebnisse von `attention_decode_split`: [rows][Köpfe][splits][258] f32, bei Flash-Next 24 Köpfe.
    let split = |rows: usize, splits: usize| rows * 24 * splits * 258 * 4;
    let check = |what: &str, rows: usize, size: usize, parts: &[(usize, usize)]| {
        for (i, &(off, len)) in parts.iter().enumerate() {
            let end = parts.get(i + 1).map_or(size, |p| p.0);
            assert!(off + len <= end, "{what}, rows={rows}: Bereich {i} endet bei {} > {end}", off + len);
        }
    };
    for rows in 1..=8192usize {
        let m8 = rows.div_ceil(8);
        // W4A8-Experten (K=2048, N=512, 256 Experten), auch die m32-Kernel nutzen t8.
        let t8 = 256 + rows;
        check("w4a8 a", rows, a, &[(0, t8 * 64 * 256), (140 * M, t8 * 64 * 64)]);
        check("w4a8 mid", rows, w, &[(0, t8 * 16 * 256), (48 * M, t8 * 16 * 64)]);
        // Dichtes W8A8 bis K=8192: sc=128, sc=32, sc=32 mit Summe.
        for sc in [64 * 32, 256 * 32, 256 * 64] { check("w8a8", rows, x, &[(0, m8 * 256 * 256), (64 * M, m8 * sc)]); }
        // Vereinigungen der dünnen Attention.
        check("mrq", rows, w, &[(0, rows.div_ceil(16) * 8192 * 4), (16 * M, rows.div_ceil(16) * 4), (16 * M + 4096, rows)]);
        check("4q", rows, w, &[(0, rows.div_ceil(4) * 2048 * 4), (16 * M, rows.div_ceil(4) * 4), (16 * M + 8192, rows)]);
        if rows <= 4096 {
            // GDN läuft in Teilen von höchstens 4096 Zeilen.
            let hc = rows.div_ceil(16) * 32;
            check("wy w", rows, w, &[(0, hc * 2048 * 2), (32 * M, hc * 2048 * 2)]);
            check("wy u", rows, x, &[(0, hc * 2048 * 4)]);
            check("wy a", rows, a, &[(0, hc * 2048 * 2), (32 * M, hc * 256 * 4), (40 * M, hc * 4)]);
            let c32 = rows.div_ceil(32) * 32;
            check("ck32", rows, w, &[(0, c32 * 3 * 1024 * 2), (32 * M, c32 * 3 * 32 * 4)]);
            check("w8a16", rows, x, &[(0, m8 * 256 * 512)]);
        }
        if rows <= 64 { check("split", rows, w, &[(0, split(rows, 32))]); }
    }
    check("split b1", 1, w, &[(0, split(1, 128))]);
}

/// Jedes Feld eines Kernels braucht eine eigene Argumentnummer ab 0. Erbt ein Kernel seine Felder, legt der Übersetzer sie auf Nummer 0
/// zusammen und der Start scheitert erst auf der Karte.
#[test]
fn esimd_kernels_have_one_index_per_field() {
    let fields = |bin: &[u8]| -> Vec<(String, u32)> {
        let b = String::from_utf8_lossy(bin);
        let info = &b[b.find("\nkernels:").expect(".ze_info")..];
        info.split("- name:").skip(1).filter(|k| k.trim_start().starts_with("_ZTS")).map(|k| {
            let args: Vec<u32> = k.split("arg_index:").skip(1).map(|a| a.trim_start().chars().take_while(char::is_ascii_digit).collect::<String>().parse().unwrap()).collect();
            let distinct: std::collections::BTreeSet<u32> = args.iter().copied().collect();
            let name = k.lines().next().unwrap().trim().to_string();
            let n = distinct.len() as u32;
            assert_eq!(distinct, (0..n).collect(), "{name}");
            (name, n)
        }).collect()
    };
    let qsa = fields(include_bytes!(concat!(env!("OUT_DIR"), "/esimd_qsa_rows.bin")));
    assert!(qsa.len() == 5 && qsa.iter().all(|k| k.1 == 7), "{qsa:?}");
    let index = fields(ESIMD_INDEX_ZEBIN);
    for (name, n) in [("_ZTS15ik_index_sample", 4), ("_ZTS14ik_index_bound", 4), ("_ZTS15ik_index_filter", 7), ("_ZTS15ik_index_select", 5), ("_ZTS13ik_index_redo", 6)] {
        assert!(index.contains(&(name.to_string(), n)), "{name}: {index:?}");
    }
}

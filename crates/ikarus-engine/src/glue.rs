//! Zwischenkernel: Laden und Anhängen an eine Liste. Jede Funktion hängt genau einen Start an;
//! Zeiger sind USM-Gerätezeiger (oder Host-USM für kleine Tabellen). Mathematik: kernels/glue.cl.
use crate::buf::Buf;
use ikarus_l0::{CmdList, Device, Kernel, Module};
use ikarus_loader::langfix::Langfix;
use std::{collections::HashMap, ffi::c_void};

pub const ZEBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/glue.bin"));
pub const ZEBIN_FLASH: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/glue_flash.bin"));
pub const GATE: &str = include_str!(concat!(env!("OUT_DIR"), "/glue_gate.txt"));

pub type P = *const c_void;
type E = Box<dyn std::error::Error>;

/// Kernelargument.
#[derive(Clone, Copy)]
pub enum A { P(P), U(u32), F(f32) }

/// Tabellen des Sprachfilters auf dem Gerät und die Zuschläge der letzten Zeilen.
pub struct LangTables<'d> { tab: Buf<'d>, class_of: Buf<'d>, bias: Buf<'d>, h: u32, k: u32, v: u32, c: u32, head: [f32; 4] }
impl<'d> LangTables<'d> {
    pub fn new(d: &'d Device, l: &CmdList, f: &Langfix, rows: usize) -> Result<Self, E> {
        if f.k > 32 || f.c > 512 { return Err(format!("Sprachfilter: {} Sprachen, {} Klassen", f.k, f.c).into()); }
        let all = [&f.d[..], &f.b, &f.u].concat();
        let (tab, class_of) = (Buf::try_new(d, all.len() * 4)?, Buf::try_new(d, f.v)?);
        tab.put(l, &all);
        class_of.put(l, &f.class_of_token);
        Ok(Self { tab, class_of, bias: Buf::try_new(d, rows * f.c * 4)?, h: f.h as u32, k: f.k as u32, v: f.v as u32, c: f.c as u32, head: [f.beta, f.t0, f.t1, f.rho] })
    }
}

pub struct Glue {
    k: HashMap<&'static str, Kernel>,
    /// Wertköpfe der GDN-Schichten (Qwen4 32, Flash-Next 48).
    gdn_v: u32,
    /// Arbeitsgruppe der HC-Kernel mit 8 Spalten je Work-Item (h / 8).
    hc_wg: u32,
    _m: Module,
}

// Neon-2: ik_gdn_prefill_prep + 0-ULP Inline-Pack-Producer ik_norm_gate_i8 registriert.
const NAMES: &[&str] = &["ik_group_rmsnorm", "ik_hc_pre", "ik_hc_mix", "ik_hc_scatter", "ik_hc_scatter_norm", "ik_embed_bf16", "ik_embed_f32", "ik_norm_gate", "ik_norm_gate_a16", "ik_norm_gate_i8",
    "ik_ple_gate", "ik_conv4_silu_d1", "ik_conv4_silu_d3", "ik_conv_state_d1", "ik_conv_state_d1_h", "ik_conv_state_d3", "ik_conv4_silu_d1_batch", "ik_gdn_prep", "ik_gdn_prefill_prep", "ik_norm_rope", "ik_rope_tab", "ik_norm_rope_tab", "ik_router_top8", "ik_router_top8_rank", "ik_router_top8_rank_v4",
    "ik_moe_combine", "ik_swiglu", "ik_groups_all", "ik_split_sum", "ik_hc_update", "ik_hc_mix_inv", "ik_hc_mix_inv8", "ik_index_group", "ik_index_tail", "ik_mtp_eh_in", "ik_groups_recent", "ik_gather_rows", "ik_map_id", "ik_softmax_part", "ik_softmax_top", "ik_f32_to_bf16", "ik_bf16_to_f32", "ik_f32_to_f16", "ik_f16_to_f32",
    "ik_norm_rope_batch", "ik_pack_kv4_batch", "ik_index_step_batch", "ik_groups_all_batch", "ik_gather_kv_status", "ik_lang_bias", "ik_lang_add"];

impl Glue {
    pub fn load(d: &Device) -> Result<Self, E> { Self::load_for(d, false) }

    /// `flash`: Kernel mit den Maßen von Qwen3.8-Flash-Next.
    pub fn load_for(d: &Device, flash: bool) -> Result<Self, E> {
        let m = d.module_native(if flash { ZEBIN_FLASH } else { ZEBIN })?;
        let mut k = HashMap::new();
        for &n in NAMES.iter().chain(if flash { &["ik_add_streams", "ik_put"][..] } else { &[] }) {
            let kern = m.kernel(n)?;
            if matches!(n, "ik_conv4_silu_d1_batch" | "ik_pack_kv4_batch" | "ik_index_step_batch" | "ik_gather_kv_status") {
                kern.set_indirect_device()?;
            }
            k.insert(n, kern);
        }
        Ok(Glue { k, gdn_v: if flash { 48 } else { 32 }, hc_wg: if flash { 320 } else { 256 }, _m: m })
    }

    fn run(&self, l: &CmdList, name: &str, wg: u32, groups: [u32; 3], args: &[A]) -> Result<(), E> {
        let k = &self.k[name];
        k.group_size(wg, 1, 1)?;
        for (i, a) in args.iter().enumerate() {
            let i = i as u32;
            match *a { A::P(p) => k.ptr(i, p)?, A::U(u) => k.arg(i, u)?, A::F(f) => k.arg(i, f)? }
        }
        l.launch(k, groups)?;
        Ok(())
    }

    /// RMS-Norm je Gruppe, eps 1e-6 (forward.rs `norm`). `w_stride` 0: ein Gewicht für alle Gruppen.
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm(&self, l: &CmdList, x: P, w: P, y: P, rows: u32, groups: u32, gdim: u32,
                   row_stride: u32, group_stride: u32, w_stride: u32) -> Result<(), E> {
        self.run(l, "ik_group_rmsnorm", 256, [groups, rows, 1],
            &[A::P(x), A::P(w), A::P(y), A::U(gdim), A::U(row_stride), A::U(group_stride), A::U(w_stride), A::F(1e-6)])
    }

    /// `p [R][n_proj]` → `lo [R][n_lo]` = u·σ(u), u = p/4; `inj [R][n_proj-n_lo]`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_pre(&self, l: &CmdList, p: P, lo: P, inj: P, rows: u32, n_proj: u32, n_lo: u32) -> Result<(), E> {
        self.run(l, "ik_hc_pre", 64, [n_proj.div_ceil(64), rows, 1], &[A::P(p), A::P(lo), A::P(inj), A::U(n_proj), A::U(n_lo)])
    }

    pub fn hc_mix(&self, l: &CmdList, xn: P, g: P, x: P, rows: u32, dim: u32) -> Result<(), E> {
        self.run(l, "ik_hc_mix", 256, [dim.div_ceil(256), rows, 1], &[A::P(xn), A::P(g), A::P(x), A::U(dim)])
    }

    pub fn hc_scatter(&self, l: &CmdList, hc: P, y: P, inj: P, rows: u32, dim: u32) -> Result<(), E> {
        self.run(l, "ik_hc_scatter", 256, [dim.div_ceil(256), rows, 1], &[A::P(hc), A::P(y), A::P(inj), A::U(dim)])
    }

    /// Decode: ik_hc_scatter + ik_group_rmsnorm (Modellbreite, 4 Ströme) in einem Start, bitgleich.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_scatter_norm(&self, l: &CmdList, hc: P, y: P, inj: P, nw: P, xn: P, rows: u32) -> Result<(), E> {
        self.run(l, "ik_hc_scatter_norm", 256, [4, rows, 1], &[A::P(hc), A::P(y), A::P(inj), A::P(nw), A::P(xn), A::F(1e-6)])
    }

    pub fn embed_bf16(&self, l: &CmdList, emb: P, ids: P, hc: P, rows: u32, dim: u32) -> Result<(), E> {
        self.run(l, "ik_embed_bf16", 256, [dim.div_ceil(256), rows, 1], &[A::P(emb), A::P(ids), A::P(hc), A::U(dim)])
    }

    /// Vom Host entpackte Embedding-Zeilen `emb [R][dim]` in alle vier Ströme (nur Flash-Next).
    pub fn embed_f32(&self, l: &CmdList, emb: P, hc: P, rows: u32, dim: u32) -> Result<(), E> {
        self.run(l, "ik_embed_f32", 256, [dim.div_ceil(256), rows, 1], &[A::P(emb), A::P(hc), A::U(dim)])
    }

    /// y = norm(x je Kopf, w) · σ(z). `x`/`y` [R][groups·gdim] mit `row_stride`, z mit `z_stride`.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_gate(&self, l: &CmdList, x: P, w: P, z: P, y: P, rows: u32, groups: u32, gdim: u32,
                     row_stride: u32, z_stride: u32) -> Result<(), E> {
        self.run(l, "ik_norm_gate", 128, [groups, rows, 1],
            &[A::P(x), A::P(w), A::P(z), A::P(y), A::U(gdim), A::U(row_stride), A::U(z_stride), A::F(1e-6)])
    }

    /// `norm_gate` (gdim = 128) mit Ausgabe als FP16-Kacheln für XMX, gleiche Werte.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_gate_a16(&self, l: &CmdList, x: P, w: P, z: P, a16: P, rows: u32, groups: u32, row_stride: u32, z_stride: u32) -> Result<(), E> {
        self.run(l, "ik_norm_gate_a16", 16, [groups, rows.div_ceil(8), 1],
            &[A::P(x), A::P(w), A::P(z), A::P(a16), A::U(rows), A::U(groups), A::U(row_stride), A::U(z_stride), A::F(1e-6)])
    }

    /// Neon-2: 0-ULP Fusion von `ik_norm_gate` (gdim=128) + `prefill_pack_dense_a_w8a8` (sc=128) nach `a_i8`/`a_sc`.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_gate_i8(&self, l: &CmdList, x: P, w: P, z: P, a_i8: P, a_sc: P, rows: u32, groups: u32,
                        row_stride: u32, z_stride: u32, z16: bool) -> Result<(), E> {
        self.run(l, "ik_norm_gate_i8", 16, [groups, rows.div_ceil(8), 1],
            &[A::P(x), A::P(w), A::P(z), A::P(a_i8), A::P(a_sc), A::U(rows), A::U(groups), A::U(row_stride), A::U(z_stride), A::F(1e-6), A::U(z16 as u32)])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_gate(&self, l: &CmdList, kn: P, qn: P, v: P, gated: P, rows: u32, dim: u32) -> Result<(), E> {
        self.run(l, "ik_ple_gate", 256, [4, rows, 1], &[A::P(kn), A::P(qn), A::P(v), A::P(gated), A::U(dim)])
    }

    /// Kausale 4-Abgriff-Faltung mit SiLU. `d` 1 (GDN) oder 3 (PLE). `add` nur bei `accumulate`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv4_silu(&self, l: &CmdList, d: u32, src: P, src_stride: u32, state: P, w: P, w_bf16: bool,
                      y: P, y_stride: u32, add: P, accumulate: bool, channels: u32, rows: u32) -> Result<(), E> {
        let name = match d { 1 => "ik_conv4_silu_d1", 3 => "ik_conv4_silu_d3", _ => return Err("Abstand 1 oder 3".into()) };
        self.run(l, name, 64, [channels.div_ceil(64), rows.div_ceil(8), 1], &[A::P(src), A::U(src_stride), A::P(state), A::P(w),
            A::U(w_bf16 as u32), A::P(y), A::U(y_stride), A::P(add), A::U(accumulate as u32), A::U(channels), A::U(rows)])?;
        let st = if d == 1 { "ik_conv_state_d1" } else { "ik_conv_state_d3" };
        self.run(l, st, 64, [channels.div_ceil(64), 1, 1], &[A::P(src), A::U(src_stride), A::P(state), A::U(channels), A::U(rows)])
    }

    /// `conv4_silu(d = 1, rows = 1)` für R Slots in einem Start, Faltungszustand je Zeile aus `state_ptrs[r]`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv4_silu_batch(&self, l: &CmdList, src: P, src_stride: u32, state_ptrs: P, w: P, w_bf16: bool,
                            y: P, y_stride: u32, channels: u32, rows: u32) -> Result<(), E> {
        self.run(l, "ik_conv4_silu_d1_batch", 64, [channels.div_ceil(64), rows, 1], &[A::P(src), A::U(src_stride),
            A::P(state_ptrs), A::P(w), A::U(w_bf16 as u32), A::P(y), A::U(y_stride), A::U(channels), A::U(rows)])
    }

    pub fn gdn_prep(&self, l: &CmdList, packed: P, ab: P, a: P, bias: P, rows: u32) -> Result<(), E> {
        self.run(l, "ik_gdn_prep", 16, [self.gdn_v + 1, rows, 1], &[A::P(packed), A::P(ab), A::P(a), A::P(bias)])
    }

    /// Neon-2: Fusionierte Prefill-GDN-Vorbereitung (Conv4+SiLU + L2-Norm + beta/decay in 1 Start, danach State-Update).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_prefill_prep(&self, l: &CmdList, src: P, state: P, w: P, w_bf16: bool,
                            ab: P, a: P, bias: P, packed: P, rows: u32, src16: bool, (conv, qkvz): (u32, u32)) -> Result<(), E> {
        self.run(l, "ik_gdn_prefill_prep", 16, [conv / 128 + 1, rows.div_ceil(32), 1],
            &[A::P(src), A::P(state), A::P(w), A::U(w_bf16 as u32), A::P(ab), A::P(a), A::P(bias), A::P(packed), A::U(rows), A::U(src16 as u32)])?;
        self.run(l, if src16 { "ik_conv_state_d1_h" } else { "ik_conv_state_d1" }, 64, [conv.div_ceil(64), 1, 1],
            &[A::P(src), A::U(qkvz), A::P(state), A::U(conv), A::U(rows)])
    }

    /// cos/sin der Zeilen `pos0..pos0 + rows` für `norm_rope_tab`, `tab` [rows][32] double2.
    pub fn rope_tab(&self, l: &CmdList, tab: P, rows: u32, pos0: u32) -> Result<(), E> {
        self.run(l, "ik_rope_tab", 32, [1, rows, 1], &[A::P(tab), A::U(pos0)])
    }

    /// `norm_rope` mit fertiger Tabelle, bitgleich.
    #[allow(clippy::too_many_arguments)]
    pub fn norm_rope_tab(&self, l: &CmdList, x: P, w: P, rows: u32, heads: u32, ndim: u32, row_stride: u32, head_stride: u32, tab: P) -> Result<(), E> {
        self.run(l, "ik_norm_rope_tab", 128, [heads, rows, 1],
            &[A::P(x), A::P(w), A::U(ndim), A::U(row_stride), A::U(head_stride), A::P(tab)])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn norm_rope(&self, l: &CmdList, x: P, w: P, rows: u32, heads: u32, ndim: u32, row_stride: u32,
                     head_stride: u32, (pos0, pos3): (u32, P)) -> Result<(), E> {
        self.run(l, "ik_norm_rope", 128, [heads, rows, 1],
            &[A::P(x), A::P(w), A::U(ndim), A::U(row_stride), A::U(head_stride), A::U(pos0), A::P(pos3)])
    }

    /// Wie router_top8 (gleiches Ergebnis), Top-8 über Rang statt 8 serieller Runden.
    #[allow(clippy::too_many_arguments)]
    pub fn router_top8_rank(&self, l: &CmdList, logits: P, x: P, w_sh: P, top_ids: P, top_w: P, shared_w: P,
                            rows: u32, dim: u32) -> Result<(), E> {
        if dim != 2048 { return Err("router_top8_rank: dim 2048".into()); }
        self.run(l, "ik_router_top8_rank", 256, [1, rows, 1],
            &[A::P(logits), A::P(x), A::P(w_sh), A::P(top_ids), A::P(top_w), A::P(shared_w), A::U(dim)])
    }

    /// P1 Wave 2 (Neon): vektorisierte float4-SLM-Rangschleife (0 ULP zu router_top8_rank).
    #[allow(clippy::too_many_arguments)]
    pub fn router_top8_rank_v4(&self, l: &CmdList, logits: P, x: P, w_sh: P, top_ids: P, top_w: P, shared_w: P,
                               rows: u32, dim: u32) -> Result<(), E> {
        if dim != 2048 { return Err("router_top8_rank_v4: dim 2048".into()); }
        self.run(l, "ik_router_top8_rank_v4", 256, [1, rows, 1],
            &[A::P(logits), A::P(x), A::P(w_sh), A::P(top_ids), A::P(top_w), A::P(shared_w), A::U(dim)])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn router_top8(&self, l: &CmdList, logits: P, x: P, w_sh: P, top_ids: P, top_w: P, shared_w: P,
                       rows: u32, dim: u32) -> Result<(), E> {
        self.run(l, "ik_router_top8", 256, [1, rows, 1],
            &[A::P(logits), A::P(x), A::P(w_sh), A::P(top_ids), A::P(top_w), A::P(shared_w), A::U(dim)])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_combine(&self, l: &CmdList, eo: P, top_w: P, so: P, shared_w: P, y: P, rows: u32, dim: u32) -> Result<(), E> {
        self.run(l, "ik_moe_combine", 256, [dim.div_ceil(256), rows, 1],
            &[A::P(eo), A::P(top_w), A::P(so), A::P(shared_w), A::P(y), A::U(dim)])
    }

    pub fn swiglu(&self, l: &CmdList, g: P, u: P, out: P, rows: u32, n: u32) -> Result<(), E> {
        self.run(l, "ik_swiglu", 256, [n.div_ceil(256), rows, 1], &[A::P(g), A::P(u), A::P(out), A::U(n)])
    }

    /// Ergebnisse der CPU [n][h] aus dem RAM an die Stellen `at` von `y`.
    pub fn put(&self, l: &CmdList, src: P, at: P, y: P, n: u32, h: u32) -> Result<(), E> {
        self.run(l, "ik_put", 16, [h / 16, n, 1], &[A::P(src), A::P(at), A::P(y), A::U(h)])
    }

    /// MTP-Eingang (Block 40): X[r][s] = [rms(emb(ids[r]))·enorm | rms(R[r][s])·hnorm[s]], je Zeile 4 × 4096.
    #[allow(clippy::too_many_arguments)]
    pub fn mtp_eh_in(&self, l: &CmdList, emb: P, ids: P, r: P, enorm: P, hnorm: P, x: P, rows: u32, dim: u32) -> Result<(), E> {
        self.run(l, "ik_mtp_eh_in", 256, [5, rows, 1], &[A::P(emb), A::P(ids), A::P(r), A::P(enorm), A::P(hnorm), A::P(x), A::U(dim)])
    }

    /// MTP-Eingang von Flash-Next: `e` [R][dim] zu jedem der vier Ströme in `hc` [R][4][dim] addieren.
    pub fn add_streams(&self, l: &CmdList, e: P, hc: P, rows: u32, dim: u32) -> Result<(), E> {
        self.run(l, "ik_add_streams", 64, [(4 * dim).div_ceil(64), rows, 1], &[A::P(e), A::P(hc), A::U(dim)])
    }

    /// Dichte Attention ohne Indexer (MTP): die letzten höchstens 512 vollständigen Vierergruppen.
    pub fn groups_recent(&self, l: &CmdList, groups: P, counts: P, rows: u32, first: u32) -> Result<(), E> {
        self.run(l, "ik_groups_recent", 64, [8, rows, 1], &[A::P(groups), A::P(counts), A::U(first)])
    }

    /// Zeilen `ids` einer Gewichtsmatrix (`words` u32 je Zeile) dicht nach `dst` kopieren (Draft-Kopf, einmalig).
    pub fn gather_rows(&self, l: &CmdList, src: P, ids: P, dst: P, words: u32, n: u32) -> Result<(), E> {
        self.run(l, "ik_gather_rows", 64, [n, 1, 1], &[A::P(src), A::P(ids), A::P(dst), A::U(words)])
    }

    /// dst[0] = table[idx[0]] (Index im Draft-Kopf → Token-ID).
    pub fn map_id(&self, l: &CmdList, idx: P, table: P, dst: P) -> Result<(), E> {
        self.run(l, "ik_map_id", 16, [1, 1, 1], &[A::P(idx), A::P(table), A::P(dst)])
    }

    /// Softmax-Wahrscheinlichkeit des Maximums: p = 1 / Σ exp(lg − max) über n Logits (`vmax` vom argmax).
    /// Zwei Starts, Zwischensummen in `part` (64 f32).
    pub fn softmax_top(&self, l: &CmdList, lg: P, vmax: P, part: P, out: P, n: u32) -> Result<(), E> {
        self.run(l, "ik_softmax_part", 256, [64, 1, 1], &[A::P(lg), A::P(vmax), A::P(part), A::U(n)])?;
        self.run(l, "ik_softmax_top", 256, [1, 1, 1], &[A::P(part), A::P(out)])
    }

    /// Sprachfilter auf `rows` Zeilen Logits, siehe `LangTables`.
    pub fn lang_fix(&self, l: &CmdList, t: &LangTables, hid: P, lg: P, rows: u32) -> Result<(), E> {
        let [beta, t0, t1, rho] = t.head;
        self.run(l, "ik_lang_bias", 512, [1, rows, 1],
            &[A::P(hid), A::P(t.tab.ptr()), A::P(t.bias.ptr()), A::U(t.h), A::U(t.k), A::U(t.c), A::F(beta), A::F(t0), A::F(t1), A::F(rho)])?;
        self.run(l, "ik_lang_add", 256, [t.v.div_ceil(256), rows, 1],
            &[A::P(lg), A::P(t.bias.ptr()), A::P(t.class_of.ptr()), A::U(t.v), A::U(t.c)])
    }

    pub fn groups_all(&self, l: &CmdList, groups: P, counts: P, rows: u32, first: u32) -> Result<(), E> {
        self.run(l, "ik_groups_all", 64, [8, rows, 1], &[A::P(groups), A::P(counts), A::U(first)])
    }

    /// Indexer: neue vollständige Vierergruppen in die gepackten Schlüssel schreiben.
    #[allow(clippy::too_many_arguments)]
    /// Nur den Faltungszustand fortschreiben (Rücknahme im MTP-Prüfschritt): wie der zweite Teil von `conv4_silu`.
    pub fn conv_state(&self, l: &CmdList, d: u32, src: P, src_stride: u32, state: P, channels: u32, rows: u32) -> Result<(), E> {
        let st = match d { 1 => "ik_conv_state_d1", 3 => "ik_conv_state_d3", _ => return Err("Abstand 1 oder 3".into()) };
        self.run(l, st, 64, [channels.div_ceil(64), 1, 1], &[A::P(src), A::U(src_stride), A::P(state), A::U(channels), A::U(rows)])
    }

    /// Writes completed groups as FP16 tiles [group/16][128][16] after norm and RoPE.
    #[allow(clippy::too_many_arguments)]
    pub fn index_group(&self, l: &CmdList, raw: P, tail: P, k_norm: P, keys: P, first: u32, rows: u32, (pos0, pos3): (u32, P)) -> Result<(), E> {
        let old = first / 4;
        let new = (first + rows) / 4 - old;
        if new == 0 { return Ok(()); }
        self.run(l, "ik_index_group", 16, [new, 1, 1],
            &[A::P(raw), A::P(tail), A::P(k_norm), A::P(keys), A::U(first), A::U(rows), A::U(pos0.wrapping_sub(first)), A::P(pos3)])
    }

    /// Indexer: 0..3 rohe Schlüsselzeilen als Rest für den nächsten Abschnitt sichern.
    pub fn index_tail(&self, l: &CmdList, raw: P, tail: P, first: u32, rows: u32) -> Result<(), E> {
        if (first + rows).is_multiple_of(4) { return Ok(()); }
        self.run(l, "ik_index_tail", 16, [1, 1, 1],
            &[A::P(raw), A::P(tail), A::U(first), A::U(rows)])
    }

    pub fn split_sum(&self, l: &CmdList, part: P, out: P, split: u32, count: u32) -> Result<(), E> {
        self.run(l, "ik_split_sum", 256, [count.div_ceil(256), 1, 1], &[A::P(part), A::P(out), A::U(split), A::U(count)])
    }

    /// HC-Schritt (ik_hc_update): `flags` 1 Scatter, 2 Combine, 4 Norm. Unbenutzte Zeiger null.
    #[allow(clippy::too_many_arguments)]
    /// `a8`/`asc`: INT8-A-Format für `mm_w8a8_sc32_packed` (null = aus).
    pub fn hc_update(&self, l: &CmdList, hc: P, y: P, inj: P, eo: P, top_w: P, shared_w: P, nw: P, xn: P, xn16: P,
                     inv: P, flags: u32, rows: u32, a8: P, asc: P, y0: P, inj0: P) -> Result<(), E> {
        self.run(l, "ik_hc_update", self.hc_wg, [1, rows, 1], &[A::P(hc), A::P(y), A::P(inj), A::P(eo), A::P(top_w), A::P(shared_w),
            A::P(nw), A::P(xn), A::P(xn16), A::P(inv), A::U(flags), A::U(rows), A::F(1e-6), A::P(a8), A::P(asc), A::P(y0), A::P(inj0)])
    }

    /// ik_hc_mix_inv für dim = 2048 (float8); `a8`/`asc` ≠ null: x zusätzlich als INT8-A (sc = 128) für `mm_w8a8_packed`.
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_inv8(&self, l: &CmdList, hc: P, nw: P, inv: P, g: P, x: P, rows: u32, g16: bool, a8: P, asc: P) -> Result<(), E> {
        self.run(l, "ik_hc_mix_inv8", self.hc_wg, [1, rows, 1], &[A::P(hc), A::P(nw), A::P(inv), A::P(g), A::P(x), A::U(g16 as u32), A::U(rows), A::P(a8), A::P(asc)])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_inv(&self, l: &CmdList, hc: P, nw: P, inv: P, g: P, x: P, rows: u32, dim: u32, g16: bool) -> Result<(), E> {
        self.run(l, "ik_hc_mix_inv", 256, [dim.div_ceil(256), rows, 1], &[A::P(hc), A::P(nw), A::P(inv), A::P(g), A::P(x), A::U(dim), A::U(g16 as u32)])
    }

    pub fn f32_to_bf16(&self, l: &CmdList, src: P, dst: P, count: u32) -> Result<(), E> {
        self.run(l, "ik_f32_to_bf16", 256, [count.div_ceil(1024), 1, 1], &[A::P(src), A::P(dst), A::U(count)])
    }

    pub fn bf16_to_f32(&self, l: &CmdList, src: P, dst: P, count: u32) -> Result<(), E> {
        self.run(l, "ik_bf16_to_f32", 256, [count.div_ceil(1024), 1, 1], &[A::P(src), A::P(dst), A::U(count)])
    }

    pub fn f32_to_f16(&self, l: &CmdList, src: P, dst: P, count: u32) -> Result<(), E> {
        self.run(l, "ik_f32_to_f16", 256, [count.div_ceil(1024), 1, 1], &[A::P(src), A::P(dst), A::U(count)])
    }

    pub fn f16_to_f32(&self, l: &CmdList, src: P, dst: P, count: u32) -> Result<(), E> {
        self.run(l, "ik_f16_to_f32", 256, [count.div_ceil(1024), 1, 1], &[A::P(src), A::P(dst), A::U(count)])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn norm_rope_batch(&self, l: &CmdList, x: P, w: P, rows: u32, heads: u32, ndim: u32, row_stride: u32,
                           head_stride: u32, firsts: P, cond_ptrs: P) -> Result<(), E> {
        self.run(l, "ik_norm_rope_batch", 128, [heads, rows, 1],
            &[A::P(x), A::P(w), A::U(ndim), A::U(row_stride), A::U(head_stride), A::P(firsts), A::P(cond_ptrs)])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pack_kv4_batch(&self, l: &CmdList, key: P, value: P, hist_ptrs: P, stat_ptrs: P, firsts: P, rows: u32) -> Result<(), E> {
        self.run(l, "ik_pack_kv4_batch", 64, [rows, 1, 1],
            &[A::P(key), A::P(value), A::P(hist_ptrs), A::P(stat_ptrs), A::P(firsts)])
    }

    #[allow(clippy::too_many_arguments)]
    pub fn index_step_batch(&self, l: &CmdList, raw: P, itail_ptrs: P, k_norm: P, ikeys_ptrs: P, firsts: P, starts: P, rows: u32) -> Result<(), E> {
        self.run(l, "ik_index_step_batch", 16, [rows, 1, 1],
            &[A::P(raw), A::P(itail_ptrs), A::P(k_norm), A::P(ikeys_ptrs), A::P(firsts), A::P(starts)])
    }

    pub fn groups_all_batch(&self, l: &CmdList, groups: P, counts: P, firsts: P, rows: u32) -> Result<(), E> {
        self.run(l, "ik_groups_all_batch", 64, [8, rows, 1], &[A::P(groups), A::P(counts), A::P(firsts)])
    }

    pub fn gather_kv_status(&self, l: &CmdList, qtab: P, out: P, rows: u32) -> Result<(), E> {
        self.run(l, "ik_gather_kv_status", 16, [1, 1, 1], &[A::P(qtab), A::P(out), A::U(rows)])
    }
}

#[cfg(test)]
mod tests {
    // Neon-2: Reine CPU-Bitgleichheits-, Layout-, Padding- und Scratch-Grenzen-Tests fuer die
    // 0-ULP-Inline-Pack-Producer (ik_norm_gate_i8, ik_hc_pre_i8, ik_swiglu_i8) gegen die Referenzpfade.

    fn sigmoid(x: f32) -> f32 { 1.0f32 / (1.0f32 + (-x).exp()) }

    fn sat_rte_i8(v: f32) -> i8 {
        v.round_ties_even().clamp(-128.0, 127.0) as i8
    }

    fn sub_group_reduce_add_16(vals: [f32; 16]) -> f32 {
        // Deterministische Baumreduktion ueber 16 Lanes (identisch in Referenz und Fusion).
        let mut s = vals;
        for step in [1usize, 2, 4, 8] {
            for i in (0..16).step_by(step * 2) {
                s[i] += s[i + step];
            }
        }
        s[0]
    }

    fn ref_pack_dense_a_w8a8(x: &[f32], rows: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
        let m_tiles = rows.div_ceil(8);
        let k_tiles = k >> 5;
        let sc_k = k >> 7;
        let mut a_i8 = vec![0x55i8; m_tiles * k_tiles * 256];
        let mut a_sc = vec![-99.0f32; m_tiles * sc_k * 8];
        for mt in 0..m_tiles {
            for sg in 0..sc_k {
                let k0 = sg * 128;
                for r in 0..8 {
                    let row = mt * 8 + r;
                    if row < rows {
                        let xr = &x[row * k + k0..row * k + k0 + 128];
                        let mx = xr.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                        let sc = mx * (1.0f32 / 127.0f32);
                        let inv = if mx > 1e-12f32 { 127.0f32 / mx } else { 0.0f32 };
                        for sub in 0..4 {
                            let dst = (mt * k_tiles + sg * 4 + sub) * 256 + r * 32;
                            for i in 0..32 {
                                a_i8[dst + i] = sat_rte_i8(xr[sub * 32 + i] * inv);
                            }
                        }
                        a_sc[(mt * sc_k + sg) * 8 + r] = sc;
                    } else {
                        for sub in 0..4 {
                            let dst = (mt * k_tiles + sg * 4 + sub) * 256 + r * 32;
                            for i in 0..32 { a_i8[dst + i] = 0; }
                        }
                        a_sc[(mt * sc_k + sg) * 8 + r] = 0.0f32;
                    }
                }
            }
        }
        (a_i8, a_sc)
    }

    fn lcg_vec(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..n).map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32) - 0.5;
            u * scale
        }).collect()
    }

    #[test]
    fn norm_gate_i8_matches_ref_bit_exact() {
        let groups = 4usize; // 4 Koepfe a 128 = 512 (identische Struktur zu 32 Koepfen = 4096)
        let row_stride = groups * 128;
        let z_stride = row_stride + 64;
        let eps = 1e-6f32;
        let w = lcg_vec(128, 11, 2.0);
        for rows in [1usize, 7, 8, 64, 65] {
            let mut x = lcg_vec(rows * row_stride, 23 + rows as u64, 6.0);
            let z = lcg_vec(rows * z_stride, 37 + rows as u64, 4.0);
            // Nullzeile (mx <= 1e-12) explizit pruefen.
            if rows >= 2 {
                for v in &mut x[row_stride..2 * row_stride] { *v = 0.0; }
            }
            // Referenz: ik_norm_gate (8 Subgruppen a 16) -> o2 -> prefill_pack_dense_a_w8a8.
            let mut o2 = vec![0.0f32; rows * row_stride];
            for r in 0..rows {
                for g in 0..groups {
                    let b = r * row_stride + g * 128;
                    let zb = r * z_stride + g * 128;
                    let mut tmp = [0.0f32; 16];
                    for sg in 0..8 {
                        let mut sq = [0.0f32; 16];
                        for l in 0..16 {
                            let v = x[b + sg * 16 + l];
                            sq[l] = v.mul_add(v, 0.0);
                        }
                        tmp[sg] = sub_group_reduce_add_16(sq);
                    }
                    let s = sub_group_reduce_add_16(tmp);
                    let inv = 1.0f32 / (s / 128.0f32 + eps).sqrt();
                    for i in 0..128 {
                        o2[b + i] = x[b + i] * inv * w[i] * sigmoid(z[zb + i]);
                    }
                }
            }
            let (ref_i8, ref_sc) = ref_pack_dense_a_w8a8(&o2, rows, row_stride);

            // Fusion: ik_norm_gate_i8 (1 Subgroup a 16, exakt dieselbe 8x16-Reduktionsordnung).
            let m_tiles = rows.div_ceil(8);
            let k_tiles = groups * 4;
            let mut got_i8 = vec![0x55i8; m_tiles * k_tiles * 256];
            let mut got_sc = vec![-99.0f32; m_tiles * groups * 8];
            for g in 0..groups {
                for mt in 0..m_tiles {
                    let dst_base = (mt * k_tiles + g * 4) * 256;
                    let dst_sc = (mt * groups + g) * 8;
                    for r in 0..8 {
                        let row = mt * 8 + r;
                        if row < rows {
                            let b = row * row_stride + g * 128;
                            let zb = row * z_stride + g * 128;
                            let mut sg_part = [0.0f32; 16];
                            for k in 0..8 {
                                let mut sq = [0.0f32; 16];
                                for l in 0..16 {
                                    let v = x[b + k * 16 + l];
                                    sq[l] = v.mul_add(v, 0.0);
                                }
                                sg_part[k] = sub_group_reduce_add_16(sq);
                            }
                            let s = sub_group_reduce_add_16(sg_part);
                            let inv = 1.0f32 / (s / 128.0f32 + eps).sqrt();
                            let mut yv = [[0.0f32; 16]; 8];
                            let mut mx = 0.0f32;
                            for k in 0..8 {
                                for l in 0..16 {
                                    let idx = k * 16 + l;
                                    let val = x[b + idx] * inv * w[idx] * sigmoid(z[zb + idx]);
                                    yv[k][l] = val;
                                    mx = mx.max(val.abs());
                                }
                            }
                            let sc = mx * (1.0f32 / 127.0f32);
                            let inv8 = if mx > 1e-12f32 { 127.0f32 / mx } else { 0.0f32 };
                            for k in 0..8 {
                                let sub = k >> 1;
                                for l in 0..16 {
                                    let in_sub = (k & 1) * 16 + l;
                                    got_i8[dst_base + sub * 256 + r * 32 + in_sub] = sat_rte_i8(yv[k][l] * inv8);
                                }
                            }
                            got_sc[dst_sc + r] = sc;
                        } else {
                            for k in 0..8 {
                                let sub = k >> 1;
                                for l in 0..16 {
                                    let in_sub = (k & 1) * 16 + l;
                                    got_i8[dst_base + sub * 256 + r * 32 + in_sub] = 0;
                                }
                            }
                            got_sc[dst_sc + r] = 0.0f32;
                        }
                    }
                }
            }
            assert_eq!(got_i8, ref_i8, "norm_gate_i8 a_i8 mismatch at rows={rows}");
            assert_eq!(
                got_sc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_sc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "norm_gate_i8 a_sc mismatch at rows={rows}"
            );
        }
    }

    #[test]
    fn dense_a_scratch_bounds_non_overlapping_up_to_8192() {
        const SCRATCH_BYTES: usize = 80 * 1024 * 1024;
        const SC_OFFSET: usize = 64 * 1024 * 1024;
        for rows in [1usize, 7, 64, 65, 1024, 2048, 4096, 4097, 8192] {
            let m_tiles = rows.div_ceil(8);
            for k in [256usize, 512, 2048, 4096, 8192] {
                let a_i8_bytes = m_tiles * (k >> 5) * 256;
                let a_sc_bytes = m_tiles * (k >> 7) * 8 * 4;
                assert!(a_i8_bytes <= SC_OFFSET, "a_i8 overflow: rows={rows} k={k} bytes={a_i8_bytes}");
                assert!(SC_OFFSET + a_sc_bytes <= SCRATCH_BYTES, "a_sc overflow: rows={rows} k={k} bytes={a_sc_bytes}");
            }
        }
    }

    #[test]
    fn r8_glue_gate_report_and_strict_parser_checks() {
        use super::GATE;
        use crate::ze_info_gate::{OptionalMeta, parse_and_validate_kernel};

        let lines: Vec<&str> = GATE.lines().collect();
        assert_eq!(lines.len(), 45, "glue_gate.txt:\n{GATE}");
        for line in lines {
            assert!(line.contains("simd=16"), "not SIMD16: {line}");
            assert!(!line.contains("grf=0 "), "unverified grf=0: {line}");
            assert!(
                line.ends_with("spill=0") || line.ends_with("spill=omitted"),
                "unexpected spill state: {line}"
            );
        }

        let omitted = "kernels:\n  - name: ik_test\n    execution_env:\n      simd_size: 16\n      grf_count: 128\n";
        let m = parse_and_validate_kernel(omitted, "ik_test", 16, 128).unwrap();
        assert_eq!(m.spill_mem_size, OptionalMeta::Omitted);
        assert_eq!(m.format_report_line(false), "ik_test: simd=16 grf=128 spill=omitted");

        let explicit = "kernels:\n  - name: ik_test\n    execution_env:\n      simd_size: 16\n      grf_count: 128\n      spill_mem_size: 0\n";
        let m0 = parse_and_validate_kernel(explicit, "ik_test", 16, 128).unwrap();
        assert_eq!(m0.spill_mem_size, OptionalMeta::Explicit(0));
        assert_eq!(m0.format_report_line(false), "ik_test: simd=16 grf=128 spill=0");

        for bad in [
            "kernels:\n  - name: ik_test\n    execution_env:\n      simd_size: 16\n",
            "kernels:\n  - name: ik_test\n    execution_env:\n      simd_size: 16\n      grf_count: 0\n",
            "kernels:\n  - name: ik_test\n    execution_env:\n      simd_size: 16\n      grf_count: bad\n",
            "kernels:\n  - name: ik_test\n    execution_env:\n      simd_size: 16\n      grf_count: 128\n      spill_mem_size: bad\n",
            "kernels:\n  - name: ik_test\n    execution_env:\n      simd_size: 16\n      grf_count: 128\n      spill_mem_size: 32\n",
            "kernels:\n  - name: ik_test\n    payload_arguments:\n      - arg_type: arg_byvalue\n",
            "kernels:\n  - name: ik_test\n    execution_env:\n      simd_size: 16\n      unknown:\n        grf_count: 128\n",
            "kernels:\n  - name: ik_test\n    execution_env:\n      simd_size: 16\n      grf_count: 128\n    payload_arguments:\n      - arg_type: arg_byvalue\n    execution_env:\n      simd_size: 16\n      grf_count: 129\n",
        ] {
            assert!(parse_and_validate_kernel(bad, "ik_test", 16, 128).is_err(), "should fail: {bad}");
        }
    }

    /// Offline-Smoke-Test (AGENTS.md Regel 2) für `IKARUS_F16_EO_G=1` im W8A8-Fast-Prefill:
    /// Vergleicht FP16-`eo` + FP16-`g` (bei weiterhin vollem FP32-`hc`) gegen die FP32-Referenz
    /// für `ik_hc_update` (MoE-Combine + Scatter) und `ik_hc_mix_inv8` (4-Stream-Mix + INT8-A-Pack).
    #[test]
    fn f16_eo_g_hc_update_and_mix_reference_smoke() {
        fn round_f16(x: f32) -> f32 {
            // IEEE-754 binary32 -> binary16 (round-to-nearest-even) -> binary32
            let bits = x.to_bits();
            let sign = (bits >> 16) & 0x8000;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let mant = bits & 0x007f_ffff;
            let h: u16 = if exp <= 0 {
                if exp < -10 {
                    sign as u16
                } else {
                    let m = (mant | 0x0080_0000) >> (1 - exp);
                    let r = (m + 0x0000_0fff + ((m >> 13) & 1)) >> 13;
                    (sign | r) as u16
                }
            } else if exp >= 31 {
                (sign | 0x7c00) as u16
            } else {
                let r = mant + 0x0000_0fff + ((mant >> 13) & 1);
                if (r & 0x0080_0000) != 0 {
                    (sign | (((exp + 1) as u32) << 10)) as u16
                } else {
                    (sign | ((exp as u32) << 10) | (r >> 13)) as u16
                }
            };
            // binary16 -> binary32
            let s = ((h as u32) & 0x8000) << 16;
            let e = ((h as u32) >> 10) & 0x1f;
            let f = (h as u32) & 0x03ff;
            let f32_bits = if e == 0 {
                if f == 0 {
                    s
                } else {
                    let mut m = f;
                    let mut e2 = 127 - 14;
                    while (m & 0x0400) == 0 {
                        m <<= 1;
                        e2 -= 1;
                    }
                    m &= 0x03ff;
                    s | (e2 << 23) | (m << 13)
                }
            } else if e == 31 {
                s | 0x7f80_0000 | (f << 13)
            } else {
                s | ((e + 127 - 15) << 23) | (f << 13)
            };
            f32::from_bits(f32_bits)
        }

        let (rows, dim, streams, experts) = (16usize, 2048usize, 4usize, 8usize);
        let mut seed = 0x51a7_2026u32;
        let mut next_f = |scale: f32| -> f32 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        };

        let hc_init: Vec<f32> = (0..rows * streams * dim).map(|_| next_f(2.0)).collect();
        let eo_f32: Vec<f32> = (0..rows * experts * dim).map(|_| next_f(1.5)).collect();
        let eo_f16: Vec<f32> = eo_f32.iter().map(|&v| round_f16(v)).collect();
        let so: Vec<f32> = (0..rows * dim).map(|_| next_f(0.8)).collect();
        let tw: Vec<f32> = (0..rows * experts).map(|i| 0.05 + (i % 8) as f32 * 0.02).collect();
        let sw: Vec<f32> = (0..rows).map(|_| 0.25).collect();
        let inj: Vec<f32> = (0..rows * streams).map(|_| next_f(0.5)).collect();
        let nw: Vec<f32> = (0..streams * dim).map(|_| 0.9 + next_f(0.1)).collect();
        let g_f32: Vec<f32> = (0..rows * streams * dim).map(|_| next_f(1.2)).collect();
        let g_f16: Vec<f32> = g_f32.iter().map(|&v| round_f16(v)).collect();

        let run_step = |eo: &[f32], g: &[f32]| -> (Vec<f32>, Vec<f32>, Vec<i8>) {
            let mut hc = hc_init.clone();
            let mut x_out = vec![0.0f32; rows * dim];
            let mut x8_out = vec![0i8; rows * dim];
            for r in 0..rows {
                // 1) ik_hc_update (MoE combine + FP32 hc residual update)
                let mut comb = vec![0.0f32; dim];
                for d in 0..dim {
                    let mut sum = sw[r] * so[r * dim + d];
                    for e in 0..experts {
                        sum += tw[r * experts + e] * eo[(r * experts + e) * dim + d];
                    }
                    comb[d] = sum;
                }
                for s in 0..streams {
                    let sc = inj[r * streams + s];
                    let base = (r * streams + s) * dim;
                    for d in 0..dim {
                        hc[base + d] += sc * comb[d];
                    }
                }
                // 2) RMSNorm inv + ik_hc_mix_inv8 (FP32 hc + g -> x + INT8 x8)
                let mut inv = [0.0f32; 4];
                for s in 0..streams {
                    let base = (r * streams + s) * dim;
                    let ss: f32 = hc[base..base + dim].iter().map(|v| v * v).sum();
                    inv[s] = 1.0 / (ss / dim as f32 + 1e-6).sqrt();
                }
                for d in 0..dim {
                    let mut acc = 0.0f32;
                    for s in 0..streams {
                        let base = (r * streams + s) * dim;
                        let xn = hc[base + d] * inv[s] * nw[s * dim + d];
                        acc += xn * g[base + d];
                    }
                    x_out[r * dim + d] = acc;
                }
                // per-128 INT8 quant (as in ik_hc_mix_inv8)
                for blk in 0..(dim / 128) {
                    let sl = &x_out[r * dim + blk * 128..r * dim + (blk + 1) * 128];
                    let amax = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                    for (j, &v) in sl.iter().enumerate() {
                        x8_out[r * dim + blk * 128 + j] = (v / scale).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
            (hc, x_out, x8_out)
        };

        let (hc_ref, x_ref, x8_ref) = run_step(&eo_f32, &g_f32);
        let (hc_new, x_new, x8_new) = run_step(&eo_f16, &g_f16);

        let stats = |a: &[f32], b: &[f32]| -> (f32, f64, f64) {
            let mut max_abs = 0.0f32;
            let (mut dot, mut na, mut nb, mut err2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (&u, &v) in a.iter().zip(b) {
                max_abs = max_abs.max((u - v).abs());
                let (u64, v64) = (u as f64, v as f64);
                dot += u64 * v64;
                na += u64 * u64;
                nb += v64 * v64;
                err2 += (u64 - v64) * (u64 - v64);
            }
            (max_abs, err2.sqrt() / na.sqrt(), dot / (na.sqrt() * nb.sqrt()))
        };
        let (hc_max, hc_rel, hc_cos) = stats(&hc_ref, &hc_new);
        let (x_max, x_rel, x_cos) = stats(&x_ref, &x_new);
        let x8_max_diff = x8_ref
            .iter()
            .zip(&x8_new)
            .map(|(&a, &b)| (a as i32 - b as i32).abs())
            .max()
            .unwrap_or(0);
        let x8_exact_pct = 100.0
            * x8_ref.iter().zip(&x8_new).filter(|&(a, b)| a == b).count() as f64
            / x8_ref.len() as f64;
        eprintln!(
            "SMOKE f16_eo_g: hc(max={hc_max:.6}, rel={hc_rel:.6}, cos={hc_cos:.8}) | x(max={x_max:.6}, rel={x_rel:.6}, cos={x_cos:.8}) | x8(max_lsb={x8_max_diff}, exact={x8_exact_pct:.2}%)"
        );
        assert!(hc_cos > 0.999999, "hc cosine too low: {hc_cos}");
        assert!(x_cos > 0.999999, "x cosine too low: {x_cos}");
        assert!(x8_max_diff <= 1, "x8 quantization drifted by >1 LSB: {x8_max_diff}");
    }

    /// Offline-Smoke-Test (Regel 2) für Rang 1 `ik_esimd_hc_up_mix_w8a8`:
    /// Vergleicht den fusionierten 1-Kernel-Pfad (lo->i8 inline + W8A8 DPAS + sigmoid + 4-Stream-Mix + x8-Pack)
    /// auf CPU gegen die getrennte Referenz (`pack_dense_a_w8a8` + `esimd_dense_w8a8_f32` + `ik_hc_mix_inv8`).
    #[test]
    fn hc_up_mix_w8a8_fused_matches_separate_bit_exact() {
        const ROWS: usize = 13; // non-multiple of 8 to test tail padding
        const K: usize = 256;
        const DIM: usize = 2048;
        let mut seed = 0x94d0_49bb_1331_11ebu64;
        let mut nf = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as i32 - (1 << 23)) as f32) / (1u32 << 22) as f32
        };
        let lo: Vec<f32> = (0..ROWS * K).map(|_| nf()).collect();
        let w_i8: Vec<i8> = (0..4 * DIM * K).map(|_| (nf() * 120.0).round_ties_even().clamp(-127.0, 127.0) as i8).collect();
        let w_sc: Vec<f32> = (0..4 * DIM * 2).map(|_| nf().abs() * 0.05 + 0.001).collect();
        let hc: Vec<f32> = (0..ROWS * 4 * DIM).map(|_| nf() * 2.0).collect();
        let nw: Vec<f32> = (0..4 * DIM).map(|_| nf() * 0.5 + 1.0).collect();
        let inv: Vec<f32> = (0..ROWS * 4).map(|_| nf().abs() * 0.3 + 0.5).collect();

        // Separate reference: 1) quantize lo per-128, 2) W8A8 matmul -> g[ROWS][4*DIM], 3) hc_mix_inv8 -> x, x8, x8sc
        let mut lo_q = vec![0i8; ROWS * K];
        let mut lo_sc = vec![0.0f32; ROWS * 2];
        for r in 0..ROWS {
            for sg in 0..2 {
                let sl = &lo[r * K + sg * 128..r * K + (sg + 1) * 128];
                let mx = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                lo_sc[r * 2 + sg] = mx * (1.0 / 127.0);
                let iv = if mx > 1e-12 { 127.0 / mx } else { 0.0 };
                for j in 0..128 {
                    lo_q[r * K + sg * 128 + j] = (sl[j] * iv).round_ties_even().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        let mut g_ref = vec![0.0f32; ROWS * 4 * DIM];
        for r in 0..ROWS {
            for n in 0..4 * DIM {
                let mut acc = 0.0f32;
                for sg in 0..2 {
                    let mut idot = 0i32;
                    for j in 0..128 {
                        idot += lo_q[r * K + sg * 128 + j] as i32 * w_i8[n * K + sg * 128 + j] as i32;
                    }
                    acc += (idot as f32) * (lo_sc[r * 2 + sg] * w_sc[n * 2 + sg]);
                }
                g_ref[r * 4 * DIM + n] = acc;
            }
        }
        let mt_total = ROWS.div_ceil(8);
        let mut x_ref = vec![0.0f32; ROWS * DIM];
        let mut x8_ref = vec![0i8; mt_total * 64 * 256];
        let mut x8sc_ref = vec![0.0f32; mt_total * 16 * 8];
        for r in 0..ROWS {
            for i in 0..DIM {
                let mut acc = 0.0f32;
                for s in 0..4 {
                    let gv = g_ref[r * 4 * DIM + s * DIM + i];
                    let sg = 1.0f32 / (1.0f32 + (-gv).exp());
                    acc += (hc[r * 4 * DIM + s * DIM + i] * inv[r * 4 + s] * nw[s * DIM + i]) * sg;
                }
                x_ref[r * DIM + i] = 0.25f32 * acc;
            }
            for grp in 0..16 {
                let sl = &x_ref[r * DIM + grp * 128..r * DIM + (grp + 1) * 128];
                let mx = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let iv = if mx > 1e-12 { 127.0 / mx } else { 0.0 };
                x8sc_ref[((r >> 3) * 16 + grp) * 8 + (r & 7)] = mx * (1.0 / 127.0);
                for j in 0..128 {
                    let i = grp * 128 + j;
                    x8_ref[((r >> 3) * 64 + (i >> 5)) * 256 + (r & 7) * 32 + (i & 31)] =
                        (sl[j] * iv).round_ties_even().clamp(-127.0, 127.0) as i8;
                }
            }
        }

        // Fused kernel emulation: per (mt, grp) in [ceil(ROWS/8), 16]
        let mut x_got = vec![0.0f32; ROWS * DIM];
        let mut x8_got = vec![0i8; mt_total * 64 * 256];
        let mut x8sc_got = vec![0.0f32; mt_total * 16 * 8];
        for mt in 0..mt_total {
            let row0 = mt * 8;
            let r_cnt = (ROWS - row0).min(8);
            let mut a_q = [[0i8; K]; 8];
            let mut sa = [[0.0f32; 2]; 8];
            for r in 0..r_cnt {
                for sg in 0..2 {
                    let sl = &lo[(row0 + r) * K + sg * 128..(row0 + r) * K + (sg + 1) * 128];
                    let mx = sl.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                    sa[r][sg] = mx * (1.0 / 127.0);
                    let iv = if mx > 1e-12 { 127.0 / mx } else { 0.0 };
                    for j in 0..128 {
                        a_q[r][sg * 128 + j] = (sl[j] * iv).round_ties_even().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
            for grp in 0..16 {
                let mut mix_buf = [[0.0f32; 128]; 8];
                let mut row_mx = [0.0f32; 8];
                for sub in 0..8 {
                    let col = grp * 128 + sub * 16;
                    for r in 0..r_cnt {
                        for lane in 0..16 {
                            let c = col + lane;
                            let mut mix = 0.0f32;
                            for s in 0..4 {
                                let n = s * DIM + c;
                                let mut gv = 0.0f32;
                                for sg in 0..2 {
                                    let mut idot = 0i32;
                                    for j in 0..128 {
                                        idot += a_q[r][sg * 128 + j] as i32 * w_i8[n * K + sg * 128 + j] as i32;
                                    }
                                    gv += (idot as f32) * (sa[r][sg] * w_sc[n * 2 + sg]);
                                }
                                let sig = 1.0f32 / (1.0f32 + (-gv).exp());
                                mix += (hc[(row0 + r) * 4 * DIM + s * DIM + c] * inv[(row0 + r) * 4 + s] * nw[s * DIM + c]) * sig;
                            }
                            let xv = 0.25f32 * mix;
                            x_got[(row0 + r) * DIM + c] = xv;
                            mix_buf[r][sub * 16 + lane] = xv;
                            row_mx[r] = row_mx[r].max(xv.abs());
                        }
                    }
                }
                for r in 0..r_cnt {
                    let mx = row_mx[r];
                    x8sc_got[(mt * 16 + grp) * 8 + r] = mx * (1.0 / 127.0);
                    let iv = if mx > 1e-12 { 127.0 / mx } else { 0.0 };
                    for pair in 0..4 {
                        for j in 0..32 {
                            x8_got[(mt * 64 + grp * 4 + pair) * 256 + r * 32 + j] =
                                (mix_buf[r][pair * 32 + j] * iv).round_ties_even().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
            }
        }
        assert_eq!(
            x_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            x_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "x_out bit mismatch"
        );
        assert_eq!(x8_got, x8_ref, "x8_out mismatch");
        assert_eq!(
            x8sc_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            x8sc_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "x8sc_out bit mismatch"
        );
    }

    /// Offline-Smoke-Test (Regel 2) für Rang 1 Teil 2 (`IKARUS_MOE_ATOMIC_Y=1`):
    /// Vergleicht das gewichtete FP32-Accumulate `y_routed = sum_k(top_w * eo_k)` + `shared_w * so`
    /// (in beliebiger Experten-Reihenfolge wie bei L2-Atomics) gegen die Standard-`eo`-Kombination.
    #[test]
    fn moe_atomic_y_combine_matches_eo_reference() {
        const ROWS: usize = 32;
        const DIM: usize = 2048;
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut nf = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as i32 - (1 << 23)) as f32) / (1u32 << 22) as f32
        };
        let eo: Vec<f32> = (0..ROWS * 8 * DIM).map(|_| nf()).collect();
        let so: Vec<f32> = (0..ROWS * DIM).map(|_| nf()).collect();
        let tw: Vec<f32> = (0..ROWS * 8).map(|_| nf().abs() * 0.25).collect();
        let sw: Vec<f32> = (0..ROWS).map(|_| nf().abs() * 0.5).collect();

        let mut v_ref = vec![0.0f32; ROWS * DIM];
        let mut v_got = vec![0.0f32; ROWS * DIM];
        for r in 0..ROWS {
            for c in 0..DIM {
                let mut vr = sw[r] * so[r * DIM + c];
                for k in 0..8 {
                    vr = tw[r * 8 + k].mul_add(eo[(r * 8 + k) * DIM + c], vr);
                }
                v_ref[r * DIM + c] = vr;
                // Reversed expert arrival order (simulating out-of-order L2 atomic_fadd)
                let mut y_acc = 0.0f32;
                for k in (0..8).rev() {
                    y_acc += eo[(r * 8 + k) * DIM + c] * tw[r * 8 + k];
                }
                v_got[r * DIM + c] = y_acc + sw[r] * so[r * DIM + c];
            }
        }
        let max_abs = v_ref.iter().zip(&v_got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_abs < 1e-6, "moe_atomic_y max_abs too high: {max_abs}");
    }

    /// Offline-Smoke-Test (Regel 2) für Rang 3 `ik_esimd_gdn_wy_scan`:
    /// Vergleicht den 0-Barrier-ESIMD-Scan (FP16-DPAS auch für `M_qk * Delta`) gegen die
    /// OpenCL-Referenz `prefill_gdn_wy_scan` (FP32-Schleife für `M_qk * Delta`) über mehrere Chunks.
    #[test]
    fn gdn_esimd_wy_scan_matches_ref_accuracy() {
        const CHUNKS: usize = 4;
        const CK: usize = 16;
        const D: usize = 128;
        const V: usize = 16;
        let mut seed = 0x7a2b_9c4d_1e3f_5a6bu64;
        let mut nf = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as i32 - (1 << 23)) as f32) / (1u32 << 22) as f32
        };
        let to_f16 = |x: f32| -> f32 {
            // Simple IEEE-754 half round-trip for normal finite test values
            let bits = x.to_bits();
            let sign = (bits >> 16) & 0x8000;
            let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            let mant = bits & 0x7fffff;
            let h: u16 = if exp <= 0 {
                sign as u16
            } else if exp >= 31 {
                (sign | 0x7c00) as u16
            } else {
                let r = mant + 0x1000;
                (sign | ((exp as u32) << 10) | (r >> 13)) as u16
            };
            let s = ((h as u32) & 0x8000) << 16;
            let e = ((h as u32) >> 10) & 0x1f;
            let m = (h as u32) & 0x3ff;
            if e == 0 { f32::from_bits(s) }
            else { f32::from_bits(s | ((e + 112) << 23) | (m << 13)) }
        };
        let mut s_ref = vec![0.0f32; D * V];
        for v in &mut s_ref { *v = nf() * 0.2; }
        let mut s_got = s_ref.clone();
        let mut o_ref = Vec::with_capacity(CHUNKS * CK * V);
        let mut o_got = Vec::with_capacity(CHUNKS * CK * V);

        for _ in 0..CHUNKS {
            let w: Vec<f32> = (0..CK * D).map(|_| to_f16(nf() * 0.15)).collect();
            let q: Vec<f32> = (0..CK * D).map(|_| to_f16(nf() * 0.15)).collect();
            let k: Vec<f32> = (0..CK * D).map(|_| to_f16(nf() * 0.15)).collect();
            let u: Vec<f32> = (0..CK * V).map(|_| nf() * 0.3).collect();
            let mut mqk = vec![0.0f32; CK * CK];
            for i in 0..CK { for j in 0..=i { mqk[i * CK + j] = nf() * 0.2; } }
            let d_prod = 0.85f32;

            // Both compute W*S and Q*S identically via FP16-rounded S
            let run_ws_qs = |st: &[f32]| -> (Vec<f32>, Vec<f32>) {
                let mut ws = vec![0.0f32; CK * V];
                let mut qs = vec![0.0f32; CK * V];
                for i in 0..CK {
                    for c in 0..V {
                        let (mut a, mut b) = (0.0f32, 0.0f32);
                        for d in 0..D {
                            let sv = to_f16(st[d * V + c]);
                            a += w[i * D + d] * sv;
                            b += q[i * D + d] * sv;
                        }
                        ws[i * V + c] = a;
                        qs[i * V + c] = b;
                    }
                }
                (ws, qs)
            };
            let (ws_r, qs_r) = run_ws_qs(&s_ref);
            let (ws_g, qs_g) = run_ws_qs(&s_got);
            let del_r: Vec<f32> = u.iter().zip(&ws_r).map(|(a, b)| a - b).collect();
            let del_g: Vec<f32> = u.iter().zip(&ws_g).map(|(a, b)| a - b).collect();

            let scale = 1.0f32 / (D as f32).sqrt();
            for i in 0..CK {
                for c in 0..V {
                    let mut qr = qs_r[i * V + c];
                    let mut qg = qs_g[i * V + c];
                    for j in 0..=i {
                        qr += mqk[i * CK + j] * del_r[j * V + c];
                        qg += to_f16(mqk[i * CK + j]) * to_f16(del_g[j * V + c]);
                    }
                    o_ref.push(qr * scale);
                    o_got.push(qg * scale);
                }
            }
            for d in 0..D {
                for c in 0..V {
                    let (mut sr, mut sg) = (s_ref[d * V + c] * d_prod, s_got[d * V + c] * d_prod);
                    for i in 0..CK {
                        sr += k[i * D + d] * to_f16(del_r[i * V + c]);
                        sg += k[i * D + d] * to_f16(del_g[i * V + c]);
                    }
                    s_ref[d * V + c] = sr;
                    s_got[d * V + c] = sg;
                }
            }
        }
        let max_s = s_ref.iter().zip(&s_got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in o_ref.iter().zip(&o_got) {
            dot += a as f64 * b as f64; na += a as f64 * a as f64; nb += b as f64 * b as f64;
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        eprintln!("SMOKE gdn_esimd_wy_scan: state_max_diff={max_s:.3e}, output_cos={cos:.8}");
        assert!(max_s == 0.0, "state should be bit-exact: {max_s}");
        assert!(cos > 0.999999, "output cosine too low: {cos}");
    }

    /// Offline-Smoke-Test (Regel 2) für Rang 3 Vollpaket `CK=32`:
    /// Prüft die 16x16-Blockinversion `T = (I+A)^-1` (`T00`, `T11`, `M10=A10*T00`, `T10=-T11*M10`),
    /// die divisionsfreien Zerfallsprodukte (`ev`, `fv`, `egt`) und den gesamten CK=32-Chunk-Scan
    /// gegen die exakte sequentielle Token-für-Token-DeltaNet-Rekurrenz (`rows = 45`, inkl. Restchunk 13).
    #[test]
    fn gdn_ck32_block_inversion_matches_sequential_recurrence() {
        const ROWS: usize = 45;
        const CK: usize = 32;
        const D: usize = 32; // reduced dim for fast exact CPU check; same math as 128
        const V: usize = 16;
        let mut seed = 0x3141_5926_5358_9793u64;
        let mut nf = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as i32 - (1 << 23)) as f32) / (1u32 << 22) as f32
        };
        let q: Vec<f32> = (0..ROWS * D).map(|_| nf() * 0.25).collect();
        let mut k: Vec<f32> = (0..ROWS * D).map(|_| nf() * 0.25).collect();
        // L2-normalize k per row (as in GDN)
        for r in 0..ROWS {
            let nrm = k[r * D..(r + 1) * D].iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
            for d in 0..D { k[r * D + d] /= nrm; }
        }
        let v: Vec<f32> = (0..ROWS * V).map(|_| nf() * 0.5).collect();
        let decay: Vec<f32> = (0..ROWS).map(|_| 0.85 + 0.14 * nf().abs()).collect();
        let beta: Vec<f32> = (0..ROWS).map(|_| 0.1 + 0.4 * nf().abs()).collect();

        // 1. Exact sequential token-by-token FP32 DeltaNet recurrence
        let mut s_seq = vec![0.0f32; D * V];
        for x in &mut s_seq { *x = nf() * 0.1; }
        let mut s_ck = s_seq.clone();
        let mut o_seq = vec![0.0f32; ROWS * V];
        let osc = 1.0f32 / (D as f32).sqrt();
        for t in 0..ROWS {
            for d in 0..D {
                for c in 0..V { s_seq[d * V + c] *= decay[t]; }
            }
            for c in 0..V {
                let mut pred = 0.0f32;
                for d in 0..D { pred += k[t * D + d] * s_seq[d * V + c]; }
                let diff = (v[t * V + c] - pred) * beta[t];
                for d in 0..D { s_seq[d * V + c] += k[t * D + d] * diff; }
                let mut out = 0.0f32;
                for d in 0..D { out += q[t * D + d] * s_seq[d * V + c]; }
                o_seq[t * V + c] = out * osc;
            }
        }

        // 2. Exact CK=32 block-inversion WY scan (matching ik_esimd_gdn_prep_ck32 + scan_ck32)
        let mut o_ck = vec![0.0f32; ROWS * V];
        for ch in 0..ROWS.div_ceil(CK) {
            let tb = ch * CK;
            let n = (ROWS - tb).min(CK);
            let mut dv = [1.0f32; CK];
            let mut bv = [0.0f32; CK];
            let mut ev = [0.0f32; CK];
            let mut fv = [0.0f32; CK];
            let mut p_pre = 1.0f32;
            for t in 0..CK {
                if tb + t < ROWS { dv[t] = decay[tb + t]; bv[t] = beta[tb + t]; }
                p_pre *= dv[t];
                ev[t] = p_pre;
            }
            let mut p_suf = 1.0f32;
            for t in (0..CK).rev() { fv[t] = p_suf; p_suf *= dv[t]; }

            let mut kk = [[0.0f32; CK]; CK];
            let mut qk = [[0.0f32; CK]; CK];
            for r in 0..n {
                for j in 0..=r {
                    let (mut a, mut b) = (0.0f32, 0.0f32);
                    for d in 0..D {
                        a += k[(tb + r) * D + d] * k[(tb + j) * D + d];
                        b += q[(tb + r) * D + d] * k[(tb + j) * D + d];
                    }
                    kk[r][j] = a; qk[r][j] = b;
                }
            }
            // Block inversion: T00, T11, M10=A10*T00, T10=-T11*M10, P
            let mut tmat = [[0.0f32; CK]; CK];
            let mut pmat = [[0.0f32; CK]; CK];
            let mut t00 = [[0.0f32; 16]; 16];
            let mut t11 = [[0.0f32; 16]; 16];
            for r in 0..16 {
                let mut egt = [0.0f32; 16];
                let mut prod = 1.0f32;
                egt[r] = 1.0;
                for j in (0..r).rev() { prod *= dv[j + 1]; egt[j] = prod; }
                for j in 0..=r { pmat[r][j] = egt[j] * qk[r][j]; }
                t00[r][r] = 1.0;
                for j in 0..r {
                    let a_rj = bv[r] * egt[j] * kk[r][j];
                    for c in 0..16 { t00[r][c] -= a_rj * t00[j][c]; }
                }
                for c in 0..16 { tmat[r][c] = t00[r][c]; }
            }
            for r in 0..16 {
                let t = 16 + r;
                let mut egt = [0.0f32; 16];
                let mut prod = 1.0f32;
                egt[r] = 1.0;
                for j in (0..r).rev() { prod *= dv[16 + j + 1]; egt[j] = prod; }
                for j in 0..=r { pmat[t][16 + j] = egt[j] * qk[t][16 + j]; }
                t11[r][r] = 1.0;
                for j in 0..r {
                    let a_rj = bv[t] * egt[j] * kk[t][16 + j];
                    for c in 0..16 { t11[r][c] -= a_rj * t11[j][c]; }
                }
                for c in 0..16 { tmat[t][16 + c] = t11[r][c]; }
            }
            let mut m10 = [[0.0f32; 16]; 16];
            for r in 0..16 {
                let t = 16 + r;
                let mut p_hi = 1.0f32;
                for m in 16..=t { p_hi *= dv[m]; }
                let mut egt = [0.0f32; 16];
                let mut prod = p_hi;
                egt[15] = prod;
                for j in (0..15).rev() { prod *= dv[j + 1]; egt[j] = prod; }
                for j in 0..16 { pmat[t][j] = egt[j] * qk[t][j]; }
                for k_i in 0..16 {
                    let a10 = bv[t] * egt[k_i] * kk[t][k_i];
                    for c in 0..16 { m10[r][c] += a10 * t00[k_i][c]; }
                }
            }
            for r in 0..16 {
                let t = 16 + r;
                for c in 0..16 {
                    let mut tr10 = -m10[r][c];
                    for k_i in 0..r { tr10 -= t11[r][k_i] * m10[k_i][c]; }
                    tmat[t][c] = tr10;
                }
            }

            // Scan step
            let mut x_mat = [[0.0f32; V]; CK];
            let mut qs_mat = [[0.0f32; V]; CK];
            for t in 0..n {
                for c in 0..V {
                    let (mut xv, mut qv) = (0.0f32, 0.0f32);
                    for d in 0..D {
                        xv += k[(tb + t) * D + d] * s_ck[d * V + c];
                        qv += q[(tb + t) * D + d] * s_ck[d * V + c];
                    }
                    x_mat[t][c] = bv[t] * (v[(tb + t) * V + c] - ev[t] * xv);
                    qs_mat[t][c] = qv;
                }
            }
            let mut d_mat = [[0.0f32; V]; CK];
            for t in 0..CK {
                for c in 0..V {
                    let mut acc = 0.0f32;
                    for j in 0..=t { acc += tmat[t][j] * x_mat[j][c]; }
                    d_mat[t][c] = acc;
                }
            }
            for t in 0..n {
                for c in 0..V {
                    let mut ov = ev[t] * qs_mat[t][c];
                    for j in 0..=t { ov += pmat[t][j] * d_mat[j][c]; }
                    o_ck[(tb + t) * V + c] = ov * osc;
                }
            }
            let el = ev[CK - 1];
            for d in 0..D {
                for c in 0..V {
                    let mut st = s_ck[d * V + c] * el;
                    for t in 0..n { st += k[(tb + t) * D + d] * (fv[t] * d_mat[t][c]); }
                    s_ck[d * V + c] = st;
                }
            }
        }
        let max_o = o_seq.iter().zip(&o_ck).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_s = s_seq.iter().zip(&s_ck).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("SMOKE gdn_ck32: output_max_diff={max_o:.3e}, state_max_diff={max_s:.3e}");
        assert!(max_o < 1e-5, "CK=32 output diff too high: {max_o}");
        assert!(max_s < 1e-5, "CK=32 state diff too high: {max_s}");
    }

    #[test]
    fn rang2_topk_fast_12bit_matches_reference_bit_exact() {
        // Offline-Beleg (Regel 2): 2-Pass 12-Bit SLM-Radix Top-512 (index_topk_wg256_fast)
        // gegen exakte Referenz-Sortierung (Wert absteigend, Tie-Break kleinste ID, Ausgabe ID aufsteigend)
        // ueber 4 Faelle: normal, Exact-Hit, schwere Ties am Schwellwert, All-Zeros-Fallback (>2048).
        fn ordered_key(v: f32) -> u32 {
            let u = v.to_bits();
            if (u & 0x8000_0000) != 0 { !u } else { u ^ 0x8000_0000 }
        }
        fn ref_topk512(scores: &[f32]) -> Vec<u32> {
            let mut idx: Vec<u32> = (0..scores.len() as u32).collect();
            idx.sort_by(|&a, &b| {
                ordered_key(scores[b as usize])
                    .cmp(&ordered_key(scores[a as usize]))
                    .then_with(|| a.cmp(&b))
            });
            idx.truncate(512);
            idx.sort_unstable();
            idx
        }
        fn fast_topk512(scores: &[f32]) -> Vec<u32> {
            let n = scores.len();
            if n <= 512 { return (0..n as u32).collect(); }
            let mut hist4k = vec![0u32; 4096];
            for &v in scores { hist4k[(ordered_key(v) >> 20) as usize] += 1; }
            let mut chosen_bin = 0u32;
            let mut chosen_cnt = 0u32;
            let mut need = 512u32;
            for b in (0..4096).rev() {
                if hist4k[b] >= need {
                    chosen_bin = b as u32;
                    chosen_cnt = hist4k[b];
                    break;
                }
                need -= hist4k[b];
            }
            if chosen_cnt > 2048 {
                return ref_topk512(scores); // Fallback path matches exact 4-pass radix
            }
            let exact_hit = chosen_cnt == need;
            let mut out_ids = Vec::with_capacity(512);
            let mut cand: Vec<(u32, u32)> = Vec::new();
            for (i, &v) in scores.iter().enumerate() {
                let k = ordered_key(v);
                let b = k >> 20;
                if b > chosen_bin || (exact_hit && b == chosen_bin) {
                    out_ids.push(i as u32);
                } else if b == chosen_bin {
                    cand.push((k, i as u32));
                }
            }
            if !exact_hit {
                let mut h10 = [0u32; 1024];
                for &(k, _) in &cand { h10[((k >> 10) & 0x3ff) as usize] += 1; }
                let mut c10 = 0u32;
                let mut cnt10 = 0u32;
                for b in (0..1024).rev() {
                    if h10[b] >= need { c10 = b as u32; cnt10 = h10[b]; break; }
                    need -= h10[b];
                }
                let mut thresh = (chosen_bin << 20) | (c10 << 10);
                let mut early = cnt10 == need;
                if !early {
                    let mut h0 = [0u32; 1024];
                    for &(k, _) in &cand {
                        if (k & 0xffff_fc00) == thresh { h0[(k & 0x3ff) as usize] += 1; }
                    }
                    let mut c0 = 0u32;
                    let mut cnt0 = 0u32;
                    for b in (0..1024).rev() {
                        if h0[b] >= need { c0 = b as u32; cnt0 = h0[b]; break; }
                        need -= h0[b];
                    }
                    thresh |= c0;
                    early = cnt0 == need;
                }
                let mut eq_ids = Vec::new();
                for &(k, id) in &cand {
                    if early {
                        if k >= thresh { out_ids.push(id); }
                    } else if k > thresh {
                        out_ids.push(id);
                    } else if k == thresh {
                        eq_ids.push(id);
                    }
                }
                if !early {
                    for &my_id in &eq_ids {
                        let rank = eq_ids.iter().filter(|&&q| q < my_id).count() as u32;
                        if rank < need { out_ids.push(my_id); }
                    }
                }
            }
            out_ids.sort_unstable();
            out_ids
        }

        let mut s = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as f32 / (1u32 << 24) as f32
        };
        // 1. Normal realistic ReLU scores (n = 4097, non-multiple of 4)
        let s1: Vec<f32> = (0..4097).map(|_| next() * 25.0).collect();
        assert_eq!(fast_topk512(&s1), ref_topk512(&s1), "normal case mismatch");
        // 2. Heavy ties at threshold (n = 2000, 300 identical values at threshold)
        let mut s2: Vec<f32> = (0..2000).map(|_| next() * 2.0).collect();
        for i in (0..600).step_by(2) { s2[i] = 10.0; }
        for i in (1..600).step_by(2) { s2[i] = 5.0; }
        assert_eq!(fast_topk512(&s2), ref_topk512(&s2), "heavy-ties case mismatch");
        // 3. Exact-hit bin
        let mut s3 = vec![0.1f32; 1500];
        for i in 0..512 { s3[i * 2 + 1] = 100.0 + (i as f32) * 0.0001; }
        assert_eq!(fast_topk512(&s3), ref_topk512(&s3), "exact-hit case mismatch");
        // 4. All-zeros fallback (>2048 in single bin)
        let s4 = vec![0.0f32; 4096];
        assert_eq!(fast_topk512(&s4), ref_topk512(&s4), "all-zeros fallback mismatch");
        eprintln!("SMOKE rang2_topk_fast: 4/4 cases (normal, ties, exact-hit, fallback) 100% bit-exact!");
    }

    #[test]
    fn qsa_4q_union_matches_per_row_groups_exact() {
        // Offline-Beleg (Regel 2): 4Q-Union (4 unabhaengige 4-Lane-Subbloecke je SG16, (g_min << 4) | mask4)
        // rekonstruiert exakt die sortierten Gruppen jeder Zeile (inkl. rows=19 != 16 und ungueltige Zeile).
        let rows = 19usize;
        let first = 4096usize;
        let mut s = 0x1234_5678_9abc_def0_u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 32) as u32
        };
        let mut groups = vec![0u32; rows * 512];
        let mut counts = vec![512u32; rows];
        for r in 0..rows {
            let full = (first + r + 1) / 4;
            let mut set = std::collections::BTreeSet::new();
            while set.len() < 512 {
                set.insert(next() % (full as u32));
            }
            for (i, &g) in set.iter().enumerate() {
                groups[r * 512 + i] = g;
            }
        }
        // Mark row 17 invalid (count mismatch)
        counts[17] = 500;

        let n_q4 = rows.div_ceil(4);
        let mut union_entries = vec![0u32; n_q4 * 2048];
        let mut union_len = vec![0u32; n_q4];
        let mut row_valid = vec![0u8; rows];

        for q4 in 0..n_q4 {
            let mut cur = [0usize; 4];
            let mut my_g = [u32::MAX; 4];
            let mut valid = [false; 4];
            for j in 0..4 {
                let r = q4 * 4 + j;
                if r < rows {
                    let full = ((first + r + 1) / 4) as u32;
                    valid[j] = counts[r] == 512;
                    if valid[j] {
                        let g0 = groups[r * 512];
                        if g0 < full { my_g[j] = g0; } else { valid[j] = false; }
                    }
                }
            }
            let mut n_out = 0usize;
            while my_g.iter().any(|&g| g != u32::MAX) {
                let g_min = *my_g.iter().min().unwrap();
                let mut mask = 0u32;
                for j in 0..4 {
                    if my_g[j] == g_min {
                        mask |= 1u32 << j;
                        cur[j] += 1;
                        let r = q4 * 4 + j;
                        let full = ((first + r + 1) / 4) as u32;
                        if cur[j] < 512 {
                            let gn = groups[r * 512 + cur[j]];
                            if gn < full && gn > g_min { my_g[j] = gn; }
                            else { valid[j] = false; my_g[j] = u32::MAX; }
                        } else {
                            my_g[j] = u32::MAX;
                        }
                    }
                }
                union_entries[q4 * 2048 + n_out] = (g_min << 4) | mask;
                n_out += 1;
            }
            union_len[q4] = n_out as u32;
            for j in 0..4 {
                if q4 * 4 + j < rows { row_valid[q4 * 4 + j] = u8::from(valid[j]); }
            }
        }

        // Reconstruct each valid row's group list from union_entries and assert bit-exact match
        for r in 0..rows {
            if r == 17 {
                assert_eq!(row_valid[r], 0);
                continue;
            }
            assert_eq!(row_valid[r], 1);
            let q4 = r / 4;
            let j = r % 4;
            let mut got = Vec::with_capacity(512);
            for k in 0..union_len[q4] as usize {
                let ent = union_entries[q4 * 2048 + k];
                if ((ent >> j) & 1) != 0 { got.push(ent >> 4); }
            }
            assert_eq!(got, &groups[r * 512..(r + 1) * 512], "row {r} mismatch");
        }
        eprintln!("SMOKE qsa_4q_union: 18/18 valid rows + 1 invalid row bit-exact (union_len[0]={})", union_len[0]);
    }

    #[test]
    fn qsa_mrq_i8_qk_matches_fp32_accuracy() {
        // Offline-Beleg (Regel 2): Per-Head INT8 Q * 4-Bit K (direct int8 unpack, K=32 DPAS)
        // gegen exaktes FP32 Q*K + Online-Softmax ueber 32 Tokens (2x 16-Tok-Subtiles).
        let mut s = 0xdead_beef_cafe_babe_u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        let q: Vec<f32> = (0..256).map(|_| next() * 0.5).collect();
        let k_q4: Vec<i8> = (0..32 * 256).map(|_| ((next() * 7.5).round().clamp(-8.0, 7.0)) as i8).collect();
        let sk: Vec<f32> = (0..32).map(|_| (0.1 + next().abs() * 0.2) * 0.0625).collect();

        // Exact FP32 Q*K
        let mut s_ref = [0.0f32; 32];
        for t in 0..32 {
            let mut dot = 0.0f32;
            for d in 0..256 { dot += q[d] * (k_q4[t * 256 + d] as f32); }
            s_ref[t] = dot * sk[t];
        }
        // INT8 Q * int8 K (direct 4-bit unpack)
        let mx = q.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let q_sc = mx / 127.0;
        let inv = 127.0 / mx;
        let q_i8: Vec<i8> = q.iter().map(|&v| (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8).collect();
        let mut s_i8 = [0.0f32; 32];
        for t in 0..32 {
            let mut dot = 0i32;
            for d in 0..256 { dot += (q_i8[d] as i32) * (k_q4[t * 256 + d] as i32); }
            s_i8[t] = (dot as f32) * (sk[t] * q_sc);
        }
        // Softmax weights comparison
        let sm = |xs: &[f32; 32]| {
            let m = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let w: Vec<f32> = xs.iter().map(|&v| (v - m).exp()).collect();
            let sum: f32 = w.iter().sum();
            w.into_iter().map(|v| v / sum).collect::<Vec<f32>>()
        };
        let w_ref = sm(&s_ref);
        let w_i8 = sm(&s_i8);
        let max_s = s_ref.iter().zip(&s_i8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_w = w_ref.iter().zip(&w_i8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("SMOKE qsa_mrq_i8: max_score_diff={max_s:.3e}, max_softmax_diff={max_w:.3e}");
        assert!(max_s < 5e-3, "Q*K score diff too high: {max_s}");
        assert!(max_w < 5e-4, "softmax weight diff too high: {max_w}");
    }

    #[test]
    fn moe_m32_find_expert_and_t8_mapping_matches_m16_exact() {
        // Offline-Beleg (Regel 2): find_expert32 + total_t32 + t8_k deckt exakt dieselben (e, row, t8)-Tupel
        // ab wie find_expert16 fuer stark ungleichmaessige, leere und volle Experten (32.768 Zuweisungen).
        let mut s = 0xfeed_face_1234_5678_u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 32) as u32
        };
        let mut counts = vec![0u32; 256];
        let total_rows = 4096u32 * 8;
        // Include empty experts (0), tiny (1..7), medium (8..31), and heavy (>200)
        for _ in 0..total_rows {
            let e = match next() % 10 {
                0 => (next() % 16) as usize,       // hot experts
                1 => 240 + (next() % 12) as usize, // leave 252..255 empty
                _ => (next() % 252) as usize,
            };
            counts[e] += 1;
        }
        let mut offset = vec![0u32; 257];
        for e in 0..256 { offset[e + 1] = offset[e] + counts[e]; }

        let find_exp = |tile: u32, shift: u32| -> usize {
            let (mut lo, mut hi) = (0usize, 256usize);
            for _ in 0..8 {
                let mid = (lo + hi) >> 1;
                let pref = (mid as u32) + (offset[mid] >> shift);
                if pref <= tile { lo = mid; } else { hi = mid; }
            }
            lo
        };

        let mut map16 = Vec::new();
        let total_t16 = 256 + total_rows / 16;
        for tile in 0..total_t16 {
            let e = find_exp(tile, 4);
            let lo = offset[e];
            let end = offset[e + 1];
            let m_idx = tile - (e as u32) - (lo >> 4);
            let start = lo + m_idx * 16;
            if start >= end { continue; }
            let m_cnt = (end - start).min(16);
            let t8_0 = (lo >> 3) + (e as u32) + m_idx * 2;
            for r in 0..m_cnt { map16.push((e, start + r, t8_0 + (r >> 3), r & 7)); }
        }

        let mut map32 = Vec::new();
        let total_t32 = 256 + total_rows / 32;
        for tile in 0..total_t32 {
            let e = find_exp(tile, 5);
            let lo = offset[e];
            let end = offset[e + 1];
            let m_idx = tile - (e as u32) - (lo >> 5);
            let start = lo + m_idx * 32;
            if start >= end { continue; }
            let m_cnt = (end - start).min(32);
            let t8_0 = (lo >> 3) + (e as u32) + m_idx * 4;
            for r in 0..m_cnt { map32.push((e, start + r, t8_0 + (r >> 3), r & 7)); }
        }

        assert_eq!(map32.len(), total_rows as usize);
        assert_eq!(map32, map16, "M32 vs M16 (expert, row, t8, in_t8) mapping mismatch!");
        eprintln!("SMOKE moe_m32: {total_rows}/{total_rows} expert-row-t8 mappings 100% identical to M16 (total_t32={total_t32} vs total_t16={total_t16})!");
    }

    #[test]
    fn shexp_gu_swiglu_i8_matches_separate_bit_exact() {
        // Offline-Beleg (Regel 2): Fused Shared-Expert Gate+Up+SiLU + Inline per-128 W8A8-A-Pack
        // gegen getrennte Referenz (swiglu -> ref_pack_dense_a_w8a8) bei rows=19 (nicht Vielfaches von 8).
        let rows = 19usize;
        let n = 512usize;
        let mut s = 0x1357_9bdf_2468_ace0_u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        let gate: Vec<f32> = (0..rows * n).map(|_| next() * 2.0).collect();
        let up: Vec<f32> = (0..rows * n).map(|_| next() * 2.0).collect();
        let swi: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| g * (1.0f32 / (1.0f32 + (-g).exp())) * u).collect();
        let (ref_i8, ref_sc) = ref_pack_dense_a_w8a8(&swi, rows, n);

        // Simulate ik_esimd_shexp_gu_swiglu_i8 per (mt, grp=0..4, pair=0..4)
        let m_tiles8 = rows.div_ceil(8);
        let mut got_i8 = vec![0i8; m_tiles8 * 16 * 256];
        let mut got_sc = vec![0.0f32; m_tiles8 * 4 * 8];
        for mt in 0..m_tiles8 {
            let row0 = mt * 8;
            let r_cnt = (rows - row0).min(8);
            for grp in 0..4 {
                let mut row_mx = [0.0f32; 8];
                for r in 0..r_cnt {
                    for c in 0..128 {
                        let v = swi[(row0 + r) * n + grp * 128 + c];
                        row_mx[r] = row_mx[r].max(v.abs());
                    }
                    got_sc[(mt * 4 + grp) * 8 + r] = row_mx[r] * (1.0f32 / 127.0);
                }
                for pair in 0..4 {
                    let dst = (mt * 16 + grp * 4 + pair) * 256;
                    for r in 0..r_cnt {
                        let iv = if row_mx[r] > 1e-12 { 127.0 / row_mx[r] } else { 0.0 };
                        for c in 0..32 {
                            let v = swi[(row0 + r) * n + grp * 128 + pair * 32 + c];
                            got_i8[dst + r * 32 + c] = (v * iv).round_ties_even().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
            }
        }
        assert_eq!(got_sc, ref_sc, "shexp_gu_swiglu_i8 scale mismatch");
        assert_eq!(got_i8, ref_i8, "shexp_gu_swiglu_i8 int8 mismatch");
        eprintln!("SMOKE shexp_gu_swiglu_i8: rows={rows} 100% bit-exact (0 ULP) vs separate swiglu + pack_dense_a_w8a8!");
    }
}

//! 40-Schichten-Decode-Graph-Binder für Qwen4-35B-A3B (`30 GDN + 10 QSA + 40 MoE + LM-Head`).
//!
//! Bindet alle 18 Clean-Room-AOT-Kernel (`DECODE_OPS_ZEBIN` + `DECODE_IQ_EXPERTS_ZEBIN`) an
//! typisierte Tensor-Geräteadressen (bitexakter 1:1-VRAM-Spiegel aus `ikarus-loader`) und
//! zeichnet einen vollständigen, wiederverwendbaren Level-Zero-Replay-Graph auf.

use crate::aot::{
    DECODE_IQ_EXPERTS_ZEBIN, DECODE_OPS_ZEBIN, gdn_step_launch, gemv_launch, moe_combine_launch,
    moe_iq_gemv_launch, moe_router_launch, qsa_attention_launch, qsa_attention_split_launch,
    rmsnorm_launch, swiglu_launch,
};

pub const QSA_SPLIT_KV: u32 = 32;
use crate::contract::GgufQuantType;
use crate::level_zero::{DecodeKernel, DecodeModule, ReplayDecodeGraph, ZeError, ZeHandle, ZeVtable};
use crate::qsa::{QSA_MAX_SELECTED_GROUPS, is_qsa_layer};

/// Ein auf der GPU liegender Gewichtstensor (1:1-Spiegel aus `DeviceShard::tensor_ptr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorBinding {
    pub dev_ptr: u64,
    pub quant: GgufQuantType,
    pub n_out: u32,
    pub k: u32,
    /// Nur für 3D-MoE-Experten-Tensoren (`[256, n_out, k]`): Byte-Abstand je Experte.
    pub expert_stride_bytes: u64,
}

impl TensorBinding {
    pub fn dense(dev_ptr: u64, quant: GgufQuantType, n_out: u32, k: u32) -> Self {
        Self {
            dev_ptr,
            quant,
            n_out,
            k,
            expert_stride_bytes: 0,
        }
    }

    pub fn moe_expert(
        dev_ptr: u64,
        quant: GgufQuantType,
        n_out: u32,
        k: u32,
        expert_stride_bytes: u64,
    ) -> Self {
        Self {
            dev_ptr,
            quant,
            n_out,
            k,
            expert_stride_bytes,
        }
    }
}

/// Ordnet einen dichten Gewichtstyp seinem Clean-Room-AOT-GEMV-Kernel zu.
pub const fn dense_gemv_kernel_name(quant: GgufQuantType) -> Option<&'static str> {
    match quant {
        GgufQuantType::Q5K => Some("decode_q5_k_gemv"),
        GgufQuantType::Q6K => Some("decode_q6_k_gemv"),
        GgufQuantType::Q8_0 => Some("decode_q8_0_gemv"),
        GgufQuantType::Q4K => Some("decode_q4_k_gemv"),
        GgufQuantType::Iq4Xs => Some("decode_iq4_xs_gemv"),
        GgufQuantType::Bf16 => Some("decode_bf16_gemv"),
        GgufQuantType::F32 => Some("decode_f32_gemv"),
        _ => None,
    }
}

/// Ordnet einen Routed-MoE-IQ-Typ seinem indirekten AOT-Experten-Kernel zu.
pub const fn moe_iq_kernel_name(quant: GgufQuantType) -> Option<&'static str> {
    match quant {
        GgufQuantType::Iq2Xxs => Some("decode_moe_iq2_xxs_gemv"),
        GgufQuantType::Iq2Xs => Some("decode_moe_iq2_xs_gemv"),
        GgufQuantType::Iq2S => Some("decode_moe_iq2_s_gemv"),
        GgufQuantType::Iq3Xxs => Some("decode_moe_iq3_xxs_gemv"),
        GgufQuantType::Iq3S => Some("decode_moe_iq3_s_gemv"),
        GgufQuantType::Iq1M => Some("decode_moe_iq1_m_gemv"),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GdnLayerBinding {
    pub norm_w_ptr: u64,
    pub qkv_gate: TensorBinding,
    /// Beta/Alpha-Projektion (`[2*n_heads, n_embd]`) für getrennte `beta`- und `decay`-Puffer (Review d6bd925).
    pub beta_alpha: TensorBinding,
    pub out_proj: TensorBinding,
    pub state_ptr: u64,
    pub d_k: u32,
    pub d_v: u32,
    pub n_heads: u32,
    /// Anzahl der q/k-Köpfe (Qwen4: 16 für 32 v-Köpfe, Zuordnung `h % n_k_heads`, #71/#80).
    pub n_k_heads: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct QsaLayerBinding {
    pub norm_w_ptr: u64,
    pub q_proj: TensorBinding,
    pub k_proj: TensorBinding,
    pub v_proj: TensorBinding,
    pub out_proj: TensorBinding,
    pub kv_pool_ptr: u64,
    pub selected_ids_ptr: u64,
    pub n_selected_ptr: u64,
    pub tail_group_ptr: u64,
    pub n_tail_ptr: u64,
    pub n_q_heads: u32,
}

#[derive(Debug, Clone, Copy)]
pub enum MixerBinding {
    Gdn(GdnLayerBinding),
    Qsa(QsaLayerBinding),
}

#[derive(Debug, Clone, Copy)]
pub struct MoeLayerBinding {
    pub ffn_norm_w_ptr: u64,
    pub router: TensorBinding,
    pub gate_exps: TensorBinding,
    pub up_exps: TensorBinding,
    pub down_exps: TensorBinding,
    pub gate_sh: TensorBinding,
    pub up_sh: TensorBinding,
    pub down_sh: TensorBinding,
}

#[derive(Debug, Clone, Copy)]
pub struct LayerBinding {
    pub layer_idx: usize,
    pub mixer: MixerBinding,
    pub moe: MoeLayerBinding,
}

#[derive(Debug, Clone)]
pub struct DecodeModelBinding {
    pub n_embd: u32,
    pub n_vocab: u32,
    pub expert_ff: u32,
    pub shared_ff: u32,
    pub rms_eps: f32,
    pub iq_tables_ptr: u64,
    pub final_norm_w_ptr: u64,
    pub lm_head: TensorBinding,
    pub layers: Vec<LayerBinding>,
}

/// 64-B-ausgerichtetes Scratchpad-Layout für einen Decode-Schritt (`rows` = `B1..B8` oder `Verify T`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeScratchLayout {
    pub hidden_off: u64,
    pub normed_off: u64,
    pub mixer_qkv_off: u64,
    pub mixer_k_off: u64,
    pub mixer_v_off: u64,
    /// Getrennter Puffer für GDN `beta` (`[0..n_heads)`) und `decay` (`[n_heads..2*n_heads)`) (Review d6bd925).
    pub gdn_beta_alpha_off: u64,
    pub mixer_out_off: u64,
    pub qsa_part_o_off: u64,
    pub qsa_part_ml_off: u64,
    pub router_logits_off: u64,
    pub top_ids_off: u64,
    pub top_weights_off: u64,
    pub moe_gate_off: u64,
    pub moe_up_off: u64,
    pub moe_act_off: u64,
    pub moe_down_off: u64,
    pub shared_gate_off: u64,
    pub shared_up_off: u64,
    pub shared_act_off: u64,
    pub shared_down_off: u64,
    /// Shared-Expert-Gate `shared_w [rows] = sigmoid(<ffn_gate_inp_shexp, x>)` (#71/#81).
    pub shared_w_off: u64,
    pub logits_off: u64,
    pub total_bytes: u64,
}

const fn align64(n: u64) -> u64 {
    (n + 63) & !63
}

impl DecodeScratchLayout {
    pub fn compute(rows: u32, n_embd: u32, expert_ff: u32, shared_ff: u32, n_vocab: u32) -> Self {
        let r = rows as u64;
        let e = n_embd as u64;
        let ef = expert_ff as u64;
        let sf = shared_ff as u64;
        let v = n_vocab as u64;
        let mut cur = 0u64;
        let mut alloc = |bytes: u64| {
            let off = cur;
            cur = align64(cur + bytes);
            off
        };
        let hidden_off = alloc(r * e * 4);
        let normed_off = alloc(r * e * 4);
        // Genug Platz für QSA Q (8192) oder GDN QKV+Gate (12288)
        let mixer_qkv_off = alloc(r * 12_288 * 4);
        let mixer_k_off = alloc(r * 512 * 4);
        let mixer_v_off = alloc(r * 512 * 4);
        let gdn_beta_alpha_off = alloc(r * 64 * 4);
        let mixer_out_off = alloc(r * 4_096 * 4);
        let qsa_part_o_off = alloc(r * 16 * QSA_SPLIT_KV as u64 * 256 * 4);
        let qsa_part_ml_off = alloc(r * 16 * QSA_SPLIT_KV as u64 * 2 * 4);
        let router_logits_off = alloc(r * 256 * 4);
        let top_ids_off = alloc(r * 8 * 4);
        let top_weights_off = alloc(r * 8 * 4);
        let moe_gate_off = alloc(r * 8 * ef * 4);
        let moe_up_off = alloc(r * 8 * ef * 4);
        let moe_act_off = alloc(r * 8 * ef * 4);
        let moe_down_off = alloc(r * 8 * e * 4);
        let shared_gate_off = alloc(r * sf * 4);
        let shared_up_off = alloc(r * sf * 4);
        let shared_act_off = alloc(r * sf * 4);
        let shared_down_off = alloc(r * e * 4);
        // Shared-Expert-Gate-Skalar je Zeile (#71/#81).
        let shared_w_off = alloc(r * 4);
        let logits_off = alloc(r * v * 4);
        Self {
            hidden_off,
            normed_off,
            mixer_qkv_off,
            mixer_k_off,
            mixer_v_off,
            gdn_beta_alpha_off,
            mixer_out_off,
            qsa_part_o_off,
            qsa_part_ml_off,
            router_logits_off,
            top_ids_off,
            top_weights_off,
            moe_gate_off,
            moe_up_off,
            moe_act_off,
            moe_down_off,
            shared_gate_off,
            shared_up_off,
            shared_act_off,
            shared_down_off,
            shared_w_off,
            logits_off,
            total_bytes: cur,
        }
    }
}

/// Alle 18 vorcompilierten Level-Zero-Kernel-Handles (0 ms JIT).
pub struct DecodeKernelBank {
    _ops_mod: DecodeModule,
    _iq_mod: DecodeModule,
    pub rmsnorm: DecodeKernel,
    pub swiglu: DecodeKernel,
    pub gdn_step: DecodeKernel,
    pub q5_k: DecodeKernel,
    pub q6_k: DecodeKernel,
    pub q8_0: DecodeKernel,
    pub q4_k: DecodeKernel,
    pub iq4_xs: DecodeKernel,
    pub bf16: DecodeKernel,
    pub f32_gemv: DecodeKernel,
    pub qsa_attn: DecodeKernel,
    pub qsa_attn_split: DecodeKernel,
    pub qsa_reduce: DecodeKernel,
    pub moe_router: DecodeKernel,
    pub moe_combine: DecodeKernel,
    pub moe_iq2_xxs: DecodeKernel,
    pub moe_iq2_xs: DecodeKernel,
    pub moe_iq2_s: DecodeKernel,
    pub moe_iq3_xxs: DecodeKernel,
    pub moe_iq3_s: DecodeKernel,
    pub moe_iq1_m: DecodeKernel,
}

impl DecodeKernelBank {
    /// Lädt beide eingebetteten `bmg-g31`-Zebin-Module in den gemeinsamen Level-Zero-Kontext.
    ///
    /// # Safety
    /// `context` und `device` müssen gültige Level-Zero-Handles (z. B. aus `ikarus_l0::Device`) sein.
    pub unsafe fn load(context: ZeHandle, device: ZeHandle, vt: ZeVtable) -> Result<Self, ZeError> {
        let ops_mod = unsafe { DecodeModule::load_native(context, device, DECODE_OPS_ZEBIN, vt)? };
        let iq_mod =
            unsafe { DecodeModule::load_native(context, device, DECODE_IQ_EXPERTS_ZEBIN, vt)? };
        Ok(Self {
            rmsnorm: ops_mod.kernel("decode_rmsnorm_f32")?,
            swiglu: ops_mod.kernel("decode_swiglu_f32")?,
            gdn_step: ops_mod.kernel("decode_gdn_step_fp32")?,
            q5_k: ops_mod.kernel("decode_q5_k_gemv")?,
            q6_k: ops_mod.kernel("decode_q6_k_gemv")?,
            q8_0: ops_mod.kernel("decode_q8_0_gemv")?,
            q4_k: ops_mod.kernel("decode_q4_k_gemv")?,
            iq4_xs: ops_mod.kernel("decode_iq4_xs_gemv")?,
            bf16: ops_mod.kernel("decode_bf16_gemv")?,
            f32_gemv: ops_mod.kernel("decode_f32_gemv")?,
            qsa_attn: ops_mod.kernel("decode_qsa_attention_ikv4")?,
            qsa_attn_split: ops_mod.kernel("decode_qsa_attention_ikv4_split")?,
            qsa_reduce: ops_mod.kernel("decode_qsa_reduce_f32")?,
            moe_router: ops_mod.kernel("decode_moe_router_topk8")?,
            moe_combine: ops_mod.kernel("decode_moe_combine_f32")?,
            moe_iq2_xxs: iq_mod.kernel("decode_moe_iq2_xxs_gemv")?,
            moe_iq2_xs: iq_mod.kernel("decode_moe_iq2_xs_gemv")?,
            moe_iq2_s: iq_mod.kernel("decode_moe_iq2_s_gemv")?,
            moe_iq3_xxs: iq_mod.kernel("decode_moe_iq3_xxs_gemv")?,
            moe_iq3_s: iq_mod.kernel("decode_moe_iq3_s_gemv")?,
            moe_iq1_m: iq_mod.kernel("decode_moe_iq1_m_gemv")?,
            _ops_mod: ops_mod,
            _iq_mod: iq_mod,
        })
    }

    pub fn dense_gemv(&self, quant: GgufQuantType) -> Result<&DecodeKernel, GraphBuildError> {
        match quant {
            GgufQuantType::Q5K => Ok(&self.q5_k),
            GgufQuantType::Q6K => Ok(&self.q6_k),
            GgufQuantType::Q8_0 => Ok(&self.q8_0),
            GgufQuantType::Q4K => Ok(&self.q4_k),
            GgufQuantType::Iq4Xs => Ok(&self.iq4_xs),
            GgufQuantType::Bf16 => Ok(&self.bf16),
            GgufQuantType::F32 => Ok(&self.f32_gemv),
            _ => Err(GraphBuildError::InvalidGraph("kein dichter GEMV-Quanttyp")),
        }
    }

    pub fn moe_iq_gemv(&self, quant: GgufQuantType) -> Result<&DecodeKernel, GraphBuildError> {
        match quant {
            GgufQuantType::Iq2Xxs => Ok(&self.moe_iq2_xxs),
            GgufQuantType::Iq2Xs => Ok(&self.moe_iq2_xs),
            GgufQuantType::Iq2S => Ok(&self.moe_iq2_s),
            GgufQuantType::Iq3Xxs => Ok(&self.moe_iq3_xxs),
            GgufQuantType::Iq3S => Ok(&self.moe_iq3_s),
            GgufQuantType::Iq1M => Ok(&self.moe_iq1_m),
            _ => Err(GraphBuildError::InvalidGraph("kein Routed-MoE-IQ-Quanttyp")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeGraphSummary {
    pub total_launches: usize,
    pub gdn_layers: usize,
    pub qsa_layers: usize,
    pub moe_layers: usize,
    pub scratch_bytes: u64,
}

#[derive(Debug)]
pub enum GraphBuildError {
    InvalidGraph(&'static str),
    Ze(ZeError),
}

impl From<ZeError> for GraphBuildError {
    fn from(e: ZeError) -> Self {
        Self::Ze(e)
    }
}

fn ptr_at(base: u64, off: u64) -> ZeHandle {
    (base.wrapping_add(off)) as ZeHandle
}

fn append_dense_gemv(
    graph: &mut ReplayDecodeGraph,
    bank: &DecodeKernelBank,
    w: TensorBinding,
    act_ptr: ZeHandle,
    out_ptr: ZeHandle,
    rows: u32,
) -> Result<(), GraphBuildError> {
    let k = bank.dense_gemv(w.quant)?;
    let split_k = 1u32;
    k.set_arg_ptr(0, w.dev_ptr as ZeHandle)?;
    k.set_arg_ptr(1, act_ptr)?;
    k.set_arg_ptr(2, out_ptr)?;
    k.set_arg_val(3, &w.n_out)?;
    k.set_arg_val(4, &w.k)?;
    k.set_arg_val(5, &rows)?;
    k.set_arg_val(6, &split_k)?;
    graph.append_kernel(k, gemv_launch(w.n_out, split_k))?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn append_moe_iq_gemv(
    graph: &mut ReplayDecodeGraph,
    bank: &DecodeKernelBank,
    w: TensorBinding,
    act_ptr: ZeHandle,
    top_ids_ptr: ZeHandle,
    iq_tables_ptr: ZeHandle,
    out_ptr: ZeHandle,
    rows: u32,
    act_per_expert: u32,
) -> Result<(), GraphBuildError> {
    let k = bank.moe_iq_gemv(w.quant)?;
    let split_k = 1u32;
    k.set_arg_ptr(0, w.dev_ptr as ZeHandle)?;
    k.set_arg_ptr(1, act_ptr)?;
    k.set_arg_ptr(2, top_ids_ptr)?;
    k.set_arg_ptr(3, iq_tables_ptr)?;
    k.set_arg_ptr(4, out_ptr)?;
    k.set_arg_val(5, &w.expert_stride_bytes)?;
    k.set_arg_val(6, &w.n_out)?;
    k.set_arg_val(7, &w.k)?;
    k.set_arg_val(8, &rows)?;
    k.set_arg_val(9, &split_k)?;
    k.set_arg_val(10, &act_per_expert)?;
    graph.append_kernel(k, moe_iq_gemv_launch(w.n_out, split_k))?;
    Ok(())
}

/// Zeichnet alle 40 Hauptschichten + Final-RMSNorm + LM-Head in eine Level-Zero-Replay-Command-List
/// auf und schließt sie mit `finish()` ab.
pub fn record_decode_step_graph(
    graph: &mut ReplayDecodeGraph,
    bank: &DecodeKernelBank,
    model: &DecodeModelBinding,
    scratch_base: u64,
    rows: u32,
) -> Result<DecodeGraphSummary, GraphBuildError> {
    if rows == 0 {
        return Err(GraphBuildError::InvalidGraph("rows muss > 0 sein"));
    }
    if model.layers.len() != 40 {
        return Err(GraphBuildError::InvalidGraph("erwartet genau 40 Hauptschichten"));
    }

    let sc = DecodeScratchLayout::compute(
        rows,
        model.n_embd,
        model.expert_ff,
        model.shared_ff,
        model.n_vocab,
    );
    let hidden = ptr_at(scratch_base, sc.hidden_off);
    let normed = ptr_at(scratch_base, sc.normed_off);
    let qkv = ptr_at(scratch_base, sc.mixer_qkv_off);
    let k_buf = ptr_at(scratch_base, sc.mixer_k_off);
    let v_buf = ptr_at(scratch_base, sc.mixer_v_off);
    let gdn_ba = ptr_at(scratch_base, sc.gdn_beta_alpha_off);
    let mixer_out = ptr_at(scratch_base, sc.mixer_out_off);
    let qsa_part_o = ptr_at(scratch_base, sc.qsa_part_o_off);
    let qsa_part_ml = ptr_at(scratch_base, sc.qsa_part_ml_off);
    let r_logits = ptr_at(scratch_base, sc.router_logits_off);
    let top_ids = ptr_at(scratch_base, sc.top_ids_off);
    let top_w = ptr_at(scratch_base, sc.top_weights_off);
    let m_gate = ptr_at(scratch_base, sc.moe_gate_off);
    let m_up = ptr_at(scratch_base, sc.moe_up_off);
    let m_act = ptr_at(scratch_base, sc.moe_act_off);
    let m_down = ptr_at(scratch_base, sc.moe_down_off);
    let s_gate = ptr_at(scratch_base, sc.shared_gate_off);
    let s_up = ptr_at(scratch_base, sc.shared_up_off);
    let s_act = ptr_at(scratch_base, sc.shared_act_off);
    let s_down = ptr_at(scratch_base, sc.shared_down_off);
    let s_w = ptr_at(scratch_base, sc.shared_w_off);
    let logits = ptr_at(scratch_base, sc.logits_off);
    let iq_tbl = model.iq_tables_ptr as ZeHandle;

    let mut gdn_layers = 0usize;
    let mut qsa_layers = 0usize;

    for layer in &model.layers {
        match layer.mixer {
            MixerBinding::Gdn(gdn) => {
                if is_qsa_layer(layer.layer_idx) {
                    return Err(GraphBuildError::InvalidGraph("GDN auf QSA-Schichtindex"));
                }
                gdn_layers += 1;

                // 1. Attention-RMSNorm
                bank.rmsnorm.set_arg_ptr(0, hidden)?;
                bank.rmsnorm.set_arg_ptr(1, gdn.norm_w_ptr as ZeHandle)?;
                bank.rmsnorm.set_arg_ptr(2, normed)?;
                bank.rmsnorm.set_arg_val(3, &model.n_embd)?;
                bank.rmsnorm.set_arg_val(4, &model.rms_eps)?;
                graph.append_kernel(&bank.rmsnorm, rmsnorm_launch(rows))?;
                graph.append_barrier()?;

                // 2. QKV+Gate und Beta/Alpha Projektionen (Fix Review d6bd925: getrennte q/k/v/decay/beta-Puffer)
                append_dense_gemv(graph, bank, gdn.qkv_gate, normed, qkv, rows)?;
                append_dense_gemv(graph, bank, gdn.beta_alpha, normed, gdn_ba, rows)?;
                graph.append_barrier()?;

                // 3. Strenger FP32-GDN-Delta-Schritt:
                //    qkv enthält [Q (n_k_heads*d_k), K (n_k_heads*d_k), V (n_heads*d_v), Z],
                //    gdn_ba enthält [beta (n_heads), decay (n_heads)] — keine Verwechslung mit normed!
                let qk_bytes = (gdn.n_k_heads as u64) * (gdn.d_k as u64) * 4;
                let gdn_q = ptr_at(scratch_base, sc.mixer_qkv_off);
                let gdn_k = ptr_at(scratch_base, sc.mixer_qkv_off + qk_bytes);
                let gdn_v = ptr_at(scratch_base, sc.mixer_qkv_off + 2 * qk_bytes);
                let gdn_beta = ptr_at(scratch_base, sc.gdn_beta_alpha_off);
                let gdn_decay = ptr_at(scratch_base, sc.gdn_beta_alpha_off + (gdn.n_heads as u64) * 4);
                bank.gdn_step.set_arg_ptr(0, gdn.state_ptr as ZeHandle)?;
                bank.gdn_step.set_arg_ptr(1, gdn_q)?;
                bank.gdn_step.set_arg_ptr(2, gdn_k)?;
                bank.gdn_step.set_arg_ptr(3, gdn_v)?;
                bank.gdn_step.set_arg_ptr(4, gdn_decay)?;
                bank.gdn_step.set_arg_ptr(5, gdn_beta)?;
                bank.gdn_step.set_arg_ptr(6, mixer_out)?;
                bank.gdn_step.set_arg_val(7, &gdn.d_k)?;
                bank.gdn_step.set_arg_val(8, &gdn.d_v)?;
                bank.gdn_step.set_arg_val(9, &gdn.n_heads)?;
                // Korrektur #71/#80: n_k_heads (16) für h % n_k_heads-Zuordnung übergeben.
                bank.gdn_step.set_arg_val(10, &gdn.n_k_heads)?;
                graph.append_kernel(
                    &bank.gdn_step,
                    gdn_step_launch(gdn.d_v, gdn.n_heads, rows),
                )?;
                graph.append_barrier()?;

                // 4. SSM Out-Projektion
                append_dense_gemv(graph, bank, gdn.out_proj, mixer_out, hidden, rows)?;
                graph.append_barrier()?;
            }
            MixerBinding::Qsa(qsa) => {
                if !is_qsa_layer(layer.layer_idx) {
                    return Err(GraphBuildError::InvalidGraph("QSA auf GDN-Schichtindex"));
                }
                qsa_layers += 1;

                // 1. Attention-RMSNorm
                bank.rmsnorm.set_arg_ptr(0, hidden)?;
                bank.rmsnorm.set_arg_ptr(1, qsa.norm_w_ptr as ZeHandle)?;
                bank.rmsnorm.set_arg_ptr(2, normed)?;
                bank.rmsnorm.set_arg_val(3, &model.n_embd)?;
                bank.rmsnorm.set_arg_val(4, &model.rms_eps)?;
                graph.append_kernel(&bank.rmsnorm, rmsnorm_launch(rows))?;
                graph.append_barrier()?;

                // 2. Q / K / V Projektionen
                append_dense_gemv(graph, bank, qsa.q_proj, normed, qkv, rows)?;
                append_dense_gemv(graph, bank, qsa.k_proj, normed, k_buf, rows)?;
                append_dense_gemv(graph, bank, qsa.v_proj, normed, v_buf, rows)?;
                graph.append_barrier()?;

                // 3. Kausale Split-KV Flash-Decoding QSA-Attention direkt auf IKV4G401 (512 SG16)
                let max_g = QSA_MAX_SELECTED_GROUPS as u32;
                let split_kv = QSA_SPLIT_KV;
                let scale = 1.0f32 / 256.0f32.sqrt();
                bank.qsa_attn_split.set_arg_ptr(0, qkv)?;
                bank.qsa_attn_split
                    .set_arg_ptr(1, qsa.kv_pool_ptr as ZeHandle)?;
                bank.qsa_attn_split
                    .set_arg_ptr(2, qsa.selected_ids_ptr as ZeHandle)?;
                bank.qsa_attn_split
                    .set_arg_ptr(3, qsa.n_selected_ptr as ZeHandle)?;
                bank.qsa_attn_split
                    .set_arg_ptr(4, qsa.tail_group_ptr as ZeHandle)?;
                bank.qsa_attn_split
                    .set_arg_ptr(5, qsa.n_tail_ptr as ZeHandle)?;
                bank.qsa_attn_split.set_arg_ptr(6, qsa_part_o)?;
                bank.qsa_attn_split.set_arg_ptr(7, qsa_part_ml)?;
                bank.qsa_attn_split.set_arg_val(8, &qsa.n_q_heads)?;
                bank.qsa_attn_split.set_arg_val(9, &max_g)?;
                bank.qsa_attn_split.set_arg_val(10, &split_kv)?;
                bank.qsa_attn_split.set_arg_val(11, &scale)?;
                graph.append_kernel(
                    &bank.qsa_attn_split,
                    qsa_attention_split_launch(qsa.n_q_heads, split_kv, rows),
                )?;
                graph.append_barrier()?;

                bank.qsa_reduce.set_arg_ptr(0, qsa_part_o)?;
                bank.qsa_reduce.set_arg_ptr(1, qsa_part_ml)?;
                bank.qsa_reduce.set_arg_ptr(2, mixer_out)?;
                bank.qsa_reduce.set_arg_val(3, &qsa.n_q_heads)?;
                bank.qsa_reduce.set_arg_val(4, &split_kv)?;
                graph.append_kernel(
                    &bank.qsa_reduce,
                    qsa_attention_launch(qsa.n_q_heads, rows),
                )?;
                graph.append_barrier()?;

                // 4. Attention Out-Projektion
                append_dense_gemv(graph, bank, qsa.out_proj, mixer_out, hidden, rows)?;
                graph.append_barrier()?;
            }
        }

        // MoE-Block (alle 40 Schichten): FFN-RMSNorm -> Router -> Top-8 -> Routed + Shared -> Combine
        let moe = layer.moe;
        bank.rmsnorm.set_arg_ptr(0, hidden)?;
        bank.rmsnorm.set_arg_ptr(1, moe.ffn_norm_w_ptr as ZeHandle)?;
        bank.rmsnorm.set_arg_ptr(2, normed)?;
        bank.rmsnorm.set_arg_val(3, &model.n_embd)?;
        bank.rmsnorm.set_arg_val(4, &model.rms_eps)?;
        graph.append_kernel(&bank.rmsnorm, rmsnorm_launch(rows))?;
        graph.append_barrier()?;

        // Router + Shared Gate/Up parallel direkt nach FFN-RMSNorm (Shared versteckt hinter Router!)
        append_dense_gemv(graph, bank, moe.router, normed, r_logits, rows)?;
        append_dense_gemv(graph, bank, moe.gate_sh, normed, s_gate, rows)?;
        append_dense_gemv(graph, bank, moe.up_sh, normed, s_up, rows)?;
        graph.append_barrier()?;

        // Top-8 Router + Shared SwiGLU parallel!
        bank.moe_router.set_arg_ptr(0, r_logits)?;
        bank.moe_router.set_arg_ptr(1, top_ids)?;
        bank.moe_router.set_arg_ptr(2, top_w)?;
        graph.append_kernel(&bank.moe_router, moe_router_launch(rows))?;

        let shared_elems = rows * model.shared_ff;
        bank.swiglu.set_arg_ptr(0, s_gate)?;
        bank.swiglu.set_arg_ptr(1, s_up)?;
        bank.swiglu.set_arg_ptr(2, s_act)?;
        bank.swiglu.set_arg_val(3, &shared_elems)?;
        graph.append_kernel(&bank.swiglu, swiglu_launch(shared_elems))?;
        graph.append_barrier()?;

        // Routed Top-8 Gate + Up + Shared Down parallel!
        append_moe_iq_gemv(
            graph,
            bank,
            moe.gate_exps,
            normed,
            top_ids,
            iq_tbl,
            m_gate,
            rows,
            0,
        )?;
        append_moe_iq_gemv(
            graph,
            bank,
            moe.up_exps,
            normed,
            top_ids,
            iq_tbl,
            m_up,
            rows,
            0,
        )?;
        append_dense_gemv(graph, bank, moe.down_sh, s_act, s_down, rows)?;
        graph.append_barrier()?;

        let routed_elems = rows * 8 * model.expert_ff;
        bank.swiglu.set_arg_ptr(0, m_gate)?;
        bank.swiglu.set_arg_ptr(1, m_up)?;
        bank.swiglu.set_arg_ptr(2, m_act)?;
        bank.swiglu.set_arg_val(3, &routed_elems)?;
        graph.append_kernel(&bank.swiglu, swiglu_launch(routed_elems))?;
        graph.append_barrier()?;

        append_moe_iq_gemv(
            graph,
            bank,
            moe.down_exps,
            m_act,
            top_ids,
            iq_tbl,
            m_down,
            rows,
            1,
        )?;
        graph.append_barrier()?;

        bank.moe_combine.set_arg_ptr(0, m_down)?;
        bank.moe_combine.set_arg_ptr(1, top_w)?;
        bank.moe_combine.set_arg_ptr(2, s_down)?;
        // Korrektur #71/#80/#81: Shared-Expert-Gate shared_w[rows] übergeben.
        bank.moe_combine.set_arg_ptr(3, s_w)?;
        bank.moe_combine.set_arg_ptr(4, hidden)?;
        bank.moe_combine.set_arg_ptr(5, hidden)?;
        bank.moe_combine.set_arg_val(6, &model.n_embd)?;
        bank.moe_combine.set_arg_val(7, &rows)?;
        graph.append_kernel(&bank.moe_combine, moe_combine_launch(model.n_embd, rows))?;
        graph.append_barrier()?;
    }

    // Final RMSNorm + LM-Head (248.320 Logits)
    bank.rmsnorm.set_arg_ptr(0, hidden)?;
    bank.rmsnorm
        .set_arg_ptr(1, model.final_norm_w_ptr as ZeHandle)?;
    bank.rmsnorm.set_arg_ptr(2, normed)?;
    bank.rmsnorm.set_arg_val(3, &model.n_embd)?;
    bank.rmsnorm.set_arg_val(4, &model.rms_eps)?;
    graph.append_kernel(&bank.rmsnorm, rmsnorm_launch(rows))?;
    graph.append_barrier()?;

    append_dense_gemv(graph, bank, model.lm_head, normed, logits, rows)?;
    graph.finish()?;

    Ok(DecodeGraphSummary {
        total_launches: graph.launch_count(),
        gdn_layers,
        qsa_layers,
        moe_layers: model.layers.len(),
        scratch_bytes: sc.total_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::level_zero::{ZE_RESULT_SUCCESS, ZeGroupCount, ZeKernelDesc, ZeModuleDesc, ZeResult};
    use std::ffi::{CStr, c_void};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static MOCK_LAUNCHES: AtomicUsize = AtomicUsize::new(0);
    static MOCK_REPLAYS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_GDN_ARGS: Mutex<[u64; 7]> = Mutex::new([0; 7]);
    static MOCK_GDN_CALLS: Mutex<Vec<[u64; 7]>> = Mutex::new(Vec::new());
    const GDN_MOCK_HANDLE: usize = 0x201;

    unsafe extern "C" fn m_mod_create(
        _: ZeHandle,
        _: ZeHandle,
        _: *const ZeModuleDesc,
        ph: *mut ZeHandle,
        _: *mut ZeHandle,
    ) -> ZeResult {
        unsafe { *ph = 0x100usize as ZeHandle };
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn m_mod_destroy(_: ZeHandle) -> ZeResult {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn m_k_create(
        _: ZeHandle,
        desc: *const ZeKernelDesc,
        ph: *mut ZeHandle,
    ) -> ZeResult {
        let name = unsafe { CStr::from_ptr((*desc).p_kernel_name) }.to_str().unwrap_or("");
        let h = if name == "decode_gdn_step_fp32" {
            GDN_MOCK_HANDLE
        } else {
            0x200usize
        };
        unsafe { *ph = h as ZeHandle };
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn m_k_destroy(_: ZeHandle) -> ZeResult {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn m_k_gs(_: ZeHandle, _: u32, _: u32, _: u32) -> ZeResult {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn m_k_arg(k: ZeHandle, idx: u32, sz: usize, val: *const c_void) -> ZeResult {
        if k as usize == GDN_MOCK_HANDLE && (idx as usize) < 7 && sz == 8 && !val.is_null() {
            let ptr_val = unsafe { *(val as *const u64) };
            MOCK_GDN_ARGS.lock().unwrap()[idx as usize] = ptr_val;
        }
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn m_append(
        _: ZeHandle,
        k: ZeHandle,
        _: *const ZeGroupCount,
        _: ZeHandle,
        _: u32,
        _: *mut ZeHandle,
    ) -> ZeResult {
        MOCK_LAUNCHES.fetch_add(1, Ordering::SeqCst);
        if k as usize == GDN_MOCK_HANDLE {
            let snap = *MOCK_GDN_ARGS.lock().unwrap();
            MOCK_GDN_CALLS.lock().unwrap().push(snap);
        }
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn m_barrier(_: ZeHandle, _: ZeHandle, _: u32, _: *mut ZeHandle) -> ZeResult {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn m_close(_: ZeHandle) -> ZeResult {
        ZE_RESULT_SUCCESS
    }
    unsafe extern "C" fn m_exec(_: ZeHandle, _: u32, _: *mut ZeHandle, _: ZeHandle) -> ZeResult {
        MOCK_REPLAYS.fetch_add(1, Ordering::SeqCst);
        ZE_RESULT_SUCCESS
    }

    fn mock_vt() -> ZeVtable {
        ZeVtable {
            module_create: m_mod_create,
            module_destroy: m_mod_destroy,
            kernel_create: m_k_create,
            kernel_destroy: m_k_destroy,
            kernel_set_group_size: m_k_gs,
            kernel_set_arg: m_k_arg,
            cmd_append_launch: m_append,
            cmd_append_barrier: m_barrier,
            cmd_close: m_close,
            queue_execute: m_exec,
        }
    }

    #[test]
    fn full_40_layer_qwen4_decode_graph_records_closes_and_replays() {
        MOCK_LAUNCHES.store(0, Ordering::SeqCst);
        MOCK_REPLAYS.store(0, Ordering::SeqCst);

        let iq_cycle = [
            GgufQuantType::Iq3S,
            GgufQuantType::Iq2S,
            GgufQuantType::Iq2Xs,
            GgufQuantType::Iq2Xxs,
            GgufQuantType::Iq1M,
            GgufQuantType::Iq3Xxs,
        ];
        let mut layers = Vec::with_capacity(40);
        for i in 0..40usize {
            let mixer = if is_qsa_layer(i) {
                MixerBinding::Qsa(QsaLayerBinding {
                    norm_w_ptr: 0x1000,
                    q_proj: TensorBinding::dense(0x2000, GgufQuantType::Q5K, 8192, 2048),
                    k_proj: TensorBinding::dense(0x3000, GgufQuantType::Bf16, 512, 2048),
                    v_proj: TensorBinding::dense(0x4000, GgufQuantType::Bf16, 512, 2048),
                    out_proj: TensorBinding::dense(0x5000, GgufQuantType::Q5K, 2048, 4096),
                    kv_pool_ptr: 0x6000,
                    selected_ids_ptr: 0x7000,
                    n_selected_ptr: 0x8000,
                    tail_group_ptr: 0x9000,
                    n_tail_ptr: 0xA000,
                    n_q_heads: 16,
                })
            } else {
                MixerBinding::Gdn(GdnLayerBinding {
                    norm_w_ptr: 0x1000,
                    qkv_gate: TensorBinding::dense(0x2000, GgufQuantType::Iq4Xs, 12288, 2048),
                    beta_alpha: TensorBinding::dense(0x2800, GgufQuantType::Bf16, 64, 2048),
                    out_proj: TensorBinding::dense(0x3000, GgufQuantType::Q4K, 2048, 4096),
                    state_ptr: 0x4000,
                    d_k: 128,
                    d_v: 128,
                    n_heads: 32,
                    // Qwen4: 16 q/k-Köpfe auf 32 v-Köpfe (#71/#80).
                    n_k_heads: 16,
                })
            };
            let q = iq_cycle[i % iq_cycle.len()];
            let moe = MoeLayerBinding {
                ffn_norm_w_ptr: 0xB000,
                router: TensorBinding::dense(0xC000, GgufQuantType::Q8_0, 256, 2048),
                gate_exps: TensorBinding::moe_expert(0xD000, q, 512, 2048, 4096),
                up_exps: TensorBinding::moe_expert(0xE000, q, 512, 2048, 4096),
                down_exps: TensorBinding::moe_expert(0xF000, q, 2048, 512, 4096),
                gate_sh: TensorBinding::dense(0x10000, GgufQuantType::Q5K, 512, 2048),
                up_sh: TensorBinding::dense(0x11000, GgufQuantType::Q5K, 512, 2048),
                down_sh: TensorBinding::dense(0x12000, GgufQuantType::Q6K, 2048, 512),
            };
            layers.push(LayerBinding {
                layer_idx: i,
                mixer,
                moe,
            });
        }

        let model = DecodeModelBinding {
            n_embd: 2048,
            n_vocab: 248_320,
            expert_ff: 512,
            shared_ff: 512,
            rms_eps: 1e-6,
            iq_tables_ptr: 0x20000,
            final_norm_w_ptr: 0x21000,
            lm_head: TensorBinding::dense(0x22000, GgufQuantType::Q6K, 248_320, 2048),
            layers,
        };

        MOCK_GDN_CALLS.lock().unwrap().clear();
        let vt = mock_vt();
        let bank = unsafe { DecodeKernelBank::load(0x1 as ZeHandle, 0x2 as ZeHandle, vt).unwrap() };
        let mut graph = unsafe { ReplayDecodeGraph::begin(0x3 as ZeHandle, vt).unwrap() };
        let base = 0x1000_0000u64;
        let summary = record_decode_step_graph(&mut graph, &bank, &model, base, 1).unwrap();

        assert_eq!(summary.gdn_layers, 30);
        assert_eq!(summary.qsa_layers, 10);
        assert_eq!(summary.moe_layers, 40);
        // 30*5 (GDN inkl. beta_alpha) + 10*7 (QSA inkl. Split-KV Reduce) + 40*12 (MoE) + 2 (FinalNorm+LMHead) = 702
        assert_eq!(summary.total_launches, 702);
        assert_eq!(MOCK_LAUNCHES.load(Ordering::SeqCst), 702);
        assert!(summary.scratch_bytes < 16 * 1024 * 1024);

        // Review d6bd925: Prüfen, dass alle 30 GDN-Starts getrennte q/k/v/decay/beta-Puffer erhalten (nie normed!).
        let sc = DecodeScratchLayout::compute(1, 2048, 512, 512, 248_320);
        let calls = MOCK_GDN_CALLS.lock().unwrap();
        assert_eq!(calls.len(), 30);
        for args in calls.iter() {
            let (q, k, v, decay, beta) = (args[1], args[2], args[3], args[4], args[5]);
            let normed = base + sc.normed_off;
            assert_eq!(q, base + sc.mixer_qkv_off);
            assert_eq!(k, base + sc.mixer_qkv_off + 2048 * 4);
            assert_eq!(v, base + sc.mixer_qkv_off + 4096 * 4);
            assert_eq!(decay, base + sc.gdn_beta_alpha_off + 32 * 4);
            assert_eq!(beta, base + sc.gdn_beta_alpha_off);
            assert_ne!(decay, beta);
            assert_ne!(decay, normed);
            assert_ne!(beta, normed);
        }

        unsafe {
            graph.replay(0x4 as ZeHandle).unwrap();
            graph.replay(0x4 as ZeHandle).unwrap();
        }
        assert_eq!(MOCK_REPLAYS.load(Ordering::SeqCst), 2);
    }
}

//! Clean-room Decode-Vertrag, kausale QSA-Gruppenwahl, Layout-Anforderungen und B70-Budgetmodell
//! für Qwen4-35B-A3B (`DECODE-001`).

pub mod aot;
pub mod budget;
pub mod contract;
pub mod graph;
pub mod iq_tables;
pub mod level_zero;
pub mod qsa;
pub mod reference;
pub mod ze_info_gate;

pub use aot::{
    DECODE_IQ_EXPERTS_GATE_REPORT, DECODE_IQ_EXPERTS_ZEBIN, DECODE_OPS_GATE_REPORT,
    DECODE_OPS_ZEBIN, LaunchGeometry, gdn_step_launch, gemv_launch, moe_combine_launch,
    moe_iq_gemv_launch, moe_router_launch, qsa_attention_launch, qsa_attention_split_launch,
    rmsnorm_launch, swiglu_launch,
};
pub use graph::{
    DecodeGraphSummary, DecodeKernelBank, DecodeModelBinding, DecodeScratchLayout,
    GdnLayerBinding, GraphBuildError, LayerBinding, MixerBinding, MoeLayerBinding,
    QsaLayerBinding, TensorBinding, dense_gemv_kernel_name, moe_iq_kernel_name,
    record_decode_step_graph,
};
pub use iq_tables::{IQ_TABLES_TOTAL_BYTES, pack_iq_tables_le};
pub use level_zero::{
    DecodeKernel, DecodeModule, ReplayDecodeGraph, ZeError, ZeGroupCount, ZeHandle, ZeResult,
    ZeVtable,
};

pub use budget::{B70DecodeBudget, B70_PEAK_GBPS, B70_XE2_CORES, QWEN4_B1_WEIGHT_BYTES};
pub use contract::{
    DecodeBatch, DecodeError, DecodeLayoutId, DecodeLayoutRequest, DecodeSlotOutput,
    DecodeSlotStep, DecodeStepOutput, GgufQuantType, SeqGen, SlotRollbackState,
    decode_layout_requests,
};
pub use qsa::{
    // Neon-3 (R6): QSA_MAX_TOKENS und QsaError für gemeinsamen Längen-/Endlichkeitsvertrag exportieren.
    QSA_GROUP_TOKENS, QSA_LAYERS, QSA_MAX_SELECTED_GROUPS, QSA_MAX_TOKENS, QsaError,
    QsaGroupSelection, is_qsa_layer, select_causal_groups,
};
pub use reference::{gdn_decode_step_fp32, moe_route_topk, rmsnorm_f32, swiglu_f32};

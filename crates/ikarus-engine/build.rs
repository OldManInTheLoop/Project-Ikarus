//! Kompiliert die Zwischenkernel AOT für die B70 (`ocloc -device bmg-g31`) und prüft je Kernel
//! SIMD16, höchstens 128 GRF und keinen Spill (dieselbe Schranke wie ikarus-decode).
use std::{env, fs, path::PathBuf, process::Command};

include!("src/ze_info_gate.rs");

// Neon-2: ik_gdn_prefill_prep + 0-ULP Inline-Pack-Producer ik_norm_gate_i8 in der AOT-Schranke.
const KERNELS: &[&str] = &["ik_group_rmsnorm", "ik_hc_pre", "ik_hc_mix", "ik_hc_scatter", "ik_hc_scatter_norm", "ik_embed_bf16", "ik_embed_f32", "ik_norm_gate", "ik_norm_gate_i8",
    "ik_ple_gate", "ik_conv4_silu_d1", "ik_conv4_silu_d3", "ik_conv_state_d1", "ik_conv_state_d1_h", "ik_conv_state_d3", "ik_gdn_prep", "ik_gdn_prefill_prep", "ik_norm_rope", "ik_rope_tab", "ik_norm_rope_tab", "ik_router_top8", "ik_router_top8_rank", "ik_moe_combine", "ik_swiglu", "ik_put", "ik_groups_all", "ik_split_sum", "ik_hc_update", "ik_hc_mix_inv", "ik_hc_mix_inv8",
    "ik_index_group", "ik_index_tail", "ik_mtp_eh_in", "ik_groups_recent", "ik_gather_rows", "ik_map_id", "ik_softmax_part", "ik_softmax_top",
    "ik_norm_rope_batch", "ik_pack_kv4_batch", "ik_index_step_batch", "ik_groups_all_batch", "ik_gather_kv_status", "ik_lang_bias", "ik_lang_add"];

const NANO: &[&str] = &["nano_embed", "nano_down_columns", "nano_gemv_q8", "nano_gemv_q8_2", "nano_gemv_q8_3", "nano_gemv_q8_4", "nano_gemv_q8_5", "nano_gemv_q8_6", "nano_gemv_q8_7", "nano_gemv_q8_8", "nano_head_pick", "nano_head_pick_2", "nano_head_pick_3", "nano_head_pick_4", "nano_gemv_b16", "nano_gemv_b16_2", "nano_gemv_b16_3", "nano_gemv_b16_4", "nano_gemv_b16_5", "nano_gemv_b16_6", "nano_gemv_b16_7", "nano_gemv_b16_8", "nano_gemv_mx", "nano_gemv_mx_4", "nano_rms", "nano_layernorm", "nano_hc_write", "nano_add",
    "nano_dp_step", "nano_dp_out", "nano_attn_score", "nano_attn_out", "nano_ix_score", "nano_ix_top", "nano_route", "nano_top1", "nano_head_pack", "nano_head_high", "nano_head_high_2", "nano_head_high_3", "nano_head_high_4", "nano_head_high_5", "nano_head_high_6", "nano_head_high_7", "nano_head_high_8", "nano_head_cut", "nano_head_exact", "pre_unpack_q8", "pre_unpack_b16", "pre_norm", "pre_layernorm", "pre_pack", "pre_hc_write",
    "pre_dp_mix", "pre_dp_hist", "pre_dp_out", "pre_kv_put", "pre_ix_key", "pre_ix_score", "pre_pack_tiles"];

/// Ziel-GPU für AOT-Übersetzung (`IKARUS_AOT_DEVICE`: `bmg-g31` B70 Vorgabe, `bmg-g21` B60, `bmg`).
fn aot_device() -> String {
    println!("cargo:rerun-if-env-changed=IKARUS_AOT_DEVICE");
    let dev = env::var("IKARUS_AOT_DEVICE").unwrap_or_else(|_| "bmg-g31".to_owned());
    assert!(matches!(dev.as_str(), "bmg-g31" | "bmg-g21" | "bmg"), "IKARUS_AOT_DEVICE muss bmg-g31, bmg-g21 oder bmg sein, gefunden: {dev}");
    dev
}

fn main() {
    let device = aot_device();
    println!("cargo:rerun-if-changed=kernels/glue.cl");
    println!("cargo:rerun-if-changed=../ikarus-kv/kernels/kv4.cl");
    println!("cargo:rerun-if-changed=src/ze_info_gate.rs");
    // KV-Packer von codex-kv (IKV4G401), unverändert übernommen.
    let kv = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../ikarus-kv/kernels/kv4.cl");
    let out0 = PathBuf::from(env::var("OUT_DIR").unwrap());
    let st = Command::new("ocloc")
        .args(["compile", "-file", kv.to_str().unwrap(), "-device", &device, "-output", out0.join("kv4").to_str().unwrap(),
               "-output_no_suffix", "-options", "-cl-std=CL3.0"])
        .status().expect("ocloc fehlt");
    assert!(st.success(), "ocloc kv4.cl: {st}");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let src = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("kernels/glue.cl");
    // Zweiter Bau mit den Maßen von Qwen3.8-Flash-Next aus derselben Quelle.
    for (stem, defines) in [("glue", ""), ("glue_flash", " -DFLASH_NEXT")] {
        let options = format!("-cl-std=CL3.0 -cl-mad-enable -cl-intel-greater-than-4GB-buffer-required{defines}");
        let st = Command::new("ocloc")
            .args(["compile", "-file", src.to_str().unwrap(), "-device", &device, "-output", out.join(stem).to_str().unwrap(),
                   "-output_no_suffix", "-options", &options])
            .status().expect("ocloc fehlt");
        assert!(st.success(), "ocloc glue.cl{defines}: {st}");
    }
    // Resident stores the rounded DPAS operands. Standalone prefill keeps its FP32 ABI.
    let idx_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("../ikarus-prefill/kernels");
    let idx_src = idx_dir.join("index.cl");
    let topk_src = idx_dir.join("topk.cl");
    println!("cargo:rerun-if-changed={}", idx_src.display());
    println!("cargo:rerun-if-changed={}", topk_src.display());
    let mut idx_combined = String::from("#define IK_INDEX_F16 1\n");
    idx_combined.push_str(&fs::read_to_string(&idx_src).unwrap());
    idx_combined.push('\n');
    idx_combined.push_str(&fs::read_to_string(&topk_src).unwrap());
    fs::write(out.join("index.cl"), idx_combined).unwrap();
    let st = Command::new("ocloc")
        .args(["compile", "-file", out.join("index.cl").to_str().unwrap(), "-device", &device,
               "-output", out.join("index").to_str().unwrap(), "-output_no_suffix",
               "-options", "-cl-std=CL3.0 -cl-mad-enable -cl-intel-greater-than-4GB-buffer-required"])
        .status().expect("ocloc fehlt");
    assert!(st.success(), "ocloc index.cl: {st}");
    // Mistral 5 Nano: Decode- und Prefill-Kerne in einem Programm, KV in 4 Bit und zum Prüfen gegen die Referenz in FP32.
    let mut nano = String::new();
    for f in ["../ikarus-decode/kernels/nano.cl", "../ikarus-prefill/kernels/nano.cl"] {
        println!("cargo:rerun-if-changed={f}");
        nano.push_str(&fs::read_to_string(PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join(f)).unwrap());
    }
    fs::write(out.join("nano.cl"), nano).unwrap();
    let builds = [("nano_i4", " -DKV_I4"), ("nano_i4_ix8", " -DKV_I4 -DIX_I8"), ("nano_f32", "")].map(|(stem, more)| {
        Command::new("ocloc").args(["compile", "-file", out.join("nano.cl").to_str().unwrap(), "-device", &device, "-output", out.join(stem).to_str().unwrap(),
            "-output_no_suffix", "-options", &format!("-cl-std=CL3.0 -cl-mad-enable -cl-intel-greater-than-4GB-buffer-required{more}")]).spawn().expect("ocloc fehlt")
    });
    for mut b in builds { let st = b.wait().unwrap(); assert!(st.success(), "ocloc nano.cl: {st}"); }
    for stem in ["nano_i4", "nano_i4_ix8", "nano_f32"] { gate(&out, stem, "nano_gate.txt", NANO); }
    let mut flash = KERNELS.to_vec();
    flash.extend(["ik_add_streams"]);
    gate(&out, "glue", "glue_gate.txt", KERNELS);
    gate(&out, "glue_flash", "glue_flash_gate.txt", &flash);
}

fn gate(out: &std::path::Path, stem: &str, report_name: &str, kernels: &[&str]) {
    let dis = out.join(format!("disasm_{stem}"));
    let _ = fs::remove_dir_all(&dis);
    fs::create_dir_all(&dis).unwrap();
    let st = Command::new("ocloc").args(["disasm", "-file", out.join(format!("{stem}.bin")).to_str().unwrap(), "-dump", dis.to_str().unwrap()])
        .status().unwrap();
    assert!(st.success());
    let info = fs::read_to_string(dis.join(".ze_info")).unwrap();
    let mut report = String::new();
    for k in kernels {
        let meta = parse_and_validate_kernel(&info, k, 16, 128)
            .unwrap_or_else(|e| panic!("Schranke verletzt: {e}"));
        report.push_str(&meta.format_report_line(false));
        report.push('\n');
    }
    fs::write(out.join(report_name), report).unwrap();
}

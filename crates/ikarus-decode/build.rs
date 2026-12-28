use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

include!("src/ze_info_gate.rs");

const KERNEL_NAMES: &[&str] = &[
    "decode_rmsnorm_f32",
    "decode_swiglu_f32",
    "decode_gdn_step_fp32",
    "decode_q5_k_gemv",
    "decode_q6_k_gemv",
    "decode_q8_0_gemv",
    "decode_q4_k_gemv",
    "decode_iq4_xs_gemv",
    "decode_bf16_gemv",
    "decode_qsa_attention_ikv4",
    "decode_moe_router_topk8",
    "decode_moe_combine_f32",
    "decode_f32_gemv",
    "decode_qsa_attention_ikv4_split",
    "decode_qsa_reduce_f32",
    "decode_q8_0_gemv_ks",
    "decode_q8_0_gu_swiglu_ks",
    "decode_f32_gemv_ks",
    "decode_bf16_gemv_ks",
    "decode_q8_0_hc_down_pre_ks",
    "decode_q8_0_hc_up_mix",
    // Neon-2 (#1150): GEMV fuer Q5_K & IQ4_XS.
    "decode_q4_k_gemv_p2",
    "decode_q6_k_to_planar",
    "decode_q6_k_planar_gemv",
    "decode_q5_k_gemv_p2",
    "decode_iq4_xs_gemv_p2",
    // Neon Wave 6: QSA 4-Matrix BF16 Co-Launch auf geteiltem x (-30 Starts/Schritt, 0 ULP).
    "decode_bf16_qsa4_gemv",
];

const IQ_KERNEL_NAMES: &[&str] = &[
    "decode_moe_iq2_xxs_gemv",
    "decode_moe_iq2_xs_gemv",
    "decode_moe_iq2_s_gemv",
    "decode_moe_iq3_xxs_gemv",
    "decode_moe_iq3_s_gemv",
    "decode_moe_iq1_m_gemv",
    "decode_moe_q4_k_gemv",
    "decode_moe_q8_0_gemv",
];

fn main() {
    println!("cargo:rerun-if-changed=kernels/decode_ops.cl");
    println!("cargo:rerun-if-changed=kernels/decode_iq_experts.cl");
    println!("cargo:rerun-if-changed=src/ze_info_gate.rs");
    println!("cargo:rustc-check-cfg=cfg(has_aot_zebin)");
    println!("cargo:rustc-cfg=has_aot_zebin");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));

    compile_and_gate(
        &manifest_dir.join("kernels/decode_ops.cl"),
        &out_dir,
        "decode_ops",
        "gate_report.txt",
        KERNEL_NAMES,
        "",
    );
    compile_and_gate(
        &manifest_dir.join("kernels/decode_iq_experts.cl"),
        &out_dir,
        "decode_iq_experts",
        "iq_gate_report.txt",
        IQ_KERNEL_NAMES,
        "",
    );
    // Zweiter Bau derselben Quelle mit den Maßen von Qwen3.8-Flash-Next (512 Experten, Top-10, Typen IQ4_NL und Q2_0).
    let flash: Vec<&str> = IQ_KERNEL_NAMES.iter().copied().chain([
        "decode_moe_iq4_nl_gemv", "decode_moe_q2_0_gemv", "decode_iq3_s_gemv", "decode_iq4_nl_gemv", "decode_q2_0_gemv",
    ]).collect();
    compile_and_gate(
        &manifest_dir.join("kernels/decode_iq_experts.cl"),
        &out_dir,
        "decode_iq_experts_flash",
        "iq_flash_gate_report.txt",
        &flash,
        " -DFLASH_NEXT",
    );
}

/// Ziel-GPU für AOT-Übersetzung (`IKARUS_AOT_DEVICE`: `bmg-g31` B70 Vorgabe, `bmg-g21` B60, `bmg`).
fn aot_device() -> String {
    println!("cargo:rerun-if-env-changed=IKARUS_AOT_DEVICE");
    let dev = env::var("IKARUS_AOT_DEVICE").unwrap_or_else(|_| "bmg-g31".to_owned());
    assert!(matches!(dev.as_str(), "bmg-g31" | "bmg-g21" | "bmg"), "IKARUS_AOT_DEVICE muss bmg-g31, bmg-g21 oder bmg sein, gefunden: {dev}");
    dev
}

fn compile_and_gate(
    cl_src: &std::path::Path,
    out_dir: &std::path::Path,
    stem: &str,
    report_name: &str,
    kernels: &[&str],
    defines: &str,
) {
    let device = aot_device();
    let out_base = out_dir.join(stem);
    let out_bin = out_dir.join(format!("{stem}.bin"));

    let status = Command::new("ocloc")
        .args([
            "compile",
            "-file",
            cl_src.to_str().expect("utf8 path"),
            "-device",
            &device,
            "-output",
            out_base.to_str().expect("utf8 path"),
            "-output_no_suffix",
            "-options",
            &format!("-cl-std=CL3.0 -cl-mad-enable -cl-intel-greater-than-4GB-buffer-required{defines}"),
        ])
        .status()
        .expect("failed to invoke ocloc");
    assert!(status.success(), "ocloc compile {stem}.cl failed: {status}");

    // Disassemble into a clean temp dir and enforce SIMD16 + 0 spill gate on every kernel.
    let dis_dir = out_dir.join(format!("disasm_{stem}"));
    let _ = fs::remove_dir_all(&dis_dir);
    fs::create_dir_all(&dis_dir).expect("create disasm dir");

    let dstatus = Command::new("ocloc")
        .args([
            "disasm",
            "-file",
            out_bin.to_str().expect("utf8 path"),
            "-dump",
            dis_dir.to_str().expect("utf8 path"),
        ])
        .status()
        .expect("failed to invoke ocloc disasm");
    assert!(dstatus.success(), "ocloc disasm {stem} failed: {dstatus}");

    let ze_info = fs::read_to_string(dis_dir.join(".ze_info"))
        .expect("missing .ze_info after ocloc disasm");

    let mut report = String::new();
    for &kname in kernels {
        let meta = parse_and_validate_kernel(&ze_info, kname, 16, 128)
            .unwrap_or_else(|e| panic!("{e}"));
        report.push_str(&meta.format_report_line(true));
        report.push('\n');
    }

    fs::write(out_dir.join(report_name), report).expect("write gate report");
}

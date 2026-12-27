//! Eingebettete AOT-Zebin-Module (`ocloc -device bmg-g31`, 0 ms Runtime-JIT)
//! sowie Level-Zero-Launch-Geometrien für den Decode-Kern.

/// AOT-kompiliertes `bmg-g31`-Zebin-Modul für alle 12 Clean-Room-Decode-Kernel.
#[cfg(has_aot_zebin)]
pub const DECODE_OPS_ZEBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/decode_ops.bin"));
#[cfg(not(has_aot_zebin))]
pub const DECODE_OPS_ZEBIN: &[u8] = &[];

/// Vom Build-Gate erzeugter Prüfbericht (`simd=16 grf<=128 spill=0`).
#[cfg(has_aot_zebin)]
pub const DECODE_OPS_GATE_REPORT: &str =
    include_str!(concat!(env!("OUT_DIR"), "/gate_report.txt"));
#[cfg(not(has_aot_zebin))]
pub const DECODE_OPS_GATE_REPORT: &str = "";

/// AOT-kompiliertes `bmg-g31`-Zebin-Modul für alle 6 Routed-MoE-IQ-Experten-Kernel.
#[cfg(has_aot_zebin)]
pub const DECODE_IQ_EXPERTS_ZEBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/decode_iq_experts.bin"));
#[cfg(not(has_aot_zebin))]
pub const DECODE_IQ_EXPERTS_ZEBIN: &[u8] = &[];

/// Dieselbe Quelle mit den Maßen von Qwen3.8-Flash-Next (`-DFLASH_NEXT`), dazu dichte IQ3_S-, IQ4_NL- und Q2_0-Kernel.
#[cfg(has_aot_zebin)]
pub const DECODE_IQ_EXPERTS_FLASH_ZEBIN: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/decode_iq_experts_flash.bin"));
#[cfg(not(has_aot_zebin))]
pub const DECODE_IQ_EXPERTS_FLASH_ZEBIN: &[u8] = &[];

/// Vom Build-Gate erzeugter Prüfbericht für die 6 Routed-MoE-IQ-Kernel.
#[cfg(has_aot_zebin)]
pub const DECODE_IQ_EXPERTS_GATE_REPORT: &str =
    include_str!(concat!(env!("OUT_DIR"), "/iq_gate_report.txt"));
#[cfg(not(has_aot_zebin))]
pub const DECODE_IQ_EXPERTS_GATE_REPORT: &str = "";

/// Level-Zero-Launch-Geometrie (`zeGroupCount` + `zeKernelSetGroupSize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchGeometry {
    pub group_size: [u32; 3],
    pub group_count: [u32; 3],
}

/// Launch-Geometrie für `decode_rmsnorm_f32`: 1 SG16 je Zeile.
pub const fn rmsnorm_launch(rows: u32) -> LaunchGeometry {
    LaunchGeometry {
        group_size: [16, 1, 1],
        group_count: [rows, 1, 1],
    }
}

/// Launch-Geometrie für `decode_swiglu_f32`: 16-Thread-Gruppen über `total_elems`.
pub const fn swiglu_launch(total_elems: u32) -> LaunchGeometry {
    LaunchGeometry {
        group_size: [16, 1, 1],
        group_count: [total_elems.div_ceil(16), 1, 1],
    }
}

/// Launch-Geometrie für `decode_gdn_step_fp32`: 8 SG16 je WG (128 Spalten je WG = 1 Head je Xe2-Core).
pub const fn gdn_step_launch(d_v: u32, n_heads: u32, batch: u32) -> LaunchGeometry {
    LaunchGeometry {
        group_size: [16, 8, 1],
        group_count: [d_v.div_ceil(128), n_heads, batch],
    }
}

/// Launch-Geometrie für alle 7 dichten GEMVs: 8 SG16 je WG (8 Ausgabeköpfe teilen `act` im Xe2-L1).
pub const fn gemv_launch(n_out: u32, split_k: u32) -> LaunchGeometry {
    LaunchGeometry {
        group_size: [16, 8, 1],
        group_count: [n_out.div_ceil(8), split_k, 1],
    }
}

/// Launch-Geometrie für `decode_qsa_attention_ikv4_split`: 1 SG16 je `(q_head, split_kv, batch)`.
pub const fn qsa_attention_split_launch(
    n_q_heads: u32,
    split_kv: u32,
    batch: u32,
) -> LaunchGeometry {
    LaunchGeometry {
        group_size: [16, 1, 1],
        group_count: [n_q_heads, split_kv, batch],
    }
}

/// Launch-Geometrie für `decode_qsa_attention_ikv4` und `decode_qsa_reduce_f32`: 1 SG16 je `(q_head, batch)`.
pub const fn qsa_attention_launch(n_q_heads: u32, batch: u32) -> LaunchGeometry {
    LaunchGeometry {
        group_size: [16, 1, 1],
        group_count: [n_q_heads, batch, 1],
    }
}

/// Launch-Geometrie für `decode_moe_router_topk8`: 1 SG16 je Zeile über alle 256 Experten.
pub const fn moe_router_launch(rows: u32) -> LaunchGeometry {
    LaunchGeometry {
        group_size: [16, 1, 1],
        group_count: [rows, 1, 1],
    }
}

/// Launch-Geometrie für `decode_moe_combine_f32`: 16-Thread-Gruppen über `(dim, rows)`.
pub const fn moe_combine_launch(dim: u32, rows: u32) -> LaunchGeometry {
    LaunchGeometry {
        group_size: [16, 1, 1],
        group_count: [dim.div_ceil(16), rows, 1],
    }
}

/// Launch-Geometrie für alle 6 Routed-MoE-IQ-Kernel: 8 SG16 je WG (8 Zeilen teilen `act` + `iq_tables` im L1).
pub const fn moe_iq_gemv_launch(n_out: u32, split_k: u32) -> LaunchGeometry {
    LaunchGeometry {
        group_size: [16, 8, 1],
        group_count: [n_out.div_ceil(8), 8, split_k],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_zebin_has_elf_header_and_all_six_kernels_pass_aot_gate() {
        // Intel zebin ist ein 64-Bit-ELF (`\x7fELF`).
        assert!(DECODE_OPS_ZEBIN.len() > 1024);
        assert_eq!(&DECODE_OPS_ZEBIN[0..4], b"\x7fELF");

        let lines: Vec<&str> = DECODE_OPS_GATE_REPORT.lines().collect();
        assert_eq!(lines.len(), 27, "gate report:\n{DECODE_OPS_GATE_REPORT}");
        for line in lines {
            assert!(line.contains("simd=16"), "not SIMD16: {line}");
            assert!(!line.contains("grf=0 "), "unverified grf=0: {line}");
            assert!(
                line.contains("spill=0 ") || line.contains("spill=omitted "),
                "unexpected spill state: {line}"
            );
        }

        assert!(DECODE_IQ_EXPERTS_ZEBIN.len() > 1024);
        assert_eq!(&DECODE_IQ_EXPERTS_ZEBIN[0..4], b"\x7fELF");
        let iq_lines: Vec<&str> = DECODE_IQ_EXPERTS_GATE_REPORT.lines().collect();
        assert_eq!(iq_lines.len(), 8, "iq gate report:\n{DECODE_IQ_EXPERTS_GATE_REPORT}");
        for line in iq_lines {
            assert!(line.contains("simd=16"), "IQ not SIMD16: {line}");
            assert!(!line.contains("grf=0 "), "IQ unverified grf=0: {line}");
            assert!(
                line.contains("spill=0 ") || line.contains("spill=omitted "),
                "IQ unexpected spill state: {line}"
            );
        }
    }

    #[test]
    fn r8_ze_info_gate_distinguishes_missing_malformed_and_explicit_zero() {
        use crate::ze_info_gate::{OptionalMeta, parse_and_validate_kernel};

        // 1. Echtes ocloc-26.44.1-Format: spill_mem_size & slm_size bei Null ausgelassen -> omitted (nie als 0 ausgeben!)
        let omitted_ze = "\
---
version:         '1.74'
kernels:
  - name:            k_ok
    execution_env:
      grf_count:       128
      simd_size:       16
    payload_arguments:
      - arg_type:        arg_byvalue
";
        let m = parse_and_validate_kernel(omitted_ze, "k_ok", 16, 128).unwrap();
        assert_eq!(m.simd_size, 16);
        assert_eq!(m.grf_count, 128);
        assert_eq!(m.spill_mem_size, OptionalMeta::Omitted);
        assert_eq!(m.slm_size, OptionalMeta::Omitted);
        assert_eq!(m.format_report_line(true), "k_ok: simd=16 grf=128 spill=omitted slm=omitted");

        // 2. Explizite Null in execution_env -> Explicit(0) -> spill=0
        let explicit_zero = "\
kernels:
  - name:            k_zero
    execution_env:
      grf_count:       128
      simd_size:       16
      spill_mem_size:  0
      slm_size:        512
";
        let m0 = parse_and_validate_kernel(explicit_zero, "k_zero", 16, 128).unwrap();
        assert_eq!(m0.spill_mem_size, OptionalMeta::Explicit(0));
        assert_eq!(m0.slm_size, OptionalMeta::Explicit(512));
        assert_eq!(m0.format_report_line(true), "k_zero: simd=16 grf=128 spill=0 slm=512");

        // 3. Negativfälle, die auf e83abdc per unwrap_or(0) still durchrutschten:
        let missing_grf = "kernels:\n  - name: k\n    execution_env:\n      simd_size: 16\n";
        assert!(parse_and_validate_kernel(missing_grf, "k", 16, 128).is_err());

        let malformed_grf = "kernels:\n  - name: k\n    execution_env:\n      simd_size: 16\n      grf_count: abc\n";
        assert!(parse_and_validate_kernel(malformed_grf, "k", 16, 128).is_err());

        let zero_grf = "kernels:\n  - name: k\n    execution_env:\n      simd_size: 16\n      grf_count: 0\n";
        assert!(parse_and_validate_kernel(zero_grf, "k", 16, 128).is_err());

        let high_grf = "kernels:\n  - name: k\n    execution_env:\n      simd_size: 16\n      grf_count: 256\n";
        assert!(parse_and_validate_kernel(high_grf, "k", 16, 128).is_err());

        let malformed_spill = "kernels:\n  - name: k\n    execution_env:\n      simd_size: 16\n      grf_count: 128\n      spill_mem_size: bad\n";
        assert!(parse_and_validate_kernel(malformed_spill, "k", 16, 128).is_err());

        let positive_spill = "kernels:\n  - name: k\n    execution_env:\n      simd_size: 16\n      grf_count: 128\n      spill_mem_size: 64\n";
        assert!(parse_and_validate_kernel(positive_spill, "k", 16, 128).is_err());

        let malformed_slm = "kernels:\n  - name: k\n    execution_env:\n      simd_size: 16\n      grf_count: 128\n      slm_size: xyz\n";
        assert!(parse_and_validate_kernel(malformed_slm, "k", 16, 128).is_err());

        let missing_env = "kernels:\n  - name: k\n    payload_arguments:\n      - arg_type: arg_byvalue\n";
        assert!(parse_and_validate_kernel(missing_env, "k", 16, 128).is_err());

        let dup_key = "kernels:\n  - name: k\n    execution_env:\n      simd_size: 16\n      grf_count: 128\n      grf_count: 128\n";
        assert!(parse_and_validate_kernel(dup_key, "k", 16, 128).is_err());

        let missing_kernel = "kernels:\n  - name: other\n    execution_env:\n      simd_size: 16\n      grf_count: 128\n";
        assert!(parse_and_validate_kernel(missing_kernel, "k", 16, 128).is_err());

        // 4. Strukturproben (#1323): verschachteltes grf_count unter Unterobjekt & doppeltes execution_env abweisen
        let nested_grf = "\
kernels:
  - name: k
    execution_env:
      simd_size: 16
      unknown:
        grf_count: 128
";
        assert!(parse_and_validate_kernel(nested_grf, "k", 16, 128).is_err());

        let dup_env = "\
kernels:
  - name: k
    execution_env:
      simd_size: 16
      grf_count: 128
    payload_arguments:
      - arg_type: arg_byvalue
    execution_env:
      simd_size: 16
      grf_count: 129
";
        assert!(parse_and_validate_kernel(dup_env, "k", 16, 128).is_err());
    }

    #[test]
    fn launch_geometries_match_qwen4_b70_dims() {
        let gdn = gdn_step_launch(128, 32, 1);
        assert_eq!(gdn.group_size, [16, 8, 1]);
        assert_eq!(gdn.group_count, [1, 32, 1]);

        let lm_head = gemv_launch(248_320, 1);
        assert_eq!(lm_head.group_size, [16, 8, 1]);
        assert_eq!(lm_head.group_count, [31_040, 1, 1]);
    }
}

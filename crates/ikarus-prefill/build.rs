/// Ziel-GPU für AOT-Übersetzung (`IKARUS_AOT_DEVICE`: `bmg-g31` B70 Vorgabe, `bmg-g21` B60, `bmg`).
fn aot_device() -> String {
    println!("cargo:rerun-if-env-changed=IKARUS_AOT_DEVICE");
    let dev = std::env::var("IKARUS_AOT_DEVICE").unwrap_or_else(|_| "bmg-g31".to_owned());
    assert!(matches!(dev.as_str(), "bmg-g31" | "bmg-g21" | "bmg"), "IKARUS_AOT_DEVICE muss bmg-g31, bmg-g21 oder bmg sein, gefunden: {dev}");
    dev
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var_os("CARGO_FEATURE_LEVEL_ZERO").is_none() {
        return;
    }
    let device = aot_device();
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let mut combined = String::from("#define DIRECT_POOL 1\n");
    for file in ["dense", "group", "unpack16", "xmx", "flash_experts", "gdn", "scan", "qsa"] {
        let path = format!("kernels/{file}.cl");
        println!("cargo:rerun-if-changed={path}");
        combined.push_str(&std::fs::read_to_string(path).unwrap());
        combined.push('\n');
    }
    std::fs::write(out.join("all.cl"), combined).unwrap();
    // "all_flash": dieselbe Quelle mit den Maßen von Qwen3.8-Flash-Next.
    let icpx = std::env::var("ICPX")
        .unwrap_or_else(|_| "/opt/intel/oneapi/compiler/latest/bin/icpx".to_owned());
    // Jede Übersetzung hat eigene Ausgabedateien, daher laufen alle zugleich.
    std::thread::scope(|sc| {
    for name in ["index", "topk", "dense", "gdn", "qsa", "all", "all_flash"] {
        let (out, device) = (&out, &device);
        sc.spawn(move || {
        let combined = name.starts_with("all");
        let path = if combined {
            out.join("all.cl").to_str().unwrap().to_owned()
        } else {
            format!("kernels/{name}.cl")
        };
        if !combined {
            println!("cargo:rerun-if-changed={path}");
        }
        let status = std::process::Command::new("ocloc")
            .args([
                "compile",
                "-device",
                device.as_str(),
                "-file",
                &path,
                "-options",
                if name == "all_flash" { "-cl-std=CL2.0 -DFLASH_NEXT" } else { "-cl-std=CL2.0" },
                "-out_dir",
            ])
            .arg(std::env::var_os("OUT_DIR").unwrap())
            .args(["-output", name, "-output_no_suffix"])
            .status()
            .expect("ocloc required for level-zero");
        assert!(status.success(), "offline compilation failed for {path}");
        });
    }
    println!("cargo:rerun-if-changed=kernels/esimd_rows.hpp");
    println!("cargo:rerun-if-changed=kernels/esimd_iq.hpp");
    println!("cargo:rerun-if-changed=kernels/esimd_dense.hpp");
    println!("cargo:rerun-if-changed=kernels/esimd_q8.hpp");
    println!("cargo:rerun-if-changed=kernels/esimd_vnni.hpp");
    // Neon-2: Compile native Level Zero ESIMD zebins (W4A8 MoE + W8A8 Dense) via Intel icpx (no SYCL runtime needed).
    for (stem, xs_opts) in [
        ("esimd_w4a8", "-device bmg -options -ze-intel-enable-auto-large-GRF-mode"),
        ("esimd_w8a8", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_qsa", "-device bmg -options -ze-intel-enable-auto-large-GRF-mode"),
        ("esimd_qsa_flash", "-device bmg -options -ze-intel-enable-auto-large-GRF-mode"),
        ("esimd_gdn", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_gdn_hl", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_experts", "-device bmg"),
        ("esimd_dense_rows", "-device bmg -options -ze-intel-enable-auto-large-GRF-mode"),
        ("esimd_dense_wave", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_dense_eight", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_q8_rows", "-device bmg -options -ze-intel-enable-auto-large-GRF-mode"),
        ("esimd_q8_eight", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_gemm", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_tiles", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_direct", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_gdn48", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_qsa_rows", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_hc", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_index", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_nano", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_vit", "-device bmg -options -ze-opt-large-register-file"),
        ("esimd_vit_pixtral", "-device bmg -options -ze-opt-large-register-file"),
    ] {
        let (out, icpx) = (&out, &icpx);
        sc.spawn(move || {
        let rel = format!("kernels/{}.cpp", stem.trim_end_matches("_flash").trim_end_matches("_pixtral"));
        println!("cargo:rerun-if-changed={rel}");
        let esimd_src = std::fs::canonicalize(&rel).unwrap();
        let esimd_tmp = out.join(format!("{stem}_tmp"));
        let _ = std::fs::remove_dir_all(&esimd_tmp);
        std::fs::create_dir_all(&esimd_tmp).unwrap();
        let mut cmd = std::process::Command::new(icpx);
        cmd.current_dir(&esimd_tmp)
            .args([
                "-fsycl",
                "-fsycl-device-code-split=off",
                "-O3",
                "-fsycl-targets=spir64_gen",
                "-Xs",
                xs_opts,
                "-save-temps",
                "-shared",
                "-fPIC",
            ]);
        // Preserve exact IEEE FP32 evaluation + FMA contraction for 0-ULP OpenCL parity in esimd_w8a8.
        if ["esimd_gemm", "esimd_tiles", "esimd_direct", "esimd_gdn48", "esimd_qsa_rows", "esimd_hc", "esimd_index", "esimd_nano"].contains(&stem) { cmd.arg("-std=c++20"); }
        if stem.ends_with("_flash") { cmd.arg("-DFLASH_NEXT"); }
        if stem.ends_with("_pixtral") { cmd.arg("-DPIXTRAL"); }
        // esimd_dense_rows, esimd_experts: a row must round the same alone and next to others.
        if ["esimd_w8a8", "esimd_dense_rows", "esimd_dense_wave", "esimd_dense_eight", "esimd_q8_rows", "esimd_q8_eight", "esimd_experts", "esimd_gemm", "esimd_tiles", "esimd_direct", "esimd_gdn48", "esimd_qsa_rows", "esimd_hc", "esimd_index", "esimd_nano"].contains(&stem) {
            cmd.args(["-fp-model=precise", "-ffp-contract=fast"]);
        }
        let esimd_status = cmd
            .arg(&esimd_src)
            .args(["-o", &format!("{stem}.so")])
            .status()
            .expect("icpx required to compile ESIMD zebin");
        assert!(esimd_status.success(), "icpx ESIMD compilation failed for {rel}");
        let prefix = format!("{}-sycl-spir64_gen-", stem.trim_end_matches("_flash").trim_end_matches("_pixtral"));
        let mut zebin_found = None;
        for entry in std::fs::read_dir(&esimd_tmp).unwrap() {
            let p = entry.unwrap().path();
            if let Some(fname) = p.file_name().and_then(|s| s.to_str())
                && fname.starts_with(&prefix)
                && fname.ends_with(".out")
                && let Ok(bytes) = std::fs::read(&p)
                && bytes.starts_with(b"\x7fELF")
            {
                zebin_found = Some(bytes);
                break;
            }
        }
        let zebin = zebin_found.unwrap_or_else(|| panic!("ESIMD ELF zebin not found for {stem}"));
        std::fs::write(out.join(format!("{stem}.bin")), zebin).unwrap();
        let _ = std::fs::remove_dir_all(&esimd_tmp);
        });
    }
    });
}

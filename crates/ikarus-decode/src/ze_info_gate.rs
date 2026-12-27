// Strikter `.ze_info`-Metadaten-Parser für das AOT-Gate (`ocloc disasm`, Format `version: '1.74'`).
//
// Empirisches Compilerformat (`ocloc 26.44.1`, `bmg-g31`):
// - Pflichtfelder in `execution_env`: `simd_size` (muss 16 sein), `grf_count` (muss 1..=128 sein).
// - Optionale Felder in `execution_env` (von `ocloc` bei Null ausgelassen): `spill_mem_size`, `slm_size`.
// - Fehlende Pflichtfelder, fehlendes `execution_env`, doppelte Schlüssel oder unlesbare Werte
//   (z. B. `spill_mem_size: bad`, `grf_count: abc`) werden hart abgewiesen statt still als `0` gewertet.
// - Ausgelassene optionale Felder werden im Bericht explizit als `omitted` ausgewiesen, nie als `0`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptionalMeta {
    Explicit(u64),
    Omitted,
}

impl OptionalMeta {
    pub fn format_value(self) -> String {
        match self {
            OptionalMeta::Explicit(v) => v.to_string(),
            OptionalMeta::Omitted => "omitted".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelMeta {
    pub name: String,
    pub simd_size: u64,
    pub grf_count: u64,
    pub spill_mem_size: OptionalMeta,
    pub slm_size: OptionalMeta,
}

impl KernelMeta {
    pub fn format_report_line(&self, include_slm: bool) -> String {
        if include_slm {
            format!(
                "{}: simd={} grf={} spill={} slm={}",
                self.name,
                self.simd_size,
                self.grf_count,
                self.spill_mem_size.format_value(),
                self.slm_size.format_value()
            )
        } else {
            format!(
                "{}: simd={} grf={} spill={}",
                self.name,
                self.simd_size,
                self.grf_count,
                self.spill_mem_size.format_value()
            )
        }
    }
}

pub fn parse_and_validate_kernel(
    ze_info: &str,
    name: &str,
    expected_simd: u64,
    max_grf: u64,
) -> Result<KernelMeta, String> {
    let block = extract_kernel_block(ze_info, name)?;
    let env_lines = extract_execution_env_lines(&block, name)?;

    let simd_size = parse_required_u64(&env_lines, name, "simd_size")?;
    let grf_count = parse_required_u64(&env_lines, name, "grf_count")?;
    let spill_mem_size = parse_optional_u64(&env_lines, name, "spill_mem_size")?;
    let slm_size = parse_optional_u64(&env_lines, name, "slm_size")?;

    if simd_size != expected_simd {
        return Err(format!(
            "AOT gate failed: {name} simd_size={simd_size} != {expected_simd}"
        ));
    }
    if grf_count == 0 || grf_count > max_grf {
        return Err(format!(
            "AOT gate failed: {name} grf_count={grf_count} out of 1..={max_grf}"
        ));
    }
    if let OptionalMeta::Explicit(spill) = spill_mem_size {
        if spill != 0 {
            return Err(format!(
                "AOT gate failed: {name} spill_mem_size={spill} != 0"
            ));
        }
    }

    Ok(KernelMeta {
        name: name.to_string(),
        simd_size,
        grf_count,
        spill_mem_size,
        slm_size,
    })
}

fn extract_kernels_section(ze_info: &str) -> Result<String, String> {
    let mut in_kernels = false;
    let mut out = String::new();
    for line in ze_info.lines() {
        let is_top_level = !line.is_empty()
            && !line.starts_with(' ')
            && !line.starts_with('-')
            && !line.starts_with('#')
            && line != "---"
            && line != "...";
        if !in_kernels {
            if line.trim() == "kernels:" && is_top_level {
                in_kernels = true;
            }
            continue;
        }
        if is_top_level {
            break;
        }
        out.push_str(line);
        out.push('\n');
    }
    if !in_kernels {
        return Err("missing top-level `kernels:` section in .ze_info".into());
    }
    Ok(out)
}

fn extract_kernel_block(ze_info: &str, name: &str) -> Result<String, String> {
    let section = extract_kernels_section(ze_info)?;
    let mut found: Option<String> = None;
    let mut blocks = section.split("\n  - name:");
    let first = blocks.next().unwrap_or("");
    if let Some(rest) = first.strip_prefix("  - name:") {
        if block_name(rest) == name {
            found = Some(rest.to_string());
        }
    }
    for b in blocks {
        if block_name(b) == name {
            if found.is_some() {
                return Err(format!("duplicate kernel entry {name} in .ze_info"));
            }
            found = Some(b.to_string());
        }
    }
    found.ok_or_else(|| format!("kernel {name} missing in .ze_info"))
}

fn block_name(block: &str) -> &str {
    block
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .trim_matches('\'')
        .trim_matches('"')
}

fn extract_execution_env_lines<'a>(block: &'a str, name: &str) -> Result<Vec<&'a str>, String> {
    let mut in_env = false;
    let mut seen_env = false;
    let mut env_indent = 0usize;
    let mut child_indent: Option<usize> = None;
    let mut out = Vec::new();
    for line in block.lines().skip(1) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.len() - line.trim_start_matches(' ').len();
        if in_env {
            if indent <= env_indent {
                in_env = false;
            } else {
                let ci = *child_indent.get_or_insert(indent);
                if indent == ci {
                    out.push(trimmed);
                }
                // Tiefere Einrückungen (verschachtelte Unterobjekte wie `unknown:\n  grf_count: 128`)
                // sind keine unmittelbaren Felder von `execution_env` und werden ignoriert.
                continue;
            }
        }
        if trimmed == "execution_env:" {
            if seen_env {
                return Err(format!(
                    "kernel {name} has duplicate execution_env section in .ze_info"
                ));
            }
            seen_env = true;
            in_env = true;
            env_indent = indent;
            child_indent = None;
        }
    }
    if !seen_env || out.is_empty() {
        return Err(format!(
            "kernel {name} missing or empty execution_env section in .ze_info"
        ));
    }
    Ok(out)
}

fn parse_optional_u64(
    env_lines: &[&str],
    name: &str,
    key: &str,
) -> Result<OptionalMeta, String> {
    let prefix = format!("{key}:");
    let mut result: Option<u64> = None;
    for &line in env_lines {
        if let Some(rest) = line.strip_prefix(&prefix) {
            if result.is_some() {
                return Err(format!(
                    "kernel {name} has duplicate field {key} in execution_env"
                ));
            }
            let raw = rest.trim();
            let val = raw.parse::<u64>().map_err(|_| {
                format!("kernel {name} has malformed {key}={raw:?} in execution_env")
            })?;
            result = Some(val);
        }
    }
    Ok(match result {
        Some(v) => OptionalMeta::Explicit(v),
        None => OptionalMeta::Omitted,
    })
}

fn parse_required_u64(env_lines: &[&str], name: &str, key: &str) -> Result<u64, String> {
    match parse_optional_u64(env_lines, name, key)? {
        OptionalMeta::Explicit(v) => Ok(v),
        OptionalMeta::Omitted => Err(format!(
            "kernel {name} missing required field {key} in execution_env"
        )),
    }
}

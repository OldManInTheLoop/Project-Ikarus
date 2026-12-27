//! MTP-Kopf von Qwen3.8-Flash-Next. Das GGUF des Modells enthält keinen. Gelesen wird das Laufzeitformat von XeStrata
//! (`tools/mtp_rt.py`): `dense.txt` (Name, Art, Zeilen, Spalten, Versatz, Bytes), `dense.bin`, `experts.bin` und
//! wahlweise `draft_vocab.bin`. Der Block ist gebaut wie eine QSA-Schicht des Modells, nur seine Eingangsstufe ist eigen.
//! Er wird zur zusätzlichen Schicht des Katalogs; die Versätze sind künstlich und liegen hinter jeder Datei.

use crate::catalog::{Hc, Indexer, Layer, Mixer, Moe, NextN, Qsa, Tensor};
use crate::ggml::GgmlType as Ty;
use crate::gguf::{Error, Result};
use std::collections::HashMap;
use std::path::Path;

const BASE: u64 = 1 << 62;
const H: usize = 2560;
const FF: usize = 640;
const EXPERTS: usize = 512;
/// Q2_0: je 64 Werte eine F16-Skala, dann 16 Bytes Codes.
const GU_BLOCKS: usize = 2 * FF * H / 64;
const DOWN_BLOCKS: usize = H * FF / 64;

fn bad<T>(s: impl std::fmt::Display) -> Result<T> { Err(Error::Format(format!("MTP-Kopf: {s}"))) }

pub(crate) struct Head { pub(crate) layer: Layer, pub(crate) data: Vec<(u64, Vec<u8>)> }

/// Ein Experte aus `experts.bin` in GGUF-Zeilen. Dort stehen erst alle Codes (Gate- und Up-Zeilen im Wechsel, dann Down),
/// danach alle Skalen in derselben Reihenfolge.
fn unpack_expert(blob: &[u8], out: [&mut [u8]; 3]) {
    let (codes, scales) = blob.split_at((GU_BLOCKS + DOWN_BLOCKS) * 16);
    let [gate, up, down] = out;
    let row = H / 64;
    let put = |dst: &mut [u8], to: usize, from: usize| {
        dst[to * 18..][..2].copy_from_slice(&scales[from * 2..][..2]);
        dst[to * 18 + 2..][..16].copy_from_slice(&codes[from * 16..][..16]);
    };
    for r in 0..FF {
        for b in 0..row {
            put(gate, r * row + b, 2 * r * row + b);
            put(up, r * row + b, (2 * r + 1) * row + b);
        }
    }
    for b in 0..DOWN_BLOCKS { put(down, b, GU_BLOCKS + b); }
}

pub(crate) fn load(dir: &Path, index: usize) -> Result<Head> {
    let read = |n: &str| std::fs::read(dir.join(n)).or_else(|e| bad(format!("{}: {e}", dir.join(n).display())));
    let (table, dense) = (String::from_utf8(read("dense.txt")?).or_else(|_| bad("dense.txt"))?, read("dense.bin")?);
    let mut rows = HashMap::new();
    for l in table.lines().filter(|l| !l.trim().is_empty()) {
        let f: Vec<&str> = l.split_whitespace().collect();
        let [name, kind, r, c, off, len] = f[..] else { return bad(format!("dense.txt: {l}")) };
        let n = |s: &str| s.parse::<usize>().or_else(|_| bad(format!("dense.txt: {l}")));
        let (r, c, off, len) = (n(r)?, n(c)?, n(off)?, n(len)?);
        let (ty, want) = match kind {
            "f32" => (Ty::F32, r * c * 4), "bf16" => (Ty::BF16, r * c * 2), "q8_0" => (Ty::Q8_0, r * c / 32 * 34),
            _ => return bad(format!("Art {kind}")),
        };
        let Some(b) = off.checked_add(len).and_then(|e| dense.get(off..e)).filter(|_| len == want) else { return bad(format!("{name}: Länge")) };
        rows.insert(name.to_string(), (ty, r, c, b));
    }
    let (mut data, mut next) = (Vec::new(), BASE);
    let mut add = |name: &str, ty: Ty, dims: Vec<u64>, b: Vec<u8>| {
        let t = Tensor { name: format!("mtp.{name}"), ty, dims, shard: 0, file_offset: next, bytes: b.len() as u64 };
        next += (b.len() as u64).next_multiple_of(4096);
        data.push((t.file_offset, b));
        t
    };
    let get = |name: &str, r: usize, c: usize| match rows.get(name) {
        Some(&(ty, a, b, d)) if (a, b) == (r, c) => Ok((ty, d.to_vec())),
        Some(&(_, a, b, _)) => bad(format!("{name}: {a}×{b} statt {r}×{c}")),
        None => bad(format!("{name} fehlt")),
    };
    macro_rules! t { ($n:expr, $r:expr, $c:expr) => {{ let (ty, d) = get($n, $r, $c)?; add($n, ty, if $r == 1 { vec![$c as u64] } else { vec![$c as u64, $r as u64] }, d) }} }
    macro_rules! hc { ($p:expr) => {{
        let ((a, mut d), (b, i)) = (get(concat!($p, ".input_mix_weight_down.weight"), 320, 4 * H)?, get(concat!($p, ".block_inject_weight.weight"), 4, 4 * H)?);
        if a != b { return bad(concat!($p, ": down und inject verschieden")); }
        d.extend(i);
        Hc { norm: t!(concat!($p, ".hc_norm.weight"), 1, 4 * H), up: t!(concat!($p, ".input_mix_weight_up.weight"), 4 * H, 320),
             down_inject: add(concat!($p, ".down_inject"), a, vec![4 * H as u64, 324], d), inject: None }
    }} }
    let blob = (GU_BLOCKS + DOWN_BLOCKS) * 18;
    let packed = read("experts.bin")?;
    if packed.len() != EXPERTS * blob { return bad("experts.bin: Länge"); }
    let (gu, dn) = (GU_BLOCKS / 2 * 18, DOWN_BLOCKS * 18);
    let mut exps = [vec![0u8; EXPERTS * gu], vec![0u8; EXPERTS * gu], vec![0u8; EXPERTS * dn]];
    {
        let [g, u, d] = &mut exps;
        for (((b, g), u), d) in packed.chunks_exact(blob).zip(g.chunks_exact_mut(gu)).zip(u.chunks_exact_mut(gu)).zip(d.chunks_exact_mut(dn)) {
            unpack_expert(b, [g, u, d]);
        }
    }
    let [g, u, d] = exps;
    let e = EXPERTS as u64;
    // Für das Shared-Gate gibt es nur einen F32-Kernel.
    let shared_router = match get("mlp.shared_expert_gate.weight", 1, H)? {
        (Ty::BF16, b) => b.as_chunks::<2>().0.iter().flat_map(|b| f32::from_bits((u16::from_le_bytes(*b) as u32) << 16).to_le_bytes()).collect(),
        (Ty::F32, b) => b,
        (ty, _) => return bad(format!("shared_expert_gate: {ty}")),
    };
    let moe = Moe {
        router: t!("mlp.gate.weight", EXPERTS, H),
        gate_exps: add("gate_exps", Ty::Q2_0, vec![H as u64, FF as u64, e], g),
        up_exps: add("up_exps", Ty::Q2_0, vec![H as u64, FF as u64, e], u),
        down_exps: add("down_exps", Ty::Q2_0, vec![FF as u64, H as u64, e], d),
        shared_router: add("shared_router", Ty::F32, vec![H as u64], shared_router),
        gate_sh: t!("mlp.shared_expert.gate_proj.weight", FF, H), up_sh: t!("mlp.shared_expert.up_proj.weight", FF, H),
        down_sh: t!("mlp.shared_expert.down_proj.weight", H, FF),
    };
    // Die Attention des Kopfs ist dicht, der Indexer bleibt ungenutzt und zeigt auf dessen gemeinsame Projektion.
    let qk = t!("self_attn.indexer.index_qk_proj.weight", 640, H);
    let mixer = Mixer::Qsa(Qsa {
        q: t!("self_attn.q_proj.weight", 12288, H), k: t!("self_attn.k_proj.weight", 512, H), v: t!("self_attn.v_proj.weight", 512, H),
        out: t!("self_attn.o_proj.weight", H, 6144), q_norm: t!("self_attn.q_norm.weight", 1, 256), k_norm: t!("self_attn.k_norm.weight", 1, 256),
        indexer: Indexer { q_proj: qk.clone(), k_proj: qk, q_norm: t!("self_attn.indexer.q_layernorm.weight", 1, 128), k_norm: t!("self_attn.indexer.k_layernorm.weight", 1, 128) },
        compress: 4,
    });
    let nextn = NextN {
        eh_proj: t!("fc_hidden.weight", H, H), e_proj: Some(t!("fc_embedding.weight", H, H)),
        enorm: t!("pre_fc_norm_embedding.weight", 1, H), hnorm: t!("pre_fc_norm_hidden.weight", 1, 4 * H),
        hc_head_norm: t!("hyper_connection_mixer.hc_norm.weight", 1, 4 * H),
        hc_head_up: t!("hyper_connection_mixer.input_mix_weight_up.weight", 4 * H, 320),
        hc_head_down: t!("hyper_connection_mixer.input_mix_weight_down.weight", 320, 4 * H),
    };
    let layer = Layer { index, hc_attn: hc!("attn_hyper_connection"), mixer, hc_ffn: hc!("mlp_hyper_connection"), moe, ple: None, nextn: Some(nextn) };
    Ok(Head { layer, data })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expert_layout_round_trip() {
        // Blockweise mit XeStratas `blob_of` packen und wieder entpacken.
        let rows = |n: usize, s: u8| (0..n * 18).map(|i| (i as u32).wrapping_mul(2654435761).to_le_bytes()[3] ^ s).collect::<Vec<u8>>();
        let (g, u, d) = (rows(GU_BLOCKS / 2, 1), rows(GU_BLOCKS / 2, 2), rows(DOWN_BLOCKS, 3));
        let line = H / 64 * 18;
        let mut inter = Vec::new();
        for (a, b) in g.chunks(line).zip(u.chunks(line)) { inter.extend_from_slice(a); inter.extend_from_slice(b); }
        let all = [inter, d.clone()].concat();
        let blob: Vec<u8> = all.chunks(18).flat_map(|b| b[2..].to_vec()).chain(all.chunks(18).flat_map(|b| b[..2].to_vec())).collect();
        let mut o = [vec![0; g.len()], vec![0; u.len()], vec![0; d.len()]];
        let [a, b, c] = &mut o;
        unpack_expert(&blob, [a, b, c]);
        assert!(o == [g, u, d]);
    }
}

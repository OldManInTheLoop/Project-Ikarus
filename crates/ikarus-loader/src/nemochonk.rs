//! Typisierter Katalog für Mistral 5 Nano (GGUF-Architektur `nemochonk`).
//!
//! Wie `catalog.rs` für Qwen4: Jeder Tensor bekommt genau eine Rolle, jede Form wird gegen die
//! Kopfdaten geprüft, Unbekanntes, Fehlendes oder Überzähliges ist ein Fehler.
//! Die Quanttypen werden nur übernommen, nicht eingeschränkt: Das ist Sache der Kernel.
//! Rechenweg und Bedeutung: docs/rowsel/neubau-review/r2212/mistral.md, Referenz `ref/nemochonk_ref.py`.
//!
//! Die Engine kann dieses Modell noch nicht rechnen. `Model::load` lehnt es weiterhin ab.

use crate::catalog::{Take, Tensor};
use crate::dataset::Dataset;
use crate::ggml::GgmlType;
use crate::gguf::{Error, Result, Value};
use crate::offload::f16_to_f32;
use std::os::unix::fs::FileExt;

pub const ARCH: &str = "nemochonk";
/// Householder-Schritte je Token im DeltaProduct. Steht nicht im Kopf, folgt aus den Tensorformen
/// (`attn_k` = Schritte × Köpfe × Zustand) und wird dort geprüft.
pub const DELTA_STEPS: usize = 3;

fn bad<T>(s: impl Into<String>) -> Result<T> { Err(Error::Format(format!("Katalog nemochonk: {}", s.into()))) }

/// Wie die Router-Verschiebung `exp_probs_b` wirkt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiasSpace {
    /// Auswahl nach `σ(logit) + bias`.
    Score,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// Alle Schichten einschließlich MTP.
    pub n_layer: usize,
    pub n_nextn: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub head_dim: usize,
    /// Je Schicht: KV-Köpfe der Attention, 0 = DeltaProduct.
    pub kv_heads: Vec<usize>,
    /// Je Schicht: Breite des dichten FFN, 0 = keines.
    pub dense_ff: Vec<usize>,
    /// Je Schicht: Breite eines Experten, 0 = kein MoE.
    pub expert_ff: Vec<usize>,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub latent: usize,
    pub expert_scale: f64,
    pub expert_norm: bool,
    pub bias_space: BiasSpace,
    pub ssm_state: usize,
    pub ssm_inner: usize,
    pub ssm_heads: usize,
    pub ssm_conv: usize,
    pub hc_count: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    pub rms_eps: f64,
    /// Epsilon der LayerNorm im Indexer.
    pub layer_eps: f64,
    pub context: usize,
}

impl Config {
    pub fn from_dataset(ds: &Dataset) -> Result<Self> {
        let m = ds.meta();
        if ds.architecture() != Some(ARCH) { return bad(format!("Architektur {:?}", ds.architecture())); }
        let get = |k: &str| m.get(&format!("{ARCH}.{k}")).ok_or_else(|| Error::Format(format!("Katalog nemochonk: {k} fehlt oder hat den falschen Typ")));
        let miss = |k: &str| Error::Format(format!("Katalog nemochonk: {k} fehlt oder hat den falschen Typ"));
        let u = |k: &str| get(k)?.as_u64().map(|v| v as usize).ok_or_else(|| miss(k));
        let f = |k: &str| get(k)?.as_f64().ok_or_else(|| miss(k));
        let list = |k: &str| -> Result<Vec<usize>> {
            get(k)?.as_array().ok_or_else(|| miss(k))?.iter().map(|v| v.as_u64().map(|x| x as usize).ok_or_else(|| miss(k))).collect()
        };
        let expert_norm = match get("expert_weights_norm")? { Value::Bool(b) => *b, _ => return Err(miss("expert_weights_norm")) };
        let bias_space = match get("router_bias_space")?.as_str() {
            Some("score") => BiasSpace::Score,
            o => return bad(format!("router_bias_space {o:?} nicht unterstützt")),
        };
        let c = Config {
            n_layer: u("block_count")?, n_nextn: u("nextn_predict_layers")?, n_embd: u("embedding_length")?, n_vocab: u("vocab_size")?,
            n_head: u("attention.head_count")?, head_dim: u("attention.key_length")?,
            kv_heads: list("attention.head_count_kv")?, dense_ff: list("feed_forward_length")?, expert_ff: list("expert_feed_forward_length")?,
            n_expert: u("expert_count")?, n_expert_used: u("expert_used_count")?, latent: u("moe_latent_size")?,
            expert_scale: f("expert_weights_scale")?, expert_norm, bias_space,
            ssm_state: u("ssm.state_size")?, ssm_inner: u("ssm.inner_size")?, ssm_heads: u("ssm.group_count")?, ssm_conv: u("ssm.conv_kernel")?,
            hc_count: u("hyper_connection.count")?,
            idx_heads: u("attention.indexer.head_count")?, idx_dim: u("attention.indexer.key_length")?, idx_top_k: u("attention.indexer.top_k")?,
            rms_eps: f("attention.layer_norm_rms_epsilon")?, layer_eps: f("attention.layer_norm_epsilon")?, context: u("context_length")?,
        };
        if [&c.kv_heads, &c.dense_ff, &c.expert_ff].iter().any(|v| v.len() != c.n_layer) { return bad("Schichtlisten passen nicht zu block_count"); }
        // Die MTP-Schicht ist eine Attention-Schicht mit Experten; mehr als eine ist nicht belegt.
        if c.n_nextn > 1 || c.n_nextn >= c.n_layer { return bad(format!("nextn_predict_layers {}", c.n_nextn)); }
        if (c.n_main()..c.n_layer).any(|i| c.kv_heads[i] == 0 || c.expert_ff[i] == 0) { return bad("MTP-Schicht ohne Attention oder Experten"); }
        if let Some(i) = (0..c.n_layer).find(|&i| c.dense_ff[i] != 0 && c.expert_ff[i] != 0) { return bad(format!("Schicht {i}: dichtes FFN und Experten zugleich")); }
        if u("attention.value_length")? != c.head_dim { return bad("value_length ≠ key_length"); }
        if u("ssm.time_step_rank")? != c.ssm_heads { return bad("ssm.time_step_rank ≠ ssm.group_count"); }
        if u("expert_shared_count")? != 1 { return bad("expert_shared_count ≠ 1"); }
        // 2 = Sigmoid (llama.cpp).
        if u("expert_gating_func")? != 2 { return bad("expert_gating_func ist nicht Sigmoid"); }
        if c.n_expert_used == 0 || c.n_expert_used > c.n_expert { return bad("expert_used_count"); }
        if m.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()).map(|a| a.len()) != Some(c.n_vocab) { return bad("vocab_size passt nicht zu tokenizer.ggml.tokens"); }
        Ok(c)
    }

    /// Zahl der Hauptschichten ohne MTP.
    pub fn n_main(&self) -> usize { self.n_layer - self.n_nextn }
}

/// Lesen, Mischen und Schreiben der Ströme an einer Stelle; Werte liegen fertig aktiviert in der Datei.
#[derive(Clone, Debug)]
pub struct Hc { pub read: Tensor, pub mix: Tensor, pub write: Tensor }

#[derive(Clone, Debug)]
pub struct DeltaProduct {
    pub q: Tensor, pub k: Tensor, pub v: Tensor, pub gate: Tensor, pub out: Tensor,
    pub conv1d: Tensor, pub a: Tensor, pub alpha: Tensor, pub beta: Tensor, pub dt_bias: Tensor, pub norm: Tensor,
}

#[derive(Clone, Debug)]
pub struct Indexer {
    pub q: Tensor, pub k: Tensor, pub head_weight: Tensor,
    pub q_norm: Tensor, pub q_norm_bias: Tensor, pub k_norm: Tensor, pub k_norm_bias: Tensor,
}

#[derive(Clone, Debug)]
pub struct Attention { pub q: Tensor, pub k: Tensor, pub v: Tensor, pub out: Tensor, pub indexer: Indexer }

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // einmal gebaut, 41 Einträge
pub enum Mixer { DeltaProduct(DeltaProduct), Attention(Attention) }

#[derive(Clone, Debug)]
pub struct Moe {
    pub router: Tensor, pub router_bias: Tensor,
    /// Eingangsnorm von Router und Experten; sie lesen die Ströme vor dem Mixer über `read`.
    pub pre_norm: Tensor,
    /// `None` in der MTP-Schicht, die nur einen Strom hat.
    pub read: Option<Tensor>,
    pub latent_down: Tensor, pub latent_up: Tensor, pub routed_norm: Tensor,
    pub up_exps: Tensor, pub down_exps: Tensor, pub up_sh: Tensor, pub down_sh: Tensor,
}

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum FfnKind { Dense { up: Tensor, down: Tensor }, Moe(Moe) }

/// `hc` fehlt nur in der MTP-Schicht.
#[derive(Clone, Debug)]
pub struct Ffn { pub norm: Tensor, pub hc: Option<Hc>, pub kind: FfnKind }

#[derive(Clone, Debug)]
pub struct NextN { pub eh_proj: Tensor, pub enorm: Tensor, pub hnorm: Tensor, pub head_norm: Tensor }

#[derive(Clone, Debug)]
pub struct Layer {
    pub index: usize,
    pub norm: Tensor,
    pub hc: Option<Hc>,
    pub mixer: Mixer,
    /// Acht Hauptschichten haben kein FFN.
    pub ffn: Option<Ffn>,
    pub nextn: Option<NextN>,
}

#[derive(Clone, Debug)]
pub struct Catalog {
    pub config: Config,
    pub token_embd: Tensor,
    pub output: Tensor,
    pub output_norm: Tensor,
    pub head_read: Tensor,
    pub layers: Vec<Layer>,
}

impl Catalog {
    pub fn build(ds: &Dataset) -> Result<Self> {
        let c = Config::from_dataset(ds)?;
        let mut k = Take::new(ds);
        let (e, s) = (c.n_embd, c.hc_count);
        let mut layers = Vec::with_capacity(c.n_layer);
        for i in 0..c.n_layer {
            let p = |n: &str| format!("blk.{i}.{n}");
            let main = i < c.n_main();
            let hc = |k: &mut Take, w: &str| -> Result<Option<Hc>> {
                if !main { return Ok(None); }
                Ok(Some(Hc {
                    read: k.t(&p(&format!("hc_{w}_read.weight")), &[s])?,
                    mix: k.t(&p(&format!("hc_{w}_mix.weight")), &[s, s])?,
                    write: k.t(&p(&format!("hc_{w}_write.weight")), &[s])?,
                }))
            };
            let norm = k.t(&p("attn_norm.weight"), &[e])?;
            let hc_attn = hc(&mut k, "attn")?;
            let mixer = if c.kv_heads[i] == 0 {
                let (h, qk, inner) = (c.ssm_heads, c.ssm_heads * c.ssm_state, c.ssm_inner);
                Mixer::DeltaProduct(DeltaProduct {
                    q: k.t(&p("attn_q.weight"), &[e, qk])?,
                    k: k.t(&p("attn_k.weight"), &[e, DELTA_STEPS * qk])?,
                    v: k.t(&p("attn_v.weight"), &[e, DELTA_STEPS * inner])?,
                    gate: k.t(&p("attn_gate.weight"), &[e, inner])?,
                    out: k.t(&p("attn_output.weight"), &[inner, e])?,
                    conv1d: k.t(&p("ssm_conv1d.weight"), &[c.ssm_conv, (1 + DELTA_STEPS) * qk + DELTA_STEPS * inner])?,
                    a: k.t(&p("ssm_a.weight"), &[h])?,
                    alpha: k.t(&p("ssm_alpha.weight"), &[e, h])?,
                    beta: k.t(&p("ssm_beta.weight"), &[e, DELTA_STEPS * h])?,
                    dt_bias: k.t(&p("ssm_dt.bias"), &[h])?,
                    norm: k.t(&p("ssm_norm.weight"), &[inner])?,
                })
            } else {
                let (kv, id) = (c.kv_heads[i] * c.head_dim, c.idx_dim);
                Mixer::Attention(Attention {
                    q: k.t(&p("attn_q.weight"), &[e, c.n_head * c.head_dim])?,
                    k: k.t(&p("attn_k.weight"), &[e, kv])?,
                    v: k.t(&p("attn_v.weight"), &[e, kv])?,
                    out: k.t(&p("attn_output.weight"), &[c.n_head * c.head_dim, e])?,
                    indexer: Indexer {
                        q: k.t(&p("indexer.attn_q_b.weight"), &[e, c.idx_heads * id])?,
                        k: k.t(&p("indexer.attn_k.weight"), &[e, id])?,
                        head_weight: k.t(&p("indexer.proj.weight"), &[e, c.idx_heads])?,
                        q_norm: k.t(&p("indexer.q_norm.weight"), &[e])?,
                        q_norm_bias: k.t(&p("indexer.q_norm.bias"), &[e])?,
                        k_norm: k.t(&p("indexer.k_norm.weight"), &[id])?,
                        k_norm_bias: k.t(&p("indexer.k_norm.bias"), &[id])?,
                    },
                })
            };
            let ffn = if c.dense_ff[i] == 0 && c.expert_ff[i] == 0 { None } else {
                let norm = k.t(&p("ffn_norm.weight"), &[e])?;
                let hc = hc(&mut k, "ffn")?;
                let kind = if c.expert_ff[i] == 0 {
                    let ff = c.dense_ff[i];
                    FfnKind::Dense { up: k.t(&p("ffn_up.weight"), &[e, ff])?, down: k.t(&p("ffn_down.weight"), &[ff, e])? }
                } else {
                    let (ff, l, n) = (c.expert_ff[i], c.latent, c.n_expert);
                    FfnKind::Moe(Moe {
                        router: k.t(&p("ffn_gate_inp.weight"), &[e, n])?,
                        router_bias: k.t(&p("exp_probs_b.bias"), &[n])?,
                        pre_norm: k.t(&p("ffn_pre_exp_norm.weight"), &[e])?,
                        read: if main { Some(k.t(&p("hc_moe_read.weight"), &[s])?) } else { None },
                        latent_down: k.t(&p("ffn_latent_down.weight"), &[e, l])?,
                        latent_up: k.t(&p("ffn_latent_up.weight"), &[l, e])?,
                        routed_norm: k.t(&p("ffn_routed_norm.weight"), &[l])?,
                        up_exps: k.t(&p("ffn_up_exps.weight"), &[l, ff, n])?,
                        down_exps: k.t(&p("ffn_down_exps.weight"), &[ff, l, n])?,
                        up_sh: k.t(&p("ffn_up_shexp.weight"), &[e, ff])?,
                        down_sh: k.t(&p("ffn_down_shexp.weight"), &[ff, e])?,
                    })
                };
                Some(Ffn { norm, hc, kind })
            };
            let nextn = if main { None } else {
                Some(NextN {
                    eh_proj: k.t(&p("nextn.eh_proj.weight"), &[2 * e, e])?,
                    enorm: k.t(&p("nextn.enorm.weight"), &[e])?,
                    hnorm: k.t(&p("nextn.hnorm.weight"), &[e])?,
                    head_norm: k.t(&p("nextn.shared_head_norm.weight"), &[e])?,
                })
            };
            layers.push(Layer { index: i, norm, hc: hc_attn, mixer, ffn, nextn });
        }
        let token_embd = k.t("token_embd.weight", &[e, c.n_vocab])?;
        let output = k.t("output.weight", &[e, c.n_vocab])?;
        let output_norm = k.t("output_norm.weight", &[e])?;
        let head_read = k.t("hc_head_read.weight", &[s])?;
        k.finish()?;
        Ok(Catalog { config: c, token_embd, output, output_norm, head_read, layers })
    }

    /// Alle Tensoren außer den ausgelagerten Experten (`expert_tensors`); optional ohne MTP-Schicht.
    pub fn dense_tensors(&self, with_mtp: bool) -> Vec<&Tensor> {
        let mut v = vec![&self.token_embd, &self.output, &self.output_norm, &self.head_read];
        for l in self.layers.iter().filter(|l| with_mtp || l.nextn.is_none()) {
            v.push(&l.norm);
            for h in l.hc.iter().chain(l.ffn.iter().filter_map(|f| f.hc.as_ref())) { v.extend([&h.read, &h.mix, &h.write]); }
            match &l.mixer {
                Mixer::DeltaProduct(d) => v.extend([&d.q, &d.k, &d.v, &d.gate, &d.out, &d.conv1d, &d.a, &d.alpha, &d.beta, &d.dt_bias, &d.norm]),
                Mixer::Attention(a) => {
                    let x = &a.indexer;
                    v.extend([&a.q, &a.k, &a.v, &a.out, &x.q, &x.k, &x.head_weight, &x.q_norm, &x.q_norm_bias, &x.k_norm, &x.k_norm_bias]);
                }
            }
            if let Some(f) = &l.ffn {
                v.push(&f.norm);
                match &f.kind {
                    FfnKind::Dense { up, down } => v.extend([up, down]),
                    FfnKind::Moe(m) => {
                        v.extend([&m.router, &m.router_bias, &m.pre_norm, &m.latent_down, &m.latent_up, &m.routed_norm, &m.up_sh, &m.down_sh]);
                        v.extend(&m.read);
                    }
                }
            }
            if let Some(n) = &l.nextn { v.extend([&n.eh_proj, &n.enorm, &n.hnorm, &n.head_norm]); }
        }
        v
    }

    /// Je MoE-Schicht (Schichtnummer, up, down).
    pub fn expert_tensors(&self) -> Vec<(usize, &Tensor, &Tensor)> {
        self.layers.iter().filter_map(|l| match l.ffn.as_ref().map(|f| &f.kind) {
            Some(FfnKind::Moe(m)) => Some((l.index, &m.up_exps, &m.down_exps)),
            _ => None,
        }).collect()
    }
}

/// Mischfaktor je Strom. Die Kernel rechnen nur die Diagonale, jeder andere Wert ungleich null ist ein Fehler.
pub fn mix_diagonal(ds: &Dataset, hc: &Hc) -> Result<Vec<f32>> {
    let (t, n) = (&hc.mix, hc.mix.dims[0] as usize);
    if t.ty != GgmlType::F16 || t.dims != [n as u64; 2] { return bad(format!("{}: {:?} {:?}, erwartet F16 quadratisch", t.name, t.ty, t.dims)); }
    let mut b = vec![0; 2 * n * n];
    std::fs::File::open(&ds.shards[t.shard].path)?.read_exact_at(&mut b, t.file_offset)?;
    let mut out = Vec::with_capacity(n);
    for (i, w) in b.chunks_exact(2).enumerate() {
        let u = u16::from_le_bytes([w[0], w[1]]);
        if i % (n + 1) == 0 { out.push(f16_to_f32(u)); }
        else if u & 0x7fff != 0 { return bad(format!("{}: Wert neben der Diagonale", t.name)); }
    }
    if out.iter().any(|v| !v.is_finite()) { return bad(format!("{}: kein endlicher Wert", t.name)); }
    Ok(out)
}

/// Dateibereich (Shard, absoluter Versatz, Bytes) eines Experten in einem Tensor `[k, n, Experten]`.
pub fn expert_range(t: &Tensor, expert: usize) -> Result<(usize, u64, u64)> {
    let n = match t.dims[..] { [_, _, n] => n, _ => return bad(format!("{}: kein Expertentensor", t.name)) };
    if expert as u64 >= n || !t.bytes.is_multiple_of(n) { return bad(format!("{}: Experte {expert} von {n}", t.name)); }
    let b = t.bytes / n;
    Ok((t.shard, t.file_offset + b * expert as u64, b))
}

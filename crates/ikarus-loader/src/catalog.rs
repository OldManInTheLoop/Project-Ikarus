//! Typisierter Katalog der Qwen4-Gewichte (Architektur `qwen4exp`).
//!
//! Jeder Tensor des Dateisatzes wird genau einmal einer Rolle zugeordnet und seine
//! Form gegen die Modellkonfiguration geprüft. Unbekannte, fehlende oder doppelt
//! genutzte Tensoren sind ein Fehler: Der Katalog rät nichts.
//! Formen in GGUF-Reihenfolge, `dims[0]` ist die Eingabe-/Zeilenachse.

use crate::dataset::Dataset;
use crate::ggml::GgmlType;
use crate::gguf::{Error, Result};
use std::collections::HashSet;

fn bad<T>(s: impl Into<String>) -> Result<T> { Err(Error::Format(format!("Katalog: {}", s.into()))) }

/// Modellkonfiguration aus den GGUF-Metadaten.
#[derive(Clone, Debug)]
pub struct Config {
    pub n_layer: usize,
    pub n_nextn: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_ff: usize,
    pub shared_ff: usize,
    pub ssm_state: usize,
    pub ssm_inner: usize,
    pub ssm_groups: usize,
    pub ssm_heads: usize,
    pub ssm_conv: usize,
    pub hc_count: usize,
    pub hc_rank: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    pub rope_dims: usize,
    pub rope_base: f64,
    pub rms_eps: f64,
    pub context: usize,
    pub ple_dim: usize,
    pub ple_layers: Vec<usize>,
    /// Je Schicht: rekurrent (GDN) oder volle Attention (QSA).
    pub recurrent: Vec<bool>,
    pub compress: Vec<u64>,
}

impl Config {
    pub fn from_dataset(ds: &Dataset) -> Result<Self> {
        let m = ds.meta();
        if ds.architecture() != Some("qwen4exp") { return bad(format!("Architektur {:?}, erwartet qwen4exp", ds.architecture())); }
        let u = |k: &str| -> Result<usize> {
            m.get(&format!("qwen4exp.{k}")).and_then(|v| v.as_u64()).map(|v| v as usize)
                .ok_or_else(|| Error::Format(format!("Katalog: qwen4exp.{k} fehlt")))
        };
        let f = |k: &str| -> Result<f64> {
            m.get(&format!("qwen4exp.{k}")).and_then(|v| v.as_f64()).ok_or_else(|| Error::Format(format!("Katalog: qwen4exp.{k} fehlt")))
        };
        let arr = |k: &str| -> Result<&[crate::gguf::Value]> {
            m.get(&format!("qwen4exp.{k}")).and_then(|v| v.as_array()).ok_or_else(|| Error::Format(format!("Katalog: qwen4exp.{k} fehlt")))
        };
        let n_layer = u("block_count")?;
        // Flash-Next führt weder `nextn_predict_layers` (keine MTP-Schicht) noch die Liste
        // `recurrent_layers`; dann gilt wie in llama.cpp: jede `full_attention_interval`-te Schicht ist QSA.
        let n_nextn = if m.get("qwen4exp.nextn_predict_layers").is_some() { u("nextn_predict_layers")? } else { 0 };
        let recurrent: Vec<bool> = if m.get("qwen4exp.attention.recurrent_layers").is_some() {
            arr("attention.recurrent_layers")?.iter()
                .map(|v| if let crate::gguf::Value::Bool(b) = v { Ok(*b) } else { bad("recurrent_layers kein Bool") }).collect::<Result<_>>()?
        } else {
            let every = u("full_attention_interval")?;
            if every == 0 || n_nextn != 0 { return bad("recurrent_layers fehlt und ist nicht ableitbar"); }
            (0..n_layer).map(|i| !(i + 1).is_multiple_of(every)).collect()
        };
        let compress: Vec<u64> = arr("attention.compress_ratios")?.iter()
            .map(|v| v.as_u64().ok_or_else(|| Error::Format("Katalog: compress_ratios".into()))).collect::<Result<_>>()?;
        let ple_layers: Vec<usize> = arr("ple.layers")?.iter()
            .map(|v| v.as_u64().map(|x| x as usize).ok_or_else(|| Error::Format("Katalog: ple.layers".into()))).collect::<Result<_>>()?;
        let n_vocab = m.get("tokenizer.ggml.tokens").and_then(|v| v.as_array()).map(|a| a.len())
            .ok_or_else(|| Error::Format("Katalog: tokenizer.ggml.tokens fehlt".into()))?;
        let ple_dim = ds.tensor("blk.1.ple_norm_key.weight").map(|t| t.info.dims[0] as usize).unwrap_or(0);
        let c = Config {
            n_layer, n_nextn, n_embd: u("embedding_length")?, n_vocab,
            n_head: u("attention.head_count")?, n_head_kv: u("attention.head_count_kv")?, head_dim: u("attention.key_length")?,
            n_expert: u("expert_count")?, n_expert_used: u("expert_used_count")?,
            expert_ff: u("expert_feed_forward_length")?, shared_ff: u("expert_shared_feed_forward_length")?,
            ssm_state: u("ssm.state_size")?, ssm_inner: u("ssm.inner_size")?, ssm_groups: u("ssm.group_count")?,
            ssm_heads: u("ssm.time_step_rank")?, ssm_conv: u("ssm.conv_kernel")?,
            hc_count: u("hyper_connection.count")?, hc_rank: u("hyper_connection.low_rank")?,
            idx_heads: u("attention.indexer.head_count")?, idx_dim: u("attention.indexer.key_length")?, idx_top_k: u("attention.indexer.top_k")?,
            rope_dims: u("rope.dimension_count")?, rope_base: f("rope.freq_base")?, rms_eps: f("attention.layer_norm_rms_epsilon")?,
            context: u("context_length")?, ple_dim, ple_layers, recurrent, compress,
        };
        if c.recurrent.len() != n_layer || c.compress.len() != n_layer { return bad("Schichtlisten passen nicht zu block_count"); }
        if c.n_nextn >= n_layer { return bad("nextn_predict_layers ≥ block_count"); }
        if u("attention.value_length")? != c.head_dim { return bad("value_length ≠ key_length"); }
        if c.ple_layers.iter().any(|&l| l >= n_layer) { return bad("ple.layers außerhalb"); }
        Ok(c)
    }
    /// Zahl der Hauptschichten ohne MTP.
    pub fn n_main(&self) -> usize { self.n_layer - self.n_nextn }

    fn form(&self) -> [usize; 9] {
        [self.n_main(), self.n_nextn, self.n_expert, self.n_expert_used, self.expert_ff, self.shared_ff, self.n_embd, self.hc_count, self.hc_rank]
    }
    /// Qwen3.8-Flash-Next: Experten passen nicht in den VRAM (`offload.rs`).
    pub fn is_flash_next(&self) -> bool { self.form() == [48, 0, 512, 10, 640, 640, 2560, 4, 320] }

    /// Formen, auf die Engine und Kernel zugeschnitten sind (dieselbe Schranke wie `Engine::build`).
    /// `Model::load` prüft sie vor dem Upload.
    pub fn check_engine_form(&self) -> Result<()> {
        let f = self.form();
        if f != [40, 1, 256, 8, 512, 512, 2048, 4, 256] && !self.is_flash_next() {
            return Err(Error::Format(format!("Modellform nicht unterstützt (nichts geladen): {} Schichten + {} MTP, {} Experten Top-{}, FF {}/{}, Einbettung {}, HC {}x{}",
                f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8])));
        }
        Ok(())
    }
}

/// Ein Tensor im Katalog: Herkunft und Form, bitgleich wie in der Datei.
#[derive(Clone, Debug)]
pub struct Tensor {
    pub name: String,
    pub ty: GgmlType,
    pub dims: Vec<u64>,
    pub shard: usize,
    pub file_offset: u64,
    pub bytes: u64,
}

#[derive(Clone, Debug)]
pub struct Moe {
    pub router: Tensor, pub gate_exps: Tensor, pub up_exps: Tensor, pub down_exps: Tensor,
    pub shared_router: Tensor, pub gate_sh: Tensor, pub up_sh: Tensor, pub down_sh: Tensor,
}

/// Hyper-Connection-Teil vor Attention bzw. vor FFN.
///
/// Qwen4 führt `down` und `inject` verschmolzen in `down_inject` (`inject` ist dann `None`),
/// Flash-Next getrennt: `down_inject` trägt dort nur die `down`-Zeilen.
/// Verschmolzene Reihenfolge: erst `down`, dann `inject`.
#[derive(Clone, Debug)]
pub struct Hc { pub norm: Tensor, pub up: Tensor, pub down_inject: Tensor, pub inject: Option<Tensor> }

/// Getrennte Ablage (Flash-Next): `qkv_gate` trägt nur q/k/v, `gate` den Rest (anderer Quanttyp
/// möglich); `beta_alpha` nur beta, `alpha` den Rest. Verschmolzen (Qwen4) sind beide `None`.
#[derive(Clone, Debug)]
pub struct Gdn {
    pub qkv_gate: Tensor, pub a: Tensor, pub beta_alpha: Tensor, pub conv1d: Tensor,
    pub dt_bias: Tensor, pub norm: Tensor, pub out: Tensor,
    pub gate: Option<Tensor>, pub alpha: Option<Tensor>,
}

#[derive(Clone, Debug)]
pub struct Indexer { pub q_proj: Tensor, pub k_proj: Tensor, pub q_norm: Tensor, pub k_norm: Tensor }

#[derive(Clone, Debug)]
pub struct Qsa {
    pub q: Tensor, pub k: Tensor, pub v: Tensor, pub out: Tensor, pub q_norm: Tensor, pub k_norm: Tensor,
    pub indexer: Indexer, pub compress: u64,
}

#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)] // einmal gebaut, 41 Einträge: Größe egal
pub enum Mixer { Gdn(Gdn), Qsa(Qsa) }

#[derive(Clone, Debug)]
pub struct Ple { pub conv1d: Tensor, pub key: Tensor, pub value: Tensor, pub norm_conv: Tensor, pub norm_key: Tensor, pub norm_query: Tensor }

/// `e_proj`: eigene Projektion der Einbettung (Flash-Next), `eh_proj` rechnet dann nur den Zustand. Sonst beide zusammen.
#[derive(Clone, Debug)]
pub struct NextN { pub eh_proj: Tensor, pub e_proj: Option<Tensor>, pub enorm: Tensor, pub hnorm: Tensor, pub hc_head_norm: Tensor, pub hc_head_up: Tensor, pub hc_head_down: Tensor }

#[derive(Clone, Debug)]
pub struct Layer {
    pub index: usize,
    pub hc_attn: Hc,
    pub mixer: Mixer,
    pub hc_ffn: Hc,
    pub moe: Moe,
    pub ple: Option<Ple>,
    pub nextn: Option<NextN>,
}

#[derive(Clone, Debug)]
pub struct Catalog {
    pub config: Config,
    pub token_embd: Tensor,
    pub output: Tensor,
    pub output_hc_norm: Tensor,
    pub output_hc_up: Tensor,
    pub output_hc_down: Tensor,
    /// PLE-Tabelle, bleibt auf der SSD.
    pub ple_table: Tensor,
    pub layers: Vec<Layer>,
}

/// Vergibt jeden Tensor genau einmal; `finish` lehnt Übriggebliebenes ab.
pub(crate) struct Take<'a> { ds: &'a Dataset, used: HashSet<String> }

impl<'a> Take<'a> {
    pub(crate) fn new(ds: &'a Dataset) -> Self { Take { ds, used: HashSet::new() } }

    pub(crate) fn finish(self) -> Result<()> {
        let unused: Vec<&str> = self.ds.tensors().map(|l| l.info.name.as_str()).filter(|n| !self.used.contains(*n)).collect();
        if !unused.is_empty() { return bad(format!("{} Tensoren ohne Rolle, z. B. {}", unused.len(), unused[0])); }
        Ok(())
    }

    pub(crate) fn t(&mut self, name: &str, dims: &[usize]) -> Result<Tensor> {
        let l = self.ds.tensor(name).ok_or_else(|| Error::Format(format!("Katalog: {name} fehlt")))?;
        let want: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
        // Manche Schreiber füllen auf vier Achsen mit Einsen auf (Mistral 5 Nano); das ist dieselbe Form.
        let same = l.info.dims.starts_with(&want) && l.info.dims[want.len()..].iter().all(|&d| d == 1);
        if !same { return bad(format!("{name}: Form {:?}, erwartet {want:?}", l.info.dims)); }
        if !self.used.insert(name.to_owned()) { return bad(format!("{name} doppelt zugeordnet")); }
        Ok(Tensor { name: name.to_owned(), ty: l.info.ty, dims: want, shard: l.shard, file_offset: l.file_offset, bytes: l.info.bytes })
    }

    /// Verschmolzener Tensor `fused` [k, a+b] oder die getrennten Teile [k, a] und [k, b].
    /// Liegt beides vor, bleiben die Teile ohne Rolle und der Katalog lehnt ab.
    fn joined(&mut self, fused: &str, first: &str, second: &str, k: usize, a: usize, b: usize) -> Result<(Tensor, Option<Tensor>)> {
        if self.ds.tensor(fused).is_none() && self.ds.tensor(first).is_some() {
            return Ok((self.t(first, &[k, a])?, Some(self.t(second, &[k, b])?)));
        }
        Ok((self.t(fused, &[k, a + b])?, None))
    }
}

impl Catalog {
    pub fn build(ds: &Dataset) -> Result<Self> {
        let c = Config::from_dataset(ds)?;
        let mut k = Take::new(ds);
        let (e, v) = (c.n_embd, c.n_vocab);
        let hc = c.n_embd * c.hc_count;
        let mut layers = Vec::with_capacity(c.n_layer);
        for i in 0..c.n_layer {
            let p = |s: &str| format!("blk.{i}.{s}");
            let mut hcp = |w: &str| -> Result<Hc> {
                let (down_inject, inject) = k.joined(&p(&format!("hc_{w}_down_inject.weight")), &p(&format!("hc_{w}_down.weight")),
                    &p(&format!("hc_{w}_inject.weight")), hc, c.hc_rank, c.hc_count)?;
                Ok(Hc {
                    norm: k.t(&p(&format!("hc_{w}_norm.weight")), &[hc])?,
                    up: k.t(&p(&format!("hc_{w}_up.weight")), &[c.hc_rank, hc])?,
                    down_inject, inject,
                })
            };
            let hc_attn = hcp("attn")?;
            let hc_ffn = hcp("ffn")?;
            let mixer = if c.recurrent[i] {
                let qk = c.ssm_groups * c.ssm_state;
                let conv_ch = 2 * qk + c.ssm_inner;
                let (qkv_gate, gate) = k.joined(&p("attn_qkv_gate.weight"), &p("attn_qkv.weight"), &p("attn_gate.weight"), e, conv_ch, c.ssm_inner)?;
                let (beta_alpha, alpha) = k.joined(&p("ssm_beta_alpha.weight"), &p("ssm_beta.weight"), &p("ssm_alpha.weight"), e, c.ssm_heads, c.ssm_heads)?;
                Mixer::Gdn(Gdn {
                    qkv_gate, gate, beta_alpha, alpha,
                    a: k.t(&p("ssm_a"), &[c.ssm_heads])?,
                    conv1d: k.t(&p("ssm_conv1d.weight"), &[c.ssm_conv, conv_ch])?,
                    dt_bias: k.t(&p("ssm_dt.bias"), &[c.ssm_heads])?,
                    norm: k.t(&p("ssm_norm.weight"), &[c.ssm_state])?,
                    out: k.t(&p("ssm_out.weight"), &[c.ssm_inner, e])?,
                })
            } else {
                let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
                Mixer::Qsa(Qsa {
                    // Q-Projektion enthält Query und Gate je Kopf.
                    q: k.t(&p("attn_q.weight"), &[e, 2 * nh * hd])?,
                    k: k.t(&p("attn_k.weight"), &[e, nkv * hd])?,
                    v: k.t(&p("attn_v.weight"), &[e, nkv * hd])?,
                    out: k.t(&p("attn_output.weight"), &[nh * hd, e])?,
                    q_norm: k.t(&p("attn_q_norm.weight"), &[hd])?,
                    k_norm: k.t(&p("attn_k_norm.weight"), &[hd])?,
                    indexer: Indexer {
                        q_proj: k.t(&p("indexer.q_proj.weight"), &[e, c.idx_heads * c.idx_dim])?,
                        k_proj: k.t(&p("indexer.k_proj.weight"), &[e, c.idx_dim])?,
                        q_norm: k.t(&p("indexer.q_norm.weight"), &[c.idx_dim])?,
                        k_norm: k.t(&p("indexer.k_norm.weight"), &[c.idx_dim])?,
                    },
                    compress: c.compress[i],
                })
            };
            let (ne, ff, sf) = (c.n_expert, c.expert_ff, c.shared_ff);
            let moe = Moe {
                router: k.t(&p("ffn_gate_inp.weight"), &[e, ne])?,
                gate_exps: k.t(&p("ffn_gate_exps.weight"), &[e, ff, ne])?,
                up_exps: k.t(&p("ffn_up_exps.weight"), &[e, ff, ne])?,
                down_exps: k.t(&p("ffn_down_exps.weight"), &[ff, e, ne])?,
                shared_router: k.t(&p("ffn_gate_inp_shexp.weight"), &[e])?,
                gate_sh: k.t(&p("ffn_gate_shexp.weight"), &[e, sf])?,
                up_sh: k.t(&p("ffn_up_shexp.weight"), &[e, sf])?,
                down_sh: k.t(&p("ffn_down_shexp.weight"), &[sf, e])?,
            };
            let ple = if c.ple_layers.contains(&i) {
                let d = c.ple_dim;
                Some(Ple {
                    conv1d: k.t(&p("ple_conv1d.weight"), &[c.ssm_conv, d])?,
                    key: k.t(&p("ple_key.weight"), &[e, d])?,
                    value: k.t(&p("ple_value.weight"), &[e, e])?,
                    norm_conv: k.t(&p("ple_norm_conv.weight"), &[d])?,
                    norm_key: k.t(&p("ple_norm_key.weight"), &[d])?,
                    norm_query: k.t(&p("ple_norm_query.weight"), &[d])?,
                })
            } else { None };
            let nextn = if i >= c.n_main() {
                Some(NextN {
                    eh_proj: k.t(&p("nextn.eh_proj.weight"), &[2 * e, e])?,
                    e_proj: None,
                    enorm: k.t(&p("nextn.enorm.weight"), &[e])?,
                    hnorm: k.t(&p("nextn.hnorm.weight"), &[hc])?,
                    hc_head_norm: k.t(&p("nextn.hc_head_norm.weight"), &[hc])?,
                    hc_head_up: k.t(&p("nextn.hc_head_up.weight"), &[c.hc_rank, hc])?,
                    hc_head_down: k.t(&p("nextn.hc_head_down.weight"), &[hc, c.hc_rank])?,
                })
            } else { None };
            layers.push(Layer { index: i, hc_attn, mixer, hc_ffn, moe, ple, nextn });
        }
        let token_embd = k.t("token_embd.weight", &[e, v])?;
        let output = k.t("output.weight", &[e, v])?;
        let output_hc_norm = k.t("output_hc_norm.weight", &[hc])?;
        let output_hc_up = k.t("output_hc_up.weight", &[c.hc_rank, hc])?;
        let output_hc_down = k.t("output_hc_down.weight", &[hc, c.hc_rank])?;
        let ple_rows = ds.tensor("per_layer_token_embd.weight").map(|t| t.info.dims[1] as usize).unwrap_or(0);
        let ple_table = k.t("per_layer_token_embd.weight", &[c.embd_per_layer(ds)?, ple_rows])?;
        k.finish()?;
        Ok(Catalog { config: c, token_embd, output, output_hc_norm, output_hc_up, output_hc_down, ple_table, layers })
    }

    /// Alle Tensoren, die auf die Karte gehen (ohne PLE-Tabelle); optional ohne MTP-Schicht.
    pub fn device_tensors(&self, with_mtp: bool) -> Vec<&Tensor> {
        let mut v = vec![&self.token_embd, &self.output, &self.output_hc_norm, &self.output_hc_up, &self.output_hc_down];
        for l in &self.layers {
            if l.nextn.is_some() && !with_mtp { continue; }
            let hcs = [&l.hc_attn, &l.hc_ffn];
            for h in hcs { v.extend([&h.norm, &h.up, &h.down_inject]); v.extend(&h.inject); }
            match &l.mixer {
                Mixer::Gdn(g) => {
                    v.extend([&g.qkv_gate, &g.a, &g.beta_alpha, &g.conv1d, &g.dt_bias, &g.norm, &g.out]);
                    v.extend(g.gate.iter().chain(&g.alpha));
                }
                Mixer::Qsa(q) => v.extend([&q.q, &q.k, &q.v, &q.out, &q.q_norm, &q.k_norm, &q.indexer.q_proj, &q.indexer.k_proj, &q.indexer.q_norm, &q.indexer.k_norm]),
            }
            let m = &l.moe;
            v.extend([&m.router, &m.gate_exps, &m.up_exps, &m.down_exps, &m.shared_router, &m.gate_sh, &m.up_sh, &m.down_sh]);
            if let Some(p) = &l.ple { v.extend([&p.conv1d, &p.key, &p.value, &p.norm_conv, &p.norm_key, &p.norm_query]); }
            if let Some(n) = &l.nextn { v.extend([&n.eh_proj, &n.enorm, &n.hnorm, &n.hc_head_norm, &n.hc_head_up, &n.hc_head_down]); }
        }
        v
    }
}

impl Config {
    fn embd_per_layer(&self, ds: &Dataset) -> Result<usize> {
        ds.meta().get("qwen4exp.embedding_length_per_layer_input").and_then(|v| v.as_u64()).map(|v| v as usize)
            .ok_or_else(|| Error::Format("Katalog: embedding_length_per_layer_input fehlt".into()))
    }
}

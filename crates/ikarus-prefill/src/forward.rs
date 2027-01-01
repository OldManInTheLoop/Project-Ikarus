//! Layer-major CPU reference for unpadded Qwen4 text. The caller supplies weight
//! access and the KV codec. No external inference engine executes the model.
use crate::{
    Error, Prompt, VOCAB,
    attention::{Head, attend},
    indexer,
    qsa::Selector,
};
type V = Vec<f32>;
type R<T> = Result<T, Error>;
/// Shape of a `qwen4exp` model as far as the reference depends on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dims {
    /// Embedding width. The hyper connection carries four streams of it.
    pub h: usize,
    /// Layers without MTP. Every fourth one is QSA, the others are GDN.
    pub layers: usize,
    pub hc_rank: usize,
    pub experts: usize,
    pub top: usize,
    pub ff: usize,
    pub gdn_heads: usize,
    /// Query heads over both KV heads.
    pub q_heads: usize,
    /// down+inject, qkv+gate and beta+alpha stored as one tensor each.
    pub fused: bool,
}
impl Dims {
    pub const QWEN4: Self = Self { h: 2048, layers: 40, hc_rank: 256, experts: 256, top: 8, ff: 512, gdn_heads: 32, q_heads: 16, fused: true };
    pub const FLASH_NEXT: Self = Self { h: 2560, layers: 48, hc_rank: 320, experts: 512, top: 10, ff: 640, gdn_heads: 48, q_heads: 24, fused: false };
    /// q and k are 16 groups of 128 each, then v per head.
    pub const fn conv(&self) -> usize { 4096 + 128 * self.gdn_heads }
    /// Convolved q/k/v, then beta and decay per head.
    pub const fn packed(&self) -> usize { self.conv() + 2 * self.gdn_heads }
    pub const fn gdn_state(&self) -> usize { self.gdn_heads * 128 * 128 }
}
pub fn rank_cpu(first: usize, queries: &[V], keys: &[indexer::Key]) -> R<Vec<Vec<u32>>> {
    let mut selector = Selector::default();
    queries
        .iter()
        .enumerate()
        .map(|(r, q)| {
            if q.len() != 512 {
                return Err(Error::Shape);
            }
            let heads: &indexer::Query = q.as_chunks::<128>().0.try_into().unwrap();
            Ok(indexer::select(&mut selector, first + r, heads, keys)?.to_vec())
        })
        .collect()
}
pub trait Weights {
    fn dims(&self) -> Dims {
        Dims::QWEN4
    }

    /// Intermediate rows for checks: mixer, ffn and hc per layer.
    fn trace(&self, _layer: usize, _what: &'static str, _rows: &[V]) {}
    /// Checks may continue from other residual rows, so that every layer is compared on its own.
    fn replace(&self, _layer: usize, _rows: &mut [V]) {}

    /// Optional routed expert outputs in row-major top-8 order, before router scaling.
    fn grouped(&self, _layer: usize, _x: &[V], _top: &[[u32; 8]]) -> R<Option<Vec<V>>> {
        Ok(None)
    }

    fn rank(&self, first: usize, queries: &[V], keys: &[indexer::Key]) -> R<Vec<Vec<u32>>> {
        rank_cpu(first, queries, keys)
    }

    fn attention(&self, queries: &[V], histories: &[Vec<[u8; 520]>]) -> R<Vec<V>>;

    fn recurrent(&self, state: &mut [f32], packed: &[f32]) -> R<Vec<V>> {
        recurrent_cpu(state, packed)
    }

    /// Rows are in prompt order, or in the order of the expert's gather list.
    fn project(&self, name: &str, rows: &[V], expert: Option<usize>) -> R<Vec<V>> {
        rows.iter()
            .map(|row| self.matvec(name, row, expert))
            .collect()
    }

    fn embedding(&self, id: u32) -> R<V>;
    /// One SSD gather per tile. Previous IDs are oldest first.
    fn ple_batch(&self, ids: &[u32], previous: &[u32]) -> R<Vec<V>>;
    fn vector(&self, name: &str) -> R<V>;
    fn matvec(&self, name: &str, x: &[f32], expert: Option<usize>) -> R<V>;
}
pub fn recurrent_cpu(state: &mut [f32], packed: &[f32]) -> R<Vec<V>> {
    let heads = state.len() / 16384;
    let v_end = 4096 + 128 * heads;
    let width = v_end + 2 * heads;
    if heads == 0
        || !heads.is_multiple_of(16)
        || !state.len().is_multiple_of(16384)
        || packed.is_empty()
        || !packed.len().is_multiple_of(width)
    {
        return Err(Error::Shape);
    }
    let mut all = Vec::new();
    for mix in packed.chunks_exact(width) {
        let mut y = vec![0.; 128 * heads];

        for (h, matrix) in state.as_chunks_mut::<16384>().0.iter_mut().enumerate() {
            let j = h % 16 * 128;
            let q = &mix[j..j + 128];
            let k = &mix[2048 + j..2048 + j + 128];
            let v = &mix[4096 + 128 * h..4096 + 128 * (h + 1)];
            let beta = mix[v_end + h];
            let decay = mix[v_end + heads + h];
            let mut delta = [0.; 128];
            delta.copy_from_slice(v);
            for (row, &ki) in matrix.as_chunks_mut::<128>().0.iter_mut().zip(k) {
                for (cell, d) in row.iter_mut().zip(&mut delta) {
                    *cell *= decay;
                    *d -= *cell * ki;
                }
            }
            let out = &mut y[128 * h..128 * (h + 1)];
            for ((row, &ki), &qi) in matrix.as_chunks_mut::<128>().0.iter_mut().zip(k).zip(q) {
                for ((cell, d), o) in row.iter_mut().zip(delta).zip(out.iter_mut()) {
                    *cell += ki * beta * d;
                    *o += *cell * (qi / 128f32.sqrt());
                }
            }
        }
        all.push(y);
    }
    Ok(all)
}

pub trait Cache {
    fn append(&mut self, layer: usize, pos: usize, k: &[Head; 2], v: &[Head; 2]) -> R<()>;
    fn selected(&self, layer: usize, pos: usize, groups: &[u32]) -> R<Vec<[u8; 520]>>;
}
fn checked(x: V, n: usize) -> R<V> {
    if x.len() != n {
        return Err(Error::Shape);
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(Error::NonFinite);
    }
    Ok(x)
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum::<f64>() as f32
}
fn norm(x: &mut [f32], w: &[f32]) {
    let inv = (dot(x, x) / x.len() as f32 + 1e-6).sqrt().recip();
    for (v, s) in x.iter_mut().zip(w) {
        *v *= inv * s;
    }
}
/// Norm per hyper-connection stream.
fn grouped(x: &mut [f32], w: &[f32]) {
    let h = w.len() / 4;
    for (row, scale) in x.chunks_exact_mut(h).zip(w.chunks_exact(h)) {
        norm(row, scale)
    }
}
struct Layer<'a> {
    w: &'a dyn Weights,
    i: usize,
    d: Dims,
}
impl Layer<'_> {
    fn path(&self, key: &str) -> String {
        if self.i == self.d.layers {
            key.to_string()
        } else {
            format!("blk.{}.{key}", self.i)
        }
    }
    fn vec(&self, key: &str, n: usize) -> R<V> {
        checked(self.w.vector(&self.path(key))?, n)
    }
    fn mm(&self, key: &str, x: &[f32], n: usize) -> R<V> {
        checked(
            self.w
                .matvec(&self.path(&format!("{key}.weight")), x, None)?,
            n,
        )
    }
    fn batch(&self, key: &str, x: &[V], n: usize, expert: Option<usize>) -> R<Vec<V>> {
        let out = self
            .w
            .project(&self.path(&format!("{key}.weight")), x, expert)?;
        if out.len() != x.len() {
            return Err(Error::Shape);
        }
        out.into_iter().map(|row| checked(row, n)).collect()
    }
    fn mix(&self, x: &[V], part: &str) -> R<(Vec<V>, Vec<[f32; 4]>)> {
        let (h, rank) = (self.d.h, self.d.hc_rank);
        let mut xn = x.to_vec();
        let weights = self.vec(&format!("{part}_norm.weight"), 4 * h)?;
        for row in &mut xn {
            grouped(row, &weights);
        }
        let mut inject = vec![[0.; 4]; x.len()];
        let mut lo = if self.i == self.d.layers {
            self.batch("output_hc_down", &xn, rank, None)?
        } else if !self.d.fused {
            for (inj, row) in inject
                .iter_mut()
                .zip(self.batch(&format!("{part}_inject"), &xn, 4, None)?)
            {
                inj.copy_from_slice(&row);
            }
            self.batch(&format!("{part}_down"), &xn, rank, None)?
        } else {
            let mut projected = self.batch(&format!("{part}_down_inject"), &xn, rank + 4, None)?;
            for (inj, row) in inject.iter_mut().zip(&mut projected) {
                inj.copy_from_slice(&row[rank..]);
                row.truncate(rank);
            }
            projected
        };
        for v in lo.iter_mut().flatten() {
            *v *= 0.25;
            *v *= sigmoid(*v);
        }
        let gates = self.batch(&format!("{part}_up"), &lo, 4 * h, None)?;
        let mut out = vec![vec![0.; h]; x.len()];
        for ((src, gate), dst) in xn.iter().zip(gates).zip(&mut out) {
            for (i, (&v, g)) in src.iter().zip(gate).enumerate() {
                dst[i % h] += v * sigmoid(g) * 0.25;
            }
        }
        Ok((out, inject))
    }
    fn ple(&self, state: &mut History, rows: &mut [V], emb: &[V]) -> R<()> {
        let h = self.d.h;
        let keys = self.batch("ple_key", emb, 4 * h, None)?;
        let values = self.batch("ple_value", emb, h, None)?;
        for ((x, mut key), value) in rows.iter_mut().zip(keys).zip(values) {
            let mut query = x.to_vec();
            grouped(&mut key, &self.vec("ple_norm_key.weight", 4 * h)?);
            grouped(&mut query, &self.vec("ple_norm_query.weight", 4 * h)?);
            let mut gated = Vec::with_capacity(4 * h);
            for (k, q) in key
                .chunks_exact(h)
                .zip(query.chunks_exact(h))
            {
                let s = dot(k, q) / (h as f32).sqrt();
                let gate = if s == 0. {
                    0.5
                } else {
                    sigmoid(s.abs().max(1e-6).sqrt().copysign(s))
                };
                gated.extend(value.iter().map(|v| v * gate));
            }
            let mut normalized = gated.clone();
            grouped(&mut normalized, &self.vec("ple_norm_conv.weight", 4 * h)?);
            let conv = state.push(normalized, &self.vec("ple_conv1d.weight", 16 * h)?, 3);
            for ((v, g), c) in x.iter_mut().zip(gated).zip(conv) {
                *v += g + c;
            }
        }
        Ok(())
    }
    fn moe(&self, x: &[V]) -> R<Vec<V>> {
        let Dims { h, experts, top: k, ff, .. } = self.d;
        let logits = self.batch("ffn_gate_inp", x, experts, None)?;
        let shared = self.vec("ffn_gate_inp_shexp.weight", h)?;
        let mut top = vec![[0u32; 8]; x.len()];
        let mut routes = vec![Vec::new(); experts + 1];
        for (r, logits) in logits.iter().enumerate() {
            let mut ids: Vec<_> = (0..experts).collect();
            ids.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
            let max = logits[ids[0]];
            let sum: f32 = ids[..k].iter().map(|&i| (logits[i] - max).exp()).sum();
            for (rank, &id) in ids[..k].iter().enumerate() {
                if k == 8 {
                    top[r][rank] = id as u32;
                }
                routes[id].push((r, rank, (logits[id] - max).exp() / sum));
            }
            routes[experts].push((r, k, sigmoid(dot(&shared, &x[r]))));
        }
        let mut slots = vec![vec![Vec::new(); k + 1]; x.len()];
        let mut grouped = if k == 8 {
            self.w.grouped(self.i, x, &top)?
        } else {
            None
        };
        if let Some(rows) = &grouped
            && (rows.len() != 8 * x.len()
                || rows
                    .iter()
                    .any(|r| r.len() != h || r.iter().any(|v| !v.is_finite())))
        {
            return Err(Error::Shape);
        }
        for (id, group) in routes.into_iter().enumerate() {
            if group.is_empty() {
                continue;
            }
            if id < experts
                && let Some(rows) = &mut grouped
            {
                for (r, rank, factor) in group {
                    let mut row = std::mem::take(&mut rows[8 * r + rank]);
                    for v in &mut row {
                        *v *= factor;
                    }
                    slots[r][rank] = row;
                }
                continue;
            }
            let expert = (id < experts).then_some(id);
            let suffix = if expert.is_some() { "exps" } else { "shexp" };
            let gathered: Vec<_> = group.iter().map(|&(r, _, _)| x[r].clone()).collect();
            let op = |p: &str, v: &[V], n| self.batch(&format!("ffn_{p}_{suffix}"), v, n, expert);
            let mut gate = op("gate", &gathered, ff)?;
            for (g, u) in gate
                .iter_mut()
                .flatten()
                .zip(op("up", &gathered, ff)?.into_iter().flatten())
            {
                *g *= sigmoid(*g) * u;
            }
            for ((r, rank, factor), mut out) in group.into_iter().zip(op("down", &gate, h)?) {
                for v in &mut out {
                    *v *= factor;
                }
                slots[r][rank] = out;
            }
        }
        let mut y = vec![vec![0.; h]; x.len()];
        for (dst, parts) in y.iter_mut().zip(slots) {
            for part in parts {
                for (o, v) in dst.iter_mut().zip(part) {
                    *o += v;
                }
            }
        }
        Ok(y)
    }
}
fn scatter(x: &mut [f32], out: &[f32], inject: [f32; 4]) {
    for (row, v) in x.chunks_exact_mut(out.len()).zip(inject) {
        let scale = 2. * sigmoid(v * 0.25);
        for (r, &o) in row.iter_mut().zip(out) {
            *r += o * scale;
        }
    }
}
#[derive(Default, Clone)]
pub struct History(std::collections::VecDeque<V>);
impl History {
    /// Unpadded convolution inputs, oldest first, for transfer into a decode slot.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[f32]> {
        self.0.iter().map(Vec::as_slice)
    }

    fn push(&mut self, x: V, w: &[f32], d: usize) -> V {
        self.0.push_back(x);
        let n = self.0.len();
        let out = w
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .map(|(i, k)| {
                let mut v = 0.;
                for (j, weight) in k.iter().enumerate() {
                    if let Some(at) = (n - 1).checked_sub((3 - j) * d) {
                        v += weight * self.0[at][i];
                    }
                }
                v * sigmoid(v)
            })
            .collect();
        if n > 3 * d {
            self.0.pop_front();
        }
        out
    }
}
#[derive(Default, Clone)]
pub struct Recurrent {
    pub conv: History,
    pub state: V,
}
impl Layer<'_> {
    fn gdn(&self, s: &mut Recurrent, x: &[V]) -> R<Vec<V>> {
        let (hv, cw, inner) = (self.d.gdn_heads, self.d.conv(), 128 * self.d.gdn_heads);
        let joined = |both: &str, a: &str, na: usize, b: &str, nb: usize| {
            if self.d.fused {
                return self.batch(both, x, na + nb, None);
            }
            let mut rows = self.batch(a, x, na, None)?;
            for (row, tail) in rows.iter_mut().zip(self.batch(b, x, nb, None)?) {
                row.extend(tail);
            }
            Ok(rows)
        };
        let qkv = joined("attn_qkv_gate", "attn_qkv", cw, "attn_gate", inner)?;
        let control = joined("ssm_beta_alpha", "ssm_beta", hv, "ssm_alpha", hv)?;
        let mut packed = Vec::with_capacity(x.len() * self.d.packed());
        let conv = self.vec("ssm_conv1d.weight", 4 * cw)?;
        let bias = self.vec("ssm_dt.bias", hv)?;
        let a = self.vec("ssm_a", hv)?;
        let scale = self.vec("ssm_norm.weight", 128)?;
        for (qkvz, ab) in qkv.iter().zip(control) {
            let mut mix = s.conv.push(qkvz[..cw].to_vec(), &conv, 1);
            for h in mix[..4096].as_chunks_mut::<128>().0.iter_mut() {
                let inv = (dot(h, h) + 1e-6).sqrt().recip();
                for v in h {
                    *v *= inv;
                }
            }
            for &v in &ab[..hv] {
                mix.push(sigmoid(v));
            }
            for h in 0..hv {
                let u = ab[hv + h] + bias[h];
                mix.push((a[h] * (u.max(0.) + (-u.abs()).exp().ln_1p())).exp());
            }
            packed.extend(mix);
        }
        s.state.resize(self.d.gdn_state(), 0.);
        let mut all = self.w.recurrent(&mut s.state, &packed)?;
        if all.len() != x.len() || all.iter().any(|row| row.len() != inner) {
            return Err(Error::Shape);
        }
        for (y, qkvz) in all.iter_mut().zip(qkv) {
            for (h, out) in y.as_chunks_mut::<128>().0.iter_mut().enumerate() {
                norm(out, &scale);
                for (o, &z) in out.iter_mut().zip(&qkvz[cw + 128 * h..]) {
                    *o *= sigmoid(z);
                }
            }
        }
        self.batch("ssm_out", &all, self.d.h, None)
    }
}
fn rotate(x: &mut [f32], pos: usize) {
    for d in 0..32 {
        let (s, c) = (pos as f64 * 1e7f64.powf(-(d as f64) / 32.)).sin_cos();
        let (a, b) = (f64::from(x[d]), f64::from(x[d + 32]));
        x[d] = (a * c - b * s) as f32;
        x[d + 32] = (a * s + b * c) as f32;
    }
}
#[derive(Default, Clone)]
pub struct Search {
    pub keys: Vec<indexer::Key>,
    pub tail: Vec<indexer::Key>,
}
impl Layer<'_> {
    fn qsa(&self, s: &mut Search, cache: &mut dyn Cache, x: &[V], first: usize) -> R<Vec<V>> {
        let raw_keys = self.batch("indexer.k_proj", x, 128, None)?;
        let mut iq = if (first + x.len()) / 4 > 512 {
            self.batch("indexer.q_proj", x, 512, None)?
        } else {
            Vec::new()
        };
        let mut keys = self.batch("attn_k", x, 512, None)?;
        let values = self.batch("attn_v", x, 512, None)?;
        let mut queries = self.batch("attn_q", x, 512 * self.d.q_heads, None)?;
        let mut histories = Vec::with_capacity(x.len());
        if s.tail.len() != first % 4 || s.keys.len() != first / 4 {
            return Err(Error::BadPosition);
        }
        for raw in raw_keys {
            s.tail.push(raw.try_into().map_err(|_| Error::Shape)?);
            if s.tail.len() == 4 {
                let scale = self.vec("indexer.k_norm.weight", 128)?;
                let g = indexer::group_key(
                    s.tail.as_slice().try_into().unwrap(),
                    scale.as_slice().try_into().unwrap(),
                    s.keys.len() as u32,
                )?;
                s.keys.push(g);
                s.tail.clear();
            }
        }
        let mut selector = Selector::default();
        let ranked = if iq.is_empty() {
            Vec::new()
        } else {
            let w = self.vec("indexer.q_norm.weight", 128)?;
            for (r, q) in iq.iter_mut().enumerate() {
                for h in q.as_chunks_mut::<128>().0.iter_mut() {
                    norm(h, &w);
                    rotate(h, first + r);
                }
            }
            let out = self.w.rank(first, &iq, &s.keys)?;
            if out.len() != x.len() {
                return Err(Error::Shape);
            }
            out
        };
        for r in 0..x.len() {
            let pos = first + r;
            let groups = if ranked.is_empty() {
                selector.select(pos, |_| unreachable!())?
            } else {
                let ids = &ranked[r];
                let n = (pos + 1) / 4;
                if ids.len() != n.min(512)
                    || ids.windows(2).any(|p| p[0] >= p[1])
                    || ids.last().is_some_and(|&i| i as usize >= n)
                {
                    return Err(Error::BadPosition);
                }
                ids
            };
            let k = &mut keys[r];
            let v = &values[r];
            let kn = self.vec("attn_k_norm.weight", 256)?;
            for h in k.as_chunks_mut::<256>().0.iter_mut() {
                norm(h, &kn);
                rotate(h, pos);
            }
            cache.append(
                self.i,
                pos,
                k.as_chunks::<256>().0.try_into().unwrap(),
                v.as_chunks::<256>().0.try_into().unwrap(),
            )?;
            let history = cache.selected(self.i, pos, groups)?;
            if history.len() != groups.len() * 4 + (pos + 1) % 4 {
                return Err(Error::Shape);
            }
            let q = &mut queries[r];
            let qn = self.vec("attn_q_norm.weight", 256)?;
            for row in q.as_chunks_mut::<512>().0 {
                norm(&mut row[..256], &qn);
                rotate(&mut row[..256], pos);
            }
            histories.push(history);
        }
        let outputs = self.w.attention(&queries, &histories)?;
        self.batch("attn_output", &outputs, self.d.h, None)
    }
}

#[derive(Clone)]
pub struct State {
    dims: Dims,
    generation: Option<u64>,
    pub recurrent: Vec<Recurrent>,
    pub search: Vec<Search>,
    pub ple: History,
    pub previous: Vec<u32>,
    pub visible: usize,
}
/// Metadata for an already committed KV transaction. The sampled token has
/// no KV entry yet. The first decode step writes it at confirmed_pos.
#[derive(Debug, PartialEq, Eq)]
pub struct Handoff {
    pub generation: u64,
    pub confirmed_pos: u32,
    pub ple_prev_tokens: [u32; 3],
}
impl Default for State {
    fn default() -> Self {
        Self::new(Dims::QWEN4)
    }
}
impl State {
    pub fn new(dims: Dims) -> Self {
        let qsa = dims.layers / 4;
        Self {
            dims,
            generation: None,
            recurrent: vec![Recurrent::default(); dims.layers - qsa],
            search: vec![Search::default(); qsa],
            ple: History::default(),
            previous: Vec::new(),
            visible: 0,
        }
    }

    /// Check against the caller's live generation and cursor before binding
    /// the recurrent and search buffers. Missing left context is EOS.
    pub fn handoff(&self, generation: u64, cursor: usize, eos: u32) -> R<Handoff> {
        if self.generation != Some(generation)
            || self.visible != cursor
            || !(1..=crate::MAX_TOKENS).contains(&cursor)
        {
            return Err(Error::BadPosition);
        }
        if eos >= VOCAB
            || self.previous.len() != cursor.min(3)
            || self.previous.iter().any(|&x| x >= VOCAB)
            || self.ple.rows().len() != cursor.min(9)
            || self.ple.rows().any(|r| r.len() != 4 * self.dims.h)
            || self.recurrent.iter().any(|s| {
                s.state.len() != self.dims.gdn_state()
                    || s.conv.rows().len() != cursor.min(3)
                    || s.conv.rows().any(|r| r.len() != self.dims.conv())
            })
            || self
                .search
                .iter()
                .any(|s| s.keys.len() != cursor / 4 || s.tail.len() != cursor % 4)
        {
            return Err(Error::Shape);
        }
        let mut ple_prev_tokens = [eos; 3];
        ple_prev_tokens[3 - self.previous.len()..].copy_from_slice(&self.previous);
        Ok(Handoff {
            generation,
            confirmed_pos: cursor as u32,
            ple_prev_tokens,
        })
    }
}
pub struct Output {
    pub hidden: V,
    pub logits: V,
    pub state: State,
}
/// Consume a prompt with a matching committed state. The caller supplies a private
/// KV transaction and must discard it on failure. Only the final row emits logits.
pub fn run(w: &dyn Weights, cache: &mut dyn Cache, prompt: Prompt<'_>, state: State) -> R<Output> {
    let block = prompt
        .block(prompt.prefix, prompt.ids.len())?
        .ok_or(Error::Empty)?;
    let (state, final_row) = step(w, cache, block, state)?;
    let FinalRow { hidden, logits } = final_row.ok_or(Error::Empty)?;
    Ok(Output {
        hidden,
        logits,
        state,
    })
}

pub struct FinalRow {
    pub hidden: V,
    pub logits: V,
}
/// Process a scheduler block. Intermediate blocks only advance state. On failure
/// discard the private cache transaction together with the pending state.
pub fn step(
    w: &dyn Weights,
    cache: &mut dyn Cache,
    block: crate::Block<'_>,
    mut state: State,
) -> R<(State, Option<FinalRow>)> {
    let prompt = Prompt {
        generation: block.generation(),
        prefix: block.start(),
        ids: block.ids(),
    };
    let d = w.dims();
    if state.dims != d {
        return Err(Error::Shape);
    }
    if state.generation.is_some_and(|g| g != prompt.generation) || prompt.prefix != state.visible {
        return Err(Error::BadPosition);
    }
    let mut hidden = Vec::new();
    for (tile_index, ids) in prompt.ids.chunks(32).enumerate() {
        let start = prompt.prefix + tile_index * 32;
        let mut rows = Vec::with_capacity(ids.len());
        for &id in ids {
            rows.push(checked(w.embedding(id)?, d.h)?.repeat(4));
        }
        let mut recurrent = 0;
        for i in 0..d.layers {
            let layer = Layer { w, i, d };
            if i == 1 {
                let embeddings = w.ple_batch(
                    ids,
                    &state.previous[state.previous.len().saturating_sub(2)..],
                )?;
                if embeddings.len() != ids.len() || embeddings.iter().any(|x| x.len() != d.h) {
                    return Err(Error::Shape);
                }
                if embeddings.iter().flatten().any(|x| !x.is_finite()) {
                    return Err(Error::NonFinite);
                }
                state.previous.extend_from_slice(ids);
                state
                    .previous
                    .drain(..state.previous.len().saturating_sub(3));
                layer.ple(&mut state.ple, &mut rows, &embeddings)?;
            }
            let (x, inject) = layer.mix(&rows, "hc_attn")?;
            let out = if i % 4 == 3 {
                layer.qsa(&mut state.search[i / 4], cache, &x, start)?
            } else {
                let y = layer.gdn(&mut state.recurrent[recurrent], &x)?;
                recurrent += 1;
                y
            };
            w.trace(i, "mixer", &out);
            for ((row, y), scale) in rows.iter_mut().zip(out).zip(inject) {
                scatter(row, &y, scale);
            }
            // After the last attention no earlier row affects the next token.
            if i == d.layers - 1 {
                if !block.last || start + ids.len() != block.end() {
                    break;
                }
                rows.drain(..rows.len() - 1);
            }
            let (x, inject) = layer.mix(&rows, "hc_ffn")?;
            let out = layer.moe(&x)?;
            w.trace(i, "ffn", &out);
            for ((row, y), scale) in rows.iter_mut().zip(out).zip(inject) {
                scatter(row, &y, scale);
            }
            w.trace(i, "hc", &rows);
            w.replace(i, &mut rows);
        }
        hidden = rows.pop().ok_or(Error::Empty)?;
    }
    state.generation = Some(block.generation());
    state.visible = block.end();
    if !block.last {
        return Ok((state, None));
    }
    let head = Layer { w, i: d.layers, d };
    let (mut final_rows, _) = head.mix(&[hidden], "output_hc")?;
    let hidden = final_rows.pop().ok_or(Error::Empty)?;
    let logits = head.mm("output", &hidden, VOCAB as usize)?;
    Ok((state, Some(FinalRow { hidden, logits })))
}

/// Streaming per-row oracle over already selected and decoded KV.
pub fn attention_cpu(q: &[f32], history: &[[Head; 4]]) -> R<V> {
    match q.len() {
        8192 => attention_heads::<8>(q, history),
        12288 => attention_heads::<12>(q, history),
        _ => Err(Error::Shape),
    }
}
fn attention_heads<const N: usize>(q: &[f32], history: &[[Head; 4]]) -> R<V> {
    if !(1..=2051).contains(&history.len()) {
        return Err(Error::Shape);
    }
    let mut result = Vec::with_capacity(q.len() / 2);
    for (kv, heads) in q.chunks_exact(512 * N).enumerate() {
        let mut query = [[0.; 256]; N];
        let mut gate = query;
        for (h, row) in heads.as_chunks::<512>().0.iter().enumerate() {
            query[h].copy_from_slice(&row[..256]);
            gate[h].copy_from_slice(&row[256..]);
        }
        let out = attend(&query, &gate, history.iter().map(|t| (&t[kv], &t[kv + 2])))?;
        result.extend(out.into_iter().flatten());
    }
    Ok(result)
}
#[cfg(test)]
mod tests {
    use super::*;
    const H: usize = 2048;
    #[test]
    fn rank_hides_future_groups_in_same_tile() {
        let mut keys = vec![[0.; 128]; 513];
        keys[512][0] = 1.;
        let ids = rank_cpu(2048, &vec![vec![1.; 512]; 4], &keys).unwrap();
        assert!(ids[..3].iter().all(|row| row.last() == Some(&511)));
        assert_eq!(ids[3].last(), Some(&512));
        assert_eq!(ids[3][511 - 1], 510);
    }
    #[test]
    fn convolution_remembers_dilated_rows() {
        let mut c = History::default();
        for t in 1..=17 {
            let value = c.push(vec![t as f32], &[1., 2., 4., 8.], 3);
            let expected = (0..4)
                .map(|lag| ((t - 3 * lag).max(0) as f32) * (8 >> lag) as f32)
                .sum::<f32>();
            assert_eq!(value, [expected * sigmoid(expected)]);
            assert!(c.0.len() <= 9);
        }
    }
    #[test]
    fn neutral_scatter_and_stream_norm() {
        let mut x = vec![2.; 4 * H];
        x[H..2 * H].fill(100.);
        grouped(&mut x, &vec![1.; 4 * H]);
        assert!(x.iter().all(|&v| (v - 1.).abs() < 1e-5));
        scatter(&mut x, &vec![2.; H], [0.; 4]);
        assert!(x.iter().all(|&v| (v - 3.).abs() < 1e-5));
    }
    #[test]
    fn rotation_preserves_unrotated_suffix() {
        let mut x = [1.; 256];
        rotate(&mut x, 262143);
        assert_eq!(x[64..], [1.; 192]);
        assert!((dot(&x, &x) - 256.).abs() < 1e-4);
    }
}

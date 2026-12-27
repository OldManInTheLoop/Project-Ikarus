//! CPU-Referenz für Flash-Next und Qwen4 ohne Gerät: rechnet einen kurzen Prompt über `forward::step` und legt je
//! Schicht Mischer, FFN und HC sowie Logits ab. Aufruf: flash_reference AUSGABEORDNER ID...   (IKARUS_GGUF)
//! IKARUS_REF_KV_F32=1 rechnet die Attention mit unquantisierter KV, zum Vergleich mit llama.cpp.
//! IKARUS_REF_KV_DUMP=ORDNER schreibt die KV-Bytes und die Werte davor.
//! IKARUS_REF_SCHNELL=1 rundet Gewichte und Aktivierungen wie der schnelle Modus der Karte (W8A8, W4A8).
//! IKARUS_REF_HC_VON=ORDNER setzt nach jeder Schicht den Hauptstrom der Karte ein (hc-*), jede Schicht steht für sich.
//! IKARUS_REF_KV_VON=ORDNER rechnet mit den KV-Bytes einer Sonde der Karte (kv_neu-*) weiter.
use ikarus_kv::Token;
use ikarus_loader::{catalog::Catalog, ple::{PleHash, PleTable}, Dataset};
use ikarus_prefill::{attention::Head, forward::{self, Cache, Dims, State, Weights}, Error, Prompt};
use std::{fs::File, io::Write, os::unix::fs::FileExt, sync::Mutex};
#[allow(dead_code)]
#[path = "../../ikarus-prefill/checks/native.rs"]
mod native;
type V = Vec<f32>;
type R<T> = Result<T, Error>;

struct Model { ds: Dataset, files: Vec<File>, hash: PleHash, table: PleTable, dims: Dims, dir: String, cache: Mutex<std::collections::HashMap<String, V>>, exact: Option<Exact> }
/// Unquantisierte KV je QSA-Schicht; die Cache-Bytes tragen dann nur Schicht und Position.
type Exact = std::sync::Arc<Mutex<Vec<Vec<[Head; 4]>>>>;

fn f16(x: f32) -> f32 {
    let (s, a) = (x.signum(), x.abs());
    if a == 0. { return 0.; }
    let ulp = 2f32.powi(((a.to_bits() >> 23) as i32 - 127).max(-14) - 10);
    s * (a / ulp).round_ties_even() * ulp
}
/// Rundet je `g` Werte auf int8 mit Skala max/127, wie die A-Packer der Karte.
fn runde8(x: &mut [f32], g: usize, halb: bool) {
    for b in x.chunks_mut(g) {
        if halb { b.iter_mut().for_each(|v| *v = f16(*v)); }
        let m = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let (sc, inv) = (m * (1. / 127.), if m > 1e-12 { 127. / m } else { 0. });
        let sc = if halb { f16(sc) } else { sc };
        b.iter_mut().for_each(|v| *v = (*v * inv).round_ties_even().clamp(-128., 127.) * sc);
    }
}
/// Expertengewicht einer Spalte auf 4 Bit, wie `REPACK_W4_DPASB`.
fn runde4(ty: &str, raw: &[u8], w: &mut [f32]) {
    let half = |b: &[u8]| { let h = u16::from_le_bytes([b[0], b[1]]); let (e, m) = ((h >> 10 & 31) as i32, (h & 1023) as f32); if e == 0 { m * 2f32.powi(-24) } else { (1. + m / 1024.) * 2f32.powi(e - 15) } };
    for (i, b) in w.chunks_mut(32).enumerate() {
        let m = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        if ty == "IQ1M" {
            let (sc, inv) = (f16(m * (1. / 7.)), if m > 1e-12 { 7. / m } else { 0. });
            b.iter_mut().for_each(|v| *v = (*v * inv).round_ties_even().clamp(-7., 7.) * sc);
        } else if ty == "IQ2XXS" {
            let q = &raw[i / 8 * 66..];
            let sc = half(q) * (0.5 + (q[9 + 8 * (i % 8)] >> 4) as f32) * 0.25;
            b.iter_mut().for_each(|v| { let a = v.abs() / sc; *v = v.signum() * if a > 34. { 5. } else if a > 16. { 3. } else { 1. } * f16(sc * 8.5) });
        } else if ty == "IQ3S" {
            let q = &raw[i / 8 * 110..];
            let sc = half(q) * (1 + 2 * (q[106 + i % 8 / 2] >> (4 * (i % 2)) & 15)) as f32;
            b.iter_mut().for_each(|v| *v = (*v / sc).round() * f16(sc));
        } else {
            let (sc, inv) = (f16(m * (1. / 15.)), if m > 1e-12 { 15. / m } else { 0. });
            b.iter_mut().for_each(|v| *v = (2. * ((*v * inv + 15.) * 0.5).round_ties_even().clamp(0., 15.) - 15.) * sc);
        }
    }
}
/// Gruppen (Gewicht, Aktivierung) der Matrix im schnellen Modus der Karte; None = dort FP16.
fn schnell(key: &str) -> Option<usize> {
    if !key.starts_with("blk.") || key.starts_with("blk.40.") { return None; }
    if key.contains("_exps") || key.contains("down_inject") { return Some(32); }
    ["_up.weight", "attn_qkv_gate.weight", "ssm_out.weight", "attn_q.weight", "attn_output.weight", "_shexp.weight"].iter().any(|p| key.ends_with(p) && !key.ends_with("gate_inp_shexp.weight")).then_some(128)
}

impl Model {
    fn raw(&self, key: &str, part: Option<usize>) -> (ikarus_loader::GgmlType, Vec<u8>, usize) {
        let t = self.ds.tensor(key).unwrap_or_else(|| panic!("{key}"));
        let count = if part.is_some() { *t.info.dims.last().unwrap() as usize } else { 1 };
        let n = t.info.bytes as usize / count;
        let mut buf = vec![0; n];
        self.files[t.shard].read_exact_at(&mut buf, t.file_offset + (part.unwrap_or(0) * n) as u64).unwrap();
        (t.info.ty, buf, t.info.elements() as usize / count)
    }
    fn dump(&self, name: &str, rows: &[V]) {
        let mut f = File::options().create(true).append(true).open(format!("{}/{name}.bin", self.dir)).unwrap();
        for v in rows.iter().flatten() { f.write_all(&v.to_le_bytes()).unwrap(); }
    }
}

impl Weights for Model {
    fn dims(&self) -> Dims { self.dims }
    fn trace(&self, layer: usize, what: &'static str, rows: &[V]) { self.dump(&format!("{what}-{layer}"), rows); }
    fn replace(&self, layer: usize, rows: &mut [V]) {
        let Ok(d) = std::env::var("IKARUS_REF_HC_VON") else { return };
        let raw = std::fs::read(format!("{d}/hc-{layer}.bin")).unwrap();
        // `trace` hat diesen Block schon angehängt, sein Anfang ist also Dateilänge minus Block.
        let end = std::fs::metadata(format!("{}/hc-{layer}.bin", self.dir)).unwrap().len() as usize;
        if raw.len() < end { return; }
        let from = end - rows.len() * rows[0].len() * 4;
        for (v, b) in rows.iter_mut().flatten().zip(raw[from..end].as_chunks::<4>().0) { *v = f32::from_le_bytes(*b); }
    }
    fn attention(&self, q: &[V], hs: &[Vec<[u8; 528]>]) -> R<Vec<V>> {
        q.iter().zip(hs).map(|(row, h)| {
            if let Some(e) = &self.exact {
                let e = e.lock().unwrap();
                let at = |b: &[u8; 528], i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
                let d: Vec<_> = h.iter().map(|b| e[at(b, 0)][at(b, 4)]).collect();
                return forward::attention_cpu(row, &d);
            }
            let d: Vec<_> = h.iter().map(|x| Token::from_packed(*x, [0; 4]).unwrap().decode()).collect();
            forward::attention_cpu(row, &d)
        }).collect()
    }
    fn embedding(&self, id: u32) -> R<V> {
        let (ty, raw, n) = self.raw("token_embd.weight", Some(id as usize));
        let mut v = vec![0.; n];
        native::unpack(ty, &raw, &mut v);
        Ok(v)
    }
    fn ple_batch(&self, tokens: &[u32], prev: &[u32]) -> R<Vec<V>> {
        let mut ctx: Vec<_> = prev.iter().copied().map(Some).collect();
        let t = self.ds.tensor("per_layer_token_embd.weight").unwrap();
        let rb = self.table.row_bytes;
        Ok(tokens.iter().map(|&id| {
            let mut ids = vec![0; self.hash.n_heads()];
            self.hash.rows(id, &ctx, &mut ids);
            ctx.push(Some(id));
            let mut raw = vec![0; rb * ids.len()];
            self.table.read_rows(&ids, &mut raw, 4).unwrap();
            let mut v = vec![0.; self.dims.h];
            native::unpack(t.info.ty, &raw, &mut v);
            v
        }).collect())
    }
    fn vector(&self, key: &str) -> R<V> {
        if let Some(v) = self.cache.lock().unwrap().get(key) { return Ok(v.clone()); }
        let (ty, raw, n) = self.raw(key, None);
        let mut v = vec![0.; n];
        native::unpack(ty, &raw, &mut v);
        self.cache.lock().unwrap().insert(key.to_owned(), v.clone());
        Ok(v)
    }
    fn matvec(&self, key: &str, x: &[f32], expert: Option<usize>) -> R<V> { Ok(self.project(key, &[x.to_vec()], expert)?.pop().unwrap()) }
    fn project(&self, key: &str, x: &[V], expert: Option<usize>) -> R<Vec<V>> {
        let (ty, raw, n) = self.raw(key, expert);
        let width = self.ds.tensor(key).unwrap().info.dims[0] as usize;
        assert!(x.iter().all(|r| r.len() == width), "{key}");
        let rows = n / width;
        let rb = raw.len() / rows;
        let art = if std::env::var_os("IKARUS_REF_SCHNELL").is_some() { schnell(key) } else { None };
        let gerundet: Vec<V> = if let Some(g) = art { x.iter().map(|r| { let mut r = r.clone(); runde8(&mut r, g, false); r }).collect() } else { Vec::new() };
        let x = if art.is_some() { &gerundet } else { x };
        let name = format!("{ty:?}").replace('_', "").to_uppercase();
        let name = &name;
        let mut flat = vec![0f32; rows * x.len()];
        let chunk = rows.div_ceil(16);
        std::thread::scope(|s| for (part, src) in flat.chunks_mut(chunk * x.len()).zip(raw.chunks(chunk * rb)) {
            s.spawn(move || {
                let mut w = vec![0.; width];
                for (out, row) in part.chunks_exact_mut(x.len()).zip(src.chunks_exact(rb)) {
                    native::unpack(ty, row, &mut w);
                    if art == Some(128) { runde8(&mut w, 128, true); } else if art.is_some() && expert.is_some() { runde4(name, row, &mut w); }
                    for (o, x) in out.iter_mut().zip(x) {
                        let mut lanes = [0f64; 8];
                        for (a, b) in w.as_chunks::<8>().0.iter().zip(x.as_chunks::<8>().0) { for j in 0..8 { lanes[j] += a[j] as f64 * b[j] as f64; } }
                        let tail = width / 8 * 8;
                        *o = (lanes.iter().sum::<f64>() + w[tail..].iter().zip(&x[tail..]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>()) as f32;
                    }
                }
            });
        });
        let out: Vec<V> = (0..x.len()).map(|r| (0..rows).map(|c| flat[c * x.len() + r]).collect()).collect();
        if key.ends_with("ffn_gate_inp.weight") && std::env::var_os("IKARUS_REF_KV_DUMP").is_some() { self.dump(key, &out); }
        Ok(out)
    }
}

struct Kv(Vec<Vec<Token>>, Option<Exact>);
impl Cache for Kv {
    fn append(&mut self, layer: usize, pos: usize, k: &[Head; 2], v: &[Head; 2]) -> R<()> {
        assert_eq!(pos, self.0[layer / 4].len());
        if let Some(e) = &self.1 { e.lock().unwrap()[layer / 4].push([k[0], k[1], v[0], v[1]]); }
        let own = Token::encode(k, v).unwrap();
        if let Ok(d) = std::env::var("IKARUS_REF_KV_DUMP") {
            let add = |name: &str, b: &[u8]| File::options().create(true).append(true).open(format!("{d}/{name}-{layer}.bin")).unwrap().write_all(b).unwrap();
            add("kv", own.bytes());
            add("kv_roh", &k.iter().chain(v).flatten().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        }
        self.0[layer / 4].push(match std::env::var("IKARUS_REF_KV_VON") {
            Ok(d) => {
                let mut b = [0; 528];
                File::open(format!("{d}/kv_neu-{layer}.bin")).unwrap().read_exact_at(&mut b, pos as u64 * 528).unwrap();
                Token::from_packed(b, [0; 4]).unwrap()
            }
            Err(_) => own,
        });
        Ok(())
    }
    fn selected(&self, layer: usize, pos: usize, groups: &[u32]) -> R<Vec<[u8; 528]>> {
        Ok(groups.iter().flat_map(|&g| 4 * g as usize..4 * g as usize + 4).chain((pos + 1) / 4 * 4..=pos)
            .map(|p| {
                if self.1.is_none() { return *self.0[layer / 4][p].bytes(); }
                let mut b = [0; 528];
                b[..4].copy_from_slice(&(layer as u32 / 4).to_le_bytes());
                b[4..8].copy_from_slice(&(p as u32).to_le_bytes());
                b
            }).collect())
    }
}

fn main() {
    let mut a = std::env::args().skip(1);
    let dir = a.next().expect("AUSGABEORDNER ID...");
    let ids: Vec<u32> = a.map(|s| s.parse().unwrap()).collect();
    std::fs::create_dir_all(&dir).unwrap();
    assert!(std::fs::read_dir(&dir).unwrap().next().is_none(), "Ausgabeordner nicht leer");
    let ds = Dataset::open(std::env::var("IKARUS_GGUF").unwrap()).unwrap();
    let c = Catalog::build(&ds).unwrap().config;
    let dims = Dims { h: c.n_embd, layers: c.n_main(), hc_rank: c.hc_rank, experts: c.n_expert, top: c.n_expert_used, ff: c.expert_ff,
        gdn_heads: c.ssm_heads, q_heads: c.n_head, fused: ds.tensor("blk.0.attn_qkv_gate.weight").is_some() };
    assert!(dims == Dims::QWEN4 || dims == Dims::FLASH_NEXT, "{dims:?}");
    let files = ds.shards.iter().map(|s| File::open(&s.path).unwrap()).collect();
    let exact: Option<Exact> = std::env::var("IKARUS_REF_KV_F32").is_ok_and(|v| v == "1").then(|| std::sync::Arc::new(Mutex::new(vec![Vec::new(); dims.layers / 4])));
    let m = Model { exact: exact.clone(), files, hash: PleHash::from_dataset(&ds).unwrap(), table: PleTable::open(&ds, false).unwrap(), ds, dims, dir, cache: Mutex::default() };
    let mut kv = Kv(vec![Vec::new(); dims.layers / 4], exact);
    let out = forward::run(&m, &mut kv, Prompt::new(1, 0, &ids, 1, 262144).unwrap(), State::new(dims)).unwrap();
    m.dump("hidden", &[out.hidden]);
    m.dump("logits", std::slice::from_ref(&out.logits));
    let mut rank: Vec<usize> = (0..out.logits.len()).collect();
    rank.sort_unstable_by(|&a, &b| out.logits[b].total_cmp(&out.logits[a]));
    println!("top5 {:?}", rank[..5].iter().map(|&i| (i, out.logits[i])).collect::<Vec<_>>());
}

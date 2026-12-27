// CPU reference. External GGML is linked only in the optional comparison build.
use ikarus_kv::Token;
use ikarus_loader::{
    Dataset, GgmlType as Ty,
    catalog::Catalog,
    langfix::Langfix,
    ple::{PleHash, PleTable, PleUring},
};
use ikarus_prefill::{
    Error, Prompt,
    attention::Head,
    forward::{self, Cache, State, Weights},
};
use ikarus_sampler::{LangfixTransform, SamplingParams, sample};
use std::{fs::File, os::unix::fs::FileExt};
type R<T> = Result<T, Error>;
type V = Vec<f32>;
#[cfg(feature = "b70")]
mod b70;
#[cfg(feature = "b70")]
mod bench;
mod dense;
mod native;
mod rounding;
mod schedule;
#[cfg(feature = "b70")]
mod xcheck;
use native::unpack;
#[cfg(feature = "oracle")]
macro_rules! unpackers{($($ty:ident => $func:ident),*)=>{
 #[link(name="ggml-base")]
 unsafe extern "C"{$(fn $func(input:*const u8,output:*mut f32,n:i64);)*}
 fn oracle(ty:Ty,input:&[u8],out:&mut[f32]){
 let (elems,bytes)=ty.block();
 assert_eq!(out.len()%elems as usize,0);
 assert_eq!(input.len(),out.len()/elems as usize*bytes as usize);
 assert_eq!(input.as_ptr() as usize%2,0);
 match ty {
 Ty::F32=>for (v,b) in out.iter_mut().zip(input.as_chunks::<4>().0){*v=f32::from_le_bytes(*b);},
 $(Ty::$ty=>unsafe{$func(input.as_ptr(),out.as_mut_ptr(),out.len() as i64)},)*
 _=>panic!("unhandled {ty}")
 }
 }
}}
#[cfg(feature = "oracle")]
unpackers!(F16=>ggml_fp16_to_fp32_row,IQ4NL=>dequantize_row_iq4_nl,Q2_0=>dequantize_row_q2_0,BF16=>ggml_bf16_to_fp32_row,Q8_0=>dequantize_row_q8_0,Q4K=>dequantize_row_q4_K,Q5K=>dequantize_row_q5_K,Q6K=>dequantize_row_q6_K,IQ4XS=>dequantize_row_iq4_xs,IQ2XXS=>dequantize_row_iq2_xxs,IQ2XS=>dequantize_row_iq2_xs,IQ2S=>dequantize_row_iq2_s,IQ3S=>dequantize_row_iq3_s,IQ3XXS=>dequantize_row_iq3_xxs,IQ1M=>dequantize_row_iq1_m);
#[cfg(feature = "cpucl")]
unsafe extern "C" {
    fn start_cpu(lut: *const u8);
    fn project_cpu(
        name: *const std::ffi::c_char,
        w: *const u8,
        bytes: usize,
        x: *const f32,
        y: *mut f32,
        m: u32,
        n: u32,
        k: u32,
    );
    fn stop_cpu();
    fn qsa_cpu(q: *const f32, h: *const u8, y: *mut f32, rows: u32, stride: u32);
    fn gdn_cpu(state: *mut f32, packed: *const f32, output: *mut f32, rows: u32);
}
struct Model<'t> {
    probe: rounding::Probe,
    #[cfg(feature = "b70")]
    device: std::cell::RefCell<Option<b70::Engine>>,
    #[cfg(feature = "cpucl")]
    use_cl: bool,
    ds: Dataset,
    files: Vec<File>,
    hash: PleHash,
    ring: std::cell::RefCell<PleUring<'t>>,
}
impl Model<'_> {
    fn bytes(&self, key: &str, block: Option<usize>) -> (Ty, Vec<u8>, usize) {
        let t = self.ds.tensor(key).unwrap_or_else(|| panic!("{key}"));
        let count = if block.is_some() {
            *t.info.dims.last().unwrap() as usize
        } else {
            1
        };
        let index = block.unwrap_or(0);
        assert!(index < count);
        let n = t.info.bytes as usize / count;
        let mut buf = vec![0; n];
        self.files[t.shard]
            .read_exact_at(&mut buf, t.file_offset + (index * n) as u64)
            .unwrap();
        (t.info.ty, buf, t.info.elements() as usize / count)
    }
    fn read(&self, key: &str, block: Option<usize>) -> V {
        let (ty, raw, n) = self.bytes(key, block);
        let mut data = vec![0.; n];
        unpack(ty, &raw, &mut data);
        data
    }
}

fn reference(q: &[V], hs: &[Vec<[u8; 528]>]) -> R<Vec<V>> {
    q.iter()
        .zip(hs)
        .map(|(row, h)| {
            let decoded = h
                .iter()
                .map(|x| Token::from_packed(*x, [0; 4]).unwrap().decode())
                .collect::<Vec<_>>();
            forward::attention_cpu(row, &decoded)
        })
        .collect()
}
impl Weights for Model<'_> {
    fn grouped(&self, layer: usize, x: &[V], top: &[[u32; 8]]) -> R<Option<Vec<V>>> {
        if self.probe.enabled {
            assert!(layer == 39 || self.probe.trace.borrow().len() == layer * x.len());
            self.probe.trace.borrow_mut().extend_from_slice(top);
        }
        #[cfg(not(feature = "b70"))]
        return Ok(None);
        #[cfg(feature = "b70")]
        match self.device.borrow_mut().as_mut() {
            Some(engine) => engine.grouped(layer, x, top),
            None => Ok(None),
        }
    }

    #[cfg(feature = "b70")]
    fn rank(
        &self,
        first: usize,
        q: &[V],
        keys: &[ikarus_prefill::indexer::Key],
    ) -> R<Vec<Vec<u32>>> {
        if let Some(engine) = self.device.borrow_mut().as_mut() {
            return engine.rank(first, q, keys);
        }
        forward::rank_cpu(first, q, keys)
    }

    fn attention(&self, q: &[V], hs: &[Vec<[u8; 528]>]) -> R<Vec<V>> {
        let rows = q.len();
        if !(1..=32).contains(&rows)
            || hs.len() != rows
            || hs.iter().any(|x| !(1..=2051).contains(&x.len()))
            || q.iter().any(|x| x.len() != 8192)
        {
            return Err(Error::Shape);
        }
        #[cfg(any(feature = "cpucl", feature = "b70"))]
        {
            #[cfg(feature = "cpucl")]
            let enabled = self.use_cl;
            #[cfg(feature = "b70")]
            let enabled = self.device.borrow().is_some();
            if enabled {
                let stride = 4 + hs.iter().map(Vec::len).max().unwrap() * 528;
                let mut history = vec![0u8; rows * stride];
                for (row, h) in history.chunks_exact_mut(stride).zip(hs) {
                    row[..4].copy_from_slice(&(h.len() as u32).to_le_bytes());
                    row[4..4 + h.len() * 528].copy_from_slice(h.as_flattened());
                }
                let mut out = vec![0.; rows * 4096];
                let x = q.concat();
                #[cfg(feature = "cpucl")]
                unsafe {
                    qsa_cpu(
                        x.as_ptr(),
                        history.as_ptr(),
                        out.as_mut_ptr(),
                        rows as u32,
                        stride as u32,
                    );
                }
                #[cfg(feature = "b70")]
                self.device.borrow_mut().as_mut().unwrap().attention(
                    &x,
                    &history,
                    &mut out,
                    stride as u32,
                );
                if !out.iter().all(|&x: &f32| x.is_finite()) {
                    return Err(Error::NonFinite);
                }
                return Ok(out.chunks_exact(4096).map(|x| x.to_vec()).collect());
            }
        }
        reference(q, hs)
    }

    fn recurrent(&self, state: &mut [f32], packed: &[f32]) -> R<Vec<V>> {
        let rows = packed.len() / 8256;
        if !(1..=32).contains(&rows) || packed.len() != rows * 8256 || state.len() != 524288 {
            return Err(Error::Shape);
        }
        #[cfg(feature = "cpucl")]
        if self.use_cl {
            let mut out = vec![0.; rows * 4096];
            unsafe {
                gdn_cpu(
                    state.as_mut_ptr(),
                    packed.as_ptr(),
                    out.as_mut_ptr(),
                    rows as u32,
                );
            }
            return Ok(out.chunks_exact(4096).map(|r| r.to_vec()).collect());
        }
        #[cfg(feature = "b70")]
        if let Some(engine) = self.device.borrow_mut().as_mut() {
            return engine.recurrent(state, packed);
        }
        forward::recurrent_cpu(state, packed)
    }

    fn embedding(&self, id: u32) -> R<V> {
        Ok(self.read("token_embd.weight", Some(id as usize)))
    }
    fn ple_batch(&self, tokens: &[u32], prev: &[u32]) -> R<Vec<V>> {
        if !(1..=32).contains(&tokens.len()) || prev.len() > 2 {
            return Err(Error::Shape);
        }
        let mut ids = vec![0; tokens.len() * 16];
        let mut context = prev.iter().copied().map(Some).collect::<Vec<_>>();
        for (&id, row) in tokens.iter().zip(ids.chunks_exact_mut(16)) {
            self.hash.rows(id, &context, row);
            context.push(Some(id));
        }
        let mut buf = vec![0; 4096 * tokens.len()];
        self.ring.borrow_mut().read_rows(&ids, &mut buf).unwrap();
        Ok(buf
            .chunks_exact(4096)
            .map(|row| {
                row.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes([0, 0, b[0], b[1]]))
                    .collect()
            })
            .collect())
    }
    fn vector(&self, key: &str) -> R<V> {
        Ok(self.read(key, None))
    }
    fn matvec(&self, key: &str, x: &[f32], expert: Option<usize>) -> R<V> {
        Ok(self.project(key, &[x.to_vec()], expert)?.pop().unwrap())
    }
    fn project(&self, key: &str, x: &[V], expert: Option<usize>) -> R<Vec<V>> {
        #[cfg(feature = "b70")]
        if let Some(engine) = self.device.borrow_mut().as_mut() {
            let out = engine.project(self.ds.tensor(key).ok_or(Error::Shape)?, x, expert)?;
            if self.probe.enabled && key.ends_with(".ffn_gate_inp.weight") {
                let mut scores = self.probe.scores.borrow_mut();
                if self.probe.fixed {
                    assert_eq!(scores.len(), 40);
                    return Ok(scores[key].clone());
                }
                if engine.path == ikarus_prefill::xmx::Path::F32 {
                    assert!(scores.insert(key.to_owned(), out.clone()).is_none());
                } else {
                    for (i, (a, b)) in scores[key].iter().zip(&out).enumerate() {
                        let rank = |v: &V| {
                            let mut r = (0..256).collect::<Vec<usize>>();
                            r.sort_by(|&a, &b| v[b].total_cmp(&v[a]));
                            r
                        };
                        let ra = rank(a);
                        let rb = rank(b);
                        if ra[..8].iter().any(|j| !rb[..8].contains(j)) {
                            println!(
                                "swap {key} local_row={i} f32_boundary={:?} gap={} f16_boundary={:?} gap={}",
                                &ra[7..9],
                                a[ra[7]] - a[ra[8]],
                                &rb[7..9],
                                b[rb[7]] - b[rb[8]]
                            );
                        }
                    }
                }
            }
            return Ok(out);
        }
        let (ty, raw, n) = self.bytes(key, expert);
        let width = self.ds.tensor(key).unwrap().info.dims[0] as usize;
        assert!(x.iter().all(|row| row.len() == width));
        let rows = n / width;
        #[cfg(feature = "cpucl")]
        if self.use_cl {
            let name = std::ffi::CString::new(format!("prefill_{}", dense::kernel(ty))).unwrap();
            let src = x.concat();
            let mut dst = vec![0.; rows * x.len()];
            assert_eq!(rows * width, n);
            let (block, len) = ty.block();
            assert_eq!(raw.len(), n / block as usize * len as usize);
            assert!(width.is_multiple_of(block as usize));
            unsafe {
                project_cpu(
                    name.as_ptr(),
                    raw.as_ptr(),
                    raw.len(),
                    src.as_ptr(),
                    dst.as_mut_ptr(),
                    x.len() as u32,
                    rows as u32,
                    width as u32,
                );
            }
            return Ok(dst.chunks_exact(rows).map(|r| r.to_vec()).collect());
        }
        let mode = if expert.is_some() { self.probe.mode } else { 0 };
        let mut rounded;
        let x = if mode & 1 != 0 {
            rounded = x.to_vec();
            for row in &mut rounded {
                rounding::half(row);
            }
            &rounded[..]
        } else {
            x
        };
        let mut tmp = vec![0.; width];
        let mut out = vec![vec![0.; rows]; x.len()];
        for (column, row) in raw.chunks_exact(raw.len() / rows).enumerate() {
            unpack(ty, row, &mut tmp);
            if mode & 2 != 0 {
                rounding::half(&mut tmp);
            }
            for (src, dst) in x.iter().zip(&mut out) {
                let mut lanes = [0f64; 8];
                for (a, b) in tmp.as_chunks::<8>().0.iter().zip(src.as_chunks::<8>().0) {
                    for j in 0..8 {
                        lanes[j] += a[j] as f64 * b[j] as f64;
                    }
                }
                dst[column] = lanes.iter().sum::<f64>() as f32;
            }
        }
        Ok(out)
    }
}
#[derive(Default, Clone)]
struct Kv([Vec<Token>; 10]);
impl Cache for Kv {
    fn append(&mut self, layer: usize, pos: usize, k: &[Head; 2], v: &[Head; 2]) -> R<()> {
        let store = &mut self.0[layer / 4];
        assert_eq!(pos, store.len());
        store.push(Token::encode(k, v).unwrap());
        Ok(())
    }
    fn selected(&self, layer: usize, pos: usize, groups: &[u32]) -> R<Vec<[u8; 528]>> {
        Ok(groups
            .iter()
            .flat_map(|&id| 4 * id as usize..4 * id as usize + 4)
            .chain((pos + 1) / 4 * 4..=pos)
            .map(|p| *self.0[layer / 4][p].bytes())
            .collect())
    }
}
use ikarus_kv::{Batch, Sequence};
struct Tx<'a> {
    batch: Batch<'a, State>,
    abort: bool,
}
impl Cache for Tx<'_> {
    fn append(&mut self, layer: usize, pos: usize, k: &[Head; 2], v: &[Head; 2]) -> R<()> {
        let t = Token::encode(k, v).map_err(|_| Error::NonFinite)?;
        self.batch
            .append(layer, pos, &t)
            .map_err(|_| Error::BadPosition)?;
        if self.abort {
            return Err(Error::NoBudget);
        }
        Ok(())
    }
    fn selected(&self, layer: usize, pos: usize, groups: &[u32]) -> R<Vec<[u8; 528]>> {
        let sel = self
            .batch
            .select(layer, pos, groups)
            .map_err(|_| Error::BadPosition)?;
        Ok(sel
            .groups()
            .flat_map(|(_, _, g)| (0..4).map(move |i| g.token(i).unwrap()))
            .chain(sel.tail_tokens())
            .map(|t| *t.bytes())
            .collect())
    }
}
fn part(
    model: &Model,
    seq: &mut Sequence<State>,
    ids: &[u32],
    count: usize,
    abort: bool,
) -> R<Option<forward::FinalRow>> {
    let generation = seq.generation();
    let start = seq.visible();
    let state = seq.state().clone();
    let prompt = Prompt::new(generation, 0, ids, 1, 262144)?;
    let block = prompt.block(start, count)?.ok_or(Error::Empty)?;
    let mut tx = Tx {
        batch: seq.begin(generation, start, block.ids().len()).unwrap(),
        abort,
    };
    let (state, row) = forward::step(model, &mut tx, block, state)?;
    tx.batch.commit(block.ids().len(), state).unwrap();
    Ok(row)
}
mod moe_config;
fn main() {
    let ids: Vec<u32> = std::env::args()
        .skip(1)
        .map(|s| s.parse().unwrap())
        .collect();
    let ds = Dataset::open(std::env::var("IKARUS_GGUF").unwrap()).unwrap();
    let catalog = Catalog::build(&ds).unwrap();
    // The block check only reads tensors, so it also covers Flash-Next.
    if std::env::var_os("CHECK_BLOCKS").is_none() {
        moe_config::check(&catalog.config);
    }
    let files = ds
        .shards
        .iter()
        .map(|s| File::open(&s.path).unwrap())
        .collect();
    let table = PleTable::open(&ds, true).unwrap();
    let hash = PleHash::from_dataset(&ds).unwrap();
    assert_eq!((hash.ngram, hash.n_heads()), (3, 16));
    #[allow(unused_mut)]
    let mut model = Model {
        probe: Default::default(),
        #[cfg(feature = "b70")]
        device: std::cell::RefCell::default(),
        #[cfg(feature = "cpucl")]
        use_cl: false,
        hash,
        ring: std::cell::RefCell::new(PleUring::new(&table, 256).unwrap()),
        ds,
        files,
    };
    if std::env::var_os("PREFILL_VERIFY_PLE").is_some() {
        let mut tokens: Vec<u32> = (0..32).map(|i| i * 7193).collect();
        tokens[16] = model.hash.eos;
        let prev = [41, 54];
        let batch = model.ple_batch(&tokens, &prev).unwrap();
        let mut ctx = prev.to_vec();
        for (&id, row) in tokens.iter().zip(&batch) {
            let mut ids = [0; 16];
            model.hash.rows(
                id,
                &[Some(ctx[ctx.len() - 2]), Some(ctx[ctx.len() - 1])],
                &mut ids,
            );
            let mut buf = [0; 4096];
            table.read_rows(&ids, &mut buf, 2).unwrap();
            assert!(
                buf.as_chunks::<2>()
                    .0
                    .iter()
                    .zip(row)
                    .all(|(b, v)| v.to_bits() == u32::from_le_bytes([0, 0, b[0], b[1]]))
            );
            ctx.push(id);
        }
        let tail = model.ple_batch(&tokens[17..], &tokens[15..17]).unwrap();
        assert!(
            tail.iter()
                .flatten()
                .zip(batch[17..].iter().flatten())
                .all(|(x, y)| x.to_bits() == y.to_bits())
        );
        println!(
            "PLE O_DIRECT io_uring depth 256: 512 rows bitwise equal to individual reads, EOS and split 17+15 checked"
        );
    }
    #[cfg(feature = "oracle")]
    if std::env::var_os("CHECK_BLOCKS").is_some() {
        let mut types = std::collections::BTreeSet::new();
        let mut count = 0;
        for t in model.ds.tensors() {
            let ty = t.info.ty;
            let (n, bytes) = ty.block();
            let blocks = t.info.bytes / bytes;
            let take = blocks.min(16);
            for start in [0, (blocks - take) / 2, blocks - take] {
                let mut raw = vec![0; (bytes * take) as usize];
                model.files[t.shard]
                    .read_exact_at(&mut raw, t.file_offset + start * bytes)
                    .unwrap();
                let mut a = vec![0.; (n * take) as usize];
                let mut b = a.clone();
                oracle(ty, &raw, &mut a);
                native::unpack(ty, &raw, &mut b);
                for (i, (x, y)) in a.into_iter().zip(b).enumerate() {
                    assert_eq!(
                        x.to_bits(),
                        y.to_bits(),
                        "{} {ty} at {start} + {i} {x} != {y}",
                        t.info.name
                    );
                }
                count += take;
            }
            types.insert(ty.to_string());
        }
        println!(
            "{} tensors, {count} blocks, {} types bitwise equal: {types:?}",
            model.ds.tensor_count(),
            types.len()
        );
        return;
    }
    if let Ok(path) = std::env::var("PREFILL_DENSE_CHECK") {
        dense::verify(&model, path);
        return;
    }
    let fix = Langfix::open(std::env::var("IKARUS_LANGFIX").unwrap()).unwrap();
    fix.check_model(2048, 248320).unwrap();
    #[cfg(feature = "b70")]
    if let Ok(path) = std::env::var("PREFILL_ROUND_COMPARE") {
        return rounding::device(&mut model, &ids, &fix, path);
    }
    if std::env::var_os("PREFILL_ROUND").is_some() {
        return rounding::run(&mut model, &ids, &fix);
    }
    #[cfg(feature = "b70")]
    if std::env::var_os("PREFILL_XCHECK").is_some() {
        return xcheck::run(&model);
    }
    #[cfg(feature = "b70")]
    if std::env::var_os("PREFILL_BENCH").is_some() {
        return bench::run(&model, &fix, &ids);
    }
    if std::env::var_os("PREFILL_SCHEDULER").is_some() {
        schedule::check(&model, &fix);
        return;
    }
    let mut cache = Kv::default();
    let mut initial = State::default();
    if std::env::var_os("PREFILL_SYNTHETIC_PREFIX").is_some() {
        assert!(ids.len() >= 4 && std::env::var_os("PREFILL_SPLIT").is_none());
        initial.visible = 2048;
        initial.previous = vec![16, 28];
        for s in &mut initial.search {
            s.keys = (0..512)
                .map(|i| std::array::from_fn(|d| ((i * 31 + d * 17) % 53) as f32 / 26. - 1.))
                .collect();
        }
        for t in 0..2048 {
            let a = std::array::from_fn(|h| {
                std::array::from_fn(|d| ((t * 13 + d * 17 + h) % 71) as f32 / 35. - 1.)
            });
            let token = Token::encode(&a, &a).unwrap();
            for layer in &mut cache.0 {
                layer.push(token.clone());
            }
        }
        println!(
            "Synthetic prefix 2048: KV and index supplied, GDN and convolution initial state zero"
        );
    }
    let prefix = initial.visible;
    #[cfg(any(feature = "cpucl", feature = "b70"))]
    let mut second = cache.clone();
    let output = forward::run(
        &model,
        &mut cache,
        Prompt::new(1, prefix, &ids, 1, 262144).unwrap(),
        initial.clone(),
    )
    .unwrap();
    assert!(cache.0.iter().all(|x| x.len() == prefix + ids.len()));
    assert_eq!(output.state.visible, prefix + ids.len());
    let transform = LangfixTransform::new(&fix, &output.hidden).unwrap();
    let params = SamplingParams {
        temperature: 0.,
        ..Default::default()
    };
    let result = sample(&output.logits, &params, &ids, 0, 0, Some(&transform)).unwrap();
    let mut rank: Vec<usize> = (0..output.logits.len()).collect();
    rank.sort_unstable_by(|&a, &b| output.logits[b].total_cmp(&output.logits[a]));
    println!(
        "ids={ids:?} raw top5={:?} greedy + langfix={}",
        rank[..5]
            .iter()
            .map(|&i| (i, output.logits[i]))
            .collect::<Vec<_>>(),
        result.token
    );

    #[cfg(any(feature = "cpucl", feature = "b70"))]
    {
        #[cfg(feature = "b70")]
        {
            assert_eq!(std::env::var("PREFILL_DEVICE").as_deref(), Ok("0xe223"));
            assert!(
                std::process::Command::new("python3")
                    .arg("checks/idle.py")
                    .status()
                    .unwrap()
                    .success()
            );
            model.device.replace(Some(b70::Engine::new(&model.ds)));
        }
        #[cfg(feature = "cpucl")]
        {
            let table = ikarus_decode::pack_iq_tables_le();
            assert_eq!(table.len(), 33920);
            unsafe { start_cpu(table.as_ptr()) };
            model.use_cl = true;
        }
        verify_gdn(&model);
        verify_attention(&model);
        #[cfg(feature = "b70")]
        for first in [2044, 262112] {
            let keys = (0..(first + 32) / 4)
                .map(|i| {
                    let mut key = [0.; 128];
                    key[i % 128] = (i + 1) as f32;
                    key
                })
                .collect::<Vec<_>>();
            let qs = (0..32)
                .map(|r| (0..512).map(|d| ((d + r) % 4 + 1) as f32).collect::<V>())
                .collect::<Vec<_>>();
            let got = model.rank(first, &qs, &keys).unwrap();
            assert_eq!(got, forward::rank_cpu(first, &qs, &keys).unwrap());
            println!("index first={first} rows=32 CPU and B70 identical");
        }
        if std::env::var_os("PREFILL_CHECK_PAIR").is_some() {
            schedule::check(&model, &fix);
        }
        let other = forward::run(
            &model,
            &mut second,
            Prompt::new(1, prefix, &ids, 1, 262144).unwrap(),
            initial,
        )
        .unwrap();
        #[cfg(feature = "cpucl")]
        {
            model.use_cl = false;
            unsafe { stop_cpu() };
        }
        #[cfg(feature = "b70")]
        drop(model.device.take());
        let tr = LangfixTransform::new(&fix, &other.hidden).unwrap();
        let sampled = sample(&other.logits, &params, &ids, 0, 0, Some(&tr)).unwrap();
        let mut peak = 0f64;
        let mut sq = 0.;
        for (&a, &b) in output.logits.iter().zip(&other.logits) {
            let d = (f64::from(a) - f64::from(b)).abs();
            assert!(d.is_finite());
            peak = peak.max(d);
            sq += d * d;
        }
        println!(
            "{} token={} max_abs={peak:.8} rmse={:.8}",
            if cfg!(feature = "b70") {
                "B70"
            } else {
                "CPU-OpenCL"
            },
            sampled.token,
            (sq / output.logits.len() as f64).sqrt()
        );
        assert!(peak < 1e-4, "logit error {peak}");
        assert_eq!(sampled.token, result.token);
    }
    if let Ok(cut) = std::env::var("PREFILL_SPLIT") {
        let cut = cut.parse::<usize>().unwrap();
        let limit = ids.len() + 1;
        let mut other = Sequence::new(
            limit,
            Sequence::<State>::bytes_for(limit).unwrap(),
            State::default(),
        )
        .unwrap();
        assert!(
            part(&model, &mut other, &ids, cut, false)
                .unwrap()
                .is_none()
        );
        assert!(matches!(
            part(&model, &mut other, &ids, ids.len() - cut, true),
            Err(Error::NoBudget)
        ));
        assert_eq!(other.visible(), cut);
        assert_eq!(other.state().visible, cut);
        let forward::FinalRow { hidden, logits } =
            part(&model, &mut other, &ids, ids.len() - cut, false)
                .unwrap()
                .unwrap();
        assert_eq!(other.visible(), ids.len());
        let same = |x: &[f32], y: &[f32]| {
            x.iter()
                .map(|v| v.to_bits())
                .eq(y.iter().map(|v| v.to_bits()))
        };
        assert!(same(&output.logits, &logits));
        assert!(same(&output.hidden, &hidden));
        for (a, b) in output.state.recurrent.iter().zip(&other.state().recurrent) {
            assert!(same(&a.state, &b.state));
        }
        let groups: Vec<u32> = (0..(ids.len() / 4).min(512) as u32).collect();
        for (i, stream) in cache.0.iter().enumerate() {
            let selected = other.select(4 * i + 3, &groups).unwrap();
            let got = selected
                .groups()
                .flat_map(|(_, _, g)| (0..4).map(move |j| g.token(j).unwrap()))
                .chain(selected.tail_tokens());
            let expected = stream
                .iter()
                .take(groups.len() * 4)
                .chain(&stream[ids.len() / 4 * 4..])
                .copied();
            assert!(got.eq(expected));
        }
        println!(
            "split={cut} with KV abort and retry: logits, hidden, 30 GDN matrices and 10 KV streams bitwise equal"
        );
    }
}

#[cfg(any(feature = "cpucl", feature = "b70"))]
fn verify_gdn(model: &Model) {
    let mut seed = 9u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 8388608. - 1.
    };
    let initial: V = (0..524288).map(|_| sample() * 0.05).collect();
    let mut x = vec![0.; 32 * 8256];
    for r in x.as_chunks_mut::<8256>().0 {
        for v in &mut r[..4096] {
            *v = sample() * 0.15;
        }
        for v in &mut r[4096..8192] {
            *v = sample();
        }
        for v in &mut r[8192..] {
            *v = sample().abs();
        }
    }
    let mut cpu = initial.clone();
    let mut device = initial.clone();
    let a = forward::recurrent_cpu(&mut cpu, &x).unwrap().concat();
    let b = model.recurrent(&mut device, &x).unwrap().concat();
    let mut split = initial;
    let mut c = model.recurrent(&mut split, &x[..17 * 8256]).unwrap();
    c.extend(model.recurrent(&mut split, &x[17 * 8256..]).unwrap());
    assert!(
        c.iter()
            .flatten()
            .zip(&b)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    assert!(
        split
            .iter()
            .zip(&device)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
    let max = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                assert!(x.is_finite() && y.is_finite());
                (x - y).abs()
            })
            .fold(0f32, f32::max)
    };
    let dy = max(&a, &b);
    let ds = max(&cpu, &device);
    println!("GDN 32 vs 17+15 bitwise equal, max_abs output={dy:e} state={ds:e}");
    assert!(dy < 1e-5 && ds < 1e-5);
}

#[cfg(any(feature = "b70", feature = "cpucl"))]
fn verify_attention(model: &Model) {
    let mut seed = 15u32;
    let mut val = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32) as f32 / 2147483648.
    };
    let q = (0..4)
        .map(|_| (0..8192).map(|_| val() * 3.).collect::<V>())
        .collect::<Vec<_>>();
    let hs = [1, 4, 2048, 2051].map(|n| {
        (0..n)
            .map(|_| {
                let mut pair =
                    || std::array::from_fn(|h| std::array::from_fn(|_| val() * (1 + h) as f32));
                *Token::encode(&pair(), &pair()).unwrap().bytes()
            })
            .collect::<Vec<_>>()
    });
    let a = reference(&q, &hs).unwrap().concat();
    let b = model.attention(&q, &hs).unwrap().concat();
    assert_eq!(a.len(), b.len());
    let err = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    println!("IKV4G401 QSA 1,4,2048,2051 tokens max_abs={err:e}");
    assert!(err < 1e-5);
}

//! B70 model projection validation using the shared Level Zero context.
//! Synchronous transfers intentionally expose the numerical boundary after each projection.
use super::*;
use ikarus_l0::{CmdList, DevicePtr};
use ikarus_loader::model::{LoadOptions, Model as DeviceModel};
use ikarus_prefill::level_zero::{Dense, Format};
use std::{collections::BTreeMap, ffi::c_void};

use ikarus_prefill::xmx::{Path, Product, Routes, Xmx};
pub struct Engine {
    xmx: Option<Xmx>,
    pub(super) path: Path,
    kernels: BTreeMap<&'static str, Dense>,
    list: CmdList,

    input: DevicePtr,
    gdn: ikarus_prefill::level_zero::Gdn,
    state: DevicePtr,
    history: DevicePtr,
    index: ikarus_prefill::level_zero::Index,
    scores: DevicePtr,
    qsa: ikarus_prefill::level_zero::Qsa,
    output: DevicePtr,
    tables: DevicePtr,
    model: DeviceModel,
    pub calls: usize,
}
fn transfer(list: &CmdList, dst: *mut c_void, src: *const c_void, n: usize) {
    // Private idle list, allocations remain live through host synchronization.
    unsafe { list.copy(dst, src, n, None) }.unwrap();
    list.sync().unwrap();
}
impl Engine {
    pub fn new(ds: &Dataset) -> Self {
        let mut options = LoadOptions::new(ds.shards[0].path.clone());
        options.langfix = Some(std::env::var("IKARUS_LANGFIX").unwrap().into());
        let model = DeviceModel::load(&options).unwrap();
        let device = &model.device;
        let group = *device.groups.iter().find(|g| g.compute && g.copy).unwrap();
        let xmx = std::env::var_os("PREFILL_XMX").map(|_| Xmx::load(device).unwrap());
        let path = if std::env::var("PREFILL_XMX").as_deref() == Ok("f32") {
            Path::F32
        } else {
            Path::F16
        };
        println!("grouped {:?}", xmx.as_ref().map(|_| path));
        let list = if xmx.is_some() {
            device.compute_list(true)
        } else {
            device.immediate_list(group, 0)
        }
        .unwrap();

        let input = device.alloc_device(32 * 8256 * 4, 64).unwrap();
        let output = device.alloc_device(32 * 12288 * 4, 64).unwrap();
        let packed = ikarus_decode::pack_iq_tables_le();
        let tables = device.alloc_device(packed.len(), 64).unwrap();
        transfer(&list, tables.ptr, packed.as_ptr().cast(), tables.size);
        println!("B70 shard={} bytes", model.weights.bytes);
        Self {
            xmx,
            path,
            kernels: BTreeMap::new(),
            list,

            gdn: unsafe { ikarus_prefill::level_zero::Gdn::load(device.ctx, device.dev) }.unwrap(),
            index: unsafe { ikarus_prefill::level_zero::Index::load(device.ctx, device.dev) }
                .unwrap(),
            scores: device.alloc_device(32 * 65536 * 4, 64).unwrap(),
            history: device.alloc_device(32 * (4 + 528 * 2051), 64).unwrap(),
            qsa: unsafe { ikarus_prefill::level_zero::Qsa::load(device.ctx, device.dev) }.unwrap(),
            state: device.alloc_device(524288 * 4, 64).unwrap(),
            input,
            output,
            tables,
            model,
            calls: 0,
        }
    }
    pub fn project(
        &mut self,
        t: ikarus_loader::Located<'_>,
        x: &[V],
        expert: Option<usize>,
    ) -> R<Vec<V>> {
        let ty = t.info.ty;
        let format = match ty {
            Ty::F32 => Format::F32,
            Ty::BF16 => Format::Bf16,
            Ty::Q8_0 => Format::Q8_0,
            Ty::Q4K => Format::Q4K,
            Ty::Q5K => Format::Q5K,
            Ty::Q6K => Format::Q6K,
            Ty::IQ4XS => Format::Iq4Xs,
            Ty::IQ1M => Format::Iq1M,
            Ty::IQ2XXS => Format::Iq2Xxs,
            Ty::IQ2XS => Format::Iq2Xs,
            Ty::IQ2S => Format::Iq2S,
            Ty::IQ3XXS => Format::Iq3Xxs,
            Ty::IQ3S => Format::Iq3S,
            _ => return Err(Error::Shape),
        };
        let dims = &t.info.dims;
        if t.shard != 0
            || dims.len() != 2 + usize::from(expert.is_some())
            || x.is_empty()
            || x.len() > 32
        {
            return Err(Error::Shape);
        }
        let k = u32::try_from(dims[0]).map_err(|_| Error::Shape)?;
        let n = u32::try_from(dims[1]).map_err(|_| Error::Shape)?;
        let m = x.len() as u32;
        let [w, a, b] = format.bytes(m, n, k).map_err(|_| Error::Shape)?;
        let count = dims.get(2).copied().unwrap_or(1);
        let id = expert.unwrap_or(0) as u64;
        if id >= count
            || (w as u64).checked_mul(count) != Some(t.info.bytes)
            || a > self.input.size
            || b > self.output.size
            || x.iter().any(|row| row.len() != k as usize)
        {
            return Err(Error::Shape);
        }
        let matrix = self
            .model
            .dataset
            .tensor(&t.info.name)
            .ok_or(Error::Shape)?;
        if matrix.info.ty != ty
            || matrix.info.dims != *dims
            || matrix.shard != 0
            || matrix.info.bytes != t.info.bytes
        {
            return Err(Error::Shape);
        }
        let offset = matrix
            .file_offset
            .checked_add(id * w as u64)
            .ok_or(Error::Shape)?;
        let weights = (
            self.model
                .weights
                .ptr_at_file_offset(offset, w as u64)
                .ok_or(Error::Shape)?,
            w,
        );
        let src = x.concat();
        let mut out = vec![0f32; b / 4];
        transfer(&self.list, self.input.ptr, src.as_ptr().cast(), a);
        let kernel = self.kernels.entry(ty.name()).or_insert_with(|| {
            unsafe { Dense::load(self.model.device.ctx, self.model.device.dev, format) }.unwrap()
        });
        let input = (self.input.ptr, a);
        let output = (self.output.ptr, b);
        unsafe {
            if format.needs_tables() {
                kernel.run_expert(
                    self.list.h,
                    m,
                    n,
                    k,
                    [weights, input, output, (self.tables.ptr, self.tables.size)],
                )
            } else {
                kernel.run(self.list.h, m, n, k, [weights, input, output])
            }
        }
        .unwrap();
        transfer(&self.list, out.as_mut_ptr().cast(), self.output.ptr, b);
        self.calls += 1;
        Ok(out
            .chunks_exact(n as usize)
            .map(|row| row.to_vec())
            .collect())
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        self.list.sync().unwrap();
        for p in [
            self.scores,
            self.history,
            self.state,
            self.input,
            self.output,
            self.tables,
        ] {
            unsafe { self.model.device.free(p.ptr) }.unwrap();
        }
        println!(
            "B70 projections={} formats={:?}",
            self.calls,
            self.kernels.keys()
        );
    }
}

impl Engine {
    pub fn recurrent(&mut self, state: &mut [f32], packed: &[f32]) -> R<Vec<V>> {
        let rows = packed.len() / 8256;
        let mut out = vec![0f32; rows * 4096];
        assert_eq!(state.len() * 4, self.state.size);
        assert!(packed.len() * 4 <= self.input.size && out.len() * 4 <= self.output.size);
        transfer(
            &self.list,
            self.state.ptr,
            state.as_ptr().cast(),
            self.state.size,
        );
        transfer(
            &self.list,
            self.input.ptr,
            packed.as_ptr().cast(),
            packed.len() * 4,
        );
        unsafe {
            self.gdn.run(
                self.list.h,
                rows as u32,
                [self.state, self.input, self.output].map(|p| (p.ptr, p.size)),
            )
        }
        .unwrap();
        transfer(
            &self.list,
            state.as_mut_ptr().cast(),
            self.state.ptr,
            self.state.size,
        );
        transfer(
            &self.list,
            out.as_mut_ptr().cast(),
            self.output.ptr,
            out.len() * 4,
        );
        Ok(out.chunks_exact(4096).map(|r| r.to_vec()).collect())
    }
}

impl Engine {
    pub fn attention(&mut self, x: &[f32], history: &[u8], out: &mut [f32], stride: u32) {
        let rows = x.len() / 8192;
        assert!(
            rows <= 32
                && x.len() == rows * 8192
                && history.len() == rows * stride as usize
                && history.len() <= self.history.size
                && out.len() == rows * 4096
        );
        transfer(&self.list, self.input.ptr, x.as_ptr().cast(), x.len() * 4);
        transfer(
            &self.list,
            self.history.ptr,
            history.as_ptr().cast(),
            history.len(),
        );
        unsafe {
            self.qsa.run(
                self.list.h,
                rows as u32,
                stride,
                [self.input, self.history, self.output].map(|p| (p.ptr, p.size)),
            )
        }
        .unwrap();
        transfer(
            &self.list,
            out.as_mut_ptr().cast(),
            self.output.ptr,
            out.len() * 4,
        );
    }
}

impl Engine {
    fn tiles(&self) -> [DevicePtr; 5] {
        [
            self.history,
            self.input,
            self.scores,
            self.output,
            self.state,
        ]
    }
    pub fn rank(
        &mut self,
        first: usize,
        q: &[V],
        keys: &[ikarus_prefill::indexer::Key],
    ) -> R<Vec<Vec<u32>>> {
        let rows = q.len();
        let tile = ikarus_prefill::level_zero::Tile::new(first as u32, rows as u32)
            .map_err(|_| Error::Shape)?;
        let sizes = tile.bytes();
        if keys.len() != (first + rows) / 4 || keys.len() <= 512 || q.iter().any(|x| x.len() != 512)
        {
            return Err(Error::Shape);
        }
        let mut packed = vec![0f32; sizes[0] / 4];
        for (i, key) in keys.iter().enumerate() {
            for (d, v) in key.iter().enumerate() {
                packed[i / 16 * 2048 + d * 16 + i % 16] = *v;
            }
        }
        let buffers = self.tiles();
        for (p, n) in buffers.iter().zip(sizes) {
            assert!(p.size >= n);
        }
        transfer(&self.list, buffers[0].ptr, packed.as_ptr().cast(), sizes[0]);
        transfer(
            &self.list,
            buffers[1].ptr,
            q.concat().as_ptr().cast(),
            sizes[1],
        );
        unsafe {
            self.index
                .run(self.list.h, tile, buffers.map(|p| (p.ptr, p.size)))
        }
        .unwrap();
        let mut counts = vec![0u32; rows];
        let mut ids = vec![0u32; rows * 512];
        transfer(
            &self.list,
            counts.as_mut_ptr().cast(),
            buffers[4].ptr,
            sizes[4],
        );
        if counts
            .iter()
            .enumerate()
            .any(|(r, &n)| n as usize != ((first + r + 1) / 4).min(512))
        {
            return Err(Error::BadPosition);
        }
        transfer(
            &self.list,
            ids.as_mut_ptr().cast(),
            buffers[3].ptr,
            sizes[3],
        );
        Ok(ids
            .chunks_exact(512)
            .zip(counts)
            .map(|(x, n)| x[..n as usize].to_vec())
            .collect())
    }
}

impl Engine {
    pub fn grouped(&mut self, layer: usize, x: &[V], top: &[[u32; 8]]) -> R<Option<Vec<V>>> {
        let Some(k) = &mut self.xmx else {
            return Ok(None);
        };
        let m = x.len();
        assert!((1..=32).contains(&m) && top.len() == m && x.iter().all(|v| v.len() == 2048));
        let weight = |part: &str, shape: [u64; 3]| {
            let a = self
                .model
                .dataset
                .tensor(&format!("blk.{layer}.ffn_{part}_exps.weight"))
                .unwrap();
            assert_eq!(a.shard, 0);
            assert_eq!(a.info.dims, shape);
            (
                a.info.ty,
                self.model
                    .weights
                    .ptr_at_file_offset(a.file_offset, a.info.bytes)
                    .unwrap(),
            )
        };
        let (gt, g) = weight("gate", [2048, 512, 256]);
        let (ut, u) = weight("up", [2048, 512, 256]);
        assert_eq!(gt, ut);
        let (dt, d) = weight("down", [512, 2048, 256]);
        // Reuse scratch only between synchronous operations. Recurrent uploads its own state.
        let routes = Routes {
            rows: m as u32,
            perm: self.scores.ptr,
            offset: self.history.ptr,
        };
        let gate = Product {
            ty: gt,
            w: g,
            x: self.input.ptr,
            out: self.output.ptr,
            k: 2048,
            n: 512,
        };
        let down = Product {
            ty: dt,
            w: d,
            x: self.output.ptr,
            out: self.state.ptr,
            k: 512,
            n: 2048,
        };
        let l = &self.list;
        let input = x.concat();
        let mut result = vec![0f32; m * 8 * 2048];
        assert!(result.len() * 4 <= self.state.size && m * 8 * 512 * 4 <= self.output.size);
        unsafe {
            let ids = self.history.ptr.byte_add(2048);
            l.copy(ids, top.as_ptr().cast(), m * 32, None).unwrap();
            l.copy(self.input.ptr, input.as_ptr().cast(), input.len() * 4, None)
                .unwrap();
            k.group(l, ids, routes).unwrap();
            k.gate_up(l, self.path, routes, gate, u, self.tables.ptr)
                .unwrap();
            k.down(l, self.path, routes, down, self.tables.ptr).unwrap();
            transfer(
                l,
                result.as_mut_ptr().cast(),
                self.state.ptr,
                result.len() * 4,
            );
        }
        self.calls += 3;
        Ok(Some(
            result.chunks_exact(2048).map(<[f32]>::to_vec).collect(),
        ))
    }
}

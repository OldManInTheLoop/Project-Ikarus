//! Echter Intel Arc Pro B70 (`0xe223`) Hardware-Korrektheits- und Bandbreitenlauf für `ikarus-decode`.
//!
//! - Lädt den echten Qwen4-35B-A3B `IQ3_XXS`-GGUF-Shard bitgleich in B70-VRAM (`ikarus-loader`).
//! - Lädt beide `bmg-g31`-AOT-Zebins (`DECODE_OPS_ZEBIN` + `DECODE_IQ_EXPERTS_ZEBIN`, 0 ms JIT).
//! - Zeichnet den vollständigen 40-Schichten-Decode-Replay-Graph (30 GDN + 10 QSA + 40 MoE + LM-Head,
//!   662 Kernel-Starts) auf und misst echte B1-Latenz, `tok/s` und effektive Speicherbandbreite.
//! - Misst zusätzlich eine Aufschlüsselung (LM-Head, 1 GDN-Schicht, 1 QSA-Schicht, 1 MoE-Schicht).

use ikarus_decode::{
    DecodeKernelBank, DecodeModelBinding, DecodeScratchLayout, GdnLayerBinding, GgufQuantType,
    LayerBinding, MixerBinding, MoeLayerBinding, QSA_MAX_SELECTED_GROUPS, QsaLayerBinding,
    ReplayDecodeGraph, TensorBinding, ZeHandle, ZeResult, ZeVtable, pack_iq_tables_le,
    record_decode_step_graph,
};
use ikarus_l0::Device;
use ikarus_loader::catalog::{Catalog, Mixer, Tensor};
use ikarus_loader::dataset::Dataset;
use ikarus_loader::ggml::GgmlType;
use ikarus_loader::upload::{DeviceShard, upload_shard};
use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::time::Instant;

const DEFAULT_GGUF: &str = "/path/to/models/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";

const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: u32 = 0x10;
const ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC: u32 = 0x11;
const ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS: u32 = 2;
const ZE_COMMAND_LIST_FLAG_IN_ORDER: u32 = 1 << 2;

#[repr(C)]
struct ZeCommandQueueDesc {
    stype: u32,
    pnext: *const c_void,
    ordinal: u32,
    index: u32,
    flags: u32,
    mode: u32,
    priority: u32,
}

#[repr(C)]
struct ZeCommandListDesc {
    stype: u32,
    pnext: *const c_void,
    command_queue_group_ordinal: u32,
    flags: u32,
}

#[link(name = "ze_loader")]
unsafe extern "C" {
    fn zeCommandQueueCreate(
        h_context: ZeHandle,
        h_device: ZeHandle,
        desc: *const ZeCommandQueueDesc,
        ph_queue: *mut ZeHandle,
    ) -> ZeResult;
    fn zeCommandQueueDestroy(h_queue: ZeHandle) -> ZeResult;
    fn zeCommandQueueSynchronize(h_queue: ZeHandle, timeout: u64) -> ZeResult;
    fn zeCommandListCreate(
        h_context: ZeHandle,
        h_device: ZeHandle,
        desc: *const ZeCommandListDesc,
        ph_list: *mut ZeHandle,
    ) -> ZeResult;
    fn zeCommandListDestroy(h_list: ZeHandle) -> ZeResult;
}

fn ze_ok(op: &str, r: ZeResult) {
    assert_eq!(r, 0, "Level Zero {op} failed: 0x{r:08x}");
}

fn map_quant(ty: GgmlType) -> GgufQuantType {
    match ty {
        GgmlType::Q4K => GgufQuantType::Q4K,
        GgmlType::Q5K => GgufQuantType::Q5K,
        GgmlType::Q6K => GgufQuantType::Q6K,
        GgmlType::Q8_0 => GgufQuantType::Q8_0,
        GgmlType::IQ4XS => GgufQuantType::Iq4Xs,
        GgmlType::BF16 => GgufQuantType::Bf16,
        GgmlType::F32 => GgufQuantType::F32,
        GgmlType::IQ2XXS => GgufQuantType::Iq2Xxs,
        GgmlType::IQ2XS => GgufQuantType::Iq2Xs,
        GgmlType::IQ2S => GgufQuantType::Iq2S,
        GgmlType::IQ3XXS => GgufQuantType::Iq3Xxs,
        GgmlType::IQ3S => GgufQuantType::Iq3S,
        GgmlType::IQ1M => GgufQuantType::Iq1M,
        other => panic!("unerwarteter Decode-Quanttyp: {other:?}"),
    }
}

fn dev_ptr_of(shard: &DeviceShard, t: &Tensor) -> u64 {
    assert_eq!(t.shard, 0, "Tensor {} liegt in Shard {}", t.name, t.shard);
    (shard.mem.ptr as u64) + (t.file_offset - shard.file_base)
}

fn bind_dense(shard: &DeviceShard, t: &Tensor) -> TensorBinding {
    assert_eq!(t.dims.len(), 2, "erwartet 2D-Tensor für {}", t.name);
    TensorBinding::dense(
        dev_ptr_of(shard, t),
        map_quant(t.ty),
        t.dims[1] as u32,
        t.dims[0] as u32,
    )
}

fn bind_moe(shard: &DeviceShard, t: &Tensor) -> TensorBinding {
    assert_eq!(t.dims.len(), 3, "erwartet 3D-MoE-Tensor für {}", t.name);
    let n_experts = t.dims[2];
    assert_eq!(t.bytes % n_experts, 0);
    TensorBinding::moe_expert(
        dev_ptr_of(shard, t),
        map_quant(t.ty),
        t.dims[1] as u32,
        t.dims[0] as u32,
        t.bytes / n_experts,
    )
}

fn main() {
    let gguf_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| DEFAULT_GGUF.to_string());

    println!("=== Ikarus Decode B70 Hardware-Benchmark (0xe223) ===");
    let dev = Device::open(0xe223).expect("B70 0xe223 öffnen");
    println!(
        "Device: {} (0x{:04x}, max_alloc={:.2} GiB)",
        dev.info.name,
        dev.info.device_id,
        dev.info.max_alloc as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    let compute_grp = dev
        .groups
        .iter()
        .find(|g| g.compute)
        .copied()
        .expect("Compute-Queue-Gruppe");
    let copy_grp = dev.copy_group().expect("Copy-Queue-Gruppe");
    println!(
        "Queues: compute_ordinal={} (n={}), copy_ordinal={} (n={})",
        compute_grp.ordinal, compute_grp.num_queues, copy_grp.ordinal, copy_grp.num_queues
    );

    // 1. GGUF öffnen & Katalog bauen
    let ds = Dataset::open(&gguf_path).expect("Dataset öffnen");
    let cat = Catalog::build(&ds).expect("Catalog bauen");
    assert_eq!(cat.config.n_main(), 40);
    println!(
        "Catalog: {} Hauptschichten, embd={}, vocab={}, expert_ff={}, shared_ff={}",
        cat.config.n_main(),
        cat.config.n_embd,
        cat.config.n_vocab,
        cat.config.expert_ff,
        cat.config.shared_ff
    );

    // 2. Shard 1 bitgleich in B70 VRAM laden
    let (shard0, ustats) = upload_shard(&dev, &ds.shards[0], 8, None).expect("Shard 0 upload");
    println!(
        "Upload Shard 0: {:.3} GiB in {:.3} s ({:.2} GB/s)",
        ustats.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        ustats.seconds,
        (ustats.bytes as f64 / 1e9) / ustats.seconds
    );

    // 3. AOT-Zebins laden (0 ms JIT!)
    let t_aot = Instant::now();
    let vt = ZeVtable::live();
    let bank = unsafe { DecodeKernelBank::load(dev.ctx, dev.dev, vt).expect("DecodeKernelBank::load") };
    println!(
        "AOT Zebin Load (18 Kernel, 0 ms JIT): {:.2} ms",
        t_aot.elapsed().as_secs_f64() * 1e3
    );

    // 4. Hilfspuffer in B70 VRAM allokieren & initialisieren
    let iq_blob = pack_iq_tables_le();
    let iq_dev = dev.alloc_device(iq_blob.len(), 64).expect("iq_tables alloc");

    let sc = DecodeScratchLayout::compute(
        1,
        cat.config.n_embd as u32,
        cat.config.expert_ff as u32,
        cat.config.shared_ff as u32,
        cat.config.n_vocab as u32,
    );
    let scratch_dev = dev.alloc_device(sc.total_bytes as usize, 64).expect("scratch alloc");
    let gdn_state_bytes = 30 * 32 * 128 * 128 * 4; // 30 Schichten * 2 MiB = 60 MiB
    let gdn_state_dev = dev.alloc_device(gdn_state_bytes, 64).expect("gdn_state alloc");

    // 10 QSA-Schichten * 512 Gruppen * 2112 B = 10,81 MiB (volle 32K/256K Sparse-Last)
    let qsa_pool_per_layer = QSA_MAX_SELECTED_GROUPS * 2112;
    let qsa_pool_dev = dev.alloc_device(10 * qsa_pool_per_layer, 64).expect("qsa_pool alloc");
    let qsa_meta_dev = dev.alloc_device(64 * 1024, 64).expect("qsa_meta alloc");

    // Upload IQ tables + init hidden vector + QSA metadata (512 selected groups, 0 tail)
    let copy_list = dev.immediate_list(copy_grp, 0).expect("copy list");
    let mut host_init = dev.alloc_host(2 * 1024 * 1024, 4096).expect("host_init");
    host_init.as_mut_slice()[..iq_blob.len()].copy_from_slice(&iq_blob);
    unsafe {
        copy_list.copy(iq_dev.ptr, host_init.ptr.cast(), iq_blob.len(), None).expect("copy iq");
    }
    copy_list.sync().expect("sync iq");

    // Initial hidden vector: kleine endliche Werte (0.01f) + Scratch/GDN/QSA sauber nullen
    host_init.as_mut_slice().fill(0);
    let mut off = 0usize;
    while off < gdn_state_bytes {
        let len = (gdn_state_bytes - off).min(host_init.size);
        unsafe {
            copy_list
                .copy((gdn_state_dev.ptr as *mut u8).add(off).cast(), host_init.ptr.cast(), len, None)
                .expect("zero gdn");
        }
        off += len;
    }
    let mut qoff = 0usize;
    let qsa_total = 10 * qsa_pool_per_layer;
    while qoff < qsa_total {
        let len = (qsa_total - qoff).min(host_init.size);
        unsafe {
            copy_list
                .copy((qsa_pool_dev.ptr as *mut u8).add(qoff).cast(), host_init.ptr.cast(), len, None)
                .expect("zero qsa");
        }
        qoff += len;
    }
    copy_list.sync().expect("sync zero");

    let hidden_bytes = cat.config.n_embd * 4;
    let hidden_f32: Vec<f32> = (0..cat.config.n_embd).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
    host_init.as_mut_slice()[..hidden_bytes]
        .copy_from_slice(unsafe { std::slice::from_raw_parts(hidden_f32.as_ptr().cast(), hidden_bytes) });
    unsafe {
        copy_list
            .copy(
                (scratch_dev.ptr as *mut u8).add(sc.hidden_off as usize).cast(),
                host_init.ptr.cast(),
                hidden_bytes,
                None,
            )
            .expect("copy hidden");
    }
    // QSA selected_ids = [4 x 512] (0..512), n_selected = [512; 4], n_tail = [0; 4]
    let mut qsa_meta_bytes = vec![0u8; 16 * 1024];
    for b in 0..4usize {
        for g in 0..QSA_MAX_SELECTED_GROUPS {
            let off = (b * QSA_MAX_SELECTED_GROUPS + g) * 4;
            qsa_meta_bytes[off..off + 4].copy_from_slice(&(g as u32).to_le_bytes());
        }
        let nsel_off = 8192 + b * 4;
        qsa_meta_bytes[nsel_off..nsel_off + 4]
            .copy_from_slice(&(QSA_MAX_SELECTED_GROUPS as u32).to_le_bytes());
    }
    host_init.as_mut_slice()[..qsa_meta_bytes.len()].copy_from_slice(&qsa_meta_bytes);
    unsafe {
        copy_list.copy(qsa_meta_dev.ptr, host_init.ptr.cast(), qsa_meta_bytes.len(), None).expect("copy qsa_meta");
    }
    copy_list.sync().expect("sync init");

    // 5. Alle 40 Hauptschichten aus dem echten Katalog binden
    let mut layers = Vec::with_capacity(40);
    let mut gdn_idx = 0usize;
    let mut qsa_idx = 0usize;
    for l in &cat.layers[..40] {
        let mixer = match &l.mixer {
            Mixer::Gdn(g) => {
                let st_ptr = (gdn_state_dev.ptr as u64) + (gdn_idx as u64) * (32 * 128 * 128 * 4);
                gdn_idx += 1;
                MixerBinding::Gdn(GdnLayerBinding {
                    norm_w_ptr: dev_ptr_of(&shard0, &l.hc_attn.norm),
                    qkv_gate: bind_dense(&shard0, &g.qkv_gate),
                    beta_alpha: bind_dense(&shard0, &g.beta_alpha),
                    out_proj: bind_dense(&shard0, &g.out),
                    state_ptr: st_ptr,
                    d_k: cat.config.ssm_state as u32,
                    d_v: cat.config.ssm_state as u32,
                    n_heads: cat.config.ssm_heads as u32,
                    // Qwen4 GDN: 16 q/k-Köpfe für 32 v-Köpfe (h % n_k_heads, #71/#80).
                    n_k_heads: (cat.config.ssm_heads / 2).max(1) as u32,
                })
            }
            Mixer::Qsa(q) => {
                let pool_ptr = (qsa_pool_dev.ptr as u64) + (qsa_idx as u64) * (qsa_pool_per_layer as u64);
                qsa_idx += 1;
                let meta_base = qsa_meta_dev.ptr as u64;
                MixerBinding::Qsa(QsaLayerBinding {
                    norm_w_ptr: dev_ptr_of(&shard0, &l.hc_attn.norm),
                    q_proj: bind_dense(&shard0, &q.q),
                    k_proj: bind_dense(&shard0, &q.k),
                    v_proj: bind_dense(&shard0, &q.v),
                    out_proj: bind_dense(&shard0, &q.out),
                    kv_pool_ptr: pool_ptr,
                    selected_ids_ptr: meta_base,
                    n_selected_ptr: meta_base + 8192,
                    tail_group_ptr: meta_base + 16384,
                    n_tail_ptr: meta_base + 8208,
                    n_q_heads: cat.config.n_head as u32,
                })
            }
        };
        let moe = MoeLayerBinding {
            ffn_norm_w_ptr: dev_ptr_of(&shard0, &l.hc_ffn.norm),
            router: bind_dense(&shard0, &l.moe.router),
            gate_exps: bind_moe(&shard0, &l.moe.gate_exps),
            up_exps: bind_moe(&shard0, &l.moe.up_exps),
            down_exps: bind_moe(&shard0, &l.moe.down_exps),
            gate_sh: bind_dense(&shard0, &l.moe.gate_sh),
            up_sh: bind_dense(&shard0, &l.moe.up_sh),
            down_sh: bind_dense(&shard0, &l.moe.down_sh),
        };
        layers.push(LayerBinding {
            layer_idx: l.index,
            mixer,
            moe,
        });
    }

    let model = DecodeModelBinding {
        n_embd: cat.config.n_embd as u32,
        n_vocab: cat.config.n_vocab as u32,
        expert_ff: cat.config.expert_ff as u32,
        shared_ff: cat.config.shared_ff as u32,
        rms_eps: cat.config.rms_eps as f32,
        iq_tables_ptr: iq_dev.ptr as u64,
        final_norm_w_ptr: dev_ptr_of(&shard0, &cat.output_hc_norm),
        lm_head: bind_dense(&shard0, &cat.output),
        layers,
    };

    // 6. Compute-Queue & reguläre Replay-Command-List erzeugen
    let q_desc = ZeCommandQueueDesc {
        stype: ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
        pnext: null(),
        ordinal: compute_grp.ordinal,
        index: 0,
        flags: 0,
        mode: ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS,
        priority: 0,
    };
    let mut cmd_queue: ZeHandle = null_mut();
    ze_ok("zeCommandQueueCreate", unsafe {
        zeCommandQueueCreate(dev.ctx, dev.dev, &q_desc, &mut cmd_queue)
    });

    let cl_desc = ZeCommandListDesc {
        stype: ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC,
        pnext: null(),
        command_queue_group_ordinal: compute_grp.ordinal,
        flags: ZE_COMMAND_LIST_FLAG_IN_ORDER,
    };
    let mut cmd_list: ZeHandle = null_mut();
    ze_ok("zeCommandListCreate", unsafe {
        zeCommandListCreate(dev.ctx, dev.dev, &cl_desc, &mut cmd_list)
    });

    let t_rec = Instant::now();
    let mut graph =
        unsafe { ReplayDecodeGraph::begin_in_order(cmd_list, vt).expect("ReplayDecodeGraph::begin_in_order") };
    let summary = record_decode_step_graph(&mut graph, &bank, &model, scratch_dev.ptr as u64, 1)
        .expect("record_decode_step_graph");
    println!(
        "Replay-Graph aufgezeichnet: {} Kernel-Starts (30 GDN + 10 QSA + 40 MoE + LM-Head), Scratch={:.2} MiB in {:.2} ms",
        summary.total_launches,
        summary.scratch_bytes as f64 / (1024.0 * 1024.0),
        t_rec.elapsed().as_secs_f64() * 1e3
    );

    // 7. Warmup (5) + Messung (30 Replays) auf echter B70
    for _ in 0..5 {
        unsafe {
            graph.replay(cmd_queue).expect("warmup replay");
            ze_ok("zeCommandQueueSynchronize", zeCommandQueueSynchronize(cmd_queue, u64::MAX));
        }
    }

    let iters = 30usize;
    let mut times_ms = Vec::with_capacity(iters);
    let t_all = Instant::now();
    for _ in 0..iters {
        let t0 = Instant::now();
        unsafe {
            graph.replay(cmd_queue).expect("bench replay");
            ze_ok("zeCommandQueueSynchronize", zeCommandQueueSynchronize(cmd_queue, u64::MAX));
        }
        times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let total_s = t_all.elapsed().as_secs_f64();
    times_ms.sort_by(|a, b| a.total_cmp(b));
    let med_ms = times_ms[iters / 2];
    let min_ms = times_ms[0];
    let mean_ms = total_s * 1e3 / iters as f64;
    let tok_s_med = 1000.0 / med_ms;
    let tok_s_mean = iters as f64 / total_s;

    // 1.758 GB aktive Gewichte + 125.8 MB GDN R+W + 10.8 MB QSA IKV4 = 1.894 GB Kernverkehr
    let core_bytes_gb = 1.89435;
    let eff_bw = core_bytes_gb / (med_ms / 1000.0);

    // Logits-Stichprobe zurücklesen (Endlichkeit prüfen)
    let mut logits_sample = vec![0f32; 16];
    unsafe {
        copy_list
            .copy(
                host_init.ptr.cast(),
                (scratch_dev.ptr as *const u8).add(sc.logits_off as usize).cast(),
                64,
                None,
            )
            .expect("readback logits");
    }
    copy_list.sync().expect("sync readback");
    unsafe {
        std::ptr::copy_nonoverlapping(host_init.ptr.cast::<f32>(), logits_sample.as_mut_ptr(), 16);
    }
    let finite_ok = logits_sample.iter().all(|v| v.is_finite());

    println!("\n=== ERGEBNIS B70 B1 RAW DECODE (40 Schichten + LM-Head, 512 QSA-Gruppen) ===");
    println!("  Median:  {med_ms:.3} ms/tok  ->  {tok_s_med:.2} tok/s");
    println!("  Mean:    {mean_ms:.3} ms/tok  ->  {tok_s_mean:.2} tok/s (min {min_ms:.3} ms)");
    println!("  Eff. BW: {eff_bw:.1} GB/s ({:.1}% von 608 GB/s Peak bei 1,894 GB Kernverkehr)", eff_bw / 608.0 * 100.0);
    println!("  Logits[0..4] (finite={finite_ok}): {:?}", &logits_sample[..4]);

    // 8. Komponenten-Aufschlüsselung (jeweils 20 Replays)
    let time_sub = |label: &str, record_fn: &dyn Fn(&mut ReplayDecodeGraph)| -> f64 {
        let mut sub_cl: ZeHandle = null_mut();
        ze_ok("zeCommandListCreate sub", unsafe {
            zeCommandListCreate(dev.ctx, dev.dev, &cl_desc, &mut sub_cl)
        });
        let mut g = unsafe { ReplayDecodeGraph::begin_in_order(sub_cl, vt).unwrap() };
        record_fn(&mut g);
        g.finish().unwrap();
        for _ in 0..3 {
            unsafe {
                g.replay(cmd_queue).unwrap();
                ze_ok("sync", zeCommandQueueSynchronize(cmd_queue, u64::MAX));
            }
        }
        let n = 20usize;
        let t0 = Instant::now();
        for _ in 0..n {
            unsafe {
                g.replay(cmd_queue).unwrap();
                ze_ok("sync", zeCommandQueueSynchronize(cmd_queue, u64::MAX));
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
        unsafe { ze_ok("destroy sub", zeCommandListDestroy(sub_cl)) };
        println!("  [Breakdown] {label:<28}: {ms:7.3} ms");
        ms
    };

    println!("\n=== KOMPONENTEN-AUFSCHLÜSSELUNG (B70 live) ===");
    let hidden_p = (scratch_dev.ptr as u64 + sc.hidden_off) as ZeHandle;
    let normed_p = (scratch_dev.ptr as u64 + sc.normed_off) as ZeHandle;
    let qkv_p = (scratch_dev.ptr as u64 + sc.mixer_qkv_off) as ZeHandle;
    let mixer_out_p = (scratch_dev.ptr as u64 + sc.mixer_out_off) as ZeHandle;
    let top_ids_p = (scratch_dev.ptr as u64 + sc.top_ids_off) as ZeHandle;
    let m_gate_p = (scratch_dev.ptr as u64 + sc.moe_gate_off) as ZeHandle;
    let m_act_p = (scratch_dev.ptr as u64 + sc.moe_act_off) as ZeHandle;
    let m_down_p = (scratch_dev.ptr as u64 + sc.moe_down_off) as ZeHandle;
    let logits_p = (scratch_dev.ptr as u64 + sc.logits_off) as ZeHandle;
    let iq_p = iq_dev.ptr as ZeHandle;

    let _t_lm = time_sub("LM-Head (Q6_K 248320x2048)", &|g| {
        let w = model.lm_head;
        let k = bank.dense_gemv(w.quant).unwrap();
        let (rows, sp) = (1u32, 1u32);
        k.set_arg_ptr(0, w.dev_ptr as ZeHandle).unwrap();
        k.set_arg_ptr(1, normed_p).unwrap();
        k.set_arg_ptr(2, logits_p).unwrap();
        k.set_arg_val(3, &w.n_out).unwrap();
        k.set_arg_val(4, &w.k).unwrap();
        k.set_arg_val(5, &rows).unwrap();
        k.set_arg_val(6, &sp).unwrap();
        g.append_kernel(k, ikarus_decode::gemv_launch(w.n_out, sp)).unwrap();
    });

    let qsa_po_p = (scratch_dev.ptr as u64 + sc.qsa_part_o_off) as ZeHandle;
    let qsa_ml_p = (scratch_dev.ptr as u64 + sc.qsa_part_ml_off) as ZeHandle;
    let _t_qsa10 = time_sub("10x QSA Split-KV (32x16)", &|g| {
        let max_g = QSA_MAX_SELECTED_GROUPS as u32;
        let split_kv = ikarus_decode::graph::QSA_SPLIT_KV;
        let scale = 1.0f32 / 256.0f32.sqrt();
        for l in &model.layers {
            if let MixerBinding::Qsa(qsa) = l.mixer {
                bank.qsa_attn_split.set_arg_ptr(0, qkv_p).unwrap();
                bank.qsa_attn_split.set_arg_ptr(1, qsa.kv_pool_ptr as ZeHandle).unwrap();
                bank.qsa_attn_split.set_arg_ptr(2, qsa.selected_ids_ptr as ZeHandle).unwrap();
                bank.qsa_attn_split.set_arg_ptr(3, qsa.n_selected_ptr as ZeHandle).unwrap();
                bank.qsa_attn_split.set_arg_ptr(4, qsa.tail_group_ptr as ZeHandle).unwrap();
                bank.qsa_attn_split.set_arg_ptr(5, qsa.n_tail_ptr as ZeHandle).unwrap();
                bank.qsa_attn_split.set_arg_ptr(6, qsa_po_p).unwrap();
                bank.qsa_attn_split.set_arg_ptr(7, qsa_ml_p).unwrap();
                bank.qsa_attn_split.set_arg_val(8, &qsa.n_q_heads).unwrap();
                bank.qsa_attn_split.set_arg_val(9, &max_g).unwrap();
                bank.qsa_attn_split.set_arg_val(10, &split_kv).unwrap();
                bank.qsa_attn_split.set_arg_val(11, &scale).unwrap();
                g.append_kernel(&bank.qsa_attn_split, ikarus_decode::qsa_attention_split_launch(qsa.n_q_heads, split_kv, 1)).unwrap();
                g.append_barrier().unwrap();
                bank.qsa_reduce.set_arg_ptr(0, qsa_po_p).unwrap();
                bank.qsa_reduce.set_arg_ptr(1, qsa_ml_p).unwrap();
                bank.qsa_reduce.set_arg_ptr(2, mixer_out_p).unwrap();
                bank.qsa_reduce.set_arg_val(3, &qsa.n_q_heads).unwrap();
                bank.qsa_reduce.set_arg_val(4, &split_kv).unwrap();
                g.append_kernel(&bank.qsa_reduce, ikarus_decode::qsa_attention_launch(qsa.n_q_heads, 1)).unwrap();
                g.append_barrier().unwrap();
            }
        }
    });

    let _t_qsa_proj = time_sub("10x QSA Projs (Q/K/V/Out)", &|g| {
        let (rows, sp) = (1u32, 1u32);
        for l in &model.layers {
            if let MixerBinding::Qsa(qsa) = l.mixer {
                for (w, inp, outp) in [
                    (qsa.q_proj, normed_p, qkv_p),
                    (qsa.k_proj, normed_p, qkv_p),
                    (qsa.v_proj, normed_p, qkv_p),
                    (qsa.out_proj, mixer_out_p, hidden_p),
                ] {
                    let k = bank.dense_gemv(w.quant).unwrap();
                    k.set_arg_ptr(0, w.dev_ptr as ZeHandle).unwrap();
                    k.set_arg_ptr(1, inp).unwrap();
                    k.set_arg_ptr(2, outp).unwrap();
                    k.set_arg_val(3, &w.n_out).unwrap();
                    k.set_arg_val(4, &w.k).unwrap();
                    k.set_arg_val(5, &rows).unwrap();
                    k.set_arg_val(6, &sp).unwrap();
                    g.append_kernel(k, ikarus_decode::gemv_launch(w.n_out, sp)).unwrap();
                }
                g.append_barrier().unwrap();
            }
        }
    });

    let _t_moe_sh = time_sub("40x MoE Shared+Router", &|g| {
        let (rows, sp) = (1u32, 1u32);
        for l in &model.layers {
            for (w, inp, outp) in [
                (l.moe.router, normed_p, m_gate_p),
                (l.moe.gate_sh, normed_p, m_gate_p),
                (l.moe.up_sh, normed_p, m_gate_p),
                (l.moe.down_sh, m_act_p, m_down_p),
            ] {
                let k = bank.dense_gemv(w.quant).unwrap();
                k.set_arg_ptr(0, w.dev_ptr as ZeHandle).unwrap();
                k.set_arg_ptr(1, inp).unwrap();
                k.set_arg_ptr(2, outp).unwrap();
                k.set_arg_val(3, &w.n_out).unwrap();
                k.set_arg_val(4, &w.k).unwrap();
                k.set_arg_val(5, &rows).unwrap();
                k.set_arg_val(6, &sp).unwrap();
                g.append_kernel(k, ikarus_decode::gemv_launch(w.n_out, sp)).unwrap();
            }
            g.append_barrier().unwrap();
        }
    });

    let _t_gdn30 = time_sub("30x GDN State Step (FP32)", &|g| {
        for l in &model.layers {
            if let MixerBinding::Gdn(gdn) = l.mixer {
                bank.gdn_step.set_arg_ptr(0, gdn.state_ptr as ZeHandle).unwrap();
                bank.gdn_step.set_arg_ptr(1, qkv_p).unwrap();
                bank.gdn_step.set_arg_ptr(2, normed_p).unwrap();
                bank.gdn_step.set_arg_ptr(3, normed_p).unwrap();
                bank.gdn_step.set_arg_ptr(4, normed_p).unwrap();
                bank.gdn_step.set_arg_ptr(5, normed_p).unwrap();
                bank.gdn_step.set_arg_ptr(6, mixer_out_p).unwrap();
                bank.gdn_step.set_arg_val(7, &gdn.d_k).unwrap();
                bank.gdn_step.set_arg_val(8, &gdn.d_v).unwrap();
                bank.gdn_step.set_arg_val(9, &gdn.n_heads).unwrap();
                // Korrektur #71/#80: n_k_heads übergeben.
                bank.gdn_step.set_arg_val(10, &gdn.n_k_heads).unwrap();
                g.append_kernel(&bank.gdn_step, ikarus_decode::gdn_step_launch(gdn.d_v, gdn.n_heads, 1)).unwrap();
                g.append_barrier().unwrap();
            }
        }
    });

    let _t_gdn_proj = time_sub("30x GDN Projs (qkv+out)", &|g| {
        let (rows, sp) = (1u32, 1u32);
        for l in &model.layers {
            if let MixerBinding::Gdn(gdn) = l.mixer {
                for (w, inp, outp) in [(gdn.qkv_gate, normed_p, qkv_p), (gdn.out_proj, mixer_out_p, hidden_p)] {
                    let k = bank.dense_gemv(w.quant).unwrap();
                    k.set_arg_ptr(0, w.dev_ptr as ZeHandle).unwrap();
                    k.set_arg_ptr(1, inp).unwrap();
                    k.set_arg_ptr(2, outp).unwrap();
                    k.set_arg_val(3, &w.n_out).unwrap();
                    k.set_arg_val(4, &w.k).unwrap();
                    k.set_arg_val(5, &rows).unwrap();
                    k.set_arg_val(6, &sp).unwrap();
                    g.append_kernel(k, ikarus_decode::gemv_launch(w.n_out, sp)).unwrap();
                    g.append_barrier().unwrap();
                }
            }
        }
    });

    let _t_moe_iq = time_sub("40x MoE Routed IQ (g+u+d)", &|g| {
        let (rows, sp) = (1u32, 1u32);
        for l in &model.layers {
            for (w, inp, outp, ape) in [
                (l.moe.gate_exps, normed_p, m_gate_p, 0u32),
                (l.moe.up_exps, normed_p, m_gate_p, 0u32),
                (l.moe.down_exps, m_act_p, m_down_p, 1u32),
            ] {
                let k = bank.moe_iq_gemv(w.quant).unwrap();
                k.set_arg_ptr(0, w.dev_ptr as ZeHandle).unwrap();
                k.set_arg_ptr(1, inp).unwrap();
                k.set_arg_ptr(2, top_ids_p).unwrap();
                k.set_arg_ptr(3, iq_p).unwrap();
                k.set_arg_ptr(4, outp).unwrap();
                k.set_arg_val(5, &w.expert_stride_bytes).unwrap();
                k.set_arg_val(6, &w.n_out).unwrap();
                k.set_arg_val(7, &w.k).unwrap();
                k.set_arg_val(8, &rows).unwrap();
                k.set_arg_val(9, &sp).unwrap();
                k.set_arg_val(10, &ape).unwrap();
                g.append_kernel(k, ikarus_decode::moe_iq_gemv_launch(w.n_out, sp)).unwrap();
                g.append_barrier().unwrap();
            }
        }
    });

    // 9. B4 / Verify T=4 Durchsatzmessung (4 parallele Slots / 4 Verify-Tokens in einem Schritt)
    let sc4 = DecodeScratchLayout::compute(
        4,
        cat.config.n_embd as u32,
        cat.config.expert_ff as u32,
        cat.config.shared_ff as u32,
        cat.config.n_vocab as u32,
    );
    let scratch4_dev = dev.alloc_device(sc4.total_bytes as usize, 64).expect("scratch4 alloc");
    let gdn_state4_dev = dev.alloc_device(4 * gdn_state_bytes, 64).expect("gdn_state4 alloc");
    let mut model4 = model.clone();
    for (idx, l) in model4.layers.iter_mut().enumerate() {
        if let MixerBinding::Gdn(ref mut gdn) = l.mixer {
            let g_i = idx - (idx / 4); // 30 GDN layers
            gdn.state_ptr = (gdn_state4_dev.ptr as u64) + (g_i as u64) * (4 * 32 * 128 * 128 * 4);
        }
    }
    let mut cl4: ZeHandle = null_mut();
    ze_ok("zeCommandListCreate b4", unsafe {
        zeCommandListCreate(dev.ctx, dev.dev, &cl_desc, &mut cl4)
    });
    let mut graph4 = unsafe { ReplayDecodeGraph::begin_in_order(cl4, vt).unwrap() };
    let _sum4 = record_decode_step_graph(&mut graph4, &bank, &model4, scratch4_dev.ptr as u64, 4).unwrap();
    for _ in 0..3 {
        unsafe {
            graph4.replay(cmd_queue).unwrap();
            ze_ok("sync b4", zeCommandQueueSynchronize(cmd_queue, u64::MAX));
        }
    }
    let t_b4 = Instant::now();
    let iters4 = 20usize;
    for _ in 0..iters4 {
        unsafe {
            graph4.replay(cmd_queue).unwrap();
            ze_ok("sync b4", zeCommandQueueSynchronize(cmd_queue, u64::MAX));
        }
    }
    let b4_ms = t_b4.elapsed().as_secs_f64() * 1e3 / iters4 as f64;
    let b4_tok_s = 4000.0 / b4_ms;
    println!("\n=== ERGEBNIS B70 B4 / VERIFY T=4 RAW DECODE (40 Schichten + LM-Head) ===");
    println!("  Mean:    {b4_ms:.3} ms/step (4 Tokens) ->  {b4_tok_s:.2} tok/s gesamt ({:.2} tok/s/Slot)", b4_tok_s / 4.0);
    unsafe {
        ze_ok("destroy cl4", zeCommandListDestroy(cl4));
        dev.free(gdn_state4_dev.ptr).expect("free gdn4");
        dev.free(scratch4_dev.ptr).expect("free scratch4");
    }

    // Cleanup
    unsafe {
        ze_ok("zeCommandListDestroy", zeCommandListDestroy(cmd_list));
        ze_ok("zeCommandQueueDestroy", zeCommandQueueDestroy(cmd_queue));
        dev.free(host_init.ptr.cast()).expect("free host");
        dev.free(qsa_meta_dev.ptr).expect("free qsa_meta");
        dev.free(qsa_pool_dev.ptr).expect("free qsa_pool");
        dev.free(gdn_state_dev.ptr).expect("free gdn_state");
        dev.free(scratch_dev.ptr).expect("free scratch");
        dev.free(iq_dev.ptr).expect("free iq");
        dev.free(shard0.mem.ptr).expect("free shard0");
    }
}

"""Patch only a git archive of 4940be6. The FP16 build is not for deployment."""
from pathlib import Path
import sys

engine = Path("crates/ikarus-engine")
src = engine / "src/engine.rs"
assert not Path(".git").exists()
def replace(path, old, new, count=1):
    text = path.read_text()
    assert text.count(old) == count, old
    path.write_text(text.replace(old, new))

src.write_text(src.read_text() + "\n" + Path(__file__).with_name("trace.rs").read_text())
a = "self.indexer.topk(&self.l, iscores, ip, cp, first + b as u32, stride, nb, itopk)?;"
replace(src, a, a + """
                if !TRACE_OFF.load(std::sync::atomic::Ordering::Relaxed) {
                    self.check_index(&(1..=nb).map(|j|(first as usize+b+j as usize)/4).collect::<Vec<_>>(),stride as usize,b,false)?;
                }""")
a = 'self.tick("indexer")?;\n        unsafe { self.xmx.attention_decode_split_batch'
replace(src, a, '''if !TRACE_OFF.load(std::sync::atomic::Ordering::Relaxed) {
            let lens:Vec<_>=sl.iter().map(|t|(t.first as usize+1)/4).collect();
            if let Some(&max)=lens.iter().max().filter(|&&m| m>512) {
                self.check_index(&lens,max.next_multiple_of(16),0,true)?;
            }
        }
        ''' + a)
a = 'let key_stride = ((ctx_max / 4).max(1)).next_multiple_of(16);'
replace(src, a, a + '\n        println!("index_bytes_per_slot={}",key_stride * 128 * 4 * 10);')
if sys.argv[1] == 'fp32':
    sys.exit(0)
assert sys.argv[1] == 'fp16'
glue = engine / "kernels/glue.cl"
glue.write_text("#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n" + glue.read_text())
replace(glue, "__global float *keys,", "__global half *keys,")
replace(glue, "keys[base + d * 16] = v[i];", "keys[base + d * 16] = convert_half_rte(v[i]);")
index = Path("crates/ikarus-prefill/kernels/index.cl")
replace(index, "__global const float *keys", "__global const half *keys", 2)
replace(index, "(__global const float *)(uintptr_t)kptr", "(__global const half *)(uintptr_t)kptr")
for k in ('k0','k1'):
    replace(index, f"const float {k} = g_ok ? keys", f"const half {k} = g_ok ? keys", 2)
replace(index, "16ul] : 0.0f;", "16ul] : (half)0;", 4)
replace(index, "as_int(convert_half2_rte((float2)(k0, k1)))", "as_int((half2)(k0, k1))", 2)
replace(src, "key_stride * 128 * 4", "key_stride * 128 * 2", 2)
replace(src, '"index_keys", ikeys, (first as usize + r) / 4 * 128 * 4', '"index_keys", ikeys, (first as usize + r) / 4 * 128 * 2')
replace(engine / "src/engine/resident/swap.rs", "LayerBytes::new(pos)?", "LayerBytes::with_index(pos,ikarus_kv::snapshot::IndexLayout::F16Tiles)?")

#!/bin/bash
# Only instrument a private copy of the CPU reference. No GPU features or service calls.
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
out=$root/target/audit
mkdir -p "$out"
tmp=$(mktemp -d "$out/capture.XXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
mkdir -p "$tmp/crates/ikarus-prefill"
cp -r ../ikarus-prefill/{Cargo.toml,src,checks} "$tmp/crates/ikarus-prefill/"
cp ../../Cargo.toml "$tmp/"
for c in kv loader decode l0 sampler scheduler; do ln -s "$root/../ikarus-$c" "$tmp/crates/ikarus-$c"; done
cd "$tmp/crates/ikarus-prefill"
sha256sum src/forward.rs checks/forward.rs
python3 - <<'PY'
from pathlib import Path
p=Path('src/forward.rs')
s=p.read_text()
key='            histories.push(history);'
assert s.count(key)==1
s=s.replace(key,'''            // CPU-only trace immediately before attention, after normalization and RoPE.
            {
                use std::io::Write;
                let mut file=std::io::BufWriter::new(std::fs::OpenOptions::new().append(true).create(true).open(std::env::var("KV_CAPTURE").unwrap()).unwrap());
                for z in [self.i as f32,pos as f32].iter().chain(k.iter()).chain(v.iter()).chain(q.iter()){
                    file.write_all(&z.to_le_bytes()).unwrap();
                }
                file.flush().unwrap();
            }
'''+key)
p.write_text(s)
PY
# Keep all builds and traces under the KV crate.
unset B70_BUILD CPU_OPENCL CHECK_BLOCKS PREFILL_SPLIT PREFILL_BENCH PREFILL_SCHEDULER PREFILL_SYNTHETIC_PREFIX PREFILL_DENSE_CHECK PREFILL_VERIFY_PLE
export IKARUS_GGUF=/path/to/models/qwen4-35b-a3b/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
export IKARUS_LANGFIX=/path/to/ikarus-packs/qwen4-langfix-v4.lfx
python3 "$root/checks/ablation.py"
for sample in arithmetic capital; do
  export KV_CAPTURE="$tmp/$sample.f32"
  ids=(16 10 16 28)
  if [[ "$sample" == capital ]]; then ids=(760 6511 314 9338 369); fi
  for mode in base vh fp; do
    export ABLATE="$mode" LOGITS="$out/$sample.$mode.logits"
    export KV_CAPTURE="$tmp/$sample.$mode.raw"
    echo "$sample $mode"
    bash checks/forward.sh "${ids[@]}"
  done
  export KV_CAPTURE="$tmp/$sample.base.raw"
  cp "$KV_CAPTURE" "$out/$sample.f32"
  (cd "$out"; sha256sum "$sample.f32")
done

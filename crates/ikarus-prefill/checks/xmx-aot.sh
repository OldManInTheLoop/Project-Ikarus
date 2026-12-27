#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dir=../../target/prefill-xmx
mkdir -p "$dir"
{ echo "#define DIRECT_POOL 1"; cat kernels/{dense,group,unpack16,xmx,gdn,scan,qsa}.cl; } > "$dir/all.cl"
ocloc compile -device bmg-g31 -file "$dir/all.cl" -options '-cl-std=CL2.0' -out_dir "$dir" -output all -output_no_suffix
readelf -p .ze_info "$dir/all.bin"|grep -E 'name: +prefill_|grf_count|spill|scratch|simd_size|private_size'

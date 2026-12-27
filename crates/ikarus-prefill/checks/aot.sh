#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=../../target/prefill-index
mkdir -p "$out"
ocloc compile -device bmg-g31 -file kernels/index.cl -options '-cl-std=CL2.0' -out_dir "$out" -output index -output_no_suffix
sha256sum kernels/index.cl "$out/index.bin"
readelf -SW "$out/index.bin" | grep -F .text.index_scores
readelf -p .ze_info "$out/index.bin" | grep -E 'simd_size|grf_count|spill|scratch|private_size|required_work_group_size'
ocloc compile -device bmg-g31 -file kernels/topk.cl -options '-cl-std=CL2.0' -out_dir "$out" -output topk -output_no_suffix
sha256sum kernels/topk.cl "$out/topk.bin"
readelf -SW "$out/topk.bin" | grep -F .text.index_topk
readelf -p .ze_info "$out/topk.bin" | grep -E 'simd_size|grf_count|spill|scratch|private_size|required_work_group_size'
ocloc compile -device bmg-g31 -file kernels/dense.cl -options '-cl-std=CL2.0' -out_dir "$out" -output dense -output_no_suffix
sha256sum kernels/dense.cl "$out/dense.bin"
readelf -p .ze_info "$out/dense.bin" | grep -E 'name: +prefill_|simd_size|grf_count|spill|scratch|private_size|required_work_group_size'
ocloc compile -device bmg-g31 -file kernels/gdn.cl -options '-cl-std=CL2.0' -out_dir "$out" -output gdn -output_no_suffix
sha256sum kernels/gdn.cl "$out/gdn.bin"
readelf -p .ze_info "$out/gdn.bin" | grep -E 'name: +prefill_|simd_size|grf_count|spill|scratch|private_size|required_work_group_size|slm_size'
ocloc compile -device bmg-g31 -file kernels/qsa.cl -options '-cl-std=CL2.0' -out_dir "$out" -output qsa -output_no_suffix
sha256sum kernels/qsa.cl "$out/qsa.bin"
readelf -p .ze_info "$out/qsa.bin" | grep -E 'name: +prefill_|simd_size|grf_count|spill|scratch|private_size|required_work_group_size|slm_size'

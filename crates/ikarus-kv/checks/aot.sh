#!/bin/bash
# Offline compilation only. Keep the device binary outside Git.
set -eu
cd "$(dirname "$0")/.."
mkdir -p target/kv4
readlink -f "$(command -v ocloc)"
ocloc compile -file kernels/kv4.cl -device bmg-g31 -options "-cl-std=CL2.0 -cl-fp32-correctly-rounded-divide-sqrt" -output ikv4 -out_dir target/kv4 -output_no_suffix
sha256sum kernels/kv4.cl target/kv4/ikv4.bin
readelf -W -S target/kv4/ikv4.bin | grep -F ' .text.ikv4_pack '
readelf -p .ze_info target/kv4/ikv4.bin | grep -E 'simd_size|grf_count|spill|scratch|required_work_group_size|private_size'

#!/usr/bin/env bash
# Optionen wie in build.rs.
# Übersetzt kernels/nano.cl für die B70, ohne Karte. Bricht ab, wenn ein Kernel Register auslagert.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=${1:-../../target/nano-aot}
mkdir -p "$dir"
for o in "" -DKV_HALF -DKV_I4; do
    ocloc compile -device bmg-g31 -file kernels/nano.cl -options "-cl-std=CL3.0 -cl-mad-enable -cl-intel-greater-than-4GB-buffer-required $o" -out_dir "$dir" -output "nano$o" -output_no_suffix >"$dir/log" 2>&1 || { cat "$dir/log"; exit 1; }
    info=$(readelf -p .ze_info "$dir/nano$o.bin")
    echo "nano$o: $(grep -c 'grf_count' <<<"$info") Kernel"
    if grep -E 'spill|scratch|private_size' <<<"$info"; then echo "Auslagerung gefunden"; exit 1; fi
done

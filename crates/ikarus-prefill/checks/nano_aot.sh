#!/usr/bin/env bash
# Übersetzt die Nano-Kerne (Decode und Prefill in einem Programm) für die B70, ohne Karte. Bricht bei ausgelagerten Registern ab.
set -euo pipefail
cd "$(dirname "$0")/.."
dir=${1:-../../target/nano-aot}
mkdir -p "$dir"
cat ../ikarus-decode/kernels/nano.cl kernels/nano.cl > "$dir/nano_all.cl"
for o in "" -DKV_HALF -DKV_I4; do
    ocloc compile -device bmg-g31 -file "$dir/nano_all.cl" -options "-cl-std=CL3.0 -cl-mad-enable -cl-intel-greater-than-4GB-buffer-required $o" -out_dir "$dir" -output "all$o" -output_no_suffix >"$dir/log$o" 2>&1 || { cat "$dir/log$o"; exit 1; }
    readelf -p .ze_info "$dir/all$o.bin" > "$dir/info$o"
    echo "all$o: $(grep -c grf_count "$dir/info$o") Kernel"
    if grep -E 'spill|scratch|private_size' "$dir/info$o"; then echo "Auslagerung gefunden"; exit 1; fi
done

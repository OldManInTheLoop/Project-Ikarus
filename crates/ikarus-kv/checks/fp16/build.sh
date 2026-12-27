#!/bin/bash
# Isolated test executables only. No GPU commands.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=4940be655fa55f3937cfaa8147b813d398ebc2c8
root=${1:?absolute path to a new directory}
mkdir "$root"
for mode in fp32 fp16; do
  dir="$root/$mode"
  mkdir "$dir"
  git -C "$(git -C "$here" rev-parse --show-toplevel)" archive "$base" | tar -x -C "$dir"
  cp "$here/probe.rs" "$dir/crates/ikarus-engine/examples/kv_index_check.rs"
  bytes=4; if [[ $mode == fp16 ]]; then bytes=2; fi
  sed "s/KEY_BYTES/$bytes/" "$here/wide.rs" > "$dir/crates/ikarus-engine/examples/kv_wide.rs"
  (cd "$dir"
   python3 "$here/variant.py" "$mode"
   export CARGO_TARGET_DIR="$dir/target"
   cargo build -j 5 --release --locked --offline -p ikarus-engine --example kv_index_check --example kv_wide
  ) >"$dir/build.log" 2>&1 &
  pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
exit "$fail"

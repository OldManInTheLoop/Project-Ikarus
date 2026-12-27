#!/bin/bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${1:?output directory}"
for trial in a b; do
    echo "trial $trial"
    python3 "$here/compare.py" kv_wide-fp32-$trial kv_wide-fp16-$trial wide
    python3 "$here/compare.py" kv_index_check-fp32-$trial kv_index_check-fp16-$trial
done
for file in outputs.bin serial.bin batch.bin; do
    cmp "kv_index_check-fp32-a/$file" "kv_index_check-fp32-b/$file"
done
cmp kv_wide-fp32-a/wide.bin kv_wide-fp32-b/wide.bin
echo "repeated outputs and scores identical"

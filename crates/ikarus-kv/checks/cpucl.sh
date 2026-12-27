#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OCL_ICD_VENDORS=/etc/OpenCL/vendors/intel64.icd
test -f "$OCL_ICD_VENDORS"
d=target/audit
mkdir -p "$d"
cc -Wall -Werror -std=c11 -O2 -c checks/cpucl.c -o "$d/cpucl.o"
rustc --edition=2024 -O --crate-type lib --crate-name ikarus_kv src/lib.rs --out-dir "$d"
rustc --edition=2024 -O checks/cpucl.rs --extern ikarus_kv="$d/libikarus_kv.rlib" -C link-arg="$d/cpucl.o" -C link-arg=-l:libOpenCL.so.1 -o "$d/cpucl"
"$d/cpucl" "$@"

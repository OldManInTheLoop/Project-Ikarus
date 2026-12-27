#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OCL_ICD_VENDORS=/etc/OpenCL/vendors/intel64.icd
test -f "$OCL_ICD_VENDORS"
mkdir -p ../../../target/prefill-index
export PREFILL_DENSE_CHECK="$PWD/../../../target/prefill-index/dense"
cc -std=c11 -O2 -Wall -Werror dense.c -l:libOpenCL.so.1 -lm -o "$PREFILL_DENSE_CHECK"
bash forward.sh

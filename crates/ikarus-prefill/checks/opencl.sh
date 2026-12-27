#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OCL_ICD_VENDORS=/etc/OpenCL/vendors/intel64.icd
test -f "$OCL_ICD_VENDORS"
mkdir -p ../../target/prefill-index
cc -std=c11 -O2 -Wall -Werror checks/opencl.c -l:libOpenCL.so.1 -o ../../target/prefill-index/opencl
../../target/prefill-index/opencl

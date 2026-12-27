#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${IKARUS_GGUF:?first shard}" "${IKARUS_LANGFIX:?lfx}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat >"$tmp/Cargo.toml" <<MANIFEST
[package]
name="prefill-forward"
version="0.1.0"
edition="2024"
[features]
oracle=[]
cpucl=[]
b70=["ikarus-prefill/level-zero"]
[dependencies]
ikarus-l0={path="$PWD/../../ikarus-l0"}
ikarus-prefill={path="$PWD/.."}
ikarus-decode={path="$PWD/../../ikarus-decode"}
ikarus-loader={path="$PWD/../../ikarus-loader"}
ikarus-kv={path="$PWD/../../ikarus-kv"}
ikarus-sampler={path="$PWD/../../ikarus-sampler"}
ikarus-scheduler={path="$PWD/../../ikarus-scheduler"}
[[bin]]
name="forward"
path="$PWD/forward.rs"
MANIFEST
args=()
if [[ -n "${CHECK_BLOCKS:-}" ]]; then
: "${GGML_LIB:?GGML oracle library directory}"
args+=(--features oracle)
export RUSTFLAGS="-L native=$GGML_LIB"
export LD_LIBRARY_PATH="$GGML_LIB:${LD_LIBRARY_PATH:-}"
fi
if [[ -n "${CPU_OPENCL:-}" ]]; then
export OCL_ICD_VENDORS=/etc/OpenCL/vendors/intel64.icd
test -f "$OCL_ICD_VENDORS"
cc -Wall -Werror -O2 -std=c11 -c project.c -o "$tmp/project.o"
args+=(--features cpucl)
export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=$tmp/project.o -C link-arg=-l:libOpenCL.so.1"
fi
if [[ -n "${B70_BUILD:-}" ]]; then
args+=(--features b70)
cc -Wall -Werror -O2 -std=c11 -c timing.c -o "$tmp/timing.o"
export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=$tmp/timing.o -C link-arg=-Wl,--wrap=zeCommandListAppendLaunchKernel,--wrap=zeCommandListAppendMemoryCopy,--wrap=zeCommandListHostSynchronize"
fi
export CARGO_TARGET_DIR="$PWD/../../../target/prefill-forward"
cargo build --offline --release --manifest-path "$tmp/Cargo.toml" "${args[@]}"
if [[ -n "${B70_BUILD:-}" ]]; then
cp "$CARGO_TARGET_DIR/release/forward" "$CARGO_TARGET_DIR/release/forward-b70"
exit 0
fi
"$CARGO_TARGET_DIR/release/forward" "$@"

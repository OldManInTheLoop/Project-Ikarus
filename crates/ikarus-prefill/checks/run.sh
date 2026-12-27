#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# Keep the shared workspace lockfile untouched during cross-crate tests.
cat >"$tmp/Cargo.toml" <<MANIFEST
[package]
name = "prefill-contract"
version = "0.1.0"
edition = "2024"
[dependencies]
ikarus-prefill = { path = "$PWD/.." }
ikarus-kv = { path = "$PWD/../../ikarus-kv" }
ikarus-decode = { path = "$PWD/../../ikarus-decode" }
ikarus-loader = { path = "$PWD/../../ikarus-loader" }
[[test]]
name = "contract"
path = "$PWD/contract.rs"
MANIFEST
cc -std=c11 -O2 -Wall -Werror -Wno-unknown-pragmas host.c -lm -o "$tmp/host"
export INDEX_HOST="$tmp/host"
cc -std=c11 -O2 -Wall -Werror -pthread topk.c -o "$tmp/topk"
export TOPK_HOST="$tmp/topk"
cargo test --offline --manifest-path "$tmp/Cargo.toml" "$@"

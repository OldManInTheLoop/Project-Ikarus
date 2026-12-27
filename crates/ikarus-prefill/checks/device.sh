#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat >"$tmp/Cargo.toml" <<MANIFEST
[package]
name="prefill-device"
version="0.1.0"
edition="2024"
[dependencies]
ikarus-prefill={path="$PWD/..",features=["level-zero"]}
ikarus-l0={path="$PWD/../../ikarus-l0"}
[[bin]]
name="prefill-device"
path="$PWD/device.rs"
MANIFEST
export CARGO_TARGET_DIR="$PWD/../../../target/prefill-device"
cargo build --release --offline --manifest-path "$tmp/Cargo.toml"
"$CARGO_TARGET_DIR/release/prefill-device" "$@"

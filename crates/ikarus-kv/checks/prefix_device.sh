#!/bin/bash
# Keep the standalone probe out of the KV -> Engine -> KV dependency cycle.
set -euo pipefail
root=$(cd "$(dirname "$0")"/../.. && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cat >"$tmp/Cargo.toml" <<TOML
[workspace]
[package]
name="prefix-device"
version="0.1.0"
edition="2024"
[dependencies]
ikarus-engine={path="$root/ikarus-engine"}
ikarus-loader={path="$root/ikarus-loader"}
[[bin]]
name="prefix-device"
path="$root/ikarus-kv/checks/prefix_device.rs"
TOML
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$root/ikarus-kv/target/prefix-device}"
cargo build --offline --release --manifest-path "$tmp/Cargo.toml"
if [[ $# == 1 ]]; then "$CARGO_TARGET_DIR/release/prefix-device" "$1"; fi

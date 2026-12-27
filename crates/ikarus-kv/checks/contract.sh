#!/bin/bash
# Build only the public CPU interfaces. No changes to any other crate or manifest.
set -eu
case "${1:-contract}" in contract|attention) check=${1:-contract} ;; *) exit 2 ;; esac
cd "$(dirname "$0")/../../.."
d=$(mktemp -d)
trap 'rm -f "$d/check" "$d"/libikarus_*.rlib; rmdir "$d"' EXIT
out="$d"
for c in kv prefill decode; do
    rustc --edition=2024 --crate-type=lib --crate-name "ikarus_$c" "crates/ikarus-$c/src/lib.rs" --out-dir "$out"
done
rustc --edition=2024 "crates/ikarus-kv/checks/$check.rs" \
    --extern "ikarus_prefill=$out/libikarus_prefill.rlib" \
    --extern "ikarus_decode=$out/libikarus_decode.rlib" \
    --extern "ikarus_kv=$out/libikarus_kv.rlib" -o "$d/check"
"$d/check"

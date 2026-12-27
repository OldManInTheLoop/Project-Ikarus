#!/bin/sh
# CPU-Kern der Experten gegen den nachgebildeten Kartenkernel, ohne Karte. Aufruf: checks/run.sh MODELL.gguf
set -e
cd "$(dirname "$0")"
so=${CARGO_TARGET_DIR:-../../../target}/experts_ref.so
g++ -std=c++20 -O2 -march=native -ffp-contract=off -shared -fPIC -I../../ikarus-prefill/checks/dense_rows_cpu -I../../ikarus-prefill/kernels ref.cpp -o "$so"
cargo run --release -q -p ikarus-cpu --example experts_check -- "$1" "$so"

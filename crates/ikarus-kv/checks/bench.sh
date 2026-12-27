#!/bin/bash
# Local CPU build. Do not touch the shared workspace lockfile.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p target/audit
rustc -V
rustc --edition=2024 -O -C target-cpu=native --crate-type lib --crate-name ikarus_kv src/lib.rs --out-dir target/audit
rustc --edition=2024 -O -C target-cpu=native checks/bench.rs --extern ikarus_kv=target/audit/libikarus_kv.rlib -o target/audit/bench
target/audit/bench

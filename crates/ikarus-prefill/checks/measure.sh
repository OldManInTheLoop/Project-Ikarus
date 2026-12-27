#!/usr/bin/env bash
# Run after reserving the B70 on the board. Build once with B70_BUILD=1 bash checks/forward.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export PREFILL_DEVICE=0xe223 PREFILL_BENCH=1
unset PREFILL_TRACE
bin=../../target/prefill-forward/release/forward-b70
case "${1:-}" in
    warm) bash checks/window.sh "$bin" 512 1024 4096 ;;
    profile)
        case "${2:-}" in 512|1024|4096) ;; *) exit 2;; esac
        export PREFILL_TRACE="prefill$$"
        bash checks/window.sh unitrace -d -h --start-paused --session "$PREFILL_TRACE" "$bin" "$2" ;;
    *) echo "usage: $0 warm | profile {512|1024|4096}" >&2; exit 2;;
esac

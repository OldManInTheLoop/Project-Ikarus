#!/bin/bash
# Start Mistral 5 Nano (MXFP4) on the B70: experts in pinned RAM (about 46 GiB), the hot ones in VRAM, KV in 4 bit.
#   tools/serve-nano.sh [host:port] [further ikarus-server options]
# The KV grows with the text up to CONTEXT and takes its VRAM from the expert pool. MTP: 3 drafts, DRAFTS=0 turns it off.
# Up to SLOTS (8) sequences compute together. Pictures when the mmproj file lies next to the model; MMPROJ= turns them off.
# Paths: MODEL, SERVER, MMPROJ. The IKARUS_ variables below can be overridden.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
addr=${1:-127.0.0.1:8137}; shift || true
model=${MODEL:?Set MODEL=/path/to/Mistral-5-Nano-95B-A7B-MXFP4-Q8_0-00001-of-00002.gguf}
server=${SERVER:-${CARGO_TARGET_DIR:-$root/target}/release/ikarus-server}
def() { [ -n "${!1+x}" ] || export "$1=$2"; }
def IKARUS_DEVICE b70
def IKARUS_VRAM_RESERVE_MIB 512
def IKARUS_LOOP_GUARD abort
def IKARUS_RAM_LIMIT_GB 98
# Idle conversations leave the VRAM for RAM: at once when a request would otherwise shrink the expert pool, and after this many seconds. Empty: only on demand.
def IKARUS_IDLE_RAM_S 60
# Later from RAM to files next to the model, at the latest when the server ends. They survive a restart and hold the text of the
# conversations, unencrypted. Oldest first out: above ..._GB, after ..._DAYS. An empty folder name turns it off.
def IKARUS_KV_DISK "$(dirname "$model")/cache"
def IKARUS_IDLE_SSD_S 600
def IKARUS_KV_DISK_GB 50
def IKARUS_KV_DISK_DAYS 1
def IKARUS_KV_DISK_MIN_TOKENS 16384
# Compute missing experts on CPU threads in parallel with copies. Set 0 to disable.
def IKARUS_CPU_WORKERS 4
# How often each expert is used, kept across restarts: fills the pool at start. Empty turns it off. See engine/profile.rs.
def IKARUS_EXPERT_PROFILE "${XDG_STATE_HOME:-$HOME/.local/state}/ikarus/nano.experts"
proj=${MMPROJ-$(dirname "$model")/mmproj-Mistral-5-Nano-95B-A7B-Q8_0.gguf}
vision=(); [ -n "$proj" ] && [ -e "$proj" ] && vision=(--mmproj "$proj")
mtp=(); [ "${DRAFTS:-3}" = 0 ] || mtp=(--verify mtp --drafts "${DRAFTS:-3}")
# IKARUS_LOG_DIR: own log files, one per day. Lines older than IKARUS_LOG_HOURS (72) are deleted. Unset: output goes to the terminal or the journal.
if [ -n "${IKARUS_LOG_DIR:-}" ]; then exec > >(exec "$(dirname "$0")/log-days.py" "$IKARUS_LOG_DIR" nano) 2>&1; fi
exec "$server" --serve "$addr" --gguf "$model" --slots "${SLOTS:-8}" --context "${CONTEXT:-131072}" --chunk "${CHUNK:-8192}" --mode fast \
  --model mistral-5-nano --max-tokens 4096 "${mtp[@]}" "${vision[@]}" "$@"

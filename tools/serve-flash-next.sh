#!/bin/bash
# Start Qwen3.8-Flash-Next on the B70: experts in pinned RAM (about 40 GiB), the hot ones in VRAM, PLE from SSD.
#   tools/serve-flash-next.sh [host:port] [further ikarus-server options]
# Up to 8 sequences at once (SLOTS=1..8). Their KV grows with the text and takes its VRAM from the expert pool, which keeps at
# least IKARUS_POOL_MIN experts per layer; beyond that, and for idle conversations, KV goes to RAM below IKARUS_RAM_LIMIT_GB. MTP drafting (3 drafts) when the head's folder exists; MTP_HEAD= turns it off.
# Pictures when the mmproj file lies next to the model; MMPROJ= turns them off.
# Missing experts are computed on 8 CPU threads next to the copies (IKARUS_CPU_WORKERS=8,0); 0 turns that off.
# Paths: MODEL, SERVER, MTP_HEAD, MMPROJ. The IKARUS_ variables below can be overridden.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
addr=${1:-127.0.0.1:8137}; shift || true
model=${MODEL:?Set MODEL=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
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
def IKARUS_CPU_WORKERS 8,0
# How often each expert is used, kept across restarts: fills the pool at start. Empty turns it off. See engine/profile.rs.
def IKARUS_EXPERT_PROFILE "${XDG_STATE_HOME:-$HOME/.local/state}/ikarus/flash-next.experts"
head=${MTP_HEAD-}
mtp=(); [ -n "$head" ] && [ -e "$head/experts.bin" ] && mtp=(--mtp-head "$head")
proj=${MMPROJ-$(dirname "$model")/mmproj-Qwen3.8-Flash-Next-BF16.gguf}
vision=(); [ -n "$proj" ] && [ -e "$proj" ] && vision=(--mmproj "$proj")
# IKARUS_LOG_DIR: own log files, one per day. Lines older than IKARUS_LOG_HOURS (72) are deleted. Unset: output goes to the terminal or the journal.
if [ -n "${IKARUS_LOG_DIR:-}" ]; then exec > >(exec "$(dirname "$0")/log-days.py" "$IKARUS_LOG_DIR" flash-next) 2>&1; fi
exec "$server" --serve "$addr" --gguf "$model" --slots "${SLOTS:-8}" --context "${CONTEXT:-131072}" --chunk "${CHUNK:-16384}" --mode fast \
  --model qwen3.8-flash-next --max-tokens 4096 "${mtp[@]}" "${vision[@]}" "$@"

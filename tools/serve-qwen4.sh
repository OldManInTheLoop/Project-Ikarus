#!/bin/bash
# Start Qwen4-35B-A3B on the B70 with the profile that passed r2212.
#   tools/serve-qwen4.sh [host:port] [further ikarus-server options]
# Paths: MODEL, TOKENIZER, SERVER, LANGFIX. Every IKARUS_ variable below can be overridden.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
addr=${1:-127.0.0.1:8137}; shift || true
model=${MODEL:?Set MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf}
tokenizer=${TOKENIZER:-}
server=${SERVER:-${CARGO_TARGET_DIR:-$root/target}/release/ikarus-server}
def() { [ -n "${!1+x}" ] || export "$1=$2"; }
def IKARUS_DEVICE b70
def IKARUS_MEMORY_AUTO 1            # slots and KV follow the free VRAM
def IKARUS_KV_GROW 1
def IKARUS_VRAM_RESERVE_MIB 1536
def IKARUS_PARK 1                   # idle conversations wait in RAM
def IKARUS_PARK_IMAGES 16
def IKARUS_SHARED_HEAD 1            # tools and system prompt are computed once
def IKARUS_MTP_BATCH_FALLBACK 1
def IKARUS_MTP_ADAPTIVE 1
def IKARUS_MTP_SKIP_SOFTMAX 1
def IKARUS_MTP_MIN_P 0.7            # stop checking at the first unsure draft
def IKARUS_LOOP_GUARD abort
# As with Nano and Flash Next: idle conversations leave the VRAM for RAM after ..._RAM_S seconds, or when others need the room.
def IKARUS_KV_SPILL 1               # the next four need it
def IKARUS_IDLE_RAM_S 60
# Later from RAM to files next to the model, at the latest when the server ends. They survive a restart and hold the text of the
# conversations, unencrypted. Oldest first out: above ..._GB, after ..._DAYS. An empty folder name turns it off.
def IKARUS_KV_DISK "$(dirname "$model")/cache"
def IKARUS_IDLE_SSD_S 600
def IKARUS_KV_DISK_GB 50
def IKARUS_KV_DISK_DAYS 1
def IKARUS_KV_DISK_MIN_TOKENS 16384
proj=${MMPROJ-$(dirname "$model")/mmproj-Qwen4-35B-A3B-BF16.gguf}
vision=(); [ -n "$proj" ] && [ -e "$proj" ] && vision=(--mmproj "$proj")
fix=${LANGFIX-}   # optional Qwen4 GPU language filter (set LANGFIX=/path/to/qwen4-langfix-v4.lfx)
tok=(); [ -n "$tokenizer" ] && [ -e "$tokenizer" ] && tok=(--tokenizer "$tokenizer")
lang=(); [ -n "$fix" ] && [ -e "$fix" ] && lang=(--langfix "$fix")
# IKARUS_LOG_DIR: own log files, one per day. Lines older than IKARUS_LOG_HOURS (72) are deleted. Unset: output goes to the terminal or the journal.
if [ -n "${IKARUS_LOG_DIR:-}" ]; then exec > >(exec "$(dirname "$0")/log-days.py" "$IKARUS_LOG_DIR" qwen4) 2>&1; fi
exec "$server" --serve "$addr" --gguf "$model" "${tok[@]}" \
  --slots 8 --context 49152 --chunk 4096 --mode fast --model qwen4-35b-a3b \
  --max-tokens 4096 --verify mtp --drafts 6 "${lang[@]}" "${vision[@]}" "$@"

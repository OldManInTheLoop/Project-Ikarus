# Project: Ikarus — Launch Configurations & Flags Reference (`FLAGS.md`)

This document lists the **complete production `ikarus-server` launch configurations** for all three supported models on the Intel Arc Pro B70 (32 GB), followed by a reference of all **CLI flags** and **`IKARUS_*` environment variables**.

---

## 1. Direct Server Launch Configurations (Per Model)

You can launch Ikarus either via the wrapper scripts (`tools/serve-*.sh`) or by invoking `ikarus-server` directly with the exact production flags below. Replace `/path/to/...` with your local GGUF paths.

### A. Mistral 5 Nano (95B MXFP4 · 128K · 8 Slots · MTP K=3 · Vision · 8 CPU Workers)

```bash
export IKARUS_DEVICE=b70
export IKARUS_VRAM_RESERVE_MIB=512
export IKARUS_RAM_LIMIT_GB=98
export IKARUS_LOOP_GUARD=abort
export IKARUS_IDLE_RAM_S=60
export IKARUS_IDLE_SSD_S=600
export IKARUS_KV_DISK=/path/to/nano/cache
export IKARUS_KV_DISK_GB=50
export IKARUS_KV_DISK_DAYS=1
export IKARUS_KV_DISK_MIN_TOKENS=16384
export IKARUS_CPU_WORKERS=8
export IKARUS_EXPERT_PROFILE="$HOME/.local/state/ikarus/nano.experts"

./target/release/ikarus-server \
  --serve 127.0.0.1:8000 \
  --gguf /path/to/Mistral-5-Nano-95B-A7B-MXFP4-Q8_0-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-Mistral-5-Nano-95B-A7B-Q8_0.gguf \
  --model mistral-5-nano \
  --slots 8 \
  --context 131072 \
  --chunk 8192 \
  --mode fast \
  --max-tokens 4096 \
  --verify mtp \
  --drafts 3
```

### B. Qwen3.8 Flash Next (GSQ-RCO IQ3_XXS · 128K · 8 Slots · MTP K=3 · Vision · 8 CPU Workers)

```bash
export IKARUS_DEVICE=b70
export IKARUS_VRAM_RESERVE_MIB=512
export IKARUS_RAM_LIMIT_GB=98
export IKARUS_LOOP_GUARD=abort
export IKARUS_IDLE_RAM_S=60
export IKARUS_IDLE_SSD_S=600
export IKARUS_KV_DISK=/path/to/flash-next/cache
export IKARUS_KV_DISK_GB=50
export IKARUS_KV_DISK_DAYS=1
export IKARUS_KV_DISK_MIN_TOKENS=16384
export IKARUS_CPU_WORKERS=8,0
export IKARUS_EXPERT_PROFILE="$HOME/.local/state/ikarus/flash-next.experts"

./target/release/ikarus-server \
  --serve 127.0.0.1:8000 \
  --gguf /path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-Qwen3.8-Flash-Next-BF16.gguf \
  --mtp-head /path/to/mtp-head-dir \
  --model qwen3.8-flash-next \
  --slots 8 \
  --context 131072 \
  --chunk 16384 \
  --mode fast \
  --max-tokens 4096
```

### C. Qwen4 35B A3B (GSQ-RCO IQ3_XXS · 256K · 8 Slots · MTP K=6 · Vision · Fused Indexer · Optional Language Filter)

```bash
export IKARUS_DEVICE=b70
export IKARUS_VRAM_RESERVE_MIB=1536
export IKARUS_MEMORY_AUTO=1
export IKARUS_KV_GROW=1
export IKARUS_KV_SPILL=1
export IKARUS_PARK=1
export IKARUS_PARK_IMAGES=16
export IKARUS_SHARED_HEAD=1
export IKARUS_IDLE_RAM_S=60
export IKARUS_IDLE_SSD_S=600
export IKARUS_KV_DISK=/path/to/qwen4/cache
export IKARUS_KV_DISK_GB=50
export IKARUS_KV_DISK_DAYS=1
export IKARUS_KV_DISK_MIN_TOKENS=16384
export IKARUS_MTP_BATCH_FALLBACK=1
export IKARUS_MTP_ADAPTIVE=1
export IKARUS_MTP_SKIP_SOFTMAX=1
export IKARUS_MTP_MIN_P=0.7
export IKARUS_INDEX_FUSED=1
export IKARUS_INDEX_MIB=256
export IKARUS_LOOP_GUARD=abort

./target/release/ikarus-server \
  --serve 127.0.0.1:8000 \
  --gguf /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --mmproj /path/to/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --langfix /path/to/qwen4-langfix-v4.lfx \
  --model qwen4-35b-a3b \
  --slots 8 \
  --context 262144 \
  --chunk 4096 \
  --mode fast \
  --max-tokens 4096 \
  --verify mtp \
  --drafts 6
```

> **Disabling the Qwen4 language filter:** Simply omit `--langfix ...` in the command above, or pass `LANGFIX=` (empty) when using `tools/serve-qwen4.sh`.

---

## 2. CLI Flags Reference (`ikarus-server`)

| Flag | Description | Default |
|---|---|---|
| `--serve <host:port>` | HTTP bind address. The live monitor is active only when bound to a loopback address (`127.0.0.1` / `localhost`). | `127.0.0.1:8025` |
| `--gguf <file>` | Path to the model GGUF file (first shard for multi-shard GGUFs). Model architecture, tokenizer, and chat template are auto-detected. | *(required)* |
| `--tokenizer <dir>` | Optional external tokenizer directory (`vocab.json`, `merges.txt`, `tokenizer.json`). If omitted, loaded directly from GGUF metadata. | from GGUF |
| `--model <name>` | Model ID returned by `/v1/models` and in JSON/SSE responses. | `qwen4-35b-a3b` |
| `--slots <1..8>` | Maximum number of concurrent active conversations. | `2` |
| `--context <N>` | Context length per slot in tokens (up to `262144`). | `65536` |
| `--chunk <N>` | Tokens per prefill chunk (up to `16384`; values above `4096` are supported for Flash Next and Nano). | `1024` |
| `--mode fast\|exact` | `fast` uses optimized Xe2 decode/prefill kernels; `exact` disables fast-path kernel approximations for reference checks. | `fast` |
| `--verify mtp\|lookup` | Speculative decoding mode: `mtp` uses the model's multi-token prediction head; `lookup` drafts from n-gram repeats in context. | off |
| `--drafts <1..7>` | Maximum speculative draft tokens per step (Mistral 5 Nano supports up to `3`; Qwen4 up to `6`). | off |
| `--mtp-head <dir>` | External MTP head directory for Qwen3.8 Flash Next (automatically enables 3 MTP drafts). | off |
| `--mmproj <file>` | Vision projector GGUF (`mmproj-*.gguf`). Enables FP16 image input over OpenAI & Anthropic APIs. | off |
| `--image-max-tokens <N>` | Maximum vision token budget per image. | `4096` |
| `--langfix <file.lfx>` | **Qwen4 only:** Enables our custom GPU language filter v4 (`23–38 µs`/step). Omit to disable. | off |
| `--lang de\|en\|it\|fr` | Default UI, CLI, and HTTP error message language (can also be set via `IKARUS_LANG` or HTTP `Accept-Language`). | system locale / `de` |
| `--no-turn-marks` | Disables turn-boundary prefix cache markers. | markers on |
| `--api-key <secret>` | Optional API key enforced on `Authorization: Bearer` and `x-api-key`. | none |
| `--max-tokens <N>` | Default output token limit when a client omits `max_tokens` / `max_completion_tokens`. | `2048` |

---

## 3. Environment Variables Reference (`IKARUS_*`)

### Hardware & Memory Limits

| Variable | Description | Typical Value |
|---|---|---|
| `IKARUS_DEVICE` | Target Intel GPU profile (`b70` or `b60`). | `b70` |
| `IKARUS_AOT_DEVICE` | Build-time AOT target (`bmg-g31` for B70, `bmg-g21` for B60, or `bmg`). | `bmg-g31` |
| `NEOReadDebugKeys` / `EnableRecoverablePageFaults` | Intel GPU driver stability flags for **Arc Pro B60** (`NEOReadDebugKeys=1`, `EnableRecoverablePageFaults=0` prevents `0x70000001` hangs). | `1` / `0` (B60) |
| `IKARUS_VRAM_RESERVE_MIB` | VRAM headroom reserved for runtime/driver allocations (MiB). | `512` (Nano/Flash), `1536` (Qwen4) |
| `IKARUS_RAM_LIMIT_GB` | Total host RAM cap (GB) before evicting parked sessions to SSD or limiting growth. | `98` |
| `IKARUS_GPU_TIMEOUT_S` | Watchdog timeout waiting on GPU steps (`0` = unlimited). | `120` |

### 3-Tier KV Cache & Session Persistence (VRAM → RAM → SSD)

| Variable | Description | Typical Value |
|---|---|---|
| `IKARUS_KV_GROW` | Dynamically grow KV allocations with prompt length (Qwen4). | `1` |
| `IKARUS_KV_SPILL` | Allow spilling idle Qwen4 sessions to RAM/SSD. | `1` |
| `IKARUS_PARK` | Keep evicted/idle Qwen4 conversations parked in host RAM. | `1` |
| `IKARUS_PARK_IMAGES` | Maximum parked Qwen4 session slots in RAM (`8`, `16`, or `auto`). | `16` |
| `IKARUS_MEMORY_AUTO` | Scale Qwen4 slot/image budgets automatically with free VRAM. | `1` |
| `IKARUS_IDLE_RAM_S` | Seconds of inactivity before a conversation moves from VRAM to host RAM. | `60` |
| `IKARUS_IDLE_SSD_S` | Seconds of inactivity in RAM before flushing to NVMe SSD. | `600` |
| `IKARUS_KV_DISK` | Directory for restart-surviving SSD KV cache files (empty disables SSD persistence). | `<model_dir>/cache` |
| `IKARUS_KV_DISK_GB` | Maximum SSD cache size (GB); oldest sessions evicted first. | `50` |
| `IKARUS_KV_DISK_DAYS` | Retention period (days) for cached SSD conversations. | `1` |
| `IKARUS_KV_DISK_MIN_TOKENS` | Minimum conversation length (tokens) before parking to SSD (shorter sessions stay in VRAM/RAM). | `16384` |

### Hybrid Compute & Multi-Agent Scheduling

| Variable | Description | Typical Value |
|---|---|---|
| `IKARUS_CPU_WORKERS` | CPU threads computing missing MoE experts in parallel with the PCIe copy engine (`0` disables). | `4` (Nano), `8,0` (Flash Next) |
| `IKARUS_EXPERT_PROFILE` | Path to persistent expert usage profile (preloads hottest experts into VRAM on startup; empty disables). | `~/.local/state/ikarus/<model>.experts` |
| `IKARUS_SHARED_HEAD` | Deduplicate shared system prompt + tool schema prefills across concurrent Qwen4 slots (`>= 2048` tokens). | `1` |

### Speculative Decoding (MTP) Tuning (Qwen4)

| Variable | Description | Typical Value |
|---|---|---|
| `IKARUS_MTP_ADAPTIVE` | Dynamically adapt draft depth and enable multi-slot shared MTP verification. | `1` |
| `IKARUS_MTP_MIN_P` | Confidence threshold (`0.0–1.0`): stop verifying further drafts once a draft falls below this probability. | `0.7` |
| `IKARUS_MTP_BATCH_FALLBACK` | Fall back cleanly to a joint non-MTP step when batch verification cannot run. | `1` |
| `IKARUS_MTP_SKIP_SOFTMAX` | Skip full softmax on drafts when argmax/threshold check suffices. | `1` |

### Kernel & Prefill Tuning

| Variable | Description | Typical Value |
|---|---|---|
| `IKARUS_INDEX_TILED64` | Use 64-wide tiled sparse-attention indexer (default `1` on Qwen4 & Flash Next; `0` disables). | `1` |
| `IKARUS_INDEX_FUSED` | Fuse Qwen4 sparse-attention score computation and Top-K selection without materializing intermediate scores in VRAM (cuts 260K prefill from `43.67 s` to `36.09 s`, 100% bit-exact). | `1` (Qwen4) |
| `IKARUS_INDEX_MIB` | Scratch buffer size (MiB) for `IKARUS_INDEX_FUSED=1` (`64`, `128`, or `256`). | `256` |
| `IKARUS_QSA_SPLIT` | Use ESIMD split-16 decode attention kernel (`0` falls back to OpenCL kernel). | `1` |
| `IKARUS_DENSE_ESIMD` | Use ESIMD dense row kernels for decode up to 8 rows (`0` disables). | `1` |
| `IKARUS_LOOKUP_CHAIN` | Enable `LookupChain` + `O(1)` copy cursor for context repeat lookup (`0` disables; `+0 MiB` VRAM). | `1` |
| `IKARUS_NANO_INDEX8` | Use vectorized INT8 search index keys on Mistral 5 Nano (saves ~142 MiB per 128K chat). | `0` (opt-in) |

### Safety, Logging, i18n & Diagnostics

| Variable | Description | Typical Value |
|---|---|---|
| `IKARUS_LOOP_GUARD` | Repetition loop guard (`>= 512` repeated tokens): `abort` (stop with error), `observe` (log only), or `off`. | `abort` |
| `IKARUS_LOG_DIR` | Directory for daily rotating log files (via `tools/log-days.py`). Unset logs to stdout/stderr. | `~/.local/state/ikarus/log` |
| `IKARUS_LOG_HOURS` | Log retention window in hours when `IKARUS_LOG_DIR` is active. | `72` |
| `IKARUS_LANG` | Default language (`de`, `en`, `it`, `fr`) if `--lang` is not passed. | `en` / `de` |
| `IKARUS_HTTP_TRACE` | Emit per-request JSONL timing traces (`IKARUS_HTTP {...}`) on stderr. | `0` |
| `IKARUS_STEP_TRACE` | Emit per-scheduler-step timing traces (`IKARUS_STEP {...}`) on stderr. | `0` |
| `IKARUS_PREFILL_TRACE` | Log prefix-cache misses (`IKARUS_MISS`) on stderr. | `0` |
| `IKARUS_COMPARE_TOKENS` | Include u32-LE SHA-256 token hashes in HTTP traces for determinism audits. | `0` |

---

## 4. Custom Qwen4 GPU Language Filter (`--langfix`)

Qwen4 occasionally inserts isolated Chinese characters into non-Chinese text. Ikarus includes our own **GPU-side language filter v4** (`--langfix qwen4-langfix-v4.lfx`):

- **How it works:** Two lightweight GPU kernels (`ik_lang_bias` + `ik_lang_add`) classify the language across 30 languages from the pre-head hidden state (FP32) and apply a per-script logit bias directly on the GPU before token selection — compatible with single-client, multi-slot batching, and MTP.
- **Overhead:** `23 µs` (1 row), `30 µs` (4 rows), `38 µs` (8 rows) — **zero measurable throughput loss** (`376 vs. 376 tok/s` at 8 clients).
- **Verified quality:** Reduced Chinese-character leaks in 80 German test prompts from `7/80` to **`0/80`**, with no loss on 60 tool-calling tasks. Intentional Chinese, Japanese, Russian, Greek math symbols, CJK inside code, and tool calls continue to pass through normally.
- **Current status & limits:** Verified on German; **French and Italian verification tests are currently running**. Because English and German share the Latin script, the filter does not specifically block English loanwords inside German text.
- **How to disable:** Pass `LANGFIX=` (empty) to `tools/serve-qwen4.sh`, or simply omit `--langfix` when calling `ikarus-server` directly.

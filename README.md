<p align="center">
  <img src="assets/ikarus-banner.png" alt="Project: Ikarus — Rust + Xe2-AOT Inference Engine" width="100%">
</p>

<p align="center">
  <strong>English</strong> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.it.md">Italiano</a>
</p>

<h1 align="center">Project: Ikarus — <code>v0.1.2</code></h1>

<p align="center">
  <strong>A from-scratch Rust LLM inference server built exclusively for Intel Arc Pro B70 &amp; B60 GPUs</strong><br>
  AOT-compiled OpenCL &amp; ESIMD kernels on Level Zero · Unmodified GGUF · 8 concurrent slots · 4-bit KV · SSD session persistence
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="B60_BENCHMARKS.md">Arc Pro B60</a> ·
  <a href="#why-ikarus">Why Ikarus</a> ·
  <a href="#development-timeline">Timeline</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="FLAGS.md">Flags &amp; Launch Configs</a> ·
  <a href="#known-limitations">Limits</a>
</p>

---

## What is Project: Ikarus?

**Project: Ikarus** is a single-binary (~69 MB) LLM inference server written in **Rust**, built **exclusively for Intel Arc Pro B70 and Intel Arc Pro B60 GPUs** (Intel Xe2 / Battlemage). All OpenCL and ESIMD compute kernels are compiled **Ahead-of-Time (AOT)** directly into the executable — zero Python runtime, zero framework overhead, zero runtime JIT warmup, and **zero re-quantization** of your GGUF model files.

> **Hardware & Platform Scope:** Ikarus is **Linux (`x86_64`) only** (Windows and macOS are not supported and not planned) and targets **only Intel Arc Pro B70 and Intel Arc Pro B60 cards**, as these are the only GPUs I have available for development and testing. Both the **Intel Arc Pro B70 (32 GB)** and **Intel Arc Pro B60 (24 GB)** are benchmarked and verified in multi-hour continuous soak tests (27.4 h on B70, 17.5 h on B60 — zero errors). Other GPUs (NVIDIA, AMD, Apple Silicon, older Intel Arc A-series) are not supported and not planned.

One unified binary (`v0.1.2`, 2027-01-01) serves three distinct model architectures — one active model at a time — over **OpenAI** and **Anthropic** APIs, including tool calling, vision, multi-token prediction (MTP), and a built-in **4-language live monitor (DE / EN / IT / FR)** with zero external dependencies.

<p align="center">
  <img src="assets/monitor-live.png" alt="Ikarus live local API monitor running Mistral 5 Nano on Intel Arc Pro B70" width="100%"><br>
  <sub>Built-in zero-dependency live monitor (<code>http://127.0.0.1:8000/</code>, DE / EN / IT / FR): Mistral 5 Nano (95B MXFP4) serving live at 123.9 tok/s on Intel Arc Pro B70 (222/230 W), 94.4% VRAM expert cache hit rate, 8 CPU workers, and 41 conversations tiered across VRAM, RAM, and NVMe SSD.</sub>
</p>

| Model (Base) | Verified GGUF Source | Context / Slot | Slots | MTP | Cold Start | Active Features |
|---|---|---:|---:|---:|---:|---|
| **[Mistral 5 Nano (95B)](https://huggingface.co/mistralai/Mistral-5-Nano-95B-A7B)** | [`MXFP4` (HF — native MXFP4 experts)](https://huggingface.co/roman220220/Mistral-5-Nano-95B-A7B-GGUF-jang-imatrix) | 128K | 8 | K=3 | 20 s | Vision, 8 CPU workers, hot-expert profile, 2-stage LM head |
| **[Qwen3.8 Flash Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** | [`GSQ-RCO IQ3_XXS` (HF)](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 128K | 8 | K=3 | 15 s | Vision, 8 CPU workers, hot-expert profile, `O_DIRECT` PLE |
| **[Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** | [`GSQ-RCO IQ3_XXS` (HF)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 256K | 8 | K=6 | 4 s | Vision, `O_DIRECT` PLE, GPU language filter v4, Fused 256 MiB indexer |

---

<a id="why-ikarus"></a>
## Why I Built Project: Ikarus *(Author's Note)*

> My original training is in **test and measurement engineering**. My first PC was a **Sanyo MBC-555** (if you know what that is, you have a pretty good idea how old I am). After that I moved into **medical imaging** — specifically **X-ray and digital X-ray imaging**, and later **digital tomography** — working across R&D, product management, and as a department head. Today, most of my time goes into **process simulations**.
>
> So why build my own LLM inference engine now? First, whenever I use AI professionally, it **has to run locally** — data privacy and NDAs alone rule out cloud APIs. Second, because I am "cheap": I neither want to nor can justify paying current RTX GPU or DDR5 RAM prices, so I deliberately built a system around cards that were very affordable when I bought them and standard DDR4 RAM. Third, because I simply love this kind of engineering challenge — and the tools we have today actually make it possible to pull something like this off.
>
> Pushing the hardware to get everything out of it that's in there is what motivates me. Along the way, you also get to know the tools you work with — Claude, Antigravity, Codex, Qwen Code, DeepSeek Harness, etc. — in real depth, including where their limits are.

---

<a id="development-timeline"></a>
## Development History (Oct – Dec 2026)

Ikarus `v0.1.0-alpha` did not appear out of thin air in a week — it is the **third attempt** on the Intel Arc Pro B70. Both earlier projects were **scrapped** after hitting architectural dead ends, and every kernel and memory decision here builds on what failed before:

| Attempt | Period | Outcome & Lesson Learned |
|---|---|---|
| **1. Aeolus** *(scrapped)* | Late Oct 2026 | First B70 engine & server exploration (SYCL / oneMKL experiments, early QSA & MTP exactness gates). **Scrapped** because saturating Xe2 without framework overhead required direct AOT kernel and memory control. |
| **2. Ikarus v1 (`rc1.1.1`)** *(scrapped)* | Early–Mid Dec 2026 | First Rust + Xe2-AOT (`bmg-g31`, `ocloc` + Level Zero) engine using a custom `.xe2pack` format. Established the B70 hardware roofline (608 GB/s GDDR6 spec, 576 GB/s measured LM head), 4-bit KV cache, and `O_DIRECT` PLE. **Scrapped** because custom pack conversion added unnecessary complexity and 136 s cold starts. |
| **3. Ikarus Rebuild (`v0.1.0-alpha`)** | Dec 18 – Dec 26, 2026 | Clean-sheet 13-crate Rust rebuild directly on **unmodified GGUFs** in one ~69 MB binary (4–20 s cold start):<br>• **Dec 18–22:** Core runtime, GGUF loader, 4-bit KV, `O_DIRECT` PLE, FP16 vision for Qwen4 & Flash Next.<br>• **Dec 23–24:** Mistral 5 Nano (95B MXFP4) bring-up (65 → 122 tok/s, 2× prefill, vision), chunked prefill preemption (up to 11.8× shorter decode stalls), shared subagent prompt head (~3× faster startup), Qwen4 scale-search fix (106 → 115/120 arithmetic) & GPU language filter v4.<br>• **Dec 25:** 8 parallel CPU workers (Nano +13%, Flash Next +5% in 8-client batches), persistent hot-expert profile, 3-tier VRAM → RAM → SSD session persistence (41–103 ms restore).<br>• **Dec 26:** Qwen4 `TILED64` + Fused Indexer (`256 MiB`, 260K prefill `43.67 s → 36.09 s`, 1,922/1,922 checksums equal), 24/24 review findings closed, 4-language live monitor verified (0 JS errors) → **`v0.1.0-alpha`**. |

---

<a id="benchmarks"></a>
## Benchmarks & Verified Quality

All throughput numbers are client-side medians measured on an **Intel Arc Pro B70 (32 GB, 230 W)** over Port 8000 with 8 slots, 4-bit KV cache, model-card sampling defaults, and MTP enabled.

### Benchmark System, OS & Verified Intel Driver Stack

| Component | Verified Benchmark Configuration |
|---|---|
| **GPUs** | Intel Arc Pro B70 (32 GB GDDR6, Xe2 / Battlemage G31, PCI `8086:e223`, 230 W — verified) + Intel Arc Pro B60 (24 GB GDDR6, Xe2 / Battlemage G21, PCI `8086:e211`, PCIe 4.0 x4 slot — verified); ReBAR + Above 4G enabled |
| **CPU** | Intel Core i7-14700F (20 cores / 28 threads) |
| **System RAM** | 128 GB DDR4 (123 GiB usable) |
| **Motherboard** | MSI B760 GAMING PLUS WIFI DDR4 (`MS-7D98`) |
| **NVMe Storage** | Samsung SSD 990 PRO 2 TB + WD Blue SN5000 1 TB (GGUF models, `O_DIRECT` PLE & SSD KV cache) |
| **OS & Kernel** | **Ubuntu 26.04.1 LTS** (`Resolute Raccoon`) · Linux **`7.3.0-10-generic`** (`x86_64`, in-tree `xe` DRM driver) |
| **Intel Compute Runtime** | `libze-intel-gpu1` / `intel-opencl-icd` / `intel-ocloc` **`26.44.40734.8-0`** |
| **Intel Graphics Compiler (IGC)** | `intel-igc-core-2` / `intel-igc-opencl-2` **`2.43.9`** |
| **Level Zero Loader & Firmware** | `libze1` / `libze-dev` **`1.28.2-2`** · `linux-firmware-intel-graphics` **`20260319.git217ca6e4-0ubuntu2.1`** |

> **Driver Version Warning:** Earlier Intel Compute Runtime, IGC, Level Zero, or Linux `xe` kernel driver versions **may be buggy** on Xe2 / Battlemage GPUs (e.g., kernel hangs, miscompiles, or runtime instability). Always use at least the verified stack above (`26.44.40734.8-0` / IGC `2.43.9` / Linux `xe` `7.3+`) or newer before reporting GPU issues.

### 1. Latest `v0.1.2` (`8aa1eba`) B70 Benchmark Cards (1 Jan 2027)

Measured on **Intel Arc Pro B70 (32 GB)** with `vh_int4_fp16` KV (`IKV4VH02`, Qwen4 & Flash Next), shared GDN places + vectorized INT8 index (`IKARUS_NANO_INDEX8`, Nano), `LookupChain` + `O(1)` copy cursor, and Nano `WINDOW=8` (`DP_RING=12`):

| Qwen4-35B-A3B (`454 tok/s`) | Mistral 5 Nano 95B (`295 tok/s`) | Qwen3.8-Flash-Next (`207 tok/s`) |
|---|---|---|
| [![Qwen4-35B-A3B B70 Benchmark Card](assets/card-b70-qwen4.png)](assets/card-b70-qwen4.png) | [![Mistral 5 Nano 95B B70 Benchmark Card](assets/card-b70-nano.png)](assets/card-b70-nano.png) | [![Qwen3.8-Flash-Next B70 Benchmark Card](assets/card-b70-flash.png)](assets/card-b70-flash.png) |

| Model (`v0.1.2`, B70 32 GB) | VRAM Experts | JSON Copy | Structured JSON | Coding | Conversation | Prose | Prefill (14–18K / 32–41K) | 7 Parallel Chats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`MTP K=6`, `VH-INT4`) | **256 / 256** | **454.5** | **337.9** | **277.6** | **193.7** | **158.5** | 8,040 / 7,890 tok/s | **387.3 tok/s** |
| **Mistral 5 Nano 95B** (`MTP K=3`, `Index INT8`) | **264 / 512** | **294.8** | **176.2** | **148.0**\* | **125.3**\* | **141.0**\* | 5,070 / 4,968 tok/s | **265.6 tok/s** |
| **Qwen3.8-Flash-Next** (`MTP K=3`, `VH-INT4`) | **301 / 512** | **207.4** | **114.4** | **119.0** | **97.4** | **89.8** | 3,803 / 4,277 tok/s | **185.3 tok/s** |

*\*Transparency note on Mistral 5 Nano (B70 & B60): All 3 runs each in Coding, Conversation, and Prose spent the full 1,024-token output budget in reasoning (`content_len=0`, marked `(reasoning)` on the cards).*

### 2. Output & Prefill Throughput Overview (`v0.1.2`, Build `8aa1eba`)

![Project: Ikarus v0.1.2 Output Throughput on Intel Arc Pro B70](assets/bench-throughput.svg)

*128K Prefill & 8-client batch reference (`v0.1.0` baseline):*

| Metric (Median, tok/s) | Mistral 5 Nano (128K) | Qwen3.8 Flash Next (128K) | Qwen4 35B A3B (256K) |
|---|---:|---:|---:|
| **Prefill — 32K prompt** | 4,795 | 4,210 | 7,595 |
| **Prefill — 128K prompt** | 4,143 | 4,117 | 6,835 |
| **Decode — 1 Client (DE / EN / Python)** | 111 / 122 / 121 | 87 / 98 / 108 | 169 / 178 / 237 |
| **Decode — 1 Client after 32K prompt** | 126 | 85 | 162 |
| **Decode — 8 Clients aggregate** | **221** | **194** | **406** |

### 3. Established System Roofline (Intel Arc Pro B70 · 32 GB)

Instead of marketing claims, Ikarus is measured against the physical limits of the **Intel Arc Pro B70** (`bmg-g31`, 608 GB/s GDDR6 spec, 183.5 TFLOPS FP16 / 366.9 TOPS INT8 DPAS). At an effective GEMV bandwidth of **556 GB/s** (91.4% of nominal peak; Ikarus's `Q6_K` LM-head kernel reaches **576 GB/s**, or 94.7% of peak), the ridge point sits at **~660 INT8 ops/byte** — making decode strictly memory-bandwidth-bound.

![Intel Arc Pro B70 Established System Roofline](assets/bench-roofline-b70.svg)

| Context Length (Qwen4 35B A3B) | Active Bytes / Token (B1) | Ideal RAW Ceiling B1 (556 GB/s) | Ideal RAW Ceiling B4 / B8 (556 GB/s) | KV + State / Slot |
|---|---:|---:|---:|---:|
| **2K** | 2.596 GB | 214 tok/s | 483 / 631 tok/s | 73 MiB |
| **32K** | 2.659 GB | 209 tok/s | 464 / 600 tok/s | 266 MiB |
| **128K** | 2.785 GB | 200 tok/s | 420 / 529 tok/s | 885 MiB |
| **256K** | 2.953 GB | 188 tok/s | 373 / 456 tok/s | 1,710 MiB |

*Model assumptions: single read per active matrix (1,467.5 MB shared dense + 566.2 MB 8/256 routed experts + 425.6 MB head/HC + 125.8 MB GDN FP32 state + KV/index), excluding activation traffic, PLE I/O, sampling, and host sync. With MTP (K=6), Ikarus surpasses the single-client RAW bandwidth ceiling on Python (`237 tok/s`) and delivers `349` / `406 tok/s` end-to-end over Port 8000 at 4 / 8 concurrent clients.*

### 4. Qwen4 260K-Token Prefill Optimization

![Qwen4 260K-Token Prefill Progression](assets/bench-qwen4-prefill-260k.svg)

### 5. Multi-Agent Responsiveness Under Load

Long prompts no longer freeze active chats: Ikarus preempts chunked prefills between layers so active decode streams continue smoothly. Parallel subagents sharing a system prompt and tool schema share a single prefill pass.

![Multi-Agent Responsiveness](assets/bench-latency-responsiveness.svg)

### 6. Intel Arc Pro B60 (24 GB) Benchmarks & Roofline

Native `BMG-G21` AOT build (`IKARUS_AOT_DEVICE=bmg-g21`, 0 register spills; full details, `v0.1.1` power baseline, and roofline in **[`B60_BENCHMARKS.md`](B60_BENCHMARKS.md)**).
- **Measured B60 GDDR6 Roofline:** `456.0 GB/s` spec · **`435.3 GB/s`** read-only median (**96.7%** of spec) · `196.61 TOPS` INT8 XMX.

| Qwen4-35B-A3B (`180 tok/s`) | Qwen3.8-Flash-Next (`93 tok/s`) | Mistral 5 Nano 95B (`41 tok/s`) |
|---|---|---|
| [![Qwen4-35B-A3B B60 Benchmark Card](assets/card-b60-qwen4.png)](assets/card-b60-qwen4.png) | [![Qwen3.8-Flash-Next B60 Benchmark Card](assets/card-b60-flash.png)](assets/card-b60-flash.png) | [![Mistral 5 Nano 95B B60 Benchmark Card](assets/card-b60-nano.png)](assets/card-b60-nano.png) |

| Model (`v0.1.2`, B60 24 GB) | VRAM Experts | JSON Copy | Structured JSON | Coding | Conversation | Prose | Prefill (14–18K / 32–41K) | 4 Parallel Chats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`W4=0, W8=0`, `VH-INT4`, `MTP K=6`) | **100% resident** | **179.7** | **137.7** | **131.6** | **100.3** | **82.1** | 2,512 / 2,499 tok/s | **131.7 tok/s** |
| **Qwen3.8-Flash-Next**\* (`VH-INT4`, `MTP K=3`) | **162 / 512** | **93.4** | **54.7** | **48.8** | **43.3** | **43.9** | 1,495 / 1,977 tok/s | **67.9 tok/s** |
| **Mistral 5 Nano 95B**\* (`Index INT8`, `W=8`, `MTP K=3`) | **136 / 512** | **40.6** *(peak 82.4)* | **36.7** | **36.2**\*\* | **36.6**\*\* | **34.2**\*\* | 1,511 / 1,686 tok/s | **56.2 tok/s** |

*\*Measured on **PCIe 4.0 x4** only (6.85 GB/s H2D via B760 PCH). On **PCIe 4.0 x8**, Qwen3.8 Flash Next and Mistral 5 Nano are expected to run **~25–30% faster**.*  
*\*\*On Mistral 5 Nano B60, Coding, Conversation, and Prose spent all 1,024 output tokens in reasoning (`content_len=0`); Flash Next B60 delivered visible output on 15/15 runs.*

> **B60 Driver Stability Note:** Set `NEOReadDebugKeys=1` and `EnableRecoverablePageFaults=0` when running on the Intel Arc Pro B60 to prevent Intel GPU driver hangs (`0x70000001`).

### 7. Verified Continuous Stability (Soak Tests — 0 Errors, 0 Hangs, 0 Restarts)

| GPU & Model | Continuous Uptime | Requests | Prompt / Output Tokens | Avg Decode / Prefill | Energy / Token | Errors / Restarts |
|---|---:|---:|---|---:|---:|---:|
| **Arc Pro B70** (`Mistral 5 Nano`, `:8000`) | **27.42 h** | 5,145 | 350.94M (89.0% cache hit) / 4.54M | **140.3** / 4,069.8 tok/s | 1.97 J/tok (2.49 kWh) | **0 / 0** |
| **Arc Pro B60** (`Qwen4 35B A3B`, `:8001`) | **17.45 h** | 1,442 | 6.47M (44.5% cache hit) / 481K | **111.5** / 2,294.2 tok/s | 1.37 J/tok (0.18 kWh) | **0 / 0** |

*On B70, the dynamic expert pool achieved a **92.50% VRAM hit rate** (285.2 TB streamed). On B60 (with `EnableRecoverablePageFaults=0`, desktop + BERT `:8002` active), KV tiering executed `758×` resize, `32×` spill, `33×` RAM park, `34×` SSD disk park, `9×` resume, and `2×` wake without a single error.*

### 8. Verified Quality & Correctness

| Verification Suite | Mistral 5 Nano | Qwen3.8 Flash Next | Qwen4 35B A3B | Requirement |
|---|---:|---:|---:|---|
| **Long-Context Retrieval & Reasoning** | **20 / 20** (128K) | **20 / 20** (128K) | **25 / 28** (256K) | ≥ 82% / ≥ 23 — **Pass** |
| **60 Tool-Calling Tasks (8 Concurrent Clients)** | **60 / 60** | **56 / 60**\* | **58 / 60** | ≥ 55 — **Pass** |
| **2-Stage LM Head Precision (`MARGIN = 1.50`)** | 0 / 16,000 top-64 losses | n/a | n/a | min margin `0.408` — **Pass** |
| **Fused 260K Indexer Checksums** | n/a | n/a | **1,922 / 1,922** identical | 100% bit-exact — **Pass** |
| **`vh_int4_fp16` KV Cache (`IKV4VH02`)** | n/a | **34 / 34** Top-1 (vs. 29/34) | **34 / 34** Top-1 (vs. 29/34) | Mean KL `−19.1%`, Max KL `−51.2%` — **Pass** |
| **Security & Correctness Review (24 Findings)** | 24 / 24 closed | 24 / 24 closed | 24 / 24 closed | **Pass** |

*\*Transparency note on Flash Next: Scored `56/60` on build `7b5bede` and `54/60` in a single run on `9dd674b` with CPU workers enabled. A 3-arm determinism test (50 tasks/arm) proved `50/50` character-identical outputs to `7b5bede` with CPU workers off — confirming zero kernel regression; the run-to-run variance comes from CPU/GPU floating-point rounding differences (`2.9e-7` median).*

---

<a id="architecture"></a>
## Architecture: 3-Tier Memory & Hybrid Compute

Running 35B–95B Mixture-of-Experts (MoE) models on a 32 GB card without degrading weights requires strict control over where every byte lives:

![Ikarus 3-Tier Memory and Hybrid Compute Architecture](assets/architecture-memory-tiers.svg)

- **Custom Qwen4 GPU Language Filter (`--langfix`, optional):** Our own GPU-side language filter v4 prevents unwanted Chinese character leaks in non-Chinese output (verified on German: reduced from `7/80` to **`0/80`** with zero throughput loss and full MTP compatibility; French and Italian tests are currently in progress). It is completely optional and can be turned off at any time (`LANGFIX=` in `tools/serve-qwen4.sh`, or simply omit `--langfix`).
- **Slot Independence:** Short prompts, prefill chunk boundaries, and concurrent slots produce the same results as isolated single-client runs.
- **Hardened HTTP Server:** Segmented tokenization prevents Special-Token Injection (user text like `<|im_end|>` is never interpreted as a control token), 60 s Slowloris deadlines, 128-connection cap, 64 MiB chunked limit, and graceful `SIGTERM` session flush to SSD.
- **Zero-Dependency Live Monitor:** Served at `http://127.0.0.1:8000/` in **DE / EN / IT / FR** (`--lang`, `IKARUS_LANG`, or `Accept-Language`). Displays GPU power/temperature, VRAM/RAM/SSD KV usage, expert cache hit rates, `O_DIRECT` PLE reads, energy per token (`kJ/token`), and active/cached sessions.

---

<a id="quick-start"></a>
## Quick Start

### Requirements (Linux `x86_64`)

- **GPU (Required):** **Intel Arc Pro B70** or **Intel Arc Pro B60** (Xe2 / Battlemage) with **Resizable BAR (ReBAR)** and **Above 4G Decoding** enabled in BIOS. *(Only B70 and B60 are supported and tested.)*
- **Runtime only (prebuilt binary):** Linux `xe` kernel driver, Intel Compute Runtime, and `libze_loader` — **no Rust, no `ocloc`, no Intel oneAPI needed**.
- **Building from source:** Rust (Edition 2024), Intel `ocloc`, Intel oneAPI DPC++ compiler (`icpx`), and `libze-dev`.

### Build & Offline Tests

```bash
# 1. Verify build toolchain (set ICPX=/path/to/icpx if not in default oneAPI path)
./tools/check-build-env.sh

# 2. Build single release binary (AOT-compiles OpenCL & ESIMD kernels for Xe2)
cargo build --release -p ikarus-server --bin ikarus-server

# 3. Run offline unit tests (no GPU load)
cargo test --workspace --lib
```

### Run a Model

Point `MODEL` to your unmodified local GGUF file:

```bash
# Mistral 5 Nano (95B MXFP4 · 128K · 8 slots · MTP · Vision · 8 CPU workers)
SERVER=./target/release/ikarus-server \
MODEL=/path/to/Mistral-5-Nano-95B-A7B-MXFP4-Q8_0-00001-of-00002.gguf \
./tools/serve-nano.sh 127.0.0.1:8000

# Qwen3.8 Flash Next (IQ3_XXS · 128K · 8 slots · MTP · Vision · 8 CPU workers)
SERVER=./target/release/ikarus-server \
MODEL=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
./tools/serve-flash-next.sh 127.0.0.1:8000

# Qwen4 35B A3B (IQ3_XXS · 256K · 8 slots · MTP K=6 · Vision · Fused Indexer)
# Add LANGFIX= (empty) to disable the custom GPU language filter, or pass LANGFIX=/path/to/qwen4-langfix-v4.lfx
SERVER=./target/release/ikarus-server \
IKARUS_INDEX_FUSED=1 IKARUS_INDEX_MIB=256 \
MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
./tools/serve-qwen4.sh 127.0.0.1:8000 --context 262144
```

**Endpoints:**
- **Live Monitor:** `http://127.0.0.1:8000/`
- **OpenAI API:** `http://127.0.0.1:8000/v1`
- **Anthropic API:** `ANTHROPIC_BASE_URL=http://127.0.0.1:8000`
- **Health / Active Model:** `curl -s http://127.0.0.1:8000/v1/models`

Full build details and troubleshooting: see [`BUILDING.md`](BUILDING.md).  
Complete direct `ikarus-server` launch configurations for all three models + full CLI flags and `IKARUS_*` environment variable reference: see **[`FLAGS.md`](FLAGS.md)**.

---

<a id="known-limitations"></a>
## Known Limitations (`v0.1.2`)

- **Platform & hardware scope:** **Linux (`x86_64`) only** (Windows and macOS are not supported and not planned) and built/tested exclusively for **Intel Arc Pro B70** and **Intel Arc Pro B60** GPUs (I only have these cards available for testing; other GPUs are not supported and not planned).
- **Remaining decode-step overhead:** ~1.2 ms/step outside GPU kernel times and the 4→5 row latency step (+2.4 ms) on Qwen4 are identified targets for closing the remaining gap to the B70 roofline.
- **Privacy note on SSD session cache:** Cached conversations in `cache/` (default: conversations ≥ 16K tokens, auto-pruned after 24 h / 50 GB cap) are stored as unencrypted token sequences readable only by the owning OS user.

---

## Credits, Models & License

- **License:** Ikarus is released under the [MIT License](LICENSE). Model weights remain governed by the licenses on their respective model cards.
- **Base Models:** [Mistral AI (`Mistral-5-Nano-95B-A7B`)](https://huggingface.co/mistralai/Mistral-5-Nano-95B-A7B) · [Qwen (`Qwen3.8-Flash-Next`)](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [Qwen (`Qwen4-35B-A3B`)](https://huggingface.co/Qwen/Qwen4-35B-A3B) — subject to the licenses on their respective model cards.
- **Verified GGUF Quantizations:** [ISTA-DASLab (`Qwen4-35B-A3B-GSQ-RCO-GGUF`)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [ISTA-DASLab (`Qwen3.8-Flash-Next-GSQ-RCO-GGUF`)](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) · [roman220220 (`Mistral-5-Nano-95B-A7B` — **MXFP4** GGUF)](https://huggingface.co/roman220220/Mistral-5-Nano-95B-A7B-GGUF-jang-imatrix).
- **Format & Ecosystem:** [GGUF / ggml](https://github.com/ggml-org/llama.cpp).
- **Inspiration & Learning:** Thanks to **Strata**, **XeStrata**, **Basalt**, **Magnitude**, and all the other open-source projects and authors I was able to learn from along the way.

# Changelog · Project: Ikarus

All notable changes to **Project: Ikarus** are documented in this file.

## `v0.1.0-alpha` — 2026-12-26 (Unified Build `0d820c8`)

First public alpha release of the clean-sheet Rust rebuild (OpenCL, ESIMD, Level Zero) built exclusively for **Intel Arc Pro B70 & B60 GPUs** (verified on **Intel Arc Pro B70 32 GB**).

### Included
- **Three model families in one unified Rust binary (~69 MB, unmodified GGUF):**
  - **[Mistral 5 Nano (95B)](https://huggingface.co/mistralai/Mistral-5-Nano-95B-A7B)** ([`MXFP4` GGUF](https://huggingface.co/roman220220/Mistral-5-Nano-95B-A7B-GGUF-jang-imatrix)): 128K context, 8 slots, MTP K=3, FP16 Vision, 8 CPU workers, persistent hot-expert profile, 2-stage LM head (`MARGIN = 1.50`, 0/16,000 top-64 losses).
  - **[Qwen3.8 Flash Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** ([`GSQ-RCO IQ3_XXS` GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)): 128K context, 8 slots, MTP K=3, FP16 Vision, 8 CPU workers, persistent hot-expert profile, `O_DIRECT` PLE, `IKARUS_INDEX_TILED64=1`.
  - **[Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** ([`GSQ-RCO IQ3_XXS` GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)): 256K context, 8 slots, MTP K=6, FP16 Vision, `O_DIRECT` PLE, custom **GPU language filter v4** (`--langfix`, optional/disable via `LANGFIX=`; `7/80 → 0/80` Chinese leaks in German, FR/IT tests in progress), `IKARUS_INDEX_TILED64=1`, and Fused Indexer (`IKARUS_INDEX_FUSED=1`, `IKARUS_INDEX_MIB=256`).
- **3-Tier Memory & Persistence:** 4-bit KV cache in VRAM, `O_DIRECT` PLE directly from NVMe SSD (zero RAM / OS page cache usage), idle sessions evicted to RAM after 60 s and flushed to SSD (`cache/`, max 50 GB, 3-day retention) after 600 s or graceful `SIGTERM`, with 41–103 ms restart restore.
- **Server, APIs & Live Monitor:** OpenAI and Anthropic compatible endpoints including tool calling and vision, automatic model-card sampling defaults, HTTP hardening (Special-Token-Injection protection, 60 s Slowloris deadlines, 128-connection cap, 64 MiB chunked cap), 72-hour log rotation, and a zero-dependency **4-language live monitor (DE / EN / IT / FR)**.
- **Quality & Review:** All 24/24 findings from the Dec 25–26 security and correctness review resolved.

### Verified Metrics (`v0.1.0-alpha`, Intel Arc Pro B70 32 GB, 230 W)
- **Hardware Roofline:** `608 GB/s` GDDR6 spec · `602.1 GB/s` 2D stream probe · **`576 GB/s` measured on Ikarus `Q6_K` LM head (`94.7%` of spec)** · `556 GB/s` effective GEMV roofline reference · `366.9 TOPS` INT8 DPAS (`~660 INT8 ops/byte` ridge point).
- **Throughput (8 concurrent clients aggregate):** Qwen4 `406 tok/s`, Mistral 5 Nano `221 tok/s`, Qwen3.8 Flash Next `194 tok/s`. Single-client EN / Python: Qwen4 `178 / 237 tok/s`, Nano `122 / 121 tok/s`, Flash Next `98 / 108 tok/s`.
- **Qwen4 260K Prefill (isolated, no server):** `36.09 s` with `IKARUS_INDEX_FUSED=1 (256 MiB)` (down from `43.67 s`, `−17.4%`, `1,922/1,922` layer checksums identical).
- **Quality:** Nano `20/20` long-context (128K) & `60/60` tool tasks; Flash Next `20/20` long-context (128K) & `56/60` on `7b5bede` (`54/60` in a single run on `9dd674b` with CPU workers; `50/50` char-identical to `7b5bede` without CPU workers); Qwen4 `25/28` long-context (256K) & `58/60` tool tasks (`60/60` char-identical with `IKARUS_INDEX_FUSED=1`).
- **Services & UI:** Startup probes, SSD flush/restore, and 4-language live monitor (0 browser JS errors) verified across all three models.

### Known Alpha Limitations
- **Intel Arc Pro B60 testing** is not yet complete (`v0.1.0-alpha` is verified on B70 32 GB; only B70 and B60 are supported).
- **Long-duration soak test** (8 × 128K simultaneous load) and live 600 s idle SSD migration inside the running service for Qwen4 and Flash Next are not yet verified.
- **Remaining decode-step headroom to B70 roofline:** ~1.2 ms/step outside GPU kernel times and the 4→5 row latency step (+2.4 ms) on Qwen4 remain open for post-alpha optimization.

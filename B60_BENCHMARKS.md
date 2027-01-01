# Intel Arc Pro B60 (24 GB) — Roofline & Benchmarks

Verified with native `BMG-G21` AOT builds (`IKARUS_AOT_DEVICE=bmg-g21`, 0 register spills across all ESIMD/OpenCL kernels): **`v0.1.2` (`8aa1eba`, 2027-01-01)** and **`v0.1.1` baseline (`582897b`, 2026-12-27)**.

## 1. Test Hardware & Measured Roofline

| Component | Measured / Verified Spec |
| --- | --- |
| **GPU** | Intel Arc Pro B60 (`BMG-G21`, PCI ID `0xe211`), 20 Xe2-Cores (160 VE / 160 XMX), 2,400 MHz max clock |
| **VRAM** | 24 GB GDDR6, 192-bit, 19 Gbps (**456.0 GB/s** theoretical) |
| **Available VRAM during test** | **~20.5 GiB** free (coexisting with vLLM `bge-m3` BERT ~1.89 GiB + active Linux desktop ~1.55 GiB) |
| **Host CPU & RAM** | Intel Core i7-14700F (20 cores / 28 threads), 123 GiB RAM |
| **PCIe Link (this host)** | **PCIe 4.0 x4** via B760 PCH (`00:1c.4` → `08:00.0`; card supports PCIe 5.0 x8) |

### Isolated Microbenchmark (128 MiB incompressible `xorshift32` data)

| Benchmark | Median | Peak | % of Theoretical | Role in Inference |
| --- | --- | --- | --- | --- |
| **GDDR6 Read-Only (`float4`)** | **435.3 GB/s** | **440.7 GB/s** | **96.7%** of 456 GB/s | Decode weight-streaming ceiling |
| **GDDR6 STREAM Copy (256 MiB R+W)** | **380.4 GB/s** | **387.8 GB/s** | **85.0%** of 456 GB/s | KV-cache / activation R+W |
| **GDDR6 Blitter Copy** | **391.0 GB/s** | **399.6 GB/s** | **87.6%** of 456 GB/s | Internal VRAM copy engine |
| **PCIe 4.0 x4 Pinned H2D** | **6.85 GB/s** | **6.95 GB/s** | **88.3%** of 7.88 GB/s | MoE expert offloading (RAM → B60) |
| **PCIe 4.0 x4 Pinned D2H** | **7.13 GB/s** | **7.14 GB/s** | **90.6%** of 7.88 GB/s | GPU → RAM |

### Compute Peaks & Ridge Points (at 2,400 MHz / 435.3 GB/s Read)

| Path | Peak Compute | Ridge Point (@ 435.3 GB/s Read) |
| --- | --- | --- |
| **FP32 Vector** | 12.29 TFLOPS | 28.2 FLOPs/Byte |
| **FP16 / BF16 XMX** | 98.30 TFLOPS | 225.8 FLOPs/Byte |
| **INT8 XMX** | 196.61 TOPS | 451.7 OPs/Byte |
| **INT4 XMX** | 393.22 TOPS | 903.3 OPs/Byte |

> **Note on PCIe 4.0 x4 vs. x8:** Models that fit fully in VRAM (**Qwen4 35B A3B**) see **0% runtime gain** from PCIe 4.0 x8 (only ~1–1.5 s faster cold start). Models with RAM expert offloading (**Qwen3.8 Flash Next** and **Mistral 5 Nano**) were **measured on PCIe 4.0 x4 only** (6.85 GB/s H2D via B760 PCH); on a **PCIe 4.0 x8** slot they are expected to run **~25–30% faster** (and potentially more in multi-client batches).

---

## 2. Model Benchmarks on Arc Pro B60

### 2a. Latest `v0.1.2` (`8aa1eba`, 2027-01-01) Benchmark Cards

Measured with default reasoning (`temp=0`), controlled warmup, and 3-run medians over `/api/monitor` deltas (4 slots, `vh_int4_fp16` KV for Qwen4 & Flash Next, `Index INT8` + `W=8` for Nano):

| Qwen4-35B-A3B (`180 tok/s`) | Qwen3.8-Flash-Next (`93 tok/s`) | Mistral 5 Nano 95B (`41 tok/s`) |
|---|---|---|
| [![Qwen4-35B-A3B B60 Benchmark Card](assets/card-b60-qwen4.png)](assets/card-b60-qwen4.png) | [![Qwen3.8-Flash-Next B60 Benchmark Card](assets/card-b60-flash.png)](assets/card-b60-flash.png) | [![Mistral 5 Nano 95B B60 Benchmark Card](assets/card-b60-nano.png)](assets/card-b60-nano.png) |

| Model (`v0.1.2`, B60 24 GB) | VRAM Experts | JSON Copy | Structured JSON | Coding | Conversation | Prose | Prefill (14–18K / 32–41K) | 4 Parallel Chats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`W4=0, W8=0`, `VH-INT4`, `MTP K=6`) | **100% resident** | **179.7** | **137.7** | **131.6** | **100.3** | **82.1** | 2,512 / 2,499 tok/s | **131.7 tok/s** |
| **Qwen3.8-Flash-Next**\* (`VH-INT4`, `MTP K=3`) | **162 / 512** | **93.4** | **54.7** | **48.8** | **43.3** | **43.9** | 1,495 / 1,977 tok/s | **67.9 tok/s** |
| **Mistral 5 Nano 95B**\* (`Index INT8`, `W=8`, `MTP K=3`) | **136 / 512** | **40.6** *(peak 82.4)* | **36.7** | **36.2**\*\* | **36.6**\*\* | **34.2**\*\* | 1,511 / 1,686 tok/s | **56.2 tok/s** |

*\*Measured on **PCIe 4.0 x4** only (6.85 GB/s H2D via B760 PCH). On **PCIe 4.0 x8**, Qwen3.8 Flash Next and Mistral 5 Nano are expected to be roughly **+25–30% faster**.*  
*\*\*Transparency note on Mistral 5 Nano: In 9 of 15 writing runs (all 3 runs each in Coding, Conversation, and Prose), all 1,024 output tokens went into reasoning (`content_len=0`, `reasoning_len=3496..4351`). On Flash Next B60, 15/15 runs produced visible output.*

### 2b. `v0.1.1` (`582897b`, 2026-12-27) Baseline & Power Profile

All three models were tested with **4 concurrent slots**, **128K context**, **MTP enabled**, **vision disabled (`MMPROJ=""`)**, and **BERT `bge-m3` running simultaneously on the same B60**.

| Model | Cold Start | Experts in B60 VRAM | B1 Math (`17×23`) | B1 DE | B1 EN | B1 Python | **B4 (4 Clients)** | **32K+ Prefill + Needle Recall** | VRAM after 32K | Power |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Qwen4 35B A3B** (`W4=0, W8=0`) | 4 s | All (100% resident) | `391` (0.21 s) | 83.5 tok/s | 91.2 tok/s | **94.8 tok/s** | **141.3 tok/s** | 38,949 + 118 tok in 16.55 s (~2,354 eff tok/s), Needle OK | 21.97 / 23.91 GiB | 124.8 W |
| **Qwen3.8 Flash Next**\* (CPU workers `8,0`) | 16 s | 157 / 512 per layer (30.7%) | `391` (1.36 s) | 39.1 tok/s | 36.8 tok/s | **40.9 tok/s** | **56.8 tok/s** | 38,938 + 128 tok in 24.58 s (~1,584 eff tok/s), Needle OK | 22.25 / 23.91 GiB | 99.6 W |
| **Mistral 5 Nano 95B A7B**\* (CPU workers `8`) | 17 s | 129 / 512 per layer (25.2%) | `391` (2.83 s, 35 tok incl. thinking) | 28.7 tok/s | 29.0 tok/s | **29.9 tok/s** | **43.3 tok/s** | 35,044 + 512 tok in 37.49 s (~935 eff tok/s), Needle OK | 22.12 / 23.91 GiB | 86.9 W |

*\*Measured on **PCIe 4.0 x4** only. On **PCIe 4.0 x8**, Qwen3.8 Flash Next and Mistral 5 Nano are expected to be roughly **+25–30% faster**.*

### Key Takeaways
- **Qwen4 35B A3B** fits 100% in B60 VRAM alongside BERT + desktop (~2 GiB headroom after 38.9K context) and hits **94.8 tok/s (B1)** / **141.3 tok/s (B4)** — roughly **51–58%** of the real 163.7 tok/s B1-RAW GDDR6 read ceiling (`435.3 GB/s / 2.659 GB/tok`) despite disabling W4/W8 repacking to fit in 24 GB.
- **Qwen3.8 Flash Next** and **Mistral 5 Nano** run cleanly on a 24 GB B60 via the dynamic VRAM expert pool + pinned RAM + 8 CPU workers, surpassing the raw 6.85 GB/s PCIe 4.0 x4 wall by ~2×.

---

## 3. Building & Running for Arc Pro B60

```bash
# Native BMG-G21 AOT build (B60)
IKARUS_AOT_DEVICE=bmg-g21 cargo build --release --bin ikarus-server

# Qwen4 35B A3B on B60 (4 slots, 128K context, MTP, fits in 24 GB VRAM)
# Note: NEOReadDebugKeys=1 + EnableRecoverablePageFaults=0 prevents Intel B60 driver hangs (0x70000001)
NEOReadDebugKeys=1 \
EnableRecoverablePageFaults=0 \
IKARUS_DEVICE=b60 \
IKARUS_W4_LAYERS=0 \
IKARUS_W8=0 \
IKARUS_P2_Q6K_PLANAR=0 \
IKARUS_INDEX_FUSED=1 \
IKARUS_INDEX_MIB=64 \
IKARUS_VRAM_RESERVE_MIB=512 \
MMPROJ="" \
./tools/serve-qwen4.sh 127.0.0.1:8001 --slots 4 --context 131072
```

## 4. Verified Continuous Stability (17.45 h Soak Test on B60)

- **Runtime:** **17.45 hours** continuous on Port `:8001` (`Qwen4 35B A3B`, `NEOReadDebugKeys=1 EnableRecoverablePageFaults=0`), coexisting with Linux desktop + BERT `:8002` — **0 errors, 0 hangs, 0 restarts**.
- **Volume & Throughput:** **1,442 requests**, **6.47M prompt tokens** (44.5% prefix cache hit), **481,132 output tokens**, average **111.5 tok/s** decode / **2,294.2 tok/s** prefill, **79.9%** MTP acceptance (`K=6`), **1.37 J/token** (`0.18 kWh`).
- **KV Tiering under real load:** `758×` resize, `32×` spill, `33×` RAM park, `34×` SSD disk park, `9×` resume, `2×` wake — all error-free.

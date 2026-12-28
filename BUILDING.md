# Building Project: Ikarus from Source (`BUILDING.md`)

**Project: Ikarus** compiles its OpenCL and ESIMD compute kernels **Ahead-of-Time (AOT)** for Intel Xe2 (`IKARUS_AOT_DEVICE=bmg-g31` default for Intel Arc Pro B70, or `IKARUS_AOT_DEVICE=bmg-g21` for Intel Arc Pro B60) at build time and embeds them directly into the single `ikarus-server` binary.

> **Platform & Hardware Scope:** Ikarus is **Linux (`x86_64`) only** (Windows and macOS are not supported and not planned) and built/tested **exclusively for Intel Arc Pro B70 and Intel Arc Pro B60 GPUs** (Xe2 / Battlemage). Both the **Intel Arc Pro B70 (32 GB)** and **Intel Arc Pro B60 (24 GB)** are benchmarked and verified in continuous soak tests. Other GPUs (NVIDIA, AMD, Apple Silicon, older Intel Arc A-series) are not supported and not planned.

- **To build**, you need Rust (Edition 2024), Intel `ocloc`, Intel oneAPI `icpx`, and the Level Zero development headers.
- **To run** a prebuilt release binary, you need **neither Rust nor `ocloc` nor Intel oneAPI** — a current Linux kernel (`xe` driver), Intel Compute Runtime, and `libze_loader` are enough.

---

## 1. Prerequisites (Linux `x86_64`)

Verified on Linux `x86_64` with:
- **OS & Kernel:** **Ubuntu 26.04.1 LTS** (`Resolute Raccoon`) · Linux **`7.3.0-10-generic`** (`x86_64`, in-tree `xe` DRM driver)
- **GPUs & Driver Stack:** Intel Arc Pro B70 (32 GB, Xe2 / `bmg-g31`, PCI `8086:e223` — verified) + Intel Arc Pro B60 (24 GB, Xe2 / `bmg-g21`, PCI `8086:e211` — verified) with **Resizable BAR (ReBAR)** and **Above 4G Decoding** enabled in BIOS
  - `libze-intel-gpu1` / `intel-opencl-icd` / `intel-ocloc`: **`26.44.40734.8-0`**
  - `intel-igc-core-2` / `intel-igc-opencl-2`: **`2.43.9`**
  - `libze1` / `libze-dev`: **`1.28.2-2`**
  - `linux-firmware-intel-graphics`: **`20260319.git217ca6e4-0ubuntu2.1`**
- **Rust:** Edition `2024` (tested with `rustc 1.98.1` / `cargo 1.98.1`)
- **Intel `ocloc`:** AOT compiler for OpenCL C (tested with `26.44.40734.8-0`)
- **Intel oneAPI DPC++/C++ (`icpx`):** AOT compiler for ESIMD kernels (tested with `2026.3.0`, default path `/opt/intel/oneapi/compiler/latest/bin/icpx`, override via `ICPX=...`)
- **Optional:** `python3` (for daily 72-hour log rotation via `tools/log-days.py`)

> **Driver Version Warning:** Earlier Intel Compute Runtime, IGC, Level Zero, or Linux `xe` kernel driver versions **may be buggy** on Xe2 / Battlemage GPUs (kernel hangs, miscompiles, or instability). Use at least the verified driver versions above or newer.

### Typical Package Installation

**Ubuntu / Debian (with Intel GPU repository):**
```bash
sudo apt update
sudo apt install -y build-essential pkg-config libze1 libze-dev intel-opencl-icd intel-level-zero-gpu intel-ocloc
# Rust (if not already installed):
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
# Intel oneAPI Base Toolkit / DPC++ Compiler (provides `icpx` under /opt/intel/oneapi/...):
# https://www.intel.com/content/www/us/en/developer/tools/oneapi/base-toolkit-download.html
```

**Fedora / Arch:**
- Level Zero (`oneapi-level-zero` / `level-zero-loader`), Intel Compute Runtime (`intel-compute-runtime`), `intel-ocloc`, Rust (`rustup`), and Intel oneAPI DPC++ Compiler (`icpx`).

---

## 2. Check Build Environment

Before your first build, run the included environment check script to verify all required tools and libraries:

```bash
./tools/check-build-env.sh
```

If `icpx` is installed in a non-default location, pass its path via `ICPX`:

```bash
ICPX=/path/to/icpx ./tools/check-build-env.sh
```

---

## 3. Build & Offline Tests

**Build the release binary** (takes ~1.5–3 minutes depending on CPU):

```bash
# Intel Arc Pro B70 (default: bmg-g31)
cargo build --release -p ikarus-server --bin ikarus-server

# Intel Arc Pro B60 (native bmg-g21 AOT)
IKARUS_AOT_DEVICE=bmg-g21 cargo build --release -p ikarus-server --bin ikarus-server
```

> **Intel Arc Pro B60 Runtime Stability:** When running on the B60, set `NEOReadDebugKeys=1` and `EnableRecoverablePageFaults=0` to prevent Intel GPU driver hangs (`0x70000001`). See [`B60_BENCHMARKS.md`](B60_BENCHMARKS.md) for verified B60 launch commands and benchmarks.

The resulting single binary is written to:
```text
target/release/ikarus-server
```

**Run offline unit tests (no GPU load):**

```bash
cargo test --workspace --lib
```

---

## 4. Launch a Model

Ikarus loads unmodified GGUF model files directly without re-quantization. Verified GGUF sources:
- **Mistral 5 Nano (95B MXFP4):** [Hugging Face](https://huggingface.co/roman220220/Mistral-5-Nano-95B-A7B-GGUF-jang-imatrix)
- **Qwen3.8 Flash Next (GSQ-RCO IQ3_XXS):** [Hugging Face](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
- **Qwen4 35B A3B (GSQ-RCO IQ3_XXS):** [Hugging Face](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)

Pass your local GGUF path via `MODEL=...` (and `SERVER=./target/release/ikarus-server`):

```bash
# Mistral 5 Nano (128K, 8 slots, MTP K=3, Vision, 8 CPU workers)
SERVER=./target/release/ikarus-server \
MODEL=/path/to/Mistral-5-Nano-95B-A7B-MXFP4-Q8_0-00001-of-00002.gguf \
./tools/serve-nano.sh 127.0.0.1:8000

# Qwen3.8 Flash Next (128K, 8 slots, MTP K=3, Vision, 8 CPU workers)
SERVER=./target/release/ikarus-server \
MODEL=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
./tools/serve-flash-next.sh 127.0.0.1:8000

# Qwen4 35B A3B (256K, 8 slots, MTP K=6, Vision, Fused Indexer)
# Custom GPU language filter: enabled via --langfix <file.lfx>; disable anytime with LANGFIX=
SERVER=./target/release/ikarus-server \
IKARUS_INDEX_FUSED=1 IKARUS_INDEX_MIB=256 \
MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
./tools/serve-qwen4.sh 127.0.0.1:8000 --context 262144
```

**Quick verification after launch:**
```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/v1/models
# Open built-in live monitor (DE / EN / IT / FR): http://127.0.0.1:8000/
```

For direct `ikarus-server` invocations (without wrapper scripts) and the complete reference of all CLI flags and `IKARUS_*` environment variables, see **[FLAGS.md](FLAGS.md)**.

---

## 5. Common Troubleshooting

- **`icpx` not found:** Set `ICPX=/path/to/icpx cargo build --release -p ikarus-server` or run `source /opt/intel/oneapi/setvars.sh`.
- **`ocloc` missing:** Install `intel-ocloc` and verify with `ocloc --version`.
- **No GPU found / permission error on `/dev/dri/renderD*`:** Add your user to the `render` (and `video`) groups (`sudo usermod -aG render,video "$USER"`), then log out and back in.
- **Not enough host RAM for Nano / Flash Next:** Mistral 5 Nano (~50 GB) and Qwen3.8 Flash Next (~44 GB) keep MoE experts in pinned host RAM; adjust `IKARUS_RAM_LIMIT_GB` if needed.
- **BIOS / PCIe issues:** Verify that **Resizable BAR (ReBAR)** and **Above 4G Decoding** are enabled in your motherboard BIOS.

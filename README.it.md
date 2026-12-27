<p align="center">
  <img src="assets/ikarus-banner.png" alt="Project: Ikarus — Rust + Xe2-AOT Inference Engine" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <a href="README.fr.md">Français</a> ·
  <strong>Italiano</strong>
</p>

<h1 align="center">Project: Ikarus — <code>v0.1.0-alpha</code></h1>

<p align="center">
  <strong>Server di inferenza LLM scritto in Rust da zero, realizzato esclusivamente per GPU Intel Arc Pro B70 &amp; B60</strong><br>
  Kernel OpenCL &amp; ESIMD compilati AOT su Level Zero · GGUF non modificati · 8 slot concorrenti · KV a 4 bit · Persistenza SSD
</p>

<p align="center">
  <a href="#benchmarks">Benchmark</a> ·
  <a href="#perche-ikarus">Perché Ikarus</a> ·
  <a href="#cronologia">Cronologia</a> ·
  <a href="#architettura">Architettura</a> ·
  <a href="#avvio-rapido">Avvio rapido</a> ·
  <a href="#limiti-alpha">Limiti Alpha</a>
</p>

---

## Cos'è Project: Ikarus?

**Project: Ikarus** è un server di inferenza LLM in un singolo binario Rust (~69 MB), progettato **esclusivamente per GPU Intel Arc Pro B70 e Intel Arc Pro B60** (Intel Xe2 / Battlemage). Tutti i kernel OpenCL ed ESIMD sono compilati **Ahead-of-Time (AOT)** direttamente nell'eseguibile — nessun runtime Python, nessun overhead di framework, nessun riscaldamento JIT a runtime e **nessuna ri-quantizzazione** dei file GGUF.

> **Ambito piattaforma & hardware:** Ikarus è **solo per Linux (`x86_64`)** (Windows e macOS non sono supportati né pianificati) ed è realizzato **solo per schede Intel Arc Pro B70 e Intel Arc Pro B60**, poiché sono le uniche GPU a mia disposizione per sviluppo e test. Tutti i benchmark e le verifiche di `v0.1.0-alpha` sono stati eseguiti su una **Intel Arc Pro B70 (32 GB)**. Altre GPU (NVIDIA, AMD, Apple Silicon, vecchie Intel Arc serie A) non sono supportate né pianificate.

Un unico binario (`v0.1.0-alpha`, 26/12/2026) serve tre architetture distinte — un modello attivo alla volta — tramite API **OpenAI** e **Anthropic**, inclusi tool calling, visione, Multi-Token Prediction (MTP) e un **monitor live in 4 lingue (DE / EN / IT / FR)** senza dipendenze esterne.

<p align="center">
  <img src="assets/monitor-live.png" alt="Monitor live Ikarus in esecuzione con Mistral 5 Nano su Intel Arc Pro B70" width="100%"><br>
  <sub>Monitor live integrato senza dipendenze esterne (<code>http://127.0.0.1:8000/</code>, DE / EN / IT / FR): Mistral 5 Nano (95B MXFP4) sotto carico reale a 123,9 tok/s su Intel Arc Pro B70 (222/230 W), 94,4% hit-rate del pool esperti in VRAM, 8 worker CPU e 41 conversazioni distribuite tra VRAM, RAM e SSD NVMe.</sub>
</p>

| Modello (Base) | Sorgente GGUF verificata | Contesto / Slot | Slot | MTP | Avvio | Funzionalità attive |
|---|---|---:|---:|---:|---:|---|
| **[Mistral 5 Nano (95B)](https://huggingface.co/mistralai/Mistral-5-Nano-95B-A7B)** | [`MXFP4` (HF — native MXFP4 experts)](https://huggingface.co/roman220220/Mistral-5-Nano-95B-A7B-GGUF-jang-imatrix) | 128K | 8 | K=3 | 20 s | Vision, 8 worker CPU, profilo esperti, LM head a 2 stadi |
| **[Qwen3.8 Flash Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** | [`GSQ-RCO IQ3_XXS` (HF)](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 128K | 8 | K=3 | 15 s | Vision, 8 worker CPU, profilo esperti, PLE `O_DIRECT` |
| **[Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** | [`GSQ-RCO IQ3_XXS` (HF)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 256K | 8 | K=6 | 4 s | Vision, PLE `O_DIRECT`, filtro lingua GPU v4, Fused Indexer 256 MiB |

---

<a id="perche-ikarus"></a>
## Perché ho costruito Project: Ikarus *(Nota dell'autore)*

> La mia formazione di base è nella **tecnica di misura e collaudo**. Il mio primo PC è stato un **Sanyo MBC-555** (chi sa cos'era ha anche una buona idea della mia età). In seguito sono passato al **medical imaging** — in particolare **radiografia e imaging radiografico digitale**, e poi **tomografia digitale** — con ruoli in R&D, product management e come responsabile di divisione. Oggi dedico la maggior parte del tempo alle **simulazioni di processo**.
>
> Perché costruire ora un proprio motore di inferenza? Prima di tutto perché, quando uso l'IA a livello professionale, **deve girare in locale** — già solo per motivi di protezione dei dati e accordi di riservatezza (NDA). In secondo luogo perché sono «parsimonioso»: non voglio né riesco a giustificare i prezzi attuali delle schede RTX o della RAM DDR5, quindi ho puntato volutamente su un sistema con schede molto convenienti al momento dell'acquisto e normale RAM DDR4. Infine perché amo esattamente questo tipo di sfide ingegneristiche — e gli strumenti disponibili oggi rendono finalmente possibile un progetto del genere.
>
> La sfida di spremere dall'hardware tutto ciò che può dare è ciò che mi motiva. Lungo il percorso si imparano anche a conoscere molto a fondo gli strumenti con cui si lavora — Claude, Antigravity, Codex, Qwen Code, DeepSeek Harness, ecc. — compresi i loro limiti.

---

<a id="cronologia"></a>
## Cronologia di sviluppo (Ott – Dic 2026)

Ikarus `v0.1.0-alpha` non è nato dal nulla in una settimana: è il **terzo tentativo** su Intel Arc Pro B70. Entrambi i progetti precedenti sono stati **scartati** dopo aver incontrato vicoli ciechi architetturali:

| Tentativo | Periodo | Esito & Lezione appresa |
|---|---|---|
| **1. Aeolus** *(scartato)* | Fine ott. 2026 | Prima esplorazione engine/server su B70 (esperimenti SYCL/oneMKL, primi gate di esattezza QSA & MTP). **Scartato** perché saturare Xe2 senza overhead di framework richiedeva controllo diretto su kernel AOT e memoria. |
| **2. Ikarus v1 (`rc1.1.1`)** *(scartato)* | Inizio–metà dic. 2026 | Primo motore Rust + Xe2-AOT (`bmg-g31`, `ocloc` + Level Zero) con formato custom `.xe2pack`. Ha stabilito la roofline hardware B70 (608 GB/s GDDR6, 576 GB/s misurati su LM head), KV a 4 bit e PLE `O_DIRECT`. **Scartato** per la complessità dei pack e i 136 s di avvio a freddo. |
| **3. Ricostruzione Ikarus (`v0.1.0-alpha`)** | 18 – 26 dic. 2026 | Ricostruzione da zero in 13 crate Rust direttamente su **GGUF non modificati** in un singolo binario ~69 MB (avvio 4–20 s): Mistral 5 Nano + Flash Next + Qwen4, 8 slot, prefill a blocchi interrompibile (pause fino a 11,8× più brevi), deduplicazione del prefisso per subagenti (~3× più veloce), 8 worker CPU, persistenza SSD a 3 livelli (ripristino 41–103 ms), Fused Indexer 260K (`43,67 s → 36,09 s`, 1.922/1.922 checksum identici), 24/24 fix di revisione e monitor in 4 lingue. |

---

<a id="benchmarks"></a>
## Benchmark & Qualità verificata

Tutte le misure sono mediane lato client su **Intel Arc Pro B70 (32 GB, 230 W)** su porta 8000 (8 slot, KV a 4 bit, parametri di sampling da model card, MTP attivo).

### Sistema di benchmark, OS & stack driver Intel verificato

| Componente | Configurazione di benchmark verificata |
|---|---|
| **GPU** | Intel Arc Pro B70 (32 GB GDDR6, Xe2 / Battlemage G31, PCI `8086:e223`, 230 W — benchmarkata) + Intel Arc Pro B60 (Xe2 / Battlemage G21, PCI `8086:e211` — installata, test in corso); ReBAR + Above 4G attivi |
| **CPU** | Intel Core i7-14700F (20 core / 28 thread) |
| **RAM di sistema** | 128 GB DDR4 (123 GiB utilizzabili) |
| **Scheda madre** | MSI B760 GAMING PLUS WIFI DDR4 (`MS-7D98`) |
| **Storage NVMe** | Samsung SSD 990 PRO 2 TB + WD Blue SN5000 1 TB (modelli GGUF, PLE `O_DIRECT` & cache KV SSD) |
| **OS & Kernel** | **Ubuntu 26.04.1 LTS** (`Resolute Raccoon`) · Linux **`7.3.0-10-generic`** (`x86_64`, driver DRM `xe`) |
| **Intel Compute Runtime** | `libze-intel-gpu1` / `intel-opencl-icd` / `intel-ocloc` **`26.44.40734.8-0`** |
| **Intel Graphics Compiler (IGC)** | `intel-igc-core-2` / `intel-igc-opencl-2` **`2.43.9`** |
| **Level Zero & Firmware** | `libze1` / `libze-dev` **`1.28.2-2`** · `linux-firmware-intel-graphics` **`20260319.git217ca6e4-0ubuntu2.1`** |

> **Avviso sulla versione dei driver:** Versioni precedenti di Intel Compute Runtime, IGC, Level Zero o del driver kernel Linux `xe` **possono presentare bug** su GPU Xe2 / Battlemage (blocchi GPU, errori di compilazione o instabilità). Utilizzare almeno lo stack verificato sopra (`26.44.40734.8-0` / IGC `2.43.9` / Linux `xe` `7.3+`) o versioni più recenti.

### 1. Throughput di output e input (1 client vs 8 client concorrenti)

![Throughput Ikarus v0.1.0-alpha su Intel Arc Pro B70](assets/bench-throughput.svg)

| Metrica (Mediana, tok/s) | Mistral 5 Nano (128K) | Qwen3.8 Flash Next (128K) | Qwen4 35B A3B (256K) |
|---|---:|---:|---:|
| **Prefill — 32K token** | 4.795 | 4.210 | 7.595 |
| **Prefill — 128K token** | 4.143 | 4.117 | 6.835 |
| **Decode — 1 client (DE / EN / Python)** | 111 / 122 / 121 | 87 / 98 / 108 | 169 / 178 / 237 |
| **Decode — 1 client dopo prompt 32K** | 126 | 85 | 162 |
| **Decode — 8 client aggregati** | **221** | **194** | **406** |

### 2. Roofline di sistema stabilita (Intel Arc Pro B70 · 32 GB)

Invece di promesse di marketing, Ikarus è misurato contro i limiti fisici della **Intel Arc Pro B70** (`bmg-g31`, 608 GB/s GDDR6 nominali, 183,5 TFLOPS FP16 / 366,9 TOPS INT8 DPAS). Con una banda GEMV effettiva di **556 GB/s** (91,4% del picco; il kernel LM head `Q6_K` di Ikarus raggiunge **576 GB/s**, pari al 94,7% del picco), il ridge point è a **~660 ops INT8/byte** — il decode è strettamente limitato dalla banda di memoria.

![Roofline di sistema Intel Arc Pro B70](assets/bench-roofline-b70.svg)

### 3. Ottimizzazione Prefill 260K su Qwen4

![Progressione Prefill 260K Qwen4](assets/bench-qwen4-prefill-260k.svg)

### 4. Reattività multi-agente sotto carico

![Reattività multi-agente](assets/bench-latency-responsiveness.svg)

### 5. Qualità & Correttezza verificate

| Suite di verifica | Mistral 5 Nano | Qwen3.8 Flash Next | Qwen4 35B A3B | Requisito |
|---|---:|---:|---:|---|
| **Test contesto lungo** | **20 / 20** (128K) | **20 / 20** (128K) | **25 / 28** (256K) | ≥ 82% / ≥ 23 — **Superato** |
| **60 task tool-calling (8 client)** | **60 / 60** | **56 / 60**\* | **58 / 60** | ≥ 55 — **Superato** |
| **LM head a 2 stadi (`MARGIN = 1,50`)** | 0 / 16.000 perdite top-64 | n/a | n/a | margine min. `0,408` — **Superato** |
| **Checksum Fused Indexer 260K** | n/a | n/a | **1.922 / 1.922** uguali | 100% bit-exact — **Superato** |
| **Revisione sicurezza & correttezza (24 punti)** | 24 / 24 chiusi | 24 / 24 chiusi | 24 / 24 chiusi | **Superato** |

*\*Nota di trasparenza Flash Next: `56/60` su `7b5bede` e `54/60` in un singolo run su `9dd674b` con worker CPU attivi. Un test di determinismo a 3 bracci (50 task/braccio) ha confermato `50/50` output identici carattere per carattere senza worker CPU (nessuna regressione; la varianza deriva dagli arrotondamenti CPU/GPU, mediana `2,9e-7`).*

---

<a id="architettura"></a>
## Architettura: Memoria a 3 livelli & Calcolo ibrido

![Architettura memoria a 3 livelli Ikarus](assets/architecture-memory-tiers.svg)

- **Filtro lingua GPU dedicato per Qwen4 (`--langfix`, disattivabile):** Il nostro filtro lingua GPU v4 impedisce l'inserimento indesiderato di caratteri cinesi nelle risposte in altre lingue (verificato in tedesco: ridotto da `7/80` a **`0/80`** senza perdita di velocità e compatibile con MTP; i test per francese e italiano sono attualmente in corso). È completamente opzionale e disattivabile in qualsiasi momento (`LANGFIX=` in `tools/serve-qwen4.sh` oppure omettendo `--langfix`).

---

<a id="avvio-rapido"></a>
## Avvio rapido

- **GPU richiesta:** **Intel Arc Pro B70** o **Intel Arc Pro B60** con **Resizable BAR (ReBAR)** e **Above 4G Decoding** abilitati nel BIOS (Linux `x86_64`, driver `xe`, Intel Compute Runtime, `libze_loader`).
- **Compilazione da sorgenti:** Rust 2024, `ocloc`, Intel oneAPI `icpx` — vedi [BUILDING.md](BUILDING.md) per la compilazione e **[FLAGS.md](FLAGS.md)** per i comandi completi `ikarus-server` per modello e il riferimento dei flag (`--*` e `IKARUS_*`).

---

<a id="limiti-alpha"></a>
## Limiti noti (`v0.1.0-alpha`)

- **Ambito piattaforma & hardware:** **Solo Linux (`x86_64`)** (Windows e macOS non sono supportati né pianificati), progettato e testato solo per **Intel Arc Pro B70** e **Intel Arc Pro B60** (uniche schede disponibili per i test; altre GPU non sono supportate né pianificate).
- **Test su Intel Arc Pro B60:** Non ancora completati (`v0.1.0-alpha` è verificato su **Intel Arc Pro B70 32 GB**).
- **Test di durata 8 × 128K** e migrazione SSD dopo 600 s di inattività nel servizio attivo per Qwen4/Flash Next non ancora verificati.
- **Margine residuo verso la roofline B70:** ~1,2 ms/step fuori dai kernel GPU e il salto da 4 a 5 righe (+2,4 ms) su Qwen4.
- **Privacy della cache SSD:** Le conversazioni in `cache/` sono salvate non cifrate (leggibili solo dall'utente proprietario, eliminate dopo 3 giorni / 50 GB).

---

## Crediti, Modelli & Licenza

- **Licenza:** [MIT License](LICENSE). I pesi dei modelli restano soggetti alle licenze delle rispettive model card.
- **Modelli base:** [Mistral AI (`Mistral-5-Nano-95B-A7B`)](https://huggingface.co/mistralai/Mistral-5-Nano-95B-A7B) · [Qwen (`Qwen3.8-Flash-Next`)](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [Qwen (`Qwen4-35B-A3B`)](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- **Quantizzazioni GGUF verificate:** [ISTA-DASLab (`Qwen4-35B-A3B-GSQ-RCO-GGUF`)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [ISTA-DASLab (`Qwen3.8-Flash-Next-GSQ-RCO-GGUF`)](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) · [roman220220 (`Mistral-5-Nano-95B-A7B` — **MXFP4** GGUF)](https://huggingface.co/roman220220/Mistral-5-Nano-95B-A7B-GGUF-jang-imatrix).
- **Formato:** [GGUF / ggml](https://github.com/ggml-org/llama.cpp).
- **Ispirazione & Apprendimento:** Un grazie a **Strata**, **XeStrata**, **Basalt**, **Magnitude** e a tutti gli altri progetti open source da cui ho potuto imparare lungo questo percorso.

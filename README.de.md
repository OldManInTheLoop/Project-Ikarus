<p align="center">
  <img src="assets/ikarus-banner.png" alt="Project: Ikarus — Rust + Xe2-AOT Inference Engine" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <strong>Deutsch</strong> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.it.md">Italiano</a>
</p>

<h1 align="center">Project: Ikarus — <code>v0.1.2</code></h1>

<p align="center">
  <strong>Von Grund auf in Rust gebauter LLM-Inferenzserver ausschliesslich für Intel Arc Pro B70 &amp; B60 GPUs</strong><br>
  AOT-kompilierte OpenCL- &amp; ESIMD-Kernel über Level Zero · Unveränderte GGUFs · 8 parallele Slots · 4-Bit-KV · SSD-Sitzungspersistenz
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="B60_BENCHMARKS.md">Arc Pro B60</a> ·
  <a href="#warum-ikarus">Warum Ikarus</a> ·
  <a href="#entwicklungsverlauf">Verlauf</a> ·
  <a href="#architektur">Architektur</a> ·
  <a href="#schnellstart">Schnellstart</a> ·
  <a href="#bekannte-grenzen">Grenzen</a>
</p>

---

## Was ist Project: Ikarus?

**Project: Ikarus** ist ein einzelnes Rust-Binary (~69 MB) für grosse Sprachmodelle, entwickelt **ausschliesslich für Intel Arc Pro B70 und Intel Arc Pro B60 GPUs** (Intel Xe2 / Battlemage). Alle OpenCL- und ESIMD-Rechenkerne werden beim Bauen **Ahead-of-Time (AOT)** direkt in die ausführbare Datei eingebettet — keine Python-Laufzeit, kein Framework-Overhead, kein Runtime-JIT-Aufwärmen und **keine Umquantisierung** deiner GGUF-Modelldateien.

> **Plattform- & Hardware-Scope:** Ikarus läuft **ausschliesslich unter Linux (`x86_64`)** (Windows und macOS werden nicht unterstützt und sind nicht geplant) und richtet sich **ausschliesslich an Intel Arc Pro B70 und Intel Arc Pro B60 Karten**, da ich nur auf diesen Karten entwickeln und testen kann. Sowohl die **Intel Arc Pro B70 (32 GB)** als auch die **Intel Arc Pro B60 (24 GB)** sind gebenchmarkt und im mehrstündigen Dauerbetrieb geprüft (27,4 h auf B70, 17,5 h auf B60 — je 0 Fehler). Andere GPUs (NVIDIA, AMD, Apple Silicon, ältere Intel Arc A-Serie) werden nicht unterstützt und sind nicht geplant.

Ein einziges Binary (`v0.1.2`, 01.01.2027) bedient drei unterschiedliche Modellarchitekturen — immer ein aktives Modell zur gleichen Zeit — über **OpenAI**- und **Anthropic**-APIs inklusive Tool-Calling, Vision, Multi-Token Prediction (MTP) und einem eingebauten **4-sprachigen Live-Monitor (DE / EN / IT / FR)** ohne externe Abhängigkeiten.

<p align="center">
  <img src="assets/monitor-live.png" alt="Ikarus Live-Monitor im Betrieb mit Mistral 5 Nano auf Intel Arc Pro B70" width="100%"><br>
  <sub>Eingebauter Live-Monitor ohne Fremd-Abhängigkeiten (<code>http://127.0.0.1:8000/</code>, DE / EN / IT / FR): Mistral 5 Nano (95B MXFP4) im Live-Betrieb mit 123,9 tok/s auf der Intel Arc Pro B70 (222/230 W), 94,4 % VRAM-Experten-Trefferquote, 8 CPU-Workern und 41 Gesprächen über VRAM, RAM und NVMe-SSD.</sub>
</p>

| Modell (Basis) | Geprüfte GGUF-Quelle | Kontext / Slot | Slots | MTP | Kaltstart | Aktive Funktionen |
|---|---|---:|---:|---:|---:|---|
| **[Mistral 5 Nano (95B)](https://huggingface.co/mistralai/Mistral-5-Nano-95B-A7B)** | [`MXFP4` (HF — native MXFP4 experts)](https://huggingface.co/roman220220/Mistral-5-Nano-95B-A7B-GGUF-jang-imatrix) | 128K | 8 | K=3 | 20 s | Vision, 8 CPU-Worker, Expertenprofil, 2-Stufen-LM-Kopf |
| **[Qwen3.8 Flash Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** | [`GSQ-RCO IQ3_XXS` (HF)](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 128K | 8 | K=3 | 15 s | Vision, 8 CPU-Worker, Expertenprofil, `O_DIRECT`-PLE |
| **[Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** | [`GSQ-RCO IQ3_XXS` (HF)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 256K | 8 | K=6 | 4 s | Vision, `O_DIRECT`-PLE, GPU-Sprachfilter v4, Fused 256 MiB Indexer |

---

<a id="warum-ikarus"></a>
## Warum ich Project: Ikarus gebaut habe *(Notiz des Autors)*

> Meine Grundausbildung liegt in der **Mess- und Prüftechnik**. Mein erster PC war ein **Sanyo MBC-555** (wer weiss, was das war, weiss in etwa auch, wie alt ich bin). Danach ging es in den Bereich **Medical Imaging** — konkret **Röntgen- und digitale Röntgenbildgebung** sowie später **Digitale Tomographie** — in Rollen in R&D, Produktmanagement und als Bereichsleiter. Heute verbringe ich die meiste Zeit mit **Prozess-Simulationen**.
>
> Wieso jetzt eine eigene Inferenz-Engine bauen? Erstens muss es bei meiner beruflichen Arbeit mit AI zwingend **lokale AI** sein — schon allein wegen Datenschutz und NDAs kommen Cloud-APIs dafür nicht infrage. Zweitens, weil ich «billig» bin: Ich will und kann nicht einsehen, die heutigen Preise für eine RTX-GPU oder DDR5-RAM zu zahlen, und habe deshalb bewusst auf ein System mit damals sehr erschwinglichen Karten und normalem DDR4-RAM gesetzt. Drittens, weil ich genau solche technischen Challenges liebe — und die Werkzeuge, die wir heute haben, so etwas überhaupt erst ermöglichen.
>
> Die Herausforderung, wirklich alles aus der Hardware herauszuholen, was drinsteckt, motiviert mich. Nebenbei lernt man die Werkzeuge, mit denen man arbeitet — Claude, Antigravity, Codex, Qwen Code, DeepSeek Harness usw. — sehr genau kennen, einschliesslich ihrer Grenzen.

---

<a id="entwicklungsverlauf"></a>
## Entwicklungsverlauf (Okt – Dez 2026)

Ikarus `v0.1.0-alpha` ist nicht einfach in einer Woche aus dem Nichts entstanden — es ist der **dritte Versuch** auf der Intel Arc Pro B70. Beide früheren Projekte wurden **verworfen**, nachdem sie in architektonische Sackgassen liefen, und jede Kernel- und Speicherentscheidung hier baut auf diesen Erfahrungen auf:

| Versuch | Zeitraum | Ergebnis & Erkenntnis |
|---|---|---|
| **1. Aeolus** *(verworfen)* | Ende Okt 2026 | Erste B70-Engine- und Server-Erkundung (SYCL-/oneMKL-Versuche, frühe QSA- & MTP-Exaktheits-Gates). **Verworfen**, weil das Auslasten von Xe2 ohne Framework-Overhead direkte Kontrolle über AOT-Kernel und Speicherverkehr verlangte. |
| **2. Ikarus v1 (`rc1.1.1`)** *(verworfen)* | Anfang–Mitte Dez 2026 | Erste Rust + Xe2-AOT Engine (`bmg-g31`, `ocloc` + Level Zero) mit eigenem `.xe2pack`-Format. Ermittelte die B70-Hardware-Roofline (608 GB/s GDDR6-Spec, 576 GB/s gemessener LM-Head), 4-Bit-KV und `O_DIRECT`-PLE. **Verworfen** wegen Pack-Komplexität und 136-s-Kaltstarts. |
| **3. Ikarus (`v0.1.0-alpha`)** | 18. – 26. Dez 2026 | Sauberer 13-Crate-Neustart in Rust direkt auf **unveränderten GGUFs** in einem ~69-MB-Binary (4–20 s Kaltstart):<br>• **18.–22. Dez:** Kern-Laufzeit, GGUF-Lader, 4-Bit-KV, `O_DIRECT`-PLE, FP16-Vision für Qwen4 & Flash Next.<br>• **23.–24. Dez:** Mistral 5 Nano (95B MXFP4) auf B70 (65 → 122 tok/s, 2× Prefill, Vision), unterbrechbarer Prefill in Durchgängen (bis 11,8× kürzere Decode-Pausen), gemeinsamer Subagenten-Kopf (~3× schnellerer Start), Qwen4-Skalensuche-Fix (106 → 115/120 Rechnen) & GPU-Sprachfilter v4.<br>• **25. Dez:** 8 parallele CPU-Worker (Nano +13 %, Flash Next +5 % im 8er-Batch), persistentes Expertenprofil, 3-Ebenen-Sitzungspersistenz VRAM → RAM → SSD (41–103 ms Restore).<br>• **26. Dez:** Qwen4 `TILED64` + Fused Indexer (`256 MiB`, 260K-Prefill `43,67 s → 36,09 s`, 1.922/1.922 Prüfsummen gleich), 24/24 Review-Befunde geschlossen, 4-sprachiger Live-Monitor geprüft (0 JS-Fehler) → **`v0.1.0-alpha`**. |

---

<a id="benchmarks"></a>
## Benchmarks & geprüfte Qualität

Alle Durchsatzwerte sind clientseitige Mediane auf einer **Intel Arc Pro B70 (32 GB, 230 W)** über Port 8000 mit 8 Slots, 4-Bit-KV-Cache, Modellkarten-Sampling-Defaults und aktivem MTP.

### Benchmark-System, Betriebssystem & geprüfter Intel-Treiberstand

| Komponente | Geprüfte Benchmark-Konfiguration |
|---|---|
| **GPUs** | Intel Arc Pro B70 (32 GB GDDR6, Xe2 / Battlemage G31, PCI `8086:e223`, 230 W — geprüft) + Intel Arc Pro B60 (24 GB GDDR6, Xe2 / Battlemage G21, PCI `8086:e211`, PCIe 4.0 x4 — geprüft); ReBAR + Above 4G aktiv |
| **CPU** | Intel Core i7-14700F (20 Kerne / 28 Threads) |
| **Arbeitsspeicher** | 128 GB DDR4 (123 GiB nutzbar) |
| **Mainboard** | MSI B760 GAMING PLUS WIFI DDR4 (`MS-7D98`) |
| **NVMe-Speicher** | Samsung SSD 990 PRO 2 TB + WD Blue SN5000 1 TB (GGUF-Modelle, `O_DIRECT`-PLE & SSD-KV-Cache) |
| **OS & Kernel** | **Ubuntu 26.04.1 LTS** (`Resolute Raccoon`) · Linux **`7.3.0-10-generic`** (`x86_64`, `xe`-DRM-Treiber) |
| **Intel Compute Runtime** | `libze-intel-gpu1` / `intel-opencl-icd` / `intel-ocloc` **`26.44.40734.8-0`** |
| **Intel Graphics Compiler (IGC)** | `intel-igc-core-2` / `intel-igc-opencl-2` **`2.43.9`** |
| **Level Zero Loader & Firmware** | `libze1` / `libze-dev` **`1.28.2-2`** · `linux-firmware-intel-graphics` **`20260319.git217ca6e4-0ubuntu2.1`** |

> **Wichtiger Treiberhinweis:** Frühere Versionen der Intel Compute Runtime, von IGC, Level Zero oder des Linux-`xe`-Kernels **können auf Xe2 / Battlemage fehlerhaft sein** (z. B. GPU-Hänger, Fehlkompilierungen oder Instabilitäten). Bitte mindestens den oben geprüften Stand (`26.44.40734.8-0` / IGC `2.43.9` / Linux `xe` `7.3+`) oder neuer verwenden.

### 1. Aktuelle `v0.1.2`-Benchmark-Karten (`8aa1eba`, B70, 01.01.2027)

Gemessen auf **Intel Arc Pro B70 (32 GB)** mit `vh_int4_fp16`-KV (`IKV4VH02`, Qwen4 & Flash Next), geteilten GDN-Zustandsplätzen + vektorisiertem INT8-Index (`IKARUS_NANO_INDEX8`, Nano), `LookupChain` + `O(1)`-Copy-Cursor und Nano `WINDOW=8` (`DP_RING=12`):

| Qwen4-35B-A3B (`454 tok/s`) | Mistral 5 Nano 95B (`295 tok/s`) | Qwen3.8-Flash-Next (`207 tok/s`) |
|---|---|---|
| [![Qwen4-35B-A3B B70 Benchmark-Karte](assets/card-b70-qwen4.png)](assets/card-b70-qwen4.png) | [![Mistral 5 Nano 95B B70 Benchmark-Karte](assets/card-b70-nano.png)](assets/card-b70-nano.png) | [![Qwen3.8-Flash-Next B70 Benchmark-Karte](assets/card-b70-flash.png)](assets/card-b70-flash.png) |

| Modell (`v0.1.2`, B70 32 GB) | VRAM-Experten | JSON Copy | Structured JSON | Coding | Conversation | Prose | Prefill (14–18K / 32–41K) | 7 parallele Chats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`MTP K=6`, `VH-INT4`) | **256 / 256** | **454,5** | **337,9** | **277,6** | **193,7** | **158,5** | 8.040 / 7.890 tok/s | **387,3 tok/s** |
| **Mistral 5 Nano 95B** (`MTP K=3`, `Index INT8`) | **264 / 512** | **294,8** | **176,2** | **148,0**\* | **125,3**\* | **141,0**\* | 5.070 / 4.968 tok/s | **265,6 tok/s** |
| **Qwen3.8-Flash-Next** (`MTP K=3`, `VH-INT4`) | **301 / 512** | **207,4** | **114,4** | **119,0** | **97,4** | **89,8** | 3.803 / 4.277 tok/s | **185,3 tok/s** |

*\*Transparenz-Hinweis Mistral 5 Nano (B70 & B60): In allen je 3 Läufen für Coding, Conversation und Prose gingen sämtliche 1.024 Output-Token ins Reasoning (`content_len=0`, auf den Karten als `(reasoning)` gekennzeichnet).*

### 2. Ausgabe- & Eingabetempo im Überblick (`v0.1.2`, Bau `8aa1eba`)

![Project: Ikarus v0.1.2 Ausgabetempo auf Intel Arc Pro B70](assets/bench-throughput.svg)

*128K-Prefill- & 8-Client-Batch-Referenz (`v0.1.0`-Basis):*

| Kennzahl (Median, tok/s) | Mistral 5 Nano (128K) | Qwen3.8 Flash Next (128K) | Qwen4 35B A3B (256K) |
|---|---:|---:|---:|
| **Prefill — 32K Prompt** | 4.795 | 4.210 | 7.595 |
| **Prefill — 128K Prompt** | 4.143 | 4.117 | 6.835 |
| **Decode — 1 Client (DE / EN / Python)** | 111 / 122 / 121 | 87 / 98 / 108 | 169 / 178 / 237 |
| **Decode — 1 Client nach 32K Prompt** | 126 | 85 | 162 |
| **Decode — 8 Clients zusammen** | **221** | **194** | **406** |

### 3. Ermittelte System-Roofline (Intel Arc Pro B70 · 32 GB)

Statt Marketing-Versprechen messen wir Ikarus gegen die physikalischen Grenzen der **Intel Arc Pro B70** (`bmg-g31`, 608 GB/s GDDR6-Spec, 183,5 TFLOPS FP16 / 366,9 TOPS INT8 DPAS). Bei einer effektiven GEMV-Bandbreite von **556 GB/s** (91,4 % vom Peak; der `Q6_K`-LM-Head-Kernel von Ikarus erreicht **576 GB/s** bzw. 94,7 % vom Spec-Peak) liegt der Ridge Point bei **~660 INT8 Ops/Byte** — der Decode ist damit strikt speicherbandbreitenbegrenzt.

![Intel Arc Pro B70 System-Roofline](assets/bench-roofline-b70.svg)

| Kontextlänge (Qwen4 35B A3B) | Aktive Bytes / Token (B1) | Ideales RAW-Ceiling B1 (556 GB/s) | Ideales RAW-Ceiling B4 / B8 (556 GB/s) | KV + Zustand / Slot |
|---|---:|---:|---:|---:|
| **2K** | 2,596 GB | 214 tok/s | 483 / 631 tok/s | 73 MiB |
| **32K** | 2,659 GB | 209 tok/s | 464 / 600 tok/s | 266 MiB |
| **128K** | 2,785 GB | 200 tok/s | 420 / 529 tok/s | 885 MiB |
| **256K** | 2,953 GB | 188 tok/s | 373 / 456 tok/s | 1.710 MiB |

*Modellannahmen: einmaliges Lesen je aktiver Matrix (1.467,5 MB dichte Gewichte + 566,2 MB 8/256 Experten + 425,6 MB Head/HC + 125,8 MB GDN-FP32-Zustand + KV/Index), ohne Aktivierungsverkehr, PLE-I/O, Sampling und Host-Sync. Mit MTP (K=6) übertrifft Ikarus bei Python das 1-Client-RAW-Bandbreitenlimit (`237 tok/s`) und liefert über Port 8000 `349` / `406 tok/s` bei 4 / 8 gleichzeitigen Clients.*

### 4. Qwen4 260K-Token-Prefill-Optimierung

![Qwen4 260K-Token Prefill Verlauf](assets/bench-qwen4-prefill-260k.svg)

### 5. Multi-Agenten-Reaktionszeit unter Last

Lange Prompts frieren laufende Chats nicht ein: Ikarus unterbricht gestückelte Prefills zwischen den Schichten für laufende Decode-Anfragen. Parallel startende Subagenten mit demselben Systemprompt und Werkzeug-Schema teilen sich einen einzigen Prefill-Durchlauf.

![Multi-Agenten Reaktionszeit](assets/bench-latency-responsiveness.svg)

### 6. Intel Arc Pro B60 (24 GB) Benchmarks & Roofline

Nativer `BMG-G21`-AOT-Build (`IKARUS_AOT_DEVICE=bmg-g21`, 0 Register-Spills; vollständige Details, `v0.1.1`-Leistungsprofil und Roofline in **[`B60_BENCHMARKS.md`](B60_BENCHMARKS.md)**).
- **Gemessene B60-GDDR6-Roofline:** `456,0 GB/s` Spec · **`435,3 GB/s`** Read-Only-Median (**96,7 %** der Spec) · `196,61 TOPS` INT8 XMX.

| Qwen4-35B-A3B (`180 tok/s`) | Qwen3.8-Flash-Next (`93 tok/s`) | Mistral 5 Nano 95B (`41 tok/s`) |
|---|---|---|
| [![Qwen4-35B-A3B B60 Benchmark-Karte](assets/card-b60-qwen4.png)](assets/card-b60-qwen4.png) | [![Qwen3.8-Flash-Next B60 Benchmark-Karte](assets/card-b60-flash.png)](assets/card-b60-flash.png) | [![Mistral 5 Nano 95B B60 Benchmark-Karte](assets/card-b60-nano.png)](assets/card-b60-nano.png) |

| Modell (`v0.1.2`, B60 24 GB) | VRAM-Experten | JSON Copy | Structured JSON | Coding | Conversation | Prose | Prefill (14–18K / 32–41K) | 4 parallele Chats |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** (`W4=0, W8=0`, `VH-INT4`, `MTP K=6`) | **100 % resident** | **179,7** | **137,7** | **131,6** | **100,3** | **82,1** | 2.512 / 2.499 tok/s | **131,7 tok/s** |
| **Qwen3.8-Flash-Next**\* (`VH-INT4`, `MTP K=3`) | **162 / 512** | **93,4** | **54,7** | **48,8** | **43,3** | **43,9** | 1.495 / 1.977 tok/s | **67,9 tok/s** |
| **Mistral 5 Nano 95B**\* (`Index INT8`, `W=8`, `MTP K=3`) | **136 / 512** | **40,6** *(Peak 82,4)* | **36,7** | **36,2**\*\* | **36,6**\*\* | **34,2**\*\* | 1.511 / 1.686 tok/s | **56,2 tok/s** |

*\*Nur auf **PCIe 4.0 x4** gemessen (6,85 GB/s H2D über B760-PCH). Bei **PCIe 4.0 x8** werden Qwen3.8 Flash Next und Mistral 5 Nano ca. **+25–30 % schneller** erwartet.*  
*\*\*Bei Mistral 5 Nano auf B60 gingen in Coding, Conversation und Prose alle 1.024 Output-Token ins Reasoning (`content_len=0`); Flash Next B60 lieferte in 15/15 Läufen sichtbare Ausgabe.*

> **B60-Treiber-Hinweis:** Auf der Intel Arc Pro B60 `NEOReadDebugKeys=1` und `EnableRecoverablePageFaults=0` setzen — das verhindert Intel-Treiber-Hänger (`0x70000001`).

### 7. Geprüfter Dauerbetrieb (Langzeittests — 0 Fehler, 0 Hänger, 0 Restarts)

| GPU & Modell | Dauerbetrieb | Anfragen | Prompt- / Output-Token | Schnitt Decode / Prefill | Energie / Token | Fehler / Restarts |
|---|---:|---:|---|---:|---:|---:|
| **Arc Pro B70** (`Mistral 5 Nano`, `:8000`) | **27,42 h** | 5.145 | 350,94 Mio (89,0 % Cache-Hit) / 4,54 Mio | **140,3** / 4.069,8 tok/s | 1,97 J/Tok (2,49 kWh) | **0 / 0** |
| **Arc Pro B60** (`Qwen4 35B A3B`, `:8001`) | **17,45 h** | 1.442 | 6,47 Mio (44,5 % Cache-Hit) / 481K | **111,5** / 2.294,2 tok/s | 1,37 J/Tok (0,18 kWh) | **0 / 0** |

*Auf der B70 erreichte der Experten-Pool **92,50 % VRAM-Trefferquote** (285,2 TB gestreamt). Auf der B60 lief das KV-Tiering (`758×` Resize, `32×` Spill, `33×` RAM-Park, `34×` SSD-Park, `9×` Resume, `2×` Wake) parallel zu Desktop und BERT `:8002` komplett fehlerfrei.*

### 8. Geprüfte Qualität & Korrektheit

| Prüfreihe | Mistral 5 Nano | Qwen3.8 Flash Next | Qwen4 35B A3B | Anforderung |
|---|---:|---:|---:|---|
| **Langtext-Test (Retrieval & Rechnen)** | **20 / 20** (128K) | **20 / 20** (128K) | **25 / 28** (256K) | ≥ 82 % / ≥ 23 — **Bestanden** |
| **60 Werkzeugaufgaben (8 Clients zugleich)** | **60 / 60** | **56 / 60**\* | **58 / 60** | ≥ 55 — **Bestanden** |
| **2-Stufen-LM-Kopf (`MARGIN = 1,50`)** | 0 / 16.000 Top-64-Verluste | n/a | n/a | min. Puffer `0,408` — **Bestanden** |
| **Fused-260K-Indexer-Prüfsummen** | n/a | n/a | **1.922 / 1.922** gleich | 100 % bitgleich — **Bestanden** |
| **`vh_int4_fp16`-KV-Cache (`IKV4VH02`)** | n/a | **34 / 34** Top-1 (vs. 29/34) | **34 / 34** Top-1 (vs. 29/34) | Mean KL `−19,1 %`, Max KL `−51,2 %` — **Bestanden** |
| **Sicherheits- & Code-Review (24 Befunde)** | 24 / 24 geschlossen | 24 / 24 geschlossen | 24 / 24 geschlossen | **Bestanden** |

*\*Transparenz-Hinweis zu Flash Next: Erreichte `56/60` auf Bau `7b5bede` und `54/60` in einem Einzellauf auf `9dd674b` mit aktiven CPU-Workern. Ein 3-Arm-Determinismustest (50 Aufgaben/Arm) bewies `50/50` zeichengleiche Ausgaben zu `7b5bede` ohne CPU-Worker — keine Kernel-Regression; die Streuung stammt aus CPU-/GPU-Rundungsunterschieden (`2,9e-7` Median).*

---

<a id="architektur"></a>
## Architektur: 3-Ebenen-Speicher & Hybrid-Compute

![Ikarus 3-Ebenen-Speicher und Hybrid-Compute Architektur](assets/architecture-memory-tiers.svg)

- **Eigener Qwen4-GPU-Sprachfilter (`--langfix`, abschaltbar):** Unser eigener GPU-Sprachfilter v4 verhindert unerwünschte chinesische Zeicheneinstreuungen in anderssprachigen Antworten (geprüft auf Deutsch: von `7/80` auf **`0/80`** reduziert, ohne Tempoverlust und voll MTP-kompatibel; Tests für Französisch und Italienisch laufen aktuell). Der Filter ist komplett optional und jederzeit abschaltbar (`LANGFIX=` in `tools/serve-qwen4.sh` setzen oder `--langfix` weglassen).
- **Slot-Unabhängigkeit:** Kurze Prompts, Prefill-Schnitte und parallele Slots liefern dieselben Ergebnisse wie im Einzellauf.
- **Gehärteter HTTP-Server:** Segmentierte Tokenisierung verhindert Special-Token-Injection (`<|im_end|>` im User-Text wird nie zum Steuerzeichen), 60-s-Slowloris-Grenzen, 128-Verbindungen-Limit, 64-MiB-Chunked-Limit und geordnetes `SIGTERM`-Sichern auf SSD.
- **Live-Monitor ohne Abhängigkeiten:** Läuft unter `http://127.0.0.1:8000/` in **DE / EN / IT / FR** (`--lang`, `IKARUS_LANG` oder `Accept-Language`).

---

<a id="schnellstart"></a>
## Schnellstart

### Voraussetzungen (Linux `x86_64`)

- **GPU (Pflicht):** **Intel Arc Pro B70** oder **Intel Arc Pro B60** (Xe2 / Battlemage) mit aktiviertem **Resizable BAR (ReBAR)** und **Above 4G Decoding** im BIOS. *(Nur B70 und B60 werden unterstützt und getestet.)*
- **Nur Ausführen (fertiges Binary):** Linux-`xe`-Treiber, Intel Compute Runtime und `libze_loader` — **weder Rust noch `ocloc` noch Intel oneAPI nötig**.
- **Selbst bauen:** Rust (Edition 2024), Intel `ocloc`, Intel oneAPI DPC++-Compiler (`icpx`) und `libze-dev`.

### Bauen & Offline-Tests

```bash
./tools/check-build-env.sh
cargo build --release -p ikarus-server --bin ikarus-server
cargo test --workspace --lib
```

### Modell starten

```bash
# Mistral 5 Nano (95B MXFP4 · 128K · 8 Slots · MTP · Vision · 8 CPU-Worker)
SERVER=./target/release/ikarus-server \
MODEL=/pfad/zu/Mistral-5-Nano-95B-A7B-MXFP4-Q8_0-00001-of-00002.gguf \
./tools/serve-nano.sh 127.0.0.1:8000

# Qwen3.8 Flash Next (IQ3_XXS · 128K · 8 Slots · MTP · Vision · 8 CPU-Worker)
SERVER=./target/release/ikarus-server \
MODEL=/pfad/zu/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
./tools/serve-flash-next.sh 127.0.0.1:8000

# Qwen4 35B A3B (IQ3_XXS · 256K · 8 Slots · MTP K=6 · Vision · Fused Indexer)
# Mit LANGFIX= (leer) wird der eigene GPU-Sprachfilter abgeschaltet
SERVER=./target/release/ikarus-server \
IKARUS_INDEX_FUSED=1 IKARUS_INDEX_MIB=256 \
MODEL=/pfad/zu/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
./tools/serve-qwen4.sh 127.0.0.1:8000 --context 262144
```

Ausführliche Bauanleitung und Fehlerbehebung: [BUILDING.md](BUILDING.md).  
Vollständige direkte `ikarus-server`-Startkonfigurationen für alle drei Modelle sowie alle CLI-Flags und `IKARUS_*`-Umgebungsvariablen: **[FLAGS.md](FLAGS.md)**.

---

<a id="bekannte-grenzen"></a>
## Bekannte Grenzen (`v0.1.2`)

- **Plattform- & Hardware-Scope:** **Nur Linux (`x86_64`)** (Windows und macOS werden nicht unterstützt und sind nicht geplant) und ausschliesslich für **Intel Arc Pro B70** und **Intel Arc Pro B60** gebaut und getestet (nur diese Karten stehen zum Testen zur Verfügung; andere GPUs werden nicht unterstützt und sind nicht geplant).
- **Restabstand zur B70-Roofline:** ~1,2 ms/Schritt ausserhalb der GPU-Kernelzeiten und der Sprung von 4 auf 5 Zeilen (+2,4 ms) bei Qwen4 sind bekannte Optimierungsziele.
- **Datenschutz SSD-Cache:** Gecachte Gespräche unter `cache/` (Standard: Gespräche ≥ 16K Token, automatische Bereinigung nach 24 h / 50 GB) liegen als unverschlüsselte Tokenfolgen ab (nur für den eigenen Benutzer lesbar).

---

## Credits, Modelle & Lizenz

- **Lizenz:** Ikarus steht unter der [MIT License](LICENSE). Für Modellgewichte gelten die Lizenzen der jeweiligen Modellkarten.
- **Basismodelle:** [Mistral AI (`Mistral-5-Nano-95B-A7B`)](https://huggingface.co/mistralai/Mistral-5-Nano-95B-A7B) · [Qwen (`Qwen3.8-Flash-Next`)](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [Qwen (`Qwen4-35B-A3B`)](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- **Geprüfte GGUF-Quantisierungen:** [ISTA-DASLab (`Qwen4-35B-A3B-GSQ-RCO-GGUF`)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [ISTA-DASLab (`Qwen3.8-Flash-Next-GSQ-RCO-GGUF`)](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) · [roman220220 (`Mistral-5-Nano-95B-A7B` — **MXFP4** GGUF)](https://huggingface.co/roman220220/Mistral-5-Nano-95B-A7B-GGUF-jang-imatrix).
- **Format & Ökosystem:** [GGUF / ggml](https://github.com/ggml-org/llama.cpp).
- **Inspiration & Lernen:** Dank an **Strata**, **XeStrata**, **Basalt**, **Magnitude** und all die anderen Open-Source-Projekte, von denen ich auf diesem Weg lernen konnte.

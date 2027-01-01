<p align="center">
  <img src="assets/ikarus-banner.png" alt="Project: Ikarus — Rust + Xe2-AOT Inference Engine" width="100%">
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README.de.md">Deutsch</a> ·
  <strong>Français</strong> ·
  <a href="README.it.md">Italiano</a>
</p>

<h1 align="center">Project: Ikarus — <code>v0.1.2</code></h1>

<p align="center">
  <strong>Serveur d'inférence LLM écrit en Rust de zéro, conçu exclusivement pour les GPU Intel Arc Pro B70 &amp; B60</strong><br>
  Noyaux OpenCL &amp; ESIMD compilés AOT sur Level Zero · GGUF non modifiés · 8 slots simultanés · KV 4 bits · Persistance SSD
</p>

<p align="center">
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="B60_BENCHMARKS.md">Arc Pro B60</a> ·
  <a href="#pourquoi-ikarus">Pourquoi Ikarus</a> ·
  <a href="#historique">Historique</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#demarrage-rapide">Démarrage rapide</a> ·
  <a href="#limites">Limites</a>
</p>

---

## Qu'est-ce que Project: Ikarus ?

**Project: Ikarus** est un serveur d'inférence LLM en un seul binaire Rust (~69 Mo), conçu **exclusivement pour les cartes Intel Arc Pro B70 et Intel Arc Pro B60** (Intel Xe2 / Battlemage). Tous les noyaux OpenCL et ESIMD sont compilés **Ahead-of-Time (AOT)** directement dans l'exécutable — sans runtime Python, sans surcharge de framework, sans compilation JIT au démarrage et **sans re-quantification** de vos fichiers GGUF.

> **Périmètre plateforme & matériel :** Ikarus fonctionne **uniquement sous Linux (`x86_64`)** (Windows et macOS ne sont ni pris en charge ni prévus) et vise **uniquement les cartes Intel Arc Pro B70 et Intel Arc Pro B60**, car ce sont les seuls GPU dont je dispose pour développer et tester. Les deux cartes (**Intel Arc Pro B70 32 Go** et **Intel Arc Pro B60 24 Go**) sont mesurées et validées en fonctionnement continu (27,4 h sur B70, 17,5 h sur B60 — zéro erreur). Les autres GPU (NVIDIA, AMD, Apple Silicon, anciennes Intel Arc série A) ne sont ni pris en charge ni prévus.

Un seul binaire unifié (`v0.1.2`, 01/01/2027) sert trois architectures de modèles différentes — un modèle actif à la fois — via les API **OpenAI** et **Anthropic**, avec appels d'outils, vision, prédiction multi-tokens (MTP) et un **moniteur temps réel en 4 langues (DE / EN / IT / FR)** sans aucune dépendance externe.

<p align="center">
  <img src="assets/monitor-live.png" alt="Moniteur temps réel Ikarus avec Mistral 5 Nano sur Intel Arc Pro B70" width="100%"><br>
  <sub>Moniteur intégré sans dépendance (<code>http://127.0.0.1:8000/</code>, DE / EN / IT / FR) : Mistral 5 Nano (95B MXFP4) en charge réelle à 123,9 tok/s sur Intel Arc Pro B70 (222/230 W), 94,4 % de taux de succès du pool d'experts VRAM, 8 workers CPU et 41 conversations réparties entre VRAM, RAM et SSD NVMe.</sub>
</p>

| Modèle (Base) | Source GGUF vérifiée | Contexte / Slot | Slots | MTP | Démarrage | Fonctions actives |
|---|---|---:|---:|---:|---:|---|
| **[Mistral 5 Nano (95B)](https://huggingface.co/mistralai/Mistral-5-Nano-95B-A7B)** | [`MXFP4` (HF — native MXFP4 experts)](https://huggingface.co/roman220220/Mistral-5-Nano-95B-A7B-GGUF-jang-imatrix) | 128K | 8 | K=3 | 20 s | Vision, 8 workers CPU, profil d'experts, tête LM 2 étages |
| **[Qwen3.8 Flash Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)** | [`GSQ-RCO IQ3_XXS` (HF)](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) | 128K | 8 | K=3 | 15 s | Vision, 8 workers CPU, profil d'experts, PLE `O_DIRECT` |
| **[Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** | [`GSQ-RCO IQ3_XXS` (HF)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 256K | 8 | K=6 | 4 s | Vision, PLE `O_DIRECT`, filtre de langue GPU v4, Fused Indexer 256 Mio |

---

<a id="pourquoi-ikarus"></a>
## Pourquoi j'ai construit Project: Ikarus *(Note de l'auteur)*

> Ma formation initiale est en **métrologie et technique d'essai**. Mon premier PC était un **Sanyo MBC-555** (si vous savez ce que c'est, vous avez une bonne idée de mon âge). Ensuite, je suis passé à **l'imagerie médicale** — plus précisément la **radiographie et l'imagerie radiographique numérique**, puis la **tomographie numérique** — occupant des postes en R&D, gestion de produit et direction de département. Aujourd'hui, je consacre l'essentiel de mon temps aux **simulations de procédés**.
>
> Pourquoi construire mon propre moteur d'inférence aujourd'hui ? D'abord parce que, dans mon travail professionnel avec l'IA, celle-ci **doit impérativement tourner en local** — ne serait-ce que pour des raisons de protection des données et d'accords de confidentialité (NDA). Ensuite parce que je suis « économe » : je ne veux ni ne peux justifier les prix actuels des cartes RTX ou de la RAM DDR5, j'ai donc délibérément bâti une machine autour de cartes très abordables au moment de l'achat et de RAM DDR4 standard. Enfin parce que j'adore ce genre de défi technique — et que les outils dont nous disposons aujourd'hui permettent réellement de le relever.
>
> Tirer absolument tout ce que le matériel a dans le ventre est ce qui me motive. En chemin, on apprend aussi à connaître en profondeur les outils avec lesquels on travaille — Claude, Antigravity, Codex, Qwen Code, DeepSeek Harness, etc. — y compris leurs limites.

---

<a id="historique"></a>
## Historique de développement (Oct – Déc 2026)

Ikarus `v0.1.0-alpha` n'est pas apparu de nulle part en une semaine : c'est la **troisième tentative** sur Intel Arc Pro B70. Les deux projets précédents ont été **abandonnés** après avoir atteint des impasses architecturales :

| Tentative | Période | Résultat & Enseignement |
|---|---|---|
| **1. Aeolus** *(abandonné)* | Fin oct. 2026 | Première exploration moteur/serveur sur B70 (essais SYCL/oneMKL, premiers contrôles d'exactitude QSA & MTP). **Abandonné** car saturer Xe2 sans surcharge de framework exigeait un contrôle direct des noyaux AOT et de la mémoire. |
| **2. Ikarus v1 (`rc1.1.1`)** *(abandonné)* | Début–mi-déc. 2026 | Premier moteur Rust + Xe2-AOT (`bmg-g31`, `ocloc` + Level Zero) avec format propriétaire `.xe2pack`. A établi la roofline matérielle de la B70 (608 Go/s GDDR6, 576 Go/s mesurés sur la tête LM), le KV 4 bits et le PLE `O_DIRECT`. **Abandonné** à cause de la complexité des packs et des démarrages à froid de 136 s. |
| **3. Refonte Ikarus (`v0.1.0-alpha`)** | 18 – 26 déc. 2026 | Refonte complète en 13 crates Rust directement sur **GGUF non modifiés** dans un seul binaire ~69 Mo (démarrage 4–20 s) : Mistral 5 Nano + Flash Next + Qwen4, 8 slots, préemption du prefill par blocs (pauses jusqu'à 11,8× plus courtes), déduplication d'en-tête pour sous-agents (~3× plus rapide), 8 workers CPU, persistance SSD 3 niveaux (restauration 41–103 ms), Fused Indexer 260K (`43,67 s → 36,09 s`, 1 922/1 922 sommes de contrôle identiques), 24/24 correctifs de revue et moniteur 4 langues. |

---

<a id="benchmarks"></a>
## Benchmarks & Qualité vérifiée

Toutes les mesures sont des médianes côté client sur **Intel Arc Pro B70 (32 Go, 230 W)** sur le port 8000 (8 slots, KV 4 bits, paramètres d'échantillonnage des fiches modèles, MTP actif).

### Système de benchmark, OS & pile de pilotes Intel vérifiée

| Composant | Configuration vérifiée |
|---|---|
| **GPU** | Intel Arc Pro B70 (32 Go GDDR6, Xe2 / Battlemage G31, PCI `8086:e223`, 230 W — vérifiée) + Intel Arc Pro B60 (24 Go GDDR6, Xe2 / Battlemage G21, PCI `8086:e211`, PCIe 4.0 x4 — vérifiée) ; ReBAR + Above 4G activés |
| **CPU** | Intel Core i7-14700F (20 cœurs / 28 threads) |
| **Mémoire RAM** | 128 Go DDR4 (123 Gio utilisables) |
| **Carte mère** | MSI B760 GAMING PLUS WIFI DDR4 (`MS-7D98`) |
| **Stockage NVMe** | Samsung SSD 990 PRO 2 To + WD Blue SN5000 1 To (modèles GGUF, PLE `O_DIRECT` & cache KV SSD) |
| **OS & Noyau** | **Ubuntu 26.04.1 LTS** (`Resolute Raccoon`) · Linux **`7.3.0-10-generic`** (`x86_64`, pilote DRM `xe`) |
| **Intel Compute Runtime** | `libze-intel-gpu1` / `intel-opencl-icd` / `intel-ocloc` **`26.44.40734.8-0`** |
| **Intel Graphics Compiler (IGC)** | `intel-igc-core-2` / `intel-igc-opencl-2` **`2.43.9`** |
| **Level Zero & Firmware** | `libze1` / `libze-dev` **`1.28.2-2`** · `linux-firmware-intel-graphics` **`20260319.git217ca6e4-0ubuntu2.1`** |

> **Avertissement sur les pilotes :** Les versions antérieures d'Intel Compute Runtime, d'IGC, de Level Zero ou du pilote noyau Linux `xe` **peuvent contenir des bugs** sur Xe2 / Battlemage (blocages GPU, erreurs de compilation ou instabilités). Utilisez au moins la pile vérifiée ci-dessus (`26.44.40734.8-0` / IGC `2.43.9` / Linux `xe` `7.3+`) ou plus récente.

### 1. Cartes de benchmark `v0.1.2` (`8aa1eba`, B70, 01/01/2027)

| Qwen4-35B-A3B (`454 tok/s`) | Mistral 5 Nano 95B (`295 tok/s`) | Qwen3.8-Flash-Next (`207 tok/s`) |
|---|---|---|
| [![Qwen4-35B-A3B B70](assets/card-b70-qwen4.png)](assets/card-b70-qwen4.png) | [![Mistral 5 Nano 95B B70](assets/card-b70-nano.png)](assets/card-b70-nano.png) | [![Qwen3.8-Flash-Next B70](assets/card-b70-flash.png)](assets/card-b70-flash.png) |

*Note de transparence Mistral 5 Nano (B70 & B60) : sur Coding, Conversation et Prose, les 1 024 tokens de sortie ont été utilisés pour le raisonnement (`content_len=0`, indiqué `(reasoning)` sur les cartes).*

### 2. Aperçu du débit de sortie & d'entrée (`v0.1.2`, build `8aa1eba`)

![Débit de sortie Project: Ikarus v0.1.2 sur Intel Arc Pro B70](assets/bench-throughput.svg)

| Métrique (Médiane, tok/s) | Mistral 5 Nano (128K) | Qwen3.8 Flash Next (128K) | Qwen4 35B A3B (256K) |
|---|---:|---:|---:|
| **Prefill — 32K tokens** | 4 795 | 4 210 | 7 595 |
| **Prefill — 128K tokens** | 4 143 | 4 117 | 6 835 |
| **Decode — 1 client (DE / EN / Python)** | 111 / 122 / 121 | 87 / 98 / 108 | 169 / 178 / 237 |
| **Decode — 1 client après prompt 32K** | 126 | 85 | 162 |
| **Decode — 8 clients agrégés** | **221** | **194** | **406** |

### 3. Roofline système établie (Intel Arc Pro B70 · 32 Go)

Au lieu d'arguments marketing, Ikarus est évalué face aux limites physiques de l'**Intel Arc Pro B70** (`bmg-g31`, 608 Go/s GDDR6 théoriques, 183,5 TFLOPS FP16 / 366,9 TOPS INT8 DPAS). À une bande passante GEMV effective de **556 Go/s** (91,4 % du pic ; le noyau tête LM `Q6_K` d'Ikarus atteint **576 Go/s**, soit 94,7 % du pic), le point d'inflexion (*ridge point*) se situe à **~660 ops INT8/octet** — le décodage est strictement limité par la bande passante mémoire.

![Roofline système Intel Arc Pro B70](assets/bench-roofline-b70.svg)

### 4. Optimisation du Prefill 260K sur Qwen4

![Progression du Prefill 260K Qwen4](assets/bench-qwen4-prefill-260k.svg)

### 5. Réactivité multi-agents sous charge

![Réactivité multi-agents](assets/bench-latency-responsiveness.svg)

### 6. Intel Arc Pro B60 (24 Go) & Stabilité continue (27,4 h B70 / 17,5 h B60)

- **Cartes & benchmarks `v0.1.2` (`8aa1eba`) sur B60 ([`B60_BENCHMARKS.md`](B60_BENCHMARKS.md)) :** build AOT natif `IKARUS_AOT_DEVICE=bmg-g21`, GDDR6 mesurée à **435,3 Go/s** (96,7 % de 456 Go/s) :

| Qwen4-35B-A3B (`180 tok/s`) | Qwen3.8-Flash-Next (`93 tok/s`) | Mistral 5 Nano 95B (`41 tok/s`) |
|---|---|---|
| [![Qwen4-35B-A3B B60](assets/card-b60-qwen4.png)](assets/card-b60-qwen4.png) | [![Qwen3.8-Flash-Next B60](assets/card-b60-flash.png)](assets/card-b60-flash.png) | [![Mistral 5 Nano 95B B60](assets/card-b60-nano.png)](assets/card-b60-nano.png) |

  - **Qwen4-35B-A3B** (100 % VRAM, `VH-INT4`) : **179,7 tok/s** (JSON copy) · **131,7 tok/s** (4 chats)
  - **Qwen3.8-Flash-Next**\* (`162/512` VRAM, `VH-INT4`) : **93,4 tok/s** (JSON copy) · **67,9 tok/s** (4 chats)
  - **Mistral 5 Nano 95B**\* (`136/512` VRAM, `Index INT8`) : **40,6 tok/s** (pic 82,4) · **56,2 tok/s** (4 chats)
  - *\*Mesuré uniquement en **PCIe 4.0 x4** ; environ **+25–30 % plus rapide attendu en PCIe 4.0 x8**.*
  - **Stabilité pilote B60 :** utiliser `NEOReadDebugKeys=1` + `EnableRecoverablePageFaults=0` (supprime les blocages `0x70000001`).
- **Tests d'endurance (0 erreur, 0 blocage, 0 redémarrage) :**
  - **B70 (`Mistral 5 Nano`, `:8000`) :** **27,42 h** continues, 5 145 requêtes, 350,94 M tokens d'entrée (89,0 % cache hit), 4,54 M tokens de sortie, **140,3 tok/s** en moyenne, 1,97 J/token.
  - **B60 (`Qwen4 35B A3B`, `:8001`) :** **17,45 h** continues, 1 442 requêtes, 6,47 M tokens d'entrée, 481 K tokens de sortie, **111,5 tok/s** en moyenne, 1,37 J/token, KV-tiering complet (`32×` spill, `33×` RAM park, `34×` SSD park) sans erreur.

### 7. Qualité & Exactitude vérifiées

| Suite de vérification | Mistral 5 Nano | Qwen3.8 Flash Next | Qwen4 35B A3B | Exigence |
|---|---:|---:|---:|---|
| **Test long contexte** | **20 / 20** (128K) | **20 / 20** (128K) | **25 / 28** (256K) | ≥ 82 % / ≥ 23 — **Validé** |
| **60 tâches d'outils (8 clients)** | **60 / 60** | **56 / 60**\* | **58 / 60** | ≥ 55 — **Validé** |
| **Tête LM 2 étages (`MARGIN = 1,50`)** | 0 / 16 000 pertes top-64 | n/a | n/a | marge min. `0,408` — **Validé** |
| **Sommes de contrôle Fused 260K** | n/a | n/a | **1 922 / 1 922** égales | 100 % bit-exact — **Validé** |
| **Cache KV `vh_int4_fp16` (`IKV4VH02`)** | n/a | **34 / 34** Top-1 (vs 29/34) | **34 / 34** Top-1 (vs 29/34) | Mean KL `−19,1 %`, Max KL `−51,2 %` — **Validé** |
| **Revue sécurité & correction (24 points)** | 24 / 24 clos | 24 / 24 clos | 24 / 24 clos | **Validé** |

*\*Note de transparence Flash Next : `56/60` sur `7b5bede` et `54/60` sur un run isolé `9dd674b` avec workers CPU actifs. Un test de déterminisme à 3 bras (50 tâches/bras) a prouvé `50/50` sorties identiques au caractère près sans workers CPU (aucune régression ; variance due aux arrondis CPU/GPU, médiane `2,9e-7`).*

---

<a id="architecture"></a>
## Architecture : Mémoire 3 niveaux & Calcul hybride

![Architecture mémoire 3 niveaux Ikarus](assets/architecture-memory-tiers.svg)

- **Filtre de langue GPU dédié pour Qwen4 (`--langfix`, désactivable) :** Notre propre filtre de langue GPU v4 empêche les caractères chinois indésirables dans les réponses en d'autres langues (vérifié en allemand : ramené de `7/80` à **`0/80`** sans perte de vitesse et compatible MTP ; les tests pour le français et l'italien sont en cours). Il est entièrement optionnel et désactivable à tout moment (`LANGFIX=` dans `tools/serve-qwen4.sh` ou sans `--langfix`).

---

<a id="demarrage-rapide"></a>
## Démarrage rapide

- **GPU requis :** **Intel Arc Pro B70** ou **Intel Arc Pro B60** avec **Resizable BAR (ReBAR)** et **Above 4G Decoding** activés dans le BIOS (Linux `x86_64`, pilote `xe`, Intel Compute Runtime, `libze_loader`).
- **Compilation depuis les sources :** Rust 2024, `ocloc`, Intel oneAPI `icpx` — voir [BUILDING.md](BUILDING.md) pour la compilation et **[FLAGS.md](FLAGS.md)** pour les commandes complètes `ikarus-server` par modèle et la référence des flags (`--*` et `IKARUS_*`).

---

<a id="limites"></a>
## Limites connues (`v0.1.2`)

- **Périmètre plateforme & matériel :** **Linux (`x86_64`) uniquement** (Windows et macOS ne sont ni pris en charge ni prévus), conçu et testé uniquement pour **Intel Arc Pro B70** et **Intel Arc Pro B60** (seules cartes disponibles pour les tests ; les autres GPU ne sont ni pris en charge ni prévus).
- **Marge restante vers la roofline B70 :** ~1,2 ms/étape hors noyaux GPU et le saut de 4 à 5 lignes (+2,4 ms) sur Qwen4.
- **Confidentialité du cache SSD :** Les conversations dans `cache/` (par défaut ≥ 16K tokens, purgées après 24 h / 50 Go) sont stockées non chiffrées (lisibles uniquement par l'utilisateur propriétaire).

---

## Crédits, Modèles & Licence

- **Licence :** [MIT License](LICENSE). Les poids des modèles restent soumis aux licences de leurs cartes respectives.
- **Modèles de base :** [Mistral AI (`Mistral-5-Nano-95B-A7B`)](https://huggingface.co/mistralai/Mistral-5-Nano-95B-A7B) · [Qwen (`Qwen3.8-Flash-Next`)](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [Qwen (`Qwen4-35B-A3B`)](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- **Quantifications GGUF vérifiées :** [ISTA-DASLab (`Qwen4-35B-A3B-GSQ-RCO-GGUF`)](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [ISTA-DASLab (`Qwen3.8-Flash-Next-GSQ-RCO-GGUF`)](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) · [roman220220 (`Mistral-5-Nano-95B-A7B` — **MXFP4** GGUF)](https://huggingface.co/roman220220/Mistral-5-Nano-95B-A7B-GGUF-jang-imatrix).
- **Format :** [GGUF / ggml](https://github.com/ggml-org/llama.cpp).
- **Inspiration & Apprentissage :** Merci à **Strata**, **XeStrata**, **Basalt**, **Magnitude** et à tous les autres projets open source dont j'ai pu apprendre en chemin.

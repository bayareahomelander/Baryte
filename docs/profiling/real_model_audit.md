# Real-Model Diagnostic Audit: `OLMoE-1B-7B-0125-Instruct` (D1.6) & `Qwen3-30B-A3B` (D2.5)

> **Purpose:** Measure real BF16-trained Sparse-MoE weight/activation ranges, per-layer routing histograms, and Key/Value outlier geometry via memory-mapped layer-by-layer streaming before locking Phase 2–4 kernel accumulation paths, Phase 3 MoE scheduling crossover regimes, and Phase 4 KIVI-style INT4 KV layouts.  
> **Companion raw data:** [`olmoe_1b_7b_audit.json`](olmoe_1b_7b_audit.json) (all 16 layers' 64-expert routing histograms) and [`qwen3_30b_a3b_audit.json`](qwen3_30b_a3b_audit.json) (all 48 layers' 128-expert routing histograms & KV outlier telemetry for Phase 3 `D3.5` and Phase 4 `D4.4` replay).

---

## 1. Setup & Streaming Methodology

| Parameter | Value |
| :--- | :--- |
| **Checkpoint** | `allenai/OLMoE-1B-7B-0125-Instruct` (`olmoe`, 6.92B total / 1.3B active, BF16, 3 shards / 13.84 GB) |
| **Architecture** | `L = 16`, `H = 2048`, `16/16` MHA (`head_dim = 128`), full-width QK-Norm, `E = 64`, `top-8`, `norm_topk_prob = false`, `I_moe = 1024`, `V = 50304`, untied `lm_head` |
| **Hardware** | Local NVIDIA GeForce RTX 4050 Laptop GPU (`SM 8.9`, 6,140.5 MiB VRAM) |
| **Peak GPU VRAM** | **1,979.8 MiB** (< 33% of 6 GB local cap; 1 layer materialized on GPU at a time via mmap `safetensors`) |
| **Wall Time** | `76.7 s` (both chained BF16 and chained FP16 passes across all 16 layers + `embed_tokens` + `lm_head`) |
| **Prompt Corpus** | 12 prompts, **3,342 total tokens** (`wikitext`: 4 prompts / 854 tokens; `sharegpt`: 4 prompts / 956 tokens; `code`: 4 prompts / 1,532 tokens) |

### Reproduction Command
```powershell
$env:PYTHONPATH="python"
python python/tools/audit_real_model.py `
  --model-dir "<path-to-OLMoE-1B-7B-0125-Instruct>" `
  --output-json docs/profiling/olmoe_1b_7b_audit.json `
  --device cuda
```
*(Script is architecture-generic and supports `qwen3_moe` / `Qwen3-30B-A3B` on the 22 GB RTX 2080 Ti in `D2.5`.)*

---

## 2. Finding (a): Weight Safety & BF16 vs. FP16 Activation Peak Magnitudes

### Global Summary
- **Weight `BF16 -> FP16` safety:** `max |w| = 3.4375`, **`0` weights `> 65504`**, **`0` non-finite weights** across all 6.92B parameters. `24,097,401` tiny weights (`~0.35%`) fall in the FP16 subnormal/underflow range (`|w| < 2^-14`) and round under IEEE-754 RNE with absolute error `<= 2^-25` (`~2.98e-8`).
- **Activation dynamic range & overflow check:** Across all 16 layers × 14 sub-blocks × 3,342 tokens, **`0` overflows (`> 65504`)** and **`0` non-finite (`NaN`/`Inf`) activations** occurred in either BF16 or FP16. Global peaks are **`77.50` (BF16)** and **`78.06` (FP16)** — leaving **~840× headroom** below FP16 max finite (`65,504`).
- **End-to-end FP16 vs. BF16 next-token parity:** **`12 / 12` (100%) greedy next-token match** across all WikiText, ShareGPT, and Code prompts, with final next-token logit **`cosine_sim = 0.999455`** and **`KL(BF16 || FP16) = 0.00173`**.

### Global Sub-Block Peaks Across All 16 Layers

| Sub-Block | BF16 `max \|x\|` (Layer) | BF16 `p99.9` | BF16 `rms` (max layer) | FP16 `max \|x\|` (Layer) | FP16 `p99.9` | FP16 `rms` (max layer) | FP16 Non-Finite |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `embed_out` | 0.12 | 0.04 | 0.006 | 0.12 | 0.04 | 0.006 | 0 |
| `input_norm` | 3.38 (L15) | 1.23 | 0.174 | 3.37 (L15) | 1.23 | 0.174 | 0 |
| `q_proj` | 1.35 (L15) | 0.97 | 0.152 | 1.36 (L15) | 0.97 | 0.152 | 0 |
| `k_proj` | 1.98 (L09) | 0.84 | 0.131 | 1.98 (L09) | 0.84 | 0.131 | 0 |
| `v_proj` | 1.20 (L15) | 0.55 | 0.136 | 1.20 (L15) | 0.55 | 0.136 | 0 |
| `q_norm` | 17.88 (L00) | 10.12 | 1.249 | 17.95 (L00) | 10.11 | 1.249 | 0 |
| `k_norm` | 22.88 (L00) | 15.44 | 1.197 | 22.91 (L00) | 15.44 | 1.197 | 0 |
| `attn_out` | 0.72 (L15) | 0.31 | 0.043 | 0.72 (L15) | 0.31 | 0.043 | 0 |
| `o_proj` | 53.00 (L15) | 0.31 | 0.087 | 53.19 (L15) | 0.31 | 0.087 | 0 |
| `post_attn_residual` | **77.50** (L14) | 0.91 | 0.153 | **78.06** (L13) | 0.90 | 0.153 | 0 |
| `post_attn_norm` | 40.25 (L14) | 4.75 | 0.962 | 40.28 (L14) | 4.76 | 0.962 | 0 |
| `router_logits` | 9.81 (L15) | 8.56 | 3.198 | 9.93 (L15) | 8.54 | 3.198 | 0 |
| `moe_swiglu` | **59.00** (L01) | 14.94 | 0.672 | **59.28** (L01) | 14.86 | 0.673 | 0 |
| `moe_out` | 45.50 (L02) | 0.97 | 0.107 | 45.62 (L02) | 0.97 | 0.107 | 0 |
| `layer_out` | **77.50** (L13) | 1.27 | 0.179 | **78.06** (L12) | 1.28 | 0.179 | 0 |
| `final_norm_out` | 50.50 | 11.50 | 2.130 | 50.56 | 11.47 | 2.130 | 0 |
| `logits_out` | 27.50 | 10.56 | 3.656 | 27.45 | 10.60 | 3.651 | 0 |

### Per-Layer Activation Peaks, Chained FP16 vs. BF16 Drift & Router Agreement

| Layer | `max \|w\|` | FP16 `attn_res` max | FP16 `swiglu` max | FP16 `moe_out` max | BF16 `layer_out` (rms / max) | FP16 `layer_out` (rms / max) | Layer `cos_sim` | Max Token `rel_rmse` | Router Top-8 Overlap | Router Top-1 Match |
| :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| 00 | 1.758 | 0.19 | 4.77 | 0.33 | 0.007 / 0.44 | 0.007 / 0.44 | 0.999939 | 0.1232 | 99.57% | 99.31% |
| 01 | 1.922 | 0.28 | **59.28** | 6.36 | 0.011 / 6.59 | 0.011 / 6.55 | 0.999918 | 0.1256 | 99.40% | 99.49% |
| 02 | 2.609 | 6.54 | 46.91 | **45.62** | 0.065 / 51.50 | 0.065 / 51.56 | 0.999969 | 0.2143 | 99.35% | 99.19% |
| 03 | 2.766 | 51.56 | 9.50 | 8.38 | 0.076 / 59.75 | 0.076 / 59.88 | 0.999974 | 0.1808 | 99.36% | 99.40% |
| 04 | 2.297 | 59.88 | 41.47 | 6.99 | 0.077 / 60.50 | 0.077 / 60.56 | 0.999971 | 0.1966 | 99.41% | 99.04% |
| 05 | 2.406 | 60.56 | 17.41 | 0.14 | 0.078 / 60.50 | 0.078 / 60.56 | 0.999964 | 0.1949 | 99.32% | 98.83% |
| 06 | 2.594 | 60.56 | 30.78 | 1.39 | 0.079 / 60.75 | 0.079 / 60.94 | 0.999957 | 0.1954 | 99.38% | 98.59% |
| 07 | 2.375 | 60.94 | 20.27 | 0.26 | 0.079 / 60.75 | 0.080 / 60.97 | 0.999939 | 0.3703 | 99.26% | 98.50% |
| 08 | 2.953 | 60.97 | 15.84 | 11.43 | 0.086 / 64.50 | 0.086 / 64.56 | 0.999923 | 0.3110 | 99.34% | 98.80% |
| 09 | 2.625 | 64.56 | 25.64 | 19.05 | 0.099 / 72.00 | 0.099 / 72.25 | 0.999899 | 0.2197 | 99.31% | 98.29% |
| 10 | 2.922 | 72.25 | 25.11 | 16.38 | 0.109 / 76.00 | 0.110 / 76.50 | 0.999853 | 0.2402 | 99.14% | 98.44% |
| 11 | 2.547 | 76.50 | 31.22 | 24.09 | 0.120 / 77.50 | 0.120 / 78.00 | 0.999796 | 0.2084 | 99.19% | 98.68% |
| 12 | 3.000 | **78.06** | 27.53 | 0.82 | 0.131 / 77.50 | 0.131 / **78.06** | 0.999684 | 0.2664 | 99.12% | 98.80% |
| 13 | **3.438** | **78.06** | 33.12 | 1.12 | 0.147 / 77.50 | 0.147 / 78.00 | 0.999552 | 0.2708 | 99.12% | 98.44% |
| 14 | 2.703 | 78.00 | 36.72 | 5.72 | 0.166 / 74.00 | 0.166 / 74.50 | 0.999399 | 0.2428 | 98.98% | 98.59% |
| 15 | 2.453 | 21.31 | 50.28 | 7.85 | 0.179 / 20.50 | 0.179 / 20.75 | 0.998833 | 0.3640 | 98.87% | 98.14% |

**Key Observations:**
1. **FP16 execution is completely overflow-safe on `OLMoE-1B-7B`:** Even the largest quadratic SwiGLU spike (`59.28` at L01) and persistent residual-stream sink outlier (`51.5 -> 78.1` injected at L02 `moe_out = 45.62` and cancelled at L15 `o_proj = 53.19`) sit `~840×` below `65,504`. Standard FP16 activations with FP32 Tensor-Core/reduction accumulation require **no dynamic activation rescaling** for `OLMoE-1B-7B`.
2. **Router boundary flips explain worst-token BF16-vs-FP16 `rel_rmse`:** While whole-layer `cosine_sim` stays `0.9988–0.99997`, `max_token_rel_rmse` reaches `0.12–0.37` on isolated tokens whose 8th/9th router logits sit within 1 BF16 ULP (`0.43%–1.13%` top-8 flip rate between BF16 and FP16). This directly motivates `D2.5`'s router precision sensitivity study (FP32 vs. FP16 vs. W4 router gate).

---

## 3. Finding (b): Real Per-Layer Expert Routing Histograms & Skew Regimes

Across 3,342 tokens (`26,736` total expert assignments per layer; uniform mean = `417.75` tokens/expert):

| Layer | Busy / 64 (All) | Cold `<10%` Mean | Cold `<1%` Mean | Tallest Bucket (All) | Skew (All) | Gini | Norm. Entropy | WikiText Skew | ShareGPT Skew | Code Skew | `B=16` Med Busy / P95 Tall | `B=64` Med Busy / P95 Tall |
| :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 00 | 64 | 0 | 0 | 1,958 | 4.69× | 0.285 | 0.962 | 4.04× | 5.17× | 6.49× | 46 / 16 | 60 / 59 |
| 01 | 64 | 0 | 0 | 2,112 | 5.06× | 0.301 | 0.954 | 4.63× | 6.74× | 5.83× | 47 / 16 | 62 / 57 |
| 02 | 64 | 0 | 0 | 2,399 | 5.74× | 0.394 | 0.931 | 4.63× | 6.88× | 7.19× | 41 / 16 | 58 / 63 |
| 03 | 64 | 1 | 0 | 1,796 | 4.30× | 0.409 | 0.930 | 5.45× | 5.58× | 6.33× | 40 / 16 | 55 / 59 |
| 04 | 64 | 0 | 0 | 2,287 | 5.47× | 0.511 | 0.887 | 4.37× | 6.52× | 7.66× | 33 / 16 | 50 / 64 |
| 05 | 64 | 3 | 0 | 2,453 | 5.87× | 0.526 | 0.882 | 5.26× | 6.35× | **7.93×** | 32 / 16 | 49 / 64 |
| 06 | 64 | 4 | 0 | **2,459** | **5.89×** | **0.536** | **0.878** | 4.90× | 6.95× | 7.81× | 32 / 16 | 48 / 64 |
| 07 | 64 | 2 | 0 | 2,359 | 5.65× | 0.490 | 0.899 | 4.19× | 5.98× | 7.75× | 33 / 16 | 50 / 64 |
| 08 | 64 | 2 | 0 | 2,222 | 5.32× | 0.477 | 0.905 | 4.80× | 5.44× | 7.81× | 34 / 16 | 50 / 64 |
| 09 | 64 | 1 | 0 | 2,433 | 5.82× | 0.487 | 0.895 | 4.27× | 6.08× | 7.67× | 35 / 16 | 53 / 64 |
| 10 | 64 | 1 | 0 | 1,996 | 4.78× | 0.438 | 0.922 | 3.33× | 3.73× | 7.77× | 37 / 16 | 55 / 64 |
| 11 | 64 | 1 | **1** | 2,414 | 5.78× | 0.499 | 0.890 | 3.72× | 6.82× | 7.64× | 33 / 16 | 49 / 64 |
| 12 | 64 | 1 | 0 | 2,278 | 5.45× | 0.507 | 0.887 | 5.49× | 6.67× | 6.76× | 33 / 16 | 50 / 64 |
| 13 | 64 | 2 | 0 | 1,901 | 4.55× | 0.498 | 0.895 | 4.56× | 6.17× | 7.26× | 33 / 16 | 49 / 63 |
| 14 | 64 | 1 | 0 | 2,239 | 5.36× | 0.461 | 0.909 | 3.13× | **7.17×** | 6.05× | 35 / 16 | 47 / 63 |
| 15 | 64 | 4 | 0 | 2,201 | 5.27× | 0.470 | 0.904 | 5.37× | 6.78× | 6.37× | 34 / 16 | 48 / 61 |

### Batch-Size `B = 1..64` Real Routing Regimes (Averaged Across All 16 Layers)

| Batch Size `B` | Mean Busy Experts `/ 64` | Max-Layer P95 Busy `/ 64` | Mean Tallest Bucket | Avg P95 Tallest Bucket | Max-Layer P95 Tallest | Phase 3 Kernel Design Implication |
| :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **1** | 8.0 (12.5%) | 8 | 1.0 | 1.0 | 1 | Pure W4A16 GEMV (`m = 1`); padded GEMM wastes `8×` weight reads |
| **4** | 18.8 (29.4%) | 26 | 3.7 | 4.0 | 4 | Pure GEMV (`m <= 4`); `70.6%` idle experts |
| **8** | 27.2 (42.5%) | 38 | 7.1 | 8.0 | 8 | GEMV/GEMM boundary; hot experts hit `m = 8` while `57.5%` are idle |
| **16** | 36.3 (56.7%) | 51 | 13.9 | 16.0 | 16 | **Dual-regime sweet spot:** hot experts hit `m = 16` Tensor-Core tile while cold busy experts stay `m = 1..4` GEMV |
| **32** | 44.7 (69.8%) | 60 | 27.4 | 31.7 | 32 | Heavy tail (`m = 1..32`); **`D3.2` LPT tile sorting** required to avoid wave-quantization tail stalls |
| **64** | 51.0 (79.7%) | 64 | 53.8 | 62.6 | 64 | Even at `B = 64`, `20%` of experts are idle while hot experts process `~84–100%` of the batch (`64×64` padded GEMM wastes `~8×` compute) |

**Key Observations:**
1. **Severe domain-conditioned skew (`Code` approaches theoretical `8.0×` ceiling):** Because `top_k = 8` out of `E = 64`, the maximum possible `tallest / mean` skew is `8.0×` (an expert firing on 100% of tokens). On Code prompts, Layers 05–11 hit **`7.64×–7.93×`** (e.g., Layer 07 experts `17` and `2` fire on `1,484` and `1,482` of `1,532` code tokens = **96.9%**, while `3` experts fire `0` times; in Layer 15, **`8/64` experts fire `0` times on Code**).
2. **Cold-expert calibration vulnerability (`D2.5`):** Even across a mixed 3-domain corpus, `1–4` experts per layer receive `< 10%` of mean tokens (and Layer 11 has an expert `< 1%`); single-domain calibration leaves up to `12.5%` of experts completely unvisited (`0` tokens), validating the need for `D2.5`'s cold-expert calibration ablation.
3. **Dual-regime + LPT scheduling validated (`D3.2`–`D3.4`):** At realistic serving batch sizes (`B = 8..64`), a single MoE layer simultaneously contains empty experts (`m = 0`), GEMV-sized cold experts (`m = 1..4`), and Tensor-Core-sized hot experts (`m = 16..64`). Static uniform-tile or padded-batched dispatch leaves massive performance on the table.

---

## 4. Finding (c): Key vs. Value Channel-Wise & Token-Wise Outlier Geometry (Grounding `D4.4` KIVI KV)

Evaluated per sequence on the BF16 reference stream across all 12 prompts (`3,342` tokens), comparing **post-RoPE Keys** (the exact tensor stored in the KV cache), **pre-RoPE post-QK-Norm Keys**, and **Values** using asymmetric 4-bit (`0..15`) quantization:

| Layer | `K_post` Ch. RMS Ratio *(max/med)* | `K_post` Tok. RMS Ratio *(max/med)* | `K_post` Range *(Tok / Chan)* | `K_post` INT4 Rel-RMSE *(Chan / Tok)* | `K_post` INT4 Err *(Tok / Chan)* | `V` Ch. RMS Ratio | `V` Tok. RMS Ratio | `V` INT4 Rel-RMSE *(Chan / Tok)* | `V` INT4 Err *(Tok / Chan)* |
| :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: |
| 00 | *dead-med*† | 4.79× | 7.93× | 0.0517 / 0.2333 | **4.51×** | 13.07× | 2.15× | 0.0957 / 0.1806 | 1.89× |
| 01 | *dead-med*† | 2.11× | 4.28× | 0.0648 / 0.2067 | **3.19×** | 3.89× | 1.99× | 0.1117 / 0.1252 | 1.12× |
| 02 | *dead-med*† | 1.67× | 3.25× | 0.0693 / 0.1977 | **2.85×** | 2.40× | 1.77× | 0.1127 / **0.1108** | 0.98× |
| 03 | *dead-med*† | 1.95× | 2.34× | 0.0824 / 0.1780 | **2.16×** | 2.63× | 1.73× | 0.1069 / 0.1114 | 1.04× |
| 04 | *dead-med*† | 3.33× | 2.54× | 0.0765 / 0.1782 | **2.33×** | 1.95× | 1.97× | 0.1097 / **0.1055** | 0.96× |
| 05 | *dead-med*† | 1.60× | 2.15× | 0.0864 / 0.1689 | **1.96×** | 2.09× | 3.39× | 0.1179 / **0.1076** | 0.91× |
| 06 | *dead-med*† | 1.77× | 2.13× | 0.0840 / 0.1671 | **1.99×** | 2.43× | 3.53× | 0.1199 / **0.1115** | 0.93× |
| 07 | *dead-med*† | 1.48× | 2.17× | 0.0868 / 0.1646 | **1.90×** | 2.33× | 3.92× | 0.1229 / **0.1097** | 0.89× |
| 08 | **9.26×** | 1.41× | 2.16× | 0.0834 / 0.1820 | **2.18×** | 2.22× | 3.67× | 0.1236 / **0.1100** | 0.89× |
| 09 | **7.16×** | 1.42× | 1.97× | 0.0893 / 0.1631 | **1.83×** | 1.74× | 2.94× | 0.1168 / **0.1046** | 0.90× |
| 10 | **5.83×** | 1.49× | 1.73× | 0.0918 / 0.1490 | **1.62×** | 1.76× | 2.93× | 0.1184 / **0.1048** | 0.89× |
| 11 | **6.57×** | 1.40× | 1.81× | 0.0887 / 0.1504 | **1.69×** | 1.75× | 1.63× | 0.1057 / **0.1039** | 0.98× |
| 12 | **5.67×** | 1.46× | 1.76× | 0.0924 / 0.1484 | **1.61×** | 1.63× | 1.81× | 0.1069 / **0.1016** | 0.95× |
| 13 | **6.11×** | 1.57× | 1.84× | 0.0905 / 0.1619 | **1.79×** | 1.48× | 1.93× | 0.1129 / **0.1011** | 0.90× |
| 14 | **6.77×** | 1.57× | 1.91× | 0.0912 / 0.1607 | **1.76×** | 1.46× | 1.95× | 0.1103 / **0.1011** | 0.92× |
| 15 | **6.30×** | 1.50× | 1.79× | 0.0900 / 0.1486 | **1.65×** | 1.90× | 2.01× | 0.1086 / **0.1021** | 0.94× |
| **16-Layer Mean** | **6.71×** *(L08–15)* | **1.91×** | **2.61×** | **0.0824 / 0.1724** | **2.19×** | **2.80×** | **2.46×** | **0.1125 / 0.1120** | **1.01×** |

> † **Why Layers 00–07 show degenerate `max/median` channel ratios (`> 10^6`):** Direct weight inspection of `OLMoE-1B-7B`'s full-width `self_attn.k_norm.weight` reveals severe trained channel pruning in early layers: Layer 0 has **`1,496 / 2,048` (73.0%)** near-zero channels (`< 1e-4`, median `6.8e-12` in 14/16 heads), Layer 1 has `867 / 2,048` (7/16 heads), and Layer 7 has `178 / 2,048` (1/16 heads), whereas Layers 08–15 have `0/16` dead-median heads and clean `5.67×–9.26×` channel outlier ratios.

**Direct Implications for `D4.4` KIVI-Style Quantized KV Cache:**
1. **Per-channel Keys win in 16/16 layers by `1.61×–4.51×` (mean `2.19×` lower INT4 RMSE: `0.0824` vs. `0.1724`):** Even after RoPE rotation mixes channel pairs (`k_pre_rope` error ratio `2.75×` → `k_post_rope` error ratio `2.19×`), persistent channel-scale disparity (both pruned early-layer channels and `6–9×` deep-layer channel outliers) remains dominant. Naive per-token INT4 wastes nearly all 4-bit resolution on a handful of outlier channels.
2. **Per-token Values win in 13/16 layers (Layers 02 and 04–15, `0.89×–0.98×` error vs. per-channel):** Value tensors lack persistent channel outliers in deep layers (`V` channel ratio `1.46×–2.43×` vs. token ratio `1.63×–3.92×`), so online per-token INT4 quantization requires zero cross-token buffering while achieving equal or better accuracy (`0.1120` vs. `0.1125` mean rel-RMSE). Note that Layer 00 V exhibits mild channel skew (`1.89×`), making Layer 00 an interesting optional FP16/INT8 mixed-precision candidate during `D4.4` ablations.

---

## 5. Summary of Actionable Design Decisions Locked by This Audit

| Downstream Deliverable | Empirical Finding from `OLMoE-1B-7B` | Engineering Decision |
| :--- | :--- | :--- |
| **Phase 2 (`D2.1`–`D2.5`)** | `max \|w\| = 3.44`, `FP16 max \|x\| = 78.06` (`0` overflows); up to `8/64` experts receive `0` tokens on single-domain prompts; `0.4%–1.1%` router top-8 flip between BF16 and FP16 | Keep standard FP16 activations + FP32 accumulation (no dynamic activation rescaling needed for `OLMoE`); prioritize balanced multi-domain calibration and router-precision ablations in `D2.5`. |
| **Phase 3 (`D3.1`–`D3.5`)** | Real routing skew `4.3×–5.9×` mixed (`7.93×` Code); at `B=16..64`, hot experts hit `m=16..64` while cold experts stay `m=1..4` and `20–43%` stay empty | Directly validates dual-regime GEMV (`m<=4`) / Tensor-Core GEMM (`m>=8`) kernels and LPT tile sorting (`D3.2`–`D3.4`); replay `olmoe_1b_7b_audit.json` histograms in `D3.5`. |
| **Phase 4 (`D4.4`)** | Post-RoPE K per-channel INT4 cuts error **`2.19×`** (`1.61×–4.51×`) vs. per-token across all 16 layers; V per-token INT4 wins in 13/16 layers | Directly confirms **KIVI-style per-channel asymmetric INT4 Keys + per-token asymmetric INT4 Values** with an FP16 recent-token residual window. |

---

## 6. `Qwen3-30B-A3B` Streaming Diagnostic Audit (D2.5, RTX 2080 Ti)

### 6.1 Setup & Methodology

| Parameter | Value |
| :--- | :--- |
| **Checkpoint** | `Qwen/Qwen3-30B-A3B` (`qwen3_moe`, 30.5B total / 3.3B active, BF16, 16 shards / ~61 GB) |
| **Architecture** | `L = 48`, `H = 2048`, `32/4` GQA (`8:1`, `head_dim = 128`), per-head QK-Norm, `E = 128`, `top-8`, `norm_topk_prob = true`, `I_moe = 768`, `V = 151936`, untied `lm_head`, `rope_theta = 1e6` |
| **Hardware** | Remote modded NVIDIA GeForce RTX 2080 Ti (`SM 7.5`, 22,528 MiB VRAM, 14 GiB host RAM) |
| **Peak GPU VRAM / Time** | **5,948.3 MiB** (`175.4 s` wall time for both chained BF16 and chained FP16 passes across all 48 layers via mmap `safetensors`) |
| **Prompt Corpus** | Same 12 multi-domain prompts, **3,081 total tokens** (`wikitext`: 865; `sharegpt`: 926; `code`: 1,290) |

### 6.2 Weight Safety & BF16 vs. FP16 Activation Ranges (48 Layers)

- **Weight `BF16 -> FP16` safety:** `max |w| = 34.50` (`~10×` larger than `OLMoE-1B-7B`'s `3.44`), **`0` overflows (`> 65504`)**, **`0` non-finite weights**, `73,077,111` subnormals (`~0.24%` of 30.5B params).
- **Activation dynamic range & overflow safety:** Across all 48 layers × 14 sub-blocks × 3,081 tokens, **`0` overflows (`> 65504`)** and **`0` non-finite (`NaN`/`Inf`) activations** occurred in either BF16 or FP16. Global peaks reach **`1,192.0` (BF16, L42/L43)** and **`1,198.0` (FP16, L39/L40)** — `15.3×` higher than `OLMoE-1B-7B` (`78.06`), yet still **`54.7×` below FP16 max finite (`65,504`)**.
- **Notable sub-block peaks (FP16 across 48 layers):** `post_attn_residual = 1,198.0` (L40), `layer_out = 1,198.0` (L39), `o_proj = 717.0` (L47), `moe_out = 676.0` (L02), `moe_swiglu = 455.5` (L47), `post_attn_norm = 153.5` (L02), `k_norm = 152.25` (L03), `q_norm = 102.75` (L40), `router_logits = 16.55` (L45).
- **End-to-end 48-layer FP16 vs. BF16 parity:** **`12 / 12` (100%) greedy next-token match**, final next-token logit **`cosine_sim = 0.999347`**, **`KL(BF16 || FP16) = 0.00560`**.

### 6.3 Representative Layer Breakdown (48-Layer Span)

| Layer | `max \|w\|` | FP16 Peak `(Sub-Block)` | Layer `cos_sim` | Router Top-8 Overlap | Busy / 128 | Zero Experts | Cold `<10%` | Gini | Skew (All / W / S / C) | `K_post` INT4 Err *(Tok/Chan)* | `V` INT4 Err *(Tok/Chan)* |
| :---: | ---: | :---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: | ---: | ---: |
| 00 | 15.12 | 53.03 (`k_norm`) | 0.99997 | 99.37% | 124 | 4 | 8 | 0.286 | 2.90× / 7.3× / 3.1× / 4.3× | **6.30×** | 1.40× |
| 01 | 12.44 | 177.88 (`moe_swiglu`) | 0.99997 | 99.12% | 128 | 0 | 3 | 0.314 | 4.84× / 6.9× / 4.0× / 10.9× | **5.72×** | 1.06× |
| 02 | 4.91 | 783.00 (`layer_out`) | 0.99999 | 99.12% | 125 | 3 | 13 | 0.465 | 6.01× / 6.5× / 6.6× / 10.0× | **2.36×** | 1.08× |
| 07 | 9.25 | 1,195.0 (`post_attn_res`) | 0.99999 | 98.56% | 123 | 5 | 28 | 0.600 | 8.37× / 6.5× / 9.3× / 13.2× | **4.76×** | 0.97× |
| 15 | 3.20 | 1,195.0 (`post_attn_res`) | 0.99997 | 97.99% | 125 | 3 | 17 | 0.545 | 6.08× / 9.0× / 11.6× / 13.2× | **1.72×** | 0.94× |
| 23 | 4.66 | 1,195.0 (`post_attn_res`) | 0.99993 | 97.68% | 127 | 1 | 14 | 0.494 | 4.11× / 8.6× / 6.8× / 8.8× | **2.11×** | 0.81× |
| 31 | 9.56 | **1,198.0** (`post_attn_res`) | 0.99983 | 97.12% | 125 | 3 | 26 | 0.617 | 7.80× / 6.5× / 9.5× / 12.0× | **3.43×** | 1.06× |
| 39 | 3.08 | **1,198.0** (`post_attn_res`) | 0.99949 | 97.22% | 126 | 2 | 15 | 0.480 | 4.88× / 7.5× / 7.7× / 11.2× | **1.95×** | 0.96× |
| 46 | 4.47 | 1,189.0 (`post_attn_res`) | 0.99889 | 97.42% | 118 | **10** | 17 | 0.537 | 7.72× / 6.6× / 8.0× / **13.6×** | **2.58×** | 0.95× |
| 47 | 8.06 | 717.00 (`o_proj`) | 0.99867 | 97.84% | 119 | 9 | 14 | 0.477 | 3.62× / 6.7× / 7.9× / 7.5× | **2.94×** | 1.15× |

### 6.4 48-Layer Routing Regimes (`E = 128`, `top-8`) & KV Outlier Summary

| Batch Size `B` | Mean Busy Experts `/ 128` | Max-Layer P95 Busy `/ 128` | Mean Tallest Bucket | Avg P95 Tallest Bucket | Max-Layer P95 Tallest |
| :---: | ---: | ---: | ---: | ---: | ---: |
| **1** | 8.0 (6.2%) | 8 | 1.0 | 1.0 | 1 |
| **4** | 18.8 (14.7%) | 31 | 3.7 | 4.0 | 4 |
| **8** | 27.7 (21.6%) | 51 | 7.0 | 8.0 | 8 |
| **16** | 38.3 (30.0%) | 75 | 13.5 | 15.8 | 16 |
| **32** | 50.0 (39.1%) | 95 | 25.9 | 31.4 | 32 |
| **64** | 62.1 (48.5%) | 107 | 49.4 | 61.8 | 64 |

| Tensor (48-Layer Mean) | Ch. RMS Ratio *(max/med)* | Tok. RMS Ratio *(max/med)* | Per-Channel INT4 Rel-RMSE | Per-Token INT4 Rel-RMSE | Error Ratio *(Tok / Chan)* | Per-Channel Wins |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **`K` Pre-RoPE** | **17.27×** *(peak 193.4×)* | 1.24× | **0.0609** | 0.1880 | **3.48×** *(1.82×–11.66×)* | **48 / 48** |
| **`K` Post-RoPE** | **15.93×** | 1.24× | **0.0651** | 0.1877 | **3.23×** *(1.72×–11.43×)* | **48 / 48** |
| **`V` Value** | 3.00× *(peak 12.68×)* | 2.88× | 0.1184 | **0.1174** | **1.01×** *(0.69×–1.40×)* | 27 / 48 *(per-tok wins 21/48, lower global RMSE)* |

**Key `Qwen3-30B-A3B` Engineering Takeaways:**
1. **Even stronger routing sparsity than `OLMoE-1B-7B`:** With `128` fine-grained experts, over **51% of experts stay idle even at `B = 64`**, while hot experts routinely absorb `49–64` tokens (`9.21×` mixed skew, `13.6×` on Code out of `16×` theoretical max) and **`158` experts receive `0` tokens** across all 3,081 multi-domain tokens (`17.5` mean / `33` max cold `< 10%` experts per layer). This magnifies both the Phase 3 persistent LPT grouped-MoE speedup (`D3.2`–`D3.5`) and cold-expert calibration risk (`D2.5`).
2. **Even stronger Key channel-wise outliers (`3.23×` vs. `2.19×` on `OLMoE`):** Per-channel INT4 Keys beat per-token INT4 in **48 / 48 layers** by `1.72×–11.43×` (`mean 3.23×` post-RoPE), while per-token INT4 Values match or beat per-channel (`0.1174` vs. `0.1184`). This locks `D4.4` KIVI-style KV cache quantization across both target architectures.
3. **FP16 headroom remains safe (`54.7×`), but monitor residual peaks:** `Qwen3-30B-A3B`'s `1,198.0` residual sink (`o_proj = 717`, `moe_swiglu = 455.5`) confirms why Baryte accumulates all `RMSNorm`, `QK-Norm`, `SwiGLU`, `mma.sync`, and MoE scatter reductions in **FP32**.

# End-to-End W4A16 Execution & MoE Quantization Sensitivity Study (D2.5)

> **Purpose:** Verify pure C++20/CUDA end-to-end W4A16 execution across both target architectures (`OLMoE-1B-7B` locally in `< 4.5 GB` VRAM on RTX 4050 `SM 8.9`, and full 30.5B `Qwen3-30B-A3B` in `22 GB` VRAM on modded RTX 2080 Ti `SM 7.5`), and conduct a rigorous three-ablation MoE quantization science study on WikiText-2 (`cold_expert`, `router`, `mixed_precision`).  
> **Companion raw artifacts:** [`olmoe_moe_quant_study.json`](olmoe_moe_quant_study.json) (`121 KB`), [`qwen3_30b_a3b_audit.json`](qwen3_30b_a3b_audit.json) (`1.05 MB`), and [`real_model_audit.md`](real_model_audit.md) (§6 `Qwen3-30B-A3B` 48-layer audit).

---

## 1. Executive Summary & Actionable Engineering Conclusions

1. **Both target Sparse-MoE checkpoints run end-to-end in pure C++20/CUDA W4A16 with `100%` greedy parity vs. dequantized-FP16 Python reference and `0` overflows:**
   - **Full `OLMoE-1B-7B` (6.92B) on local 6 GB RTX 4050 (`SM 8.9`):** `3.62–3.65 GiB` allocated (`3.71–3.75 GiB` live GPU VRAM delta, well under the `4.5 GB` cap), **`65.9–78.6 tok/s`** autoregressive decode, `cos = 1.000000`, `max_token_rel_rmse = 1.04e-3–1.18e-3`, `KL = 3.8e-6–6.0e-6`, `100%` (`8/8`) exact greedy match.
   - **Full `Qwen3-30B-A3B` (30.5B) on 22 GB RTX 2080 Ti (`SM 7.5`):** `15.65 GiB` weights / **`16.28 GiB`** live peak VRAM (leaving `5.7 GiB` free for KV cache), **`70.6–72.7 tok/s`** autoregressive decode (still using Phase 2 per-expert dispatch before Phase 3 persistent MoE), `cos = 0.999956`, `KL = 4.41e-4`, `100%` (`8/8`) exact greedy match across all 48 layers.
2. **Cold-expert calibration exhibits two distinct failure modes (Ablation 1):**
   - **AWQ low-sample collapse (`1–7` tokens):** Under narrow single-domain calibration (`512` tokens), the `50` low-sample experts (`1..7` tokens) suffer a **`+15.2%` output RMSE spike (`0.1785` vs. `0.1550` zero-token RTN fallback and `0.1488` warm experts)**. Multi-domain balanced calibration (`4,096` tokens, `min = 64` tokens/expert, `0` low-sample experts) eliminates this collapse (`0.1477`, Cold bucket `0.1568 -> 0.1503`, lowest W4 KL `0.1365`, highest top-1 agreement `83.60%`).
   - **GPTQ fine-grained MoE Hessian double-descent collapse (`N_expert < K`):** Standard dense-LLM GPTQ damping (`damp = 0.01`) fails dramatically when MoE routing fractures `4,096` tokens into `~500` tokens/expert (`N / K ≈ 0.25–0.50` for `K = 2,048`), pushing experts onto the empirical Hessian interpolation peak (`PPL = 16.27` vs. RTN `15.53`; Layer 2 `ev_rmse = 0.1118` at `N_expert = 1,024` vs. RTN `0.0815`). Using a **shared pre-router Hessian `H_ln2` (`N = 32,768`, `damp = 0.10`)** cures the rank deficiency and beats RTN cleanly (`ev_rmse = 0.0759`, `-6.9%`).
3. **Never quantize MoE routers to INT4 (Ablation 2):** Keeping routers in **FP16** costs only **`4.0 MiB` (`0.11%`)** on `OLMoE-1B-7B` (`24 MiB` / `0.15%` on `Qwen3-30B-A3B`) and matches FP32 within **`0.01%`** local top-8 flip rate (`+0.006 PPL`). Quantizing routers to `W4A16_SYM` flips **`5.8%–6.7%`** of top-8 slots (**`43%–48%` of tokens get at least one wrong expert**, `16.4%–18.0%` rank-1 flips) for `+0.20–0.22 PPL` penalty while saving `< 0.08%` VRAM.
4. **Attention precision dominates mixed-precision ROI by `13×–46×` (Ablation 3):** Because attention projections (`qkv_proj`/`o_proj`) are shared by 100% of tokens yet hold `< 6%` of total MoE weights, keeping only attention in **W8-g128 (`+127 MiB`, `+3.4%`)** or **FP16 (`+379 MiB`, `+10.2%`)** recovers **`53.5%` of total W4 PPL loss** (`+0.7265 -> +0.3379`) and **`40.5%` of KL divergence** (`0.1541 -> 0.0917`). Upgrading attention to FP16 is deployable immediately via `--fp16-modules embed_tokens,lm_head,router,self_attn` and verified locally on `OLMoE-1B-7B` in **`4.02 GiB`** (`< 4.5 GB`).

---

## 2. End-to-End W4A16 Execution & Cross-Architecture Verification

### 2.1 Real-Model Execution Matrix (`baryte_generate`, Pure C++20/CUDA)

| Model & Hardware | Quant Config (`baryte_w4a16_v1`) | Weights (MiB) | KV + RoPE + Arena (MiB) | Total Alloc (GiB) | Live Peak VRAM | Prefill (ms) | Decode (tok/s) | Non-Finite | C++ vs. Py Dequant Parity (`cos` / `rel_rmse` / `KL` / Greedy) |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :--- |
| **`OLMoE-1B-7B`** *(RTX 4050 `SM 8.9`, 6 GB)* | `rtn_sym` (`w4a16_sym`) | 3,697.3 | 8.4 + 2.0 + 0.9 | **3.62** | **3,804 MiB** *(Δ)* | 182.3–190.9 | **77.1–78.6** | `0` | `1.000000` / `1.18e-3` / `3.83e-6` / **`100%` (8/8)** |
| **`OLMoE-1B-7B`** *(RTX 4050 `SM 8.9`, 6 GB)* | `awq_local` (`w4a16_asym`) | 3,722.3 | 8.4 + 2.0 + 0.9 | **3.65** | **3,835 MiB** *(Δ)* | 205.4–333.0 | **65.9–71.5** | `0` | `1.000000` / `1.04e-3` / `6.00e-6` / **`100%` (8/8)** |
| **`OLMoE-1B-7B`** *(RTX 4050 `SM 8.9`, 6 GB)* | `rtn_asym` + **`attn_fp16`** | 4,101.3 | 8.4 + 2.0 + 0.9 | **4.02** | **< 4.35 GB** | — | **59.5** | `0` | `1.000000` / `1.26e-3` / `7.70e-6` / **`100%` (8/8)** |
| **`OLMoE-1B-7B`** *(RTX 2080 Ti `SM 7.5`, 22 GB)* | `awq_local` (`w4a16_asym`) | 3,722.3 | 8.4 + 2.0 + 0.9 | **3.65** | **< 4.3 GB** | — | — | `0` | `0.999999` / `2.58e-3` / `1.10e-5` / **`100%` (8/8)** |
| **`Qwen3-30B-A3B`** *(RTX 2080 Ti `SM 7.5`, 22 GB)* | `rtn_asym` (`w4a16_asym`, 9 shards) | 16,024.3 | 8.4 + 20.0 + 2.5 | **15.68** | **16,670 MiB** *(16.28 GiB)* | 201.3–233.8 | **70.6–72.7** | `0` | `0.999956` / `1.83e-2`† / `4.41e-4` / **`100%` (8/8)** |

> **Notes:**
> - Local Windows `nvidia-smi` delta (`Δ`) subtracts idle desktop/WDDM baseline (~764–1,375 MiB) to isolate Baryte's GPU memory footprint (`3,796–3,835 MiB` = `3.98–4.02 GB < 4.5 GB`). On the dedicated Linux RTX 2080 Ti host, live peak is raw `nvidia-smi` total (`16,670 MiB` out of `22,528 MiB`, including ~615 MiB CUDA/cuBLAS context).
> - † On 48-layer `Qwen3-30B-A3B`, `max_token_rel_rmse = 0.0183` reflects FP16 rounding across 48 chained MoE layers (128 experts, activation peaks `~1,289`) vs. PyTorch SDPA/cuBLAS FP16 reference; logit cosine similarity remains `0.999956`, continuation PPL agrees within `0.50%` (`1.7740` vs. `1.7830`), and all `8/8` autoregressive greedy tokens match identically.
> - **Host RAM compliance on the RTX 2080 Ti host (`14 GiB` RAM):** Streaming shard flushing in `python/tools/quantize_w4a16.py --max-shard-size-gb 2.0` quantized the 61 GB BF16 `Qwen3-30B-A3B` checkpoint into 9 W4A16 shards (`15.65 GiB`) in `112.4 s` at `peak_vram = 2,078 MiB` and `peak_rss = 5.45 GiB`; `baryte_generate` loaded all 9 mmap'd shards to GPU in `8.1–10.3 s`.

### 2.2 Sample Coherent W4A16 Generation Outputs (`temperature = 0.0`)

- **`OLMoE-1B-7B` (`awq_local`, RTX 4050, 48 tokens):**
  - *Prompt:* `"Neutron stars are the collapsed cores of massive supergiant stars. They are known for"`
  - *Output:* `" their extremely strong magnetic fields and rapid rotation.\n\nThe magnetic field of a neutron star is so strong that it can accelerate charged particles to nearly the speed of light, creating beams of radiation that can be detected as pulses whenever the beam points"`
- **`Qwen3-30B-A3B` (`rtn_asym`, RTX 2080 Ti, 64 tokens):**
  - *Prompt:* `"Neutron stars are the collapsed cores of massive supergiant stars. They are known for"`
  - *Output:* `" their extreme density, with a mass comparable to the Sun compressed into a sphere about 20 kilometers in diameter. These stars are also known for their strong magnetic fields and rapid rotation, which can result in the emission of beams of electromagnetic radiation, making them detectable as pulsars. However, the recent discovery of a"`

### 2.3 Real `Qwen3-30B-A3B` Streaming Audit Highlights (RTX 2080 Ti)

Full 48-layer tables are recorded in [`real_model_audit.md` §6](real_model_audit.md#6-qwen3-30b-a3b-streaming-diagnostic-audit-d25-rtx-2080-ti) and [`qwen3_30b_a3b_audit.json`](qwen3_30b_a3b_audit.json):
- **FP16 activation safety:** `max |w| = 34.5` (`0` weight overflows); `FP16 max |x| = 1,198.0` (`0` non-finite across 48 layers × 3,081 multi-domain tokens; `54.7×` below `65,504`); `12/12` BF16-vs-FP16 greedy match (`cos = 0.999347`, `KL = 5.60e-3`).
- **Extreme 128-expert routing sparsity & skew:** Mean Gini `0.524` (peak `0.640`), tallest/mean skew `6.32×` mean / `9.21×` peak (`13.6×` on Code out of `16×` max), **`158` zero-token experts** across 48 layers (up to `10/128` in Layer 46), and **`17.5` mean / `33` max cold `< 10%` experts per layer**. Even at `B = 64`, `51.5%` of experts remain idle while hot experts absorb `49–64` tokens.
- **KV outlier geometry (`D4.4` KIVI grounding):** Per-channel asymmetric INT4 Keys beat per-token INT4 in **48 / 48 layers** by **`3.23×` mean / `11.43×` peak post-RoPE** (`3.48×` / `11.66×` pre-RoPE; `K` channel RMS ratio `15.93×` vs. token RMS ratio `1.24×`), while per-token INT4 Values match or beat per-channel (`0.1174` vs. `0.1184`, ratio `1.01×`).

---

## 3. MoE Quantization Sensitivity Study Methodology (`OLMoE-1B-7B`)

| Parameter | Configuration |
| :--- | :--- |
| **Model** | `allenai/OLMoE-1B-7B-0125-Instruct` (`L = 16`, `H = 2048`, `I_moe = 1024`, `E = 64`, `top_k = 8`, `1,024` total expert slots) |
| **Evaluation Set** | WikiText-2 (`wikitext-2-raw-v1`, `test` split): **64 non-overlapping chunks × 512 tokens = `32,768` tokens** (`32,704` next-token predictions) |
| **Metrics** | Exact FP64 perplexity $\text{PPL} = \exp(\text{mean NLL})$, exact FP64 mean per-token $\mathrm{KL}(P_{\text{FP16}} \parallel P_{\text{quant}})$, next-token top-1 agreement vs. FP16, per-bucket expert output relative RMSE, routing flip rates, and exact `baryte_w4a16_v1` / W8 / FP16 weight MiB |
| **Calibration Sets (Ablation 1)** | **`standard`:** `4 × 128 = 512` tokens from WikiText-2 `train` prefix (narrow single-domain). **`balanced`:** `32 × 128 = 4,096` tokens selected via greedy vocabulary-coverage maximization across strided WikiText-2 `train` articles + multi-domain `wikitext`/`sharegpt`/`code` prompts. |
| **Hardware & Runtime** | RTX 2080 Ti (`SM 7.5`), layer-by-layer streaming multi-variant engine: **Peak VRAM `4,616.4 MiB`**, **Wall Time `559.7 s`** for all 3 ablations + C++ cross-check |

### Reproducible Commands

```bash
# 1. Stream-quantize OLMoE-1B-7B into canonical baryte_w4a16_v1 (fits in < 1 GB VRAM)
python python/tools/quantize_w4a16.py \
  --input-dir "$OLMOE_DIR" \
  --output-dir "$AWQ_DIR" \
  --method awq_local --calib-seq-len 64 --calib-batch-size 4 \
  --max-shard-size-gb 2.0 --device cuda

# 2. Run all 3 MoE quantization sensitivity ablations + C++ baryte_generate cross-check
python python/eval/moe_quant_study.py \
  --model-dir "$OLMOE_DIR" \
  --dataset wikitext2 --ablations all \
  --eval-seq-len 512 --max-eval-seqs 64 \
  --calib-seq-len 128 --standard-calib-seqs 4 --balanced-calib-seqs 32 \
  --microbatch-size 8 \
  --verify-baryte-checkpoint "$AWQ_DIR" \
  --baryte-bin build/baryte_generate \
  --output-json docs/profiling/olmoe_moe_quant_study.json

# 3. Quantize and run 30.5B Qwen3-30B-A3B on 22 GB RTX 2080 Ti (<= 5.5 GiB host RAM)
python python/tools/quantize_w4a16.py \
  --input-dir "$QWEN3_DIR" --output-dir "$QWEN3_W4_DIR" \
  --method rtn_asym --max-shard-size-gb 2.0 --device cuda
python python/tools/tokenize_bridge.py run \
  --model-dir "$QWEN3_W4_DIR" --tokenizer "$QWEN3_DIR" \
  --text "Neutron stars are the collapsed cores of massive supergiant stars. They are known for" \
  --max-new-tokens 64 --temperature 0.0 --telemetry --json
```

---

## 4. Ablation 1 — Cold-Expert Calibration Collapse

### 4.1 Calibration Expert Coverage (`1,024` Expert Slots Across 16 Layers)

| Calibration Set | Total Tokens | Zero-Token Experts (`N=0`) | Low-Sample Experts (`N<8`) | Min / Median / Max Tokens/Expert | Mean Gini | Norm. Entropy |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| **`standard`** *(narrow prefix)* | 512 | **6 / 1,024** (`0.6%`) | **56 / 1,024** (`5.5%`) | `0 / 56.0 / 430` | `0.3772` | `0.9382` |
| **`balanced`** *(multi-domain diverse)* | 4,096 | **0 / 1,024** (`0.0%`) | **0 / 1,024** (`0.0%`) | `64 / 486.5 / 2,026` | `0.2270` | `0.9793` |

### 4.2 End-to-End WikiText-2 PPL, KL, and Per-Bucket Expert Output Rel-RMSE

Experts in each layer are partitioned by FP16 eval routing frequency into **Hot** (top 25%), **Mid** (middle 50%), and **Cold** (bottom 25%). All W4 methods use `group_size = 128`, `desc_act = False`, with FP16 embeddings, norms, router, and `lm_head`.

| Variant | Calibration | PPL | ΔPPL vs. FP16 | KL vs. FP16 | Top-1 Agree | Hot Rel-RMSE | Mid Rel-RMSE | Cold Rel-RMSE | RTN Fallbacks |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`fp16_ref`** | `none` | **14.7465** | `+0.0000` | `0.00000` | `100.00%` | — | — | — | 0 |
| `rtn_sym` | `none` | 15.5312 | `+0.7847` | 0.20012 | 79.49% | 0.1781 | 0.1824 | 0.1832 | 0 |
| `rtn_asym` | `none` | **15.4730** | **`+0.7265`** | 0.15405 | 82.07% | 0.1504 | 0.1540 | 0.1548 | 0 |
| `awq_asym_standard` | `standard` | 15.5039 | `+0.7574` | 0.14037 | 83.09% | 0.1463 | 0.1504 | **0.1568** *(↑)* | 6 |
| `awq_asym_balanced` | `balanced` | 15.5508 | `+0.8042` | **0.13649** | **83.60%** | **0.1447** | **0.1488** | **0.1503** | 0 |
| `gptq_sym_standard` | `standard` | 16.1267 | `+1.3802` | 0.24338 | 77.99% | 0.2049 | 0.1989 | 0.1856 | 6 |
| `gptq_sym_balanced` | `balanced` | 16.2739 | `+1.5274` | 0.26134 | 76.80% | 0.2415 | 0.2407 | 0.2273 | 0 |
| `gptq_asym_standard` | `standard` | 15.9591 | `+1.2126` | 0.18411 | 80.38% | 0.1724 | 0.1674 | 0.1568 | 6 |
| `gptq_asym_balanced` | `balanced` | 15.8042 | `+1.0577` | 0.19532 | 80.37% | 0.2021 | 0.2021 | 0.1919 | 0 |

### 4.3 Coverage-Conditioned Collapse Analysis (`calib_zero` vs. `calib_low_lt8` vs. `calib_warm_ge8`)

| Variant | `calib_zero` (`N = 0`, RTN Fallback) Out / Weight RMSE | `calib_low_lt8` (`1 <= N < 8`) Out / Weight RMSE | `calib_warm_ge8` (`N >= 8`) Out / Weight RMSE |
| :--- | :---: | :---: | :---: |
| **`awq_asym_standard`** | `0.1550` / `0.1017` | **`0.1785` (+15.2%) / `0.1123`** | `0.1488` / `0.1024` |
| **`awq_asym_balanced`** | *(0 experts)* | *(0 experts)* | **`0.1477` / `0.1019`** |
| **`gptq_sym_standard`** | `0.1843` / `0.1186` | `0.1874` / `0.1203` | `0.1991` / `0.1370` |
| **`gptq_sym_balanced`** | *(0 experts)* | *(0 experts)* | `0.2386` / `0.1815` |
| **`gptq_asym_standard`** | `0.1542` / `0.1013` | `0.1594` / `0.1028` | `0.1676` / `0.1166` |
| **`gptq_asym_balanced`** | *(0 experts)* | *(0 experts)* | `0.2002` / `0.1541` |

### 4.4 Root-Cause Investigation: Why Per-Expert GPTQ Collapsed While AWQ Improved

Two striking empirical findings emerge directly from Tables 4.2 and 4.3:

1. **AWQ (`O(K)` 1D scales) suffers low-sample collapse on `1..7`-token experts, cured by balanced calibration:**
   - Under `standard` calibration, experts receiving `0` tokens fall back cleanly to RTN (`0.1550`), whereas the `50` experts receiving **`1..7` tokens** fit per-channel AWQ scales `s_down` to a handful of unrepresentative activations, spiking output error by **`+15.2%`** (`0.1785` vs. `0.1550` RTN, dragging the overall Cold bucket to `0.1568` — worse than uncalibrated `rtn_asym` at `0.1548`).
   - Switching to `balanced` calibration eliminates every zero/low-sample expert (`min = 64` tokens), cutting Cold-bucket error from `0.1568 -> 0.1503`, lowering logit KL by **`-11.4%` vs. RTN (`0.1365` vs. `0.1541`)**, and reaching the highest top-1 token agreement (`83.60%`) of any W4 method.
   - *Honest caveat:* `awq_asym_balanced` achieves slightly higher WikiText-2 PPL (`15.55`) than uncalibrated `rtn_asym` (`15.47`) despite beating RTN on KL (`0.1365` vs. `0.1541`), top-1 agreement (`83.60%` vs. `82.07%`), and all three expert RMSE buckets — because `balanced` calibration intentionally mixes ShareGPT and Code prompts to cover cold experts, shifting channel scales slightly away from pure Wikipedia prose.

2. **Per-expert GPTQ (`O(K^2)` Hessian) suffers severe double-descent overfitting when `0 < N_expert < K`:**
   - Surprisingly, `gptq_sym_balanced` (`486.5` median tokens/expert, `PPL = 16.27`, `Hot = 0.2415`) performed **worse** than both `gptq_sym_standard` (`56` median tokens, `PPL = 16.13`) and `rtn_sym` (`PPL = 15.53`).
   - A controlled follow-up sweep on real `OLMoE-1B-7B` Layer 2 hot expert `e = 7` (`gate_proj`, `K = 2,048`, WikiText-2 `train` vs. `test`) pinpoints the exact mathematical cause — **empirical Hessian double descent around `N_expert / K ≈ 0.5–1.0`**:

| Layer 2 Expert `e = 7` (`K = 2,048`) | `N_expert` | `N / K` | `damp` | Calib Rel-RMSE | Eval Rel-RMSE | vs. RTN (`0.0815`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `rtn_sym` *(no calibration)* | — | — | — | — | **0.0815** | baseline |
| Per-expert GPTQ | 64 | `0.03` | `0.01` | 0.0089 | 0.0861 | `+5.6%` worse |
| Per-expert GPTQ | 512 | `0.25` | `0.01` | 0.0214 | 0.1032 | `+26.6%` worse |
| Per-expert GPTQ *(double-descent peak)* | **1,024** | **`0.50`** | `0.01` | 0.0318 | **0.1118** | **`+37.2%` worse** |
| Per-expert GPTQ | 2,048 | `1.00` | `0.01` | 0.0438 | 0.1097 | `+34.6%` worse |
| Per-expert GPTQ | 4,096 | `2.00` | `0.01` | 0.0548 | 0.0931 | `+14.2%` worse |
| Per-expert GPTQ *(stronger damping)* | 4,514 | `2.20` | `0.10` | 0.0565 | 0.0832 | `+2.1%` worse |
| **Shared pre-router `H_ln2` GPTQ** | **32,768** | **`16.0`** | `0.01` | — | **0.0768** | **`-5.8%` better** |
| **Shared pre-router `H_ln2` GPTQ** | **32,768** | **`16.0`** | **`0.10`** | — | **0.0759** | **`-6.9%` better** |

   - **Takeaway:** Dense-LLM GPTQ recipes (`4k` tokens, `damp = 0.01`) break on fine-grained MoEs (`E = 64–128`) because routing starves each expert to `N_expert < K`, turning `H^{-1}` into a high-variance null-space amplifier. Production MoE GPTQ requires either (a) **`>= 32k–128k` calibration tokens** so every expert crosses `N_expert >> K`, (b) **shared pre-router Hessian `H_ln2`** for `gate_proj`/`up_proj` plus strong rank-adaptive damping (`damp >= 0.1–1.0` when `N < K`), or (c) **`1D` activation-aware scaling (AWQ)** with a minimum token guard (`N < 16 -> RTN fallback`).

---

## 5. Ablation 2 — Router Precision Sensitivity

Evaluated on both an **FP16 body** (isolating pure routing error) and a **W4A16-asym body** (measuring interaction with quantized experts). Router weights across all 16 layers of `OLMoE-1B-7B` total only **`4.0 MiB` FP16** (`0.11%` of the `3,722 MiB` W4 model).

| Body Precision | Router Precision | Router Size (MiB) | Local Top-8 Slot Flip | Local Any-Flip (Tokens) | E2E Top-8 Slot Flip | E2E Any-Flip (Tokens) | Local Rank-1 Flip | Local Jaccard | PPL | KL vs. FP16 | Top-1 Agree |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp16` | **`fp32`** | 8.0 | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `1.0000` | **14.7405** | `0.00090` | 99.15% |
| `fp16` | **`fp16`** *(Baryte default)* | **4.0** | **`0.01%`** | **`0.07%`** | `0.15%` | `1.19%` | **`0.05%`** | **`0.9998`** | **14.7465** | **`0.00000`** | 100.00% |
| `fp16` | `w4_asym` | 1.2 | `4.37%` | `33.25%` | `5.12%` | `38.17%` | `12.40%` | `0.9231` | 14.9261 | `0.04912` | 89.55% |
| `fp16` | `w4_sym` | 1.1 | `5.81%` | `42.81%` | `6.60%` | `47.42%` | `16.40%` | `0.8983` | 14.9426 | `0.07480` | 87.15% |
| `w4_asym` | **`fp32`** | 8.0 | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `1.0000` | 15.4710 | `0.15416` | 82.13% |
| `w4_asym` | **`fp16`** *(Baryte default)* | **4.0** | **`0.01%`** | **`0.08%`** | `0.16%` | `1.28%` | **`0.05%`** | **`0.9998`** | **15.4730** | **`0.15405`** | **82.07%** |
| `w4_asym` | `w4_asym` | 1.2 | `4.43%` | `33.66%` | `5.22%` | `38.85%` | `12.40%` | `0.9221` | 15.5700 | `0.17876` | 80.57% |
| `w4_asym` | `w4_sym` | 1.1 | `5.89%` | `43.28%` | `6.71%` | `48.07%` | `16.47%` | `0.8971` | 15.6930 | `0.20033` | 79.58% |

**Key Findings:**
- **FP16 router + FP32 softmax/top-k is indistinguishable from FP32:** Only `0.01%` of local top-8 slots flip (`0.05%` rank-1, Jaccard `0.9998`, `ΔPPL = +0.002–0.006`). There is no justification for FP32 router weights.
- **W4 routers destroy routing fidelity for negligible memory savings:** Quantizing the router to `W4A16_SYM` saves just **`2.9 MiB` (`0.08%`)** yet causes **`42.8%–48.1%` of tokens per layer to select at least one wrong expert** (`16.4%–18.0%` rank-1 flips), adding **`+0.20–0.22 PPL`** and **`+0.046–0.075 KL`**. Even `W4A16_ASYM` flips **`33%–39%`** of tokens. Baryte therefore locks `"router"` in `fp16_modules` by default (while preserving W4 router execution in `TransformerLayer` for ablation testing).

---

## 6. Ablation 3 — Mixed-Precision Layer Sensitivity

All upgrades are measured against the **`all_w4_asym`** deployment baseline (`3,722.25 MiB`: W4A16-asym attention + W4A16-asym experts, with FP16 embeddings, norms, router, and `lm_head`). W8 uses symmetric INT8 `group_size = 128` (`w8_g128`).

| Configuration | Weight VRAM (MiB) | ΔMiB vs. W4 | Overhead % | PPL | ΔPPL vs. FP16 | KL vs. FP16 | Top-1 Agree | PPL Recovery / `+100 MiB` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fp16_ref` | 13,197.25 | +9,475.00 | +254.55% | **14.7465** | `+0.0000` | `0.00000` | 100.00% | 0.0077 |
| `all_w4_sym` | 3,697.25 | -25.00 | -0.67% | 15.5312 | `+0.7847` | 0.20012 | 79.49% | — |
| **`all_w4_asym`** *(Baseline)* | **3,722.25** | `+0.00` | `+0.00%` | 15.4730 | `+0.7265` | 0.15405 | 82.07% | — |
| **`attn_w8`** *(All `qkv`+`o` W8)* | **3,849.25** | **`+127.00`** | **`+3.41%`** | **15.0844** | **`+0.3379`** | **0.09215** | **85.86%** | **`0.3060`** *(Best ROI!)* |
| **`attn_fp16`** *(All `qkv`+`o` FP16)* | **4,101.25** | **`+379.00`** | **`+10.18%`** | **15.0866** | **`+0.3401`** | **0.09172** | **85.78%** | **`0.1019`** *(Deployable now)* |
| `layer0_w8` *(L0 attn + experts W8)* | 3,920.69 | +198.44 | +5.33% | 15.4270 | `+0.6805` | 0.14610 | 82.50% | 0.0232 |
| `last_layer_w8` *(L15 attn + experts W8)* | 3,920.69 | +198.44 | +5.33% | 15.4331 | `+0.6866` | 0.14867 | 82.37% | 0.0201 |
| `layer0_fp16` *(L0 attn + experts FP16)* | 4,314.44 | +592.19 | +15.91% | 15.4347 | `+0.6882` | 0.14588 | 82.70% | 0.0065 |
| `last_layer_fp16` *(L15 attn + experts FP16)* | 4,314.44 | +592.19 | +15.91% | 15.4329 | `+0.6864` | 0.14860 | 82.39% | 0.0068 |
| `first_last_fp16` *(L0 + L15 FP16)* | 4,906.63 | +1,184.38 | +31.82% | 15.3870 | `+0.6405` | 0.14036 | 83.05% | 0.0073 |
| `hot_experts_w8` *(Top 12.5% experts W8)* | 4,103.25 | +381.00 | +10.24% | 15.4478 | `+0.7013` | 0.13370 | 83.06% | 0.0066 |
| `hot_experts_fp16` *(Top 12.5% experts FP16)* | 4,859.25 | +1,137.00 | +30.55% | 15.4468 | `+0.7003` | 0.13361 | 83.20% | 0.0023 |
| `cold_experts_fp16` *(Bot 12.5% experts FP16)* | 4,859.25 | +1,137.00 | +30.55% | 15.4907 | `+0.7442` | 0.14842 | 82.42% | -0.0016 |

**Key Findings:**
1. **Attention projections are the overwhelming mixed-precision lever in Sparse-MoE models:**
   - Upgrading **only** `qkv_proj` + `o_proj` to **W8-g128 (`attn_w8`)** recovers **`53.5%` of total FP16 PPL** (`ΔPPL: +0.7265 -> +0.3379`) and **`40.2%` of KL divergence** (`0.1541 -> 0.0922`) for just **`+127 MiB` (`+3.41%` VRAM)** — yielding **`0.3060 PPL / +100 MiB`** (**`13×` more efficient than Layer 0 W8** and **`46×` more efficient than hottest experts W8**!).
   - Upgrading attention to **FP16 (`attn_fp16`)** achieves identical quality (`+0.3401 ΔPPL`, `0.0917 KL`, `85.78%` top-1 agreement) at `+379 MiB` (`+10.18%`), requires zero new W8 kernels, and runs today in Baryte at **`4.02 GiB`** locally on `OLMoE-1B-7B` (`59.5 tok/s`) and **`~16.1 GiB`** on `Qwen3-30B-A3B`.
2. **W8 matches FP16 quality at `1/3` the VRAM delta across every module:** Compare `attn_w8` (`15.0844`) vs. `attn_fp16` (`15.0866`), `layer0_w8` (`15.4270`) vs. `layer0_fp16` (`15.4347`), `last_layer_w8` (`15.4331`) vs. `last_layer_fp16` (`15.4329`), and `hot_experts_w8` (`15.4478`) vs. `hot_experts_fp16` (`15.4468`).
3. **Hot experts beat cold experts when spending VRAM on MLP precision:** Upgrading the hottest 12.5% of experts cuts KL by `-13.3%` (`0.1541 -> 0.1336`), whereas upgrading the coldest 12.5% yields only `-3.7%` KL (`0.1484`) and noisy PPL (`+0.018`) for the exact same `+1,137 MiB`.

---

## 7. Honest Limitations & Downstream Engineering Roadmap

- **Phase 2 naive per-expert MoE dispatch overhead:** Although `baryte_generate` already reaches `77–78 tok/s` (`OLMoE-1B-7B` on RTX 4050) and `71–73 tok/s` (`Qwen3-30B-A3B` on RTX 2080 Ti) at `B = 1`, each MoE layer still executes a D2H routing host-sync + 8–128 sequential kernel launches per layer (`3` launches/active expert). **Phase 3 (`D3.1`–`D3.4`)** eliminates all host syncs and per-expert launches via the 4-stage persistent grouped-MoE pipeline using our already-verified `interleaved_gate_up` layout.
- **No W8A16 kernel in Phase 2:** `attn_w8` (`+3.4%` VRAM) is simulated in dequantized FP16 in `moe_quant_study.py`; in production today, Baryte deploys `attn_fp16` (`+10.2%` VRAM on `OLMoE`, `+2.8%` on `Qwen3-30B-A3B`) via existing cuBLAS FP16 mixed-precision wiring (`--fp16-modules embed_tokens,lm_head,router,self_attn`).
- **WikiText-2 calibration domain shift:** Multi-domain `balanced` calibration eliminated AWQ's `+15.2%` cold-expert collapse and minimized KL (`0.1365`) and top-1 disagreement (`83.60%`), while trading `+0.078` WikiText-2 PPL vs. uncalibrated `rtn_asym` (`15.55` vs. `15.47`). Domain-matched calibration with a `min_tokens >= 16` RTN fallback guard is recommended when optimizing strictly for a single target domain.
- **Per-expert GPTQ requires large calibration budgets or shared Hessians:** As demonstrated in §4.4, naive per-expert GPTQ with `damp = 0.01` should **not** be run on fine-grained MoEs (`E >= 64`) when `N_expert < K`.

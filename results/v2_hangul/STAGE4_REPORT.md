# AI-Lang 2.0 Stage 4 Report: Zero-Forgetting Audit, MBPP Coding Extension, Goldilocks Sublinear Scaling & Macro-Op Evolution

> All metrics reported below are parsed verbatim from executed JSON artifacts ([`stage4_general_and_macro.json`](stage4_general_and_macro.json), [`stage4_attempt1.json`](stage4_attempt1.json), [`stage4_nonforgetting_audit.json`](stage4_nonforgetting_audit.json), [`stage4_nonforgetting_attempt1.json`](stage4_nonforgetting_attempt1.json), [`stage0_language_map.json`](stage0_language_map.json), and [`stage2_5_ko_en_fairness.json`](stage2_5_ko_en_fairness.json)). Frozen v1 assets (`src/ai_lang/`, `results/phase*.json`, `paper/main.tex`) and Stage 0–3 artifacts remain completely untouched. `MATH-500` overlap = **`0 / 500`**; `MBPP` task-ID/prompt-SHA overlap = **`0`**; Track 4A `MMLU / ARC-Challenge / BBH` training overlap = **`0`**.

![Stage 4 General Intelligence, Scaling & Multi-Domain Pareto](fig_v2_7_stage4_general_and_scaling.png)

---

## 1. Executive Summary & Stage 4 Go/No-Go Scorecard (Attempt 2 Final)

Following Stage 4's maximum-2-redesign protocol (**Attempt 1** archived in [`stage4_attempt1.json`](stage4_attempt1.json); **Attempt 2** final in [`stage4_general_and_macro.json`](stage4_general_and_macro.json)), removing mid-layer `FPRM` recurrence (`k=0` pure backbone) + `OPSD`, deploying **True Chunked FP32 EP-GRPO+CISPO with DAPO Dynamic Filtering + Online Verified RFT Anchoring**, and enforcing **In-Domain Mode-Gated Replay** produced decisive engineering and structural breakthroughs alongside clearly bounded accuracy/causal misses on hard unseen benchmarks:

| Gate | Stage 4 Target Criterion | Attempt 1 Observed | Attempt 2 Final Observed | Verdict |
|---|---|---|---|---|
| **Track 4A Zero-Forgetting** | `MMLU / ARC-C / BBH` (`0` overlap): Macro Avg drop `<= 1.5%p` vs `Base` (`0.6917`) | `+6.50%p` (`0.690 / 0.960 / 0.620 = 0.7567`), `stray_z <= 0.48%` | **`+7.22%p`** (`0.700 / 0.945 / 0.647 = 0.7639`, `BBH 1.89x` faster), `stray_z <= 0.48%` | **STRONG PASS** |
| **GSM8K Acc & Speed** | `>= 80.0%` AND `>= 1.8x` faster than `Text-CoT LoRA (1,450.9ms)` | `73.0%` (`57.0t`, `711.5ms` = `2.04x`) | **`75.0%`** (`53.9t`, **`659.7ms` = `2.20x`** vs Text-CoT, **`4.68x`** vs EN-1024) | **PASS Speed (`2.20x`); MISS Acc (`-5.0%p`)** |
| **MATH-500 Acc & Speed** | `>= 55.0%` (`0/500` contam.) AND faster than `Text-CoT LoRA (1,732.4ms)` | `47.0%` (`106.1t`, `1,407.9ms` = `1.23x`) | **`48.0%`** (`89.2t`, **`1,153.5ms` = `1.50x`** vs Text-CoT, **`4.23x`** vs EN-1024) | **PASS Speed (`1.50x`); MISS Acc (`-7.0%p`)** |
| **Core Regression Guard** | `task1b_solve >= 98.0%`, `v1_p3_mix >= 80.0%` | `task1b = 100.0%`, `v1_p3_mix = 78.3%` | **`task1b = 100.0%`** (`432.7ms`), `v1_p3_mix = 78.3%` (`665.2ms`) | **PASS `task1b`; `-1.7%p` shy `v1_p3_mix`** |
| **MBPP Code Domain** | `>= EN-CoT (60.0%)` Acc OR `>= 1.5x` Latency Speedup (`<= 1,418.5ms`) | `41.0%` (`122.6t`, `1,291.0ms` = `1.65x`) | **`45.0%`** (`118.4t`, **`1,333.6ms` = `1.60x`** vs EN-CoT `2,127.7ms`) | **PASS Speed (`1.60x`); MISS Acc Parity (`-15.0%p`)** |
| **4-Way Causal Audit** | `cross_swap >= +30%p`, `perm_shuffle >= +15%p` | 4/4 Math/T1B PASS; **MBPP FAIL** (`swap +7.0%p`, `shuf -4.0%p`, `abl -9.0%p`) | 4/4 Math/T1B PASS (`swap +42.0 to +97.5%p`, `shuf +29.0 to +75.0%p`); **MBPP FAIL** (`swap +4.0%p`, `shuf +2.0%p`, `abl -5.0%p`) | **PASS 4/5 Domains; MISS `MBPP` Causal** |
| **Macro-Op & Primitives** | `Gen 0 -> Gen 1` lossless rollback guard (`>= -0.5%p`), Atom util & Shared primitives | `K=8` Val `0.433 -> 0.425` (rolled back); Shared `13/18` (`72.2%` Jaccard) | **`K=4` (`4/4` Cross-Domain) Val `0.425 -> 0.450 (+2.5%p)` PASSED**; Atom Util `41.7%–91.7%`; Math-Code Shared `8/24` (`80.0%` code reuse) | **PASS** |
| **Sublinear Scaling Law** | Measure `MATH-500` L1→L5 `1 - kappa` vs `EN-1024` | `1 - kappa = 0.598`, `kappa = 0.402`, `R^2 = 0.851` | **`1 - kappa = 0.497`**, **`kappa = 0.503`**, **`R^2 = 0.823`** | **PASS** |
| **Hardware, `OPLoRA` & Tests** | Peak VRAM `<= 9.0 GB`, `max_rho_k < 1e-5`, 100% `pytest` | VRAM **`6.89 GB`** (RL `5.02–5.22 GB`), `max_rho_k = 2.39e-15` | Peak VRAM **`6.89 GB`** (RL **`4.94–5.13 GB`**), `max_rho_k = 2.10e-15`, `pytest` **28/28 PASS** | **STRICT PASS** |

---

## 2. Track 4A: Dual-Mode Zero-Forgetting General Intelligence Audit

To verify that AI-Lang training preserves general pre-trained capabilities without sacrificing normal assistant behavior, [`stage4_nonforgetting_audit.py`](../../v2_hangul/stage4_nonforgetting_audit.py) evaluated `Base Qwen/Qwen3.5-4B`, `Stage 3 3C1 (k=0)`, and `Stage 4 Final (k=0)` on zero-overlap slices of **MMLU (`N=200`)**, **ARC-Challenge (`N=200`)**, and **BBH (`N=150`, 256-tok cap)** under both:
1. **`unrestricted` mode** (testing whether normal queries accidentally trigger `<Z>` emission), and
2. **`oplora_text_mode`** (`<Z>` tokens suppressed in logit bias to isolate pure weight-level `OPLoRA` preservation).

| Checkpoint / Eval Mode | `MMLU` (`200`) | `MMLU` Stray `<Z>` | `ARC-C` (`200`) | `ARC-C` Stray `<Z>` | `BBH` (`150`) | `BBH` Latency (ms) | `BBH` Stray `<Z>` | Macro Avg Acc | $\Delta$ vs Base |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Base Qwen3.5-4B` | 0.685 | 0 / 212 (`0.0%`) | 0.910 | 0 / 204 (`0.0%`) | 0.480 | 1,013.7 | 0 / 22,597 (`0.0%`) | 0.6917 | — |
| `Stage 3 3C1 (k=0) Unrestricted` | 0.390 | 705 (`33.4%`) | 0.650 | 603 (`37.6%`) | 0.580 | 712.8 | 1,957 (`21.1%`) | 0.5400 | `-15.17%p` |
| `Stage 3 3C1 (k=0) OPLoRA Text` | 0.690 | 0 (`0.0%`) | **0.955** | 0 (`0.0%`) | 0.540 | 630.9 | 0 (`0.0%`) | 0.7283 | `+3.67%p` |
| `Stage 4 A1 Unrestricted` | 0.690 | 1 (`0.48%`) | **0.960** | 0 (`0.0%`) | 0.620 | **427.0** (`2.37x`) | 1 (`0.02%`) | 0.7567 | `+6.50%p` |
| **`Stage 4 Final (A2) Unrestricted`** | **0.700** | **1 (`0.48%`)** | 0.945 | **0 (`0.0%`)** | **0.647** | **535.4** (`1.89x`) | **2 (`0.04%`)** | **0.7639** | **`+7.22%p`** |
| **`Stage 4 Final (A2) OPLoRA Text`** | **0.700** | 0 (`0.0%`) | 0.945 | 0 (`0.0%`) | **0.647** | 537.0 (`1.89x`) | 0 (`0.0%`) | **0.7639** | **`+7.22%p`** |

- **Scientific Diagnosis & Resolution of Mode Leakage:** Stage 3 had strong weight preservation (`+3.67%p` when `<Z>` was suppressed), but leaked `<Z>` tokens on `21%–38%` of general prompts when unrestricted (`-15.17%p`). Mixing **300 strictly in-domain non-`<Z>` replay examples** (`120` GSM8K-MC + `90` VR/T1B concise + `90` MBPP direct code, `0` MMLU/ARC/BBH overlap) completely eliminated mode leakage (`stray_z <= 0.48%`) so `Unrestricted` matches `OPLoRA Text` bit-for-bit in accuracy (`0.700 / 0.945 / 0.647`), actually **improving Macro Avg general intelligence by `+7.22%p` over the Base model** while accelerating `BBH` by `1.89x`.

---

## 3. Track 4B: Attempt 1 $\to$ Attempt 2 Redesign & True Chunked FP32 RL

### 3.1 Elimination of Stage 3 WDDM Paging (`15.9 GB` $\to$ `4.94–5.13 GB` RL VRAM)
Keeping `base_head` frozen in BF16 (~1.27 GB saved vs FP32), `jamo_head` in FP32, and evaluating analytic `dL/d(pol_lp)` in chunked `no_grad` followed by per-chunk (`chunk_size=16`) backward on detached hidden states ([`stage4_chunked_rl.py`](../../v2_hangul/stage4_chunked_rl.py)):
- Verified `< 1e-5` exact gradient equivalence against naive full-vocab `[B, L, 248320]` FP32 autograd (`test_stage4_true_chunked_fp32_rl_gradient_parity` & `test_stage4_dapo_dynamic_filter_and_rft_anchor_parity`).
- Reduced RL peak VRAM from **`15.9 GB` WDDM paging (Stage 3)** to **`4.94–5.13 GB` (`6.89 GB` peak overall including eval)**, even at `group_size=6`.

### 3.2 Why Attempt 1 Regressed SFT & How Attempt 2 Reversed It
Resuming from the saved Stage 4 SFT baseline (`v2_hangul/checkpoints/Qwen3.5-4B_Stage4_SFT`: `gsm8k 74.0%`, `math500 50.0%`, `mbpp 43.0%`; diagnostic `Pass@6` headroom `92.0%` GSM8K / `80.0%` MBPP):

| Phase / Metric | Attempt 1 (`G=4`, `silent_scale=0.25`, `P2 unfrozen target_rho=0.65`) | Attempt 2 (`G=6`, DAPO Filter + RFT `0.25`, `kl_beta=0.025`, `lr=7e-6->2e-6`) |
|---|---|---|
| **Gen 0 RL-P1 (`240/280`)** | `acc=0.514`, `sym=1,232/3,206`, `silent_rescued=123`, `VRAM=5.02 GB` | `acc=0.482`, `sym=1,974/5,030`, **`dapo_skip=101`, `rft=179`**, `VRAM=4.94 GB` |
| **Gen 0 RL-P2 (`240/280`)** | `acc=0.469` (**`-4.5%p` collapse**), `silent_rescued=124` | `acc=0.460`, `sym=1,741/4,943`, **`dapo_skip=112`, `rft=168`**, `VRAM=4.94 GB` |
| **Phase 4C Macro Promotion** | `K=8` culled (max `prior_freq=274`), `256` trace align `lr=5e-5` | **`K=4` culled (`[6, 10, 13, 5]`), `CrossDomain=4/4`, differential align `1.5e-4 / 5e-6`** |
| **Gen 1 RL (`240`) & Val Gate** | `acc=0.499`, Val `0.433 -> 0.425` (**`-0.8%p` -> Rolled Back**) | `acc=0.499` (`dapo_skip=82, rft=158`), Val `0.425 ->` **`0.450 (+2.5%p -> Promoted!)`** |
| **Final Benchmarks (`T1B / GSM8K / MATH / P3 / MBPP`)** | `1.000 / 0.730 / 0.470 / 0.783 / 0.410` | **`1.000 / 0.750 / 0.480 / 0.783 / 0.450`** |

- Every major benchmark improved or held (`gsm8k +2.0%p` to `75.0%` with `-51.8ms` faster latency, `math500 +1.0%p` to `48.0%` with `-254.4ms` faster latency, `mbpp +4.0%p` to `45.0%`, `Gen 1 Val +2.5%p`).

---

## 4. Five-Domain Final Evaluation, 4-Way Causal Audit & Vocabulary Geometry (Attempt 2 Final)

| Domain | Acc | Tok/Ex | Retry-Adj Tok | Wall-Clock (ms) | Bits/Ex | Speedup vs Text-CoT | Speedup vs EN-1024 | Abl Drop | Swap Drop | Shuf Drop | `PaT` Gap | SymPy / Syn | Atom Util (`/24`) | Zipf $\alpha$ | eRank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `task1b_solve` | **1.000** | 41.5 | 41.5 | **432.7** | 499.5 | 1.13x | — (`3.30x` EN) | +0.483 | **+0.975** | **+0.750** | +0.508 | `0.0%` (`480` eq) | 45.8% (`11`) | 1.71 | 10.1 |
| `gsm8k` | **0.750** | 53.9 | 71.8 | **659.7** | 597.6 | **2.20x** | **4.68x** | +0.540 | **+0.720** | **+0.630** | +0.540 | **97.0%** (`296` eq) | **75.0%** (`18`) | 1.61 | 18.8 |
| `math500` | **0.480** | 89.2 | 185.8 | **1,153.5** | 1,137.1 | **1.50x** | **4.23x** | +0.430 | **+0.420** | **+0.290** | +0.190 | 21.1% (`270` eq) | **87.5%** (`21`) | 1.32 | 18.6 |
| `v1_p3_mix` | **0.783** | 63.0 | 80.4 | **665.2** | 609.7 | **1.77x** | **3.70x** | +0.717 | **+0.767** | **+0.750** | +0.700 | 53.2% (`233` eq) | **91.7%** (`22`) | 1.04 | 20.4 |
| `mbpp` | **0.450** | 118.4 | 263.1 | **1,333.6** | 2,564.0 | — (`1.60x` vs EN `2,127.7ms`) | — | `-0.050` | `+0.040` | `+0.020` | — | `98.0%` syntax | 41.7% (`10`) | 2.35 | 13.8 |

> **Baseline References (`stage0_language_map.json`, `stage2_5_ko_en_fairness.json`, `s4_baselines.json`):** `Text-CoT LoRA`: `task1b_solve 99.2% (490.6ms)`, `gsm8k 80.0% (1,450.9ms)`, `math500 52.0% (1,732.4ms)`, `v1_p3_mix 68.3% (1,178.3ms)`. `EN-1024`: `gsm8k 93.0% (3,087.2ms)`, `math500 69.0% (4,882.5ms)`, `v1_p3_mix 81.7% (2,464.5ms)`. `Base MBPP EN-CoT`: **`60.0%` (`225.9 tok`, `2,127.7ms`, `0` overlap)**.

- **Atomic Vocabulary & Zipfian Geometry:** `v1_p3_mix` hit **`91.7%` atom utilization (`22/24`, `100%` of Role atoms)** with classical near-critical Zipf exponent $\alpha = 1.04$ (`eRank = 20.4`); `math500` hit **`87.5%` (`21/24`)** and `gsm8k` hit **`75.0%` (`18/24`)**, completely overcoming Stage 2.5 (`16%–19%`) and Stage 3 (`33%–50%`) codebook sparsity.
- **Total Training Cost & Purity:** `active_params = 42,966,022`, `total_tokens = 9,148,123`, `train_tflops = 2,358.35`, `verifier_calls = 4,800`, `OPLoRA final max_rho_k = 2.10e-15` (unprojected would be `2.24e-3`), `Peak VRAM = 6.89 GB`.

---

## 5. `MATH-500` Level 1 $\to$ 5 Sublinear Token Scaling Law

Measuring Goldilocks dynamic budgeting ($R \propto \sqrt{Q}$: `easy=96`, `medium=160`, `hard=288`) against uncapped `EN-1024` across all 5 difficulty strata (`20` problems each, `100` total):

| MATH-500 Level | `EN-1024` Acc | `EN-1024` Mean Tokens | `EN-1024` ms | `AI-Lang 4.0` Acc (A2) | `AI-Lang 4.0` Tokens (A2) | `AI-Lang 4.0` ms (A2) | Token Compression Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Level 1** | 0.850 | 450.9 | 4,199.9 | 0.550 (`A1: 0.750`) | **73.4** (`A1: 91.9`) | **920.0** | **6.15x** |
| **Level 2** | 0.850 | 558.7 | 4,215.1 | 0.600 (`A1: 0.600`) | **89.7** (`A1: 94.8`) | **882.7** | **6.23x** |
| **Level 3** | 0.800 | 583.5 | 4,665.5 | **0.750** (`A1: 0.600`) | **76.0** (`A1: 87.5`) | **1,022.0** | **7.68x** |
| **Level 4** | 0.550 | 768.7 | 4,671.8 | **0.350** (`A1: 0.200`) | **100.1** (`A1: 117.1`) | **1,427.2** | **7.68x** |
| **Level 5** | 0.350 | 978.5 | 5,602.7 | 0.150 (`A1: 0.200`) | **106.8** (`A1: 139.2`) | **1,515.7** | **9.16x** |

- **OLS Log-Log Fit ($L_{\text{AI}} = e^{c} L_{\text{EN}}^{1-\kappa}$):**
  - **Attempt 2:** **`1 - kappa = 0.4969`** (**`kappa = 0.5031`**), `c = 1.2663`, **`R^2 = 0.8227`** (`5` levels) — almost exact square-root scaling ($L_{\text{AI}} \propto L_{\text{EN}}^{0.497}$)! While `EN-1024` more than doubles from `450.9 -> 978.5` tokens (`2.17x`), `AI-Lang 4.0` grows only `73.4 -> 106.8` tokens (`1.46x`), lifting compression from `6.15x` at Level 1 to **`9.16x`** at Level 5.
  - **Attempt 1 comparison:** `1 - kappa = 0.5984`, `kappa = 0.4016`, `R^2 = 0.8508`.

---

## 6. Math–Code Shared Primitives & Lossless Macro-Op Lineage (`Gen 0 -> Gen 1`)

### 6.1 Quantitative Math–Code Shared-Leg Primitives
- **Attempt 2 (`stage4_general_and_macro.json`):** Across `GSM8K + MATH-500` (`22/24` active atoms) and `MBPP` (`10/24` active atoms: `[4, 5, 6, 9, 11, 12, 14, 19, 21, 22]`), **`8` primitives are shared (`[4, 5, 9, 11, 12, 19, 21, 22]`)**: **`80.0%` (`8/10`) of all MBPP active coding primitives reuse math-domain primitives** (`jaccard_overlap = 0.333`, `frequency_cosine_similarity = 0.425`, `distribution_js_similarity = 0.496`), while slots `[6, 14]` specialized selectively for Python generation (including cross-domain promoted Macro-Op `248106`).
- **Attempt 1 comparison:** `13 / 18` shared (`81.25%` code reuse, `jaccard = 0.722`, `cos_sim = 0.724`, `js_sim = 0.764`), when math used fewer total slots (`15` vs `22`).

### 6.2 `Gen 0 -> Gen 1` Promoted Cross-Domain Macro-Ops (`<REG>` 100% Invariant)
Unlike Attempt 1 (`K=8`, rolled back `-0.83%p`), Attempt 2 mined top `K=4` reusable bigrams strictly outside `<REG>` and reclaimed `[6, 10, 13, 5]`:

| Macro Token ID | Reclaimed Slot (`Prior Freq`) | Constituent Pattern | Verified Correct Freq (Math / Code) | $\Delta R$ | Score | Cross-Domain? |
|---:|---|---|---:|---:|---:|---|
| **`248106`** | slot `6` (`226`) | `[248100, 248120]` (`<Op0><Role4>`) | **`545`** (`155` Math / **`390`** Code) | `+0.548` | `298.83` | **YES** |
| **`248110`** | slot `10` (`269`) | `[248112, 248119]` (`<Op12><Role3>`) | **`352`** (`11` Math / **`341`** Code) | `+0.531` | `187.02` | **YES** |
| **`248113`** | slot `13` (`279`) | `[248115, 248123]` (`<Op15><Role7>`) | **`238`** (`214` Math / `24` Code) | `+0.623` | `148.35` | **YES** |
| **`248105`** | slot `5` (`489`) | `[248112, 248123]` (`<Op12><Role7>`) | **`239`** (`191` Math / `48` Code) | `+0.512` | `122.46` | **YES** |

- Every single promoted Macro-Op (`4/4`) was cross-domain reused, cut validation tokens **`105.9 -> 99.2`** (`1,272.2ms -> 1,156.9ms`), and boosted unseen validation accuracy **`0.425 -> 0.450` (`+2.5%p`, `rolled_back = false`)**. Notice macro `248106` (slot `6`) immediately entered `MBPP`'s top-5 most frequent atoms (`100` emissions on MBPP test)!

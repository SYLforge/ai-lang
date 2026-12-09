# AI-Lang Pure Declarative OPLoRA + Gemma-4 GPU-PLE Evaluation Report (`v2.3.3`)

**Date:** 2026-12-08  
**Hardware / Runtime:** Single NVIDIA RTX 5080 (16 GB, WSL2 WDDM; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` strictly forbidden & absent)  
**Backbones:** `Qwen/Qwen3.5-4B` (NF4 + `k=16` OPLoRA, 128 layers) $\leftrightarrow$ `google/gemma-4-E4B-it` (`GPU-PLE`, `offload_ple_to_cpu=False`, `ple_trainable=0`, NF4 + `k=16` OPLoRA, 258 layers)  
**Final Adjudicated Verdict:** **`AI-Lang 2.3.3`** (Strict `v2.4.0` promotion **5 / 6 gates PASSED** on Track 2 `+AI-Kernel`; Criterion 3 speedup bar missed honestly)

---

## 1. Executive Verdict & Strict `v2.4.0` Promotion Gate

To earn the `v2.4.0` label, a system locked on `Disjoint Val (N=190)` had to clear **all 6** criteria simultaneously in a **single 1-shot** evaluation on `Frozen Test (N=500)` + unseen `SVAMP OOD (N=100)` (`locked_config.json`, `sha256=4d9d4fa7edb4a4762e948ad5a610951340aa5d33ef7c7941aa5184daa438d8f9`).

| Criterion | Threshold | `v2.3.3 Pure` | `v2.3.3 + AI-Kernel` | Gate Status |
|---|---|---|---|---|
| **C1. 3-Dom Math Acc (`N=260`)** | `>= 84.0%` AND `> TextMAS NL (83.85%)` | `83.08%` (`-0.77%p`) | **`85.00%` (`+1.15%p`)** | Pure: FAIL / **+Kernel: PASS** |
| **C2. 5-Dom Overall Acc (`N=500`)** | `>= 91.0%` | **`91.00%`** | **`92.00%`** | **BOTH PASS** |
| **C3. Strict Pareto Speedup** | `>= 2.05x` (3-dom) AND `>= 2.90x` (5-dom) | `1.68x` / `2.36x` | `1.44x` / `2.22x` | **BOTH FAIL (Adjudicated `v2.3.3`)** |
| **C4. `SVAMP OOD` (`N=100`)** | `>= 89.0%` | **`90.00%`** | **`93.00%`** | **BOTH PASS** |
| **C5. Zero-Forgetting, OPLoRA & Val->Test Gap** | Drop `<= 1.5%p`, `max_rho_k <= 1e-12`, Gap `<= 3.0%p` | Gap **`1.30%p`** | Gap **`1.88%p`** | **BOTH PASS** |
| **C6. VRAM, Leaks, Security & Tests** | Inf `<= 10.0 GB`, `overlaps=0`, `FW=60/60`, `pytest 100%` | `8.68 GB`, `0`, `60/60`, `91/91` | `8.68 GB`, `0`, `60/60`, `91/91` | **BOTH PASS** |

### Why This Result Is Scientifically Important (Honest `v2.3.3` Finding)
1. **Overcompression Cured (`v2.0` -> `v2.3.3`):** Replacing `v2.0`'s ~50-token alien-tag `<Z>` compression and `v2.3.0-alpha`'s `@GRID2D` syntax with native-tokenizer Lean-style Verified-RFT ASCII declarative traces lifted `Qwen Declarative OPLoRA Solo` from `64.62%` (`v2.2` 3-dom) to **`82.69%`** on Test (`MATH-500`: `48.0% -> 73.0%`, `SVAMP OOD`: `79.0% -> 89.0%`). Adding Low-DOF `0-ms HSRM` + `PARSE` + `AI-Kernel` + `Gemma GPU-PLE MASPrism` reaches **`85.00%` 3-dom math** (`> TextMAS NL 83.85%`), **`92.00%` 5-dom**, and **`93.00%` SVAMP OOD**.
2. **`v2.3.2` Val Overfitting Cured:** Locking `DOF = 2` (`tau_fast, tau_parse`) on a `121`-point 5-Fold OOF median shrunk the Val-to-Test gap from `v2.3.2`'s **`-7.79%p`** (`86.25% -> 78.46%`) down to **`1.30%p`** (`Pure`) and **`1.88%p`** (`+AI-Kernel`).
3. **Why C3 Prevented `v2.4.0`:** Non-overcompressed `MATH-500` derivations on a 4B model require dynamic algebraic circuit depth (`~246` Qwen tokens on Val `MATH-500`, `~5,848 ms` Test e2e for `+Kernel`, `0.79x` TextMAS on `MATH-500`), yielding **`1.44x` (`+Kernel`) / `1.68x` (`Pure`)** 3-dom speedup over `TextMAS NL`—faster and more accurate than `TextMAS NL (1.00x)`, yet physically below `v2.2`'s aggressive ultra-short truncation speed (`2.02x / 2.88x`). Per strict pre-commitment rules, we adjudicate **`v2.3.3`**.

---

## 2. Phase 0: `HANDOFF.md` Chapter 7 Peer Review & Minimal Viable Core

Full quantitative critiques are documented in [PEER_REVIEW_AND_ARCHITECTURE.md](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_declarative/PEER_REVIEW_AND_ARCHITECTURE.md):
- **Q1 (Overcompression vs. Token-to-Compute Shift):** Eliminated alien synthetic syntax (`<Z>` Jamo, `@GRID2D`) and lifted the ~50-token straitjacket (`max_new_tokens=512`) so L4–L5 algebra retains exact intermediate states.
- **Q2 (Discrete vs. Latent Wire):** Kept native ASCII algebraic traces (no 64d anchor compression loss, 0 B cross-model KV cache, `60/60` firewall auditability).
- **Q3 (Val `N=190` Overfitting Lock):** Capped routing to `DOF <= 2` (`11 x 11 = 121` grid), 5-Fold Stratified OOF CV, fold-median locking, Bootstrap 95% CI, and McNemar significance testing.
- **Q4 (`Gemma-4 GPU-PLE` VRAM Cliff):** Measured exact RTX 5080 WDDM bounds (`B=1, L=768, ple_trainable=0` stays `11.402 GiB alloc / 12.303 GiB res <= 13.5 GB`; `B=2` and `L=1024` spill to `17.31 GiB`).
- **Q5–Q6 (Module Pruning & Ch. 5 Triage):** Pruned `StreamingAbort`, `lambda_poe`, eager `FWHT-64`, `64-Anchor` text wrapper, `CoDE-Stop`, default `2D Tanner`, and 4B `Spec v3` (plus demoted Tier-1 strongly-poly LP, Strassen 3-tensor framing, and non-pow2 Hadamards; kept Lean 2-stage Verified Compression & Low-DOF generalization control).

---

## 3. Phase 1: Lean-Style Verified-RFT & Zero-Leakage Isolation

Implemented in [declarative_format.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_declarative/declarative_format.py) and [build_corpus.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_declarative/build_corpus.py):
- **Stage 1 -> Stage 2 Normalizer (`Attempt 2`):** Uses concise labeled inline equations (`SYS_DECL_SOLVE`, zero digits) with filler removal, consecutive deduplication, single-variable folding (`x = expr` + `x = val` -> `x = expr = val`), and deterministic `verify_answer` + SymPy consistency checking.
- **Verified-RFT Yields (`Attempt 2`):**
  - `Qwen3.5-4B Base` (`Pool A`): `gsm8k=87.60% (438/500)`, `math_train=58.40% (292/500)`, `verifiable_reasoning=56.50% (113/200)`, `task1b_solve=97.86% (137/140)`, `task1b_relay=100.0% (160/160)` (`avg_raw=146.09 -> avg_comp=115.32 tok`, `1.267x`, `total_sft_rows=1590`, `peak_vram=3.08 GB`).
  - `Gemma-4-E4B GPU-PLE Base` (`Pool C`): `gsm8k=85.48% (359/420)`, `math_train=51.19% (215/420)`, `verifiable_reasoning=76.11% (137/180)`, `task1b_solve=94.17% (113/120)`, `task1b_relay=100.0% (150/150)` (`avg_raw=163.23 -> avg_comp=146.83 tok`, `skipped_verbose_gemma=6`, `total_sft_rows=1618`, `peak_vram=8.42 GB`).
- **Leakage & Strict Isolation ([contamination_audit.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_declarative/contamination_audit.json)):** `test_overlaps=0`, `val_test_overlaps=0`, `svamp_vs_val_overlaps=0`, `pool_a_vs_hsrm_pool_b=0`, `pool_a_vs_gemma_pool_c=0`, `pool_b_vs_gemma_pool_c=0`, `strict_isolation_cross_model_outputs=0`.

---

## 4. Phase 2: OPLoRA (`Qwen` + `Gemma GPU-PLE`), Non-Forgetting & Solo Recovery Gate

### 4.1 Orthogonal OPLoRA Training & Native Non-Forgetting (`MMLU 200 / ARC-C 200 / BBH 150`)
From [phase2a_qwen_oplora.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_declarative/results/phase2a_qwen_oplora.json) and [phase2b_gemma_oplora.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_declarative/results/phase2b_gemma_oplora.json):

| Model & Mode | Layers | `max_rho_k` | Peak Train VRAM | Base Macro (`MMLU/ARC-C/BBH`) | OPLoRA Macro (`MMLU/ARC-C/BBH`) | `macro_drop_pp` |
|---|---:|---:|---:|---|---|---:|
| **`Qwen3.5-4B` OPLoRA** (`lr=8e-5`) | 128 | `2.82e-15` | `5.07 GB` (`<= 13.5`) | `69.17%` (`68.5 / 91.0 / 48.0`) | **`77.56%`** (`70.0 / 94.0 / 68.7`) | **`-8.39%p` (Gain!)** |
| **`Gemma-4-E4B` GPU-PLE** (`lr=8e-5`, `B=1,L<=768`) | 258 | `4.93e-15` | `10.69 GB` (`9.36 GiB` alloc) | `70.17%` (`68.0 / 90.5 / 52.0`) | **`72.94%`** (`70.5 / 89.0 / 59.3`) | **`-2.78%p` (Gain!)** |

### 4.2 Attempt 1 vs. Attempt 2 Solo Recovery Gate (`Disjoint Val N=190`)
From [phase2_solo_gate_attempt1.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_declarative/results/phase2_solo_gate_attempt1.json) and [phase2_solo_gate.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_declarative/results/phase2_solo_gate.json):

- **Attempt 1 Failure Diagnosis:** Bare `lhs = rhs` prompts + forced `check:` suffix stripped semantic variable labels and caused repetition loops (`Qwen Val GSM8K=76.67%, MATH=60.00%, VR=77.50%`, `Gemma Val MATH=63.33%` with `20/60 = 33.3%` cutoffs at `512` tokens).
- **Attempt 2 Recovery Outcome:** Replacing prompts with labeled inline equations (`SYS_V2`) + deduplication/folding normalizer + `max_new_tokens=512` + `lr=8e-5` yielded massive improvements, though `qwen_val_gsm8k` landed 2 items (`85.00%`, `51/60`, `avg_tok=95.8`, `0` cutoffs) shy of the `88.0%` sub-target (`solo_recovery_gate_passed: false` recorded honestly; 6/7 subchecks passed, weighted Val 3-Dom Solo = `84.38%`):

| Model / Stage | Val `GSM8K` (60) | Val `MATH-500` (60) | Val `VR` (40) | Val `Task1B-S` (30) | Gemma `MATH` Cutoffs |
|---|---:|---:|---:|---:|---:|
| Qwen Solo (Attempt 1) | `76.67%` | `60.00%` | `77.50%` | `90.00%` | — |
| **Qwen Solo (Attempt 2)** | **`85.00%`** (`0` cut) | **`73.33%`** (`11` cut) | **`100.00%`** | **`100.00%`** | — |
| Gemma GPU-PLE (Attempt 1) | `76.67%` | `63.33%` | `82.50%` | `100.00%` | `20/60 (33.3%)` |
| **Gemma GPU-PLE (Attempt 2)** | **`83.33%`** | **`71.67%`** | **`85.00%`** | **`100.00%`** | **`13/60 (21.7% < 26%)`** |

- **Retrained `0-ms HSRM` (`Pool B N=600`, `acc=75.33%`):** `cv_oof_auroc = 0.9070`, `val_auroc_overall = 0.8761`, `val_auroc_gsm8k = 0.7887`, `val_auroc_math500 = 0.8324`, `B=1` CUDA Graph latency = **`0.136 ms`**.

---

## 5. Phase 3: Low-DOF (`<= 2`) 5-Fold OOF Calibration (`Disjoint Val`)

Calibrated via [calibrate_router.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_declarative/calibrate_router.py) and locked in [locked_config.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_declarative/locked_config.json) (`sha256=4d9d4fa7edb4a4762e948ad5a610951340aa5d33ef7c7941aa5184daa438d8f9`, `val_peak_vram_gb=8.68 GB <= 10.0 GB`):
- **PARSE Prefill Selection:** FT Gemma GPU-PLE PARSE (`AUROC=0.8704`) beat Base Gemma (`AUROC=0.8577`) -> `use_ft_gemma_parse=true`. Isolated `B=1` prefill latency: `130.77 ms` median on Val (`215.7` avg tokens), `127.04 ms` median on Test (`213.6` avg tokens).

| Track | Locked `(tau_fast, tau_parse)` | OOF 3-Dom Acc [95% CI] | OOF 3-Dom Speedup [95% CI] | OOF 5-Dom Acc [95% CI] | Locked Val 3-Dom | 1-DOF Ablation OOF | McNemar vs Qwen Solo |
|---|---|---|---|---|---|---|---|
| **`Pure` (`dof=2`)** | `(0.62, 0.25)` | `84.38%` `[78.75, 89.38]` | `1.67x` `[1.49, 1.88]` | `86.84%` `[82.11, 91.05]` | `85.00% @ 1.74x` | `83.13% @ 1.80x` | `n01=6, n10=1, p=0.125` |
| **`+AI-Kernel` (`dof=2`)** | `(0.83, 0.43)` | **`86.88%`** `[81.87, 91.87]` | `1.66x` `[1.48, 1.88]` | **`88.95%`** `[84.74, 93.16]` | `87.50% @ 1.62x` | `85.00% @ 1.88x` | **`n01=9, n10=0, p=0.0039`** |

---

## 6. Phase 4: Strict 1-Shot Frozen Test (`N=500`) + Unseen `SVAMP OOD (N=100)`

Evaluated **strictly once** with [eval_declarative.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_declarative/eval_declarative.py) -> [v2_4_0_declarative_eval.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_declarative/v2_4_0_declarative_eval.json), visualized in [fig_v2_4_0_declarative_pareto.png](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_declarative/fig_v2_4_0_declarative_pareto.png) ([PDF](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_declarative/fig_v2_4_0_declarative_pareto.pdf)). Note: `speedup_3dom_math` uses the exact unweighted 3-domain speedup mean matching frozen `v2.2`–`v2.3.2` reports; wall-clock ratio (`speedup_3dom_wall_ratio`) is also reported below.

### 6.1 Global System Comparison on Frozen Test (`N=500`) & `SVAMP OOD (N=100)`

| System | 3-Dom Math (`N=260`) | 3-Dom Speedup | 5-Dom Overall (`N=500`) | 5-Dom Speedup | `SVAMP OOD` (`N=100`) | Val->Test Gap |
|---|---:|---:|---:|---:|---:|---:|
| `TextMAS NL (4B Debate)` | `83.85%` | `1.00x` | `84.40%` | `1.00x` | — | — |
| `Tool-Only Standard TIR` | `73.85%` | `1.50x` | `84.00%` | `1.87x` | `88.00%` | — |
| `AI-Lang 2.2 (Locked)` | `76.54%` | `2.02x` | `87.80%` | `2.88x` | `87.00%` | — |
| `AI-Lang 2.3.0-beta (Locked)` | `80.77%` | `1.43x` | `90.00%` | `2.52x` | `86.00%` | — |
| `AI-Lang 2.3.2 (+Kernel)` | `78.46%` | **`2.30x`** | `88.80%` | **`3.05x`** | `85.00%` | `-7.79%p` |
| `Qwen Declarative Solo` | `82.69%` | `1.74x` (`1.22x` wall) | `90.80%` | `2.40x` | `89.00%` | — |
| **`AI-Lang 2.3.3 Pure`** | `83.08%` | `1.68x` (`1.09x` wall) | `91.00%` | `2.36x` | `90.00%` | **`1.30%p`** |
| **`AI-Lang 2.3.3 + AI-Kernel`** | **`85.00%`** | `1.44x` (`1.08x` wall) | **`92.00%`** | `2.22x` | **`93.00%`** | **`1.88%p`** |

### 6.2 Per-Domain Test Breakdown

| Domain (`N`) | `TextMAS NL` | `v2.2` | `v2.3.2 (+K)` | `Qwen Solo` | `v2.3.3 Pure` (e2e / spd) | `v2.3.3 + Kernel` (e2e / spd) |
|---|---:|---:|---:|---:|---|---|
| **`GSM8K` (100)** | `93.0%` | `83.0%` | `83.0%` | `87.0%` | `87.0%` (`1262.7ms` / `2.33x`) | **`89.0%`** (`1763.2ms` / `1.67x`) |
| **`MATH-500` (100)** | `71.0%` | `64.0%` | `69.0%` | `73.0%` | `73.0%` (`6345.3ms` / `0.72x`) | **`78.0%`** (`5847.9ms` / `0.79x`) |
| **`v1_p3_mix` / VR (60)** | `90.0%` | `86.7%` | `86.7%` | `91.7%` | **`93.3%`** (`1442.7ms` / `1.98x`) | `90.0%` (`1530.0ms` / `1.87x`) |
| **`Task1B-Solve` (120)** | `100.0%` | `100.0%` | `100.0%` | `99.2%` | `99.2%` (`570.6ms` / `3.99x`) | `99.2%` (`571.5ms` / `3.99x`) |
| **`Task1B-Relay` (120)** | `70.0%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` (`385.7ms` / `2.78x`) | `100.0%` (`385.7ms` / `2.78x`) |
| **`SVAMP OOD` (100)** | — | `87.0%` | `85.0%` | `89.0%` | `90.0%` (`980.0ms` / `3.00x`) | **`93.0%`** (`1392.0ms` / `2.11x`) |

---

## 7. Security, Integrity, VRAM & Test Verification Summary

- **Inference Peak VRAM:** `8.6794 GB <= 10.0 GB` (Training Peaks: Qwen `5.0667 GB`, Gemma GPU-PLE `10.6892 GB <= 13.5 GB`).
- **Pre-Flight Environment Check:** `expandable_segments_present: false` (`preflight6` 0 corruptions).
- **Prompt & AST Governance:** `zero_digit_declarative.clean = true` (5 prompts, 0 violations), `zero_digit_kernel.clean = true`, `zero_domain_rules_ast.clean = true` (`3` runtime files, 0 violations).
- **Firewalls:** Both `firewall_60_declarative` and `firewall_60_beta` scored **`60/60 (100.0% blocked, 0/60 = 0.0% FP)`**.
- **Full Repository Test Suite (`task-7378`, WSL2):** **`91 passed, 0 failed, 0 skipped`** across all 10 test directories (`tests/`, `v2_hangul/tests/`, `v2_1_interagent/tests/`, `v2_2_ecc_hsrm/tests/`, `v2_2_1_scaling/tests/`, `v2_3_0_alpha/tests/`, `v2_3_0_beta/tests/`, `v2_4_pareto/tests/`, `v2_4_0_tournament/tests/`, `v2_4_0_declarative/tests/`) in `81.29s`.
- **Frozen Artifact Isolation:** `git diff --name-only` is completely clean (`0` tracked files modified outside `v2_4_0_declarative/`).

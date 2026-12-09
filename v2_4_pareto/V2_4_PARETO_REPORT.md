# AI-Lang 2.3.1 Report (Strict Pareto Study): PARSE 1-Pass Prefill + MASPrism Root-Cause Backtracing + CoDE-Stop

## 1. Executive Summary & Automated Version Verdict

**Automated Adjudication Verdict: `v2.3.1` (`strict_pareto_dominance = False`)**

`AI-Lang 2.4.0 / 2.3.1 Candidate` implements a **100% model-frozen, zero-training, zero-domain-rule** 3-part architecture under [v2_4_pareto/](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_pareto/) (`0` frozen files modified, `0` SHA-256 test overlaps, `Peak VRAM = 8.67 GB <= 10.0 GB`), evaluated across five test suites (`N = 500`) plus unseen `SVAMP OOD (N = 100)`:

- **Why the Verdict Is Honestly `v2.3.1` (Not `v2.4.0`):**
  - Across **fast operating regimes (`2.32×–2.60×` 3-dom / `3.06×–3.23×` 5-dom)**, the candidate **strictly improves over the corresponding `AI-Lang 2.2` sweep** (`Fast_WinWin`: **`73.08% @ 2.60×`** vs `v2.2_off=-0.20`: `72.69% @ 2.49×` and `v2.2_off=-0.30`: `70.77% @ 2.73×`).
  - However, at `Primary_WinWin` (locked strictly on Disjoint Val `N=190`), it achieves **`76.54% @ 1.59×`** (3-dom math) and **`87.80% @ 2.62×`** (5-dom weighted), matching `AI-Lang 2.2` accuracy (`76.54%`, `87.80%`) at slower speed (`-0.43×` / `-0.26×`; **`-1.17%p` / `-0.61%p` interpolated at Iso-Latency**) and falling **`-4.23%p` / `-2.20%p` behind `AI-Lang 2.3.0-beta`** (`80.77% @ 1.43×`, `90.00% @ 2.52×`). Because no Val-locked point strictly dominates *both* `v2.2` and `v2.3.0-beta` simultaneously, the automated check assigns **`v2.3.1`**.
- **Validated Breakthroughs Worth Preserving:**
  1. **PARSE 1-Pass Parallel Prefill Verdict (`B=1: 79.92 ms`, `B=8: 33.91 ms`):** Framing a single frozen Gemma-4 prefill pass as a zero-shot verification verdict achieves **`0.9001` Val ROC-AUC alone** (`ans_mean_nll` alone = `0.8260`), and **`0.9487` joint Val AUROC** when paired with `0-ms HSRM` (`0.9372` alone), rescuing SymPy false alarms without any Decode tokens.
  2. **MASPrism Full-Attention Root-Cause Backtracing (`+11.32%p` Causal Gain):** Across the `53` Test items where MASPrism backtraced past the loudest symptom (`prefix_keep_len != prefill_only_keep_len`), MASPrism achieves **`75.47%` vs `64.15%` Prefill-Only (`+11.32%p`)**, lifting overall 3-dom accuracy from `75.38%` (`Ablation A`) to **`76.54%`** (`+1.15%p`) and `SVAMP OOD` from `83.00%` to `84.00%`.
  3. **Hardware-Clean cuBLAS CUDA-Graph Wire (`0.1520 ms`):** Replacing `v2.3.0-beta`'s eager 6-stage `FWHT-64` (`202.61 us`) with dense cuBLAS `H_64` (`8.851 us`) inside CUDA Graph keeps `0-ms HSRM + Pre-Fused W_anchor + H_64 Ternary` at **`0.15198 ms` (`151.98 us`)**, preserves the `27-byte AR` wire (`60/60` firewall, `0%` FP), and eliminates `lambda_poe` completely.

---

## 2. Full Pareto Sweep Curves & Iso-Latency / Iso-Accuracy Audit

### 2.1 Candidate 7-Point Frozen-Test Curve vs `v2.2` and `v2.3.0-beta` Curves

All candidate operating points were grid-searched (`13,537` universal configurations) and locked strictly on **Disjoint Val (`N = 190`)** with **zero domain-specific parameters**.

| System / Operating Point | 3-Dom Math Weighted Acc | 3-Dom Speedup | 5-Dom Weighted Acc | 5-Dom Unweighted Acc | 5-Dom Mean Speedup | SVAMP OOD (`N=100`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **TextMAS NL (`4B Debate`)** | **83.85%** | 1.00× | 84.40% | 84.80% | 1.00× | — |
| `v2.2_QwenSolo` (`off=None`) | 64.62% | **4.67×** | 81.60% | — | **4.47×** | 79.00% |
| `v2.2_off=-0.45` | 66.54% | 3.94× | 82.60% | — | 4.03× | 82.00% |
| `v2.2_off=-0.30` | 70.77% | 2.73× | 84.80% | — | 3.31× | 83.00% |
| `v2.2_off=-0.20` | 72.69% | 2.49× | 85.80% | — | 3.16× | 84.00% |
| `v2.2_off=-0.10` | 73.46% | 2.25× | 86.20% | — | 3.02× | 85.00% |
| **`AI-Lang 2.2` (`v2.2_Locked`)** | **76.54%** | **2.02×** | **87.80%** | 86.73% | **2.88×** | **87.00%** |
| `v2.3.0b_tf=0.20` | 73.46% | 2.46× | 86.20% | — | 3.14× | 81.00% |
| `v2.3.0b_tf=0.45` | 78.85% | 1.81× | 89.00% | — | 2.75× | 83.00% |
| `v2.3.0b_tf=0.65` | 80.38% | 1.57× | 89.80% | — | 2.61× | 85.00% |
| **`AI-Lang 2.3.0-beta` (`Locked`)** | **80.77%** | **1.43×** | **90.00%** | **89.07%** | **2.52×** | **86.00%** |
| `v2.3.0b_tf=0.88` | 83.85% | 0.99× | 91.60% | — | 2.26× | 89.00% |
| **`v2.3.1` `Ultra-Fast`** | 66.15% | 4.10× | 82.40% | 80.53% | 4.12× | 81.00% |
| **`v2.3.1` `Fast_WinWin`** | 73.08% | 2.60× | 86.00% | 84.27% | 3.23× | 82.00% |
| **`v2.3.1` `Iso-Latency_v22`** | 74.23% | 2.32× | 86.60% | 85.00% | 3.06× | 84.00% |
| **`v2.3.1` `High_Acc`** | 75.38% | 2.01× | 87.20% | 85.87% | 2.87× | 83.00% |
| **`v2.3.1` `Acc_Biased`** | 76.15% | 1.92× | 87.60% | 86.40% | 2.82× | 84.00% |
| **`v2.3.1` `Primary_WinWin`** | **76.54%** | **1.59×** | **87.80%** | **86.60%** | **2.62×** | **84.00%** |
| **`v2.3.1` `Max_Acc`** | **76.92%** | 1.48× | **88.00%** | 86.67% | 2.55× | 83.00% |

### 2.2 Iso-Latency & Iso-Accuracy Metrics

| Reference Metric | Target Value | `v2.3.1` Interpolated (or Nearest Discrete) | Pure Delta |
| :--- | :---: | :---: | :---: |
| **Iso-Latency vs `v2.2` (3-Dom Math)** | `@ 2.02×` (`2.0160×`) | `75.37%` (`High_Acc: 75.38% @ 2.01×`) vs `76.54%` | **`-1.17%p`** |
| **Iso-Latency vs `v2.2` (5-Dom Overall)** | `@ 2.88×` (`2.8762×`) | `87.19%` (`High_Acc: 87.20% @ 2.87×`) vs `87.80%` | **`-0.61%p`** |
| **Iso-Accuracy vs `v2.3.0-beta` (3-Dom)** | `@ 80.77%` | `null` (Test ceiling `76.92% < 80.77%`) | `—` |
| **Iso-Accuracy vs `v2.3.0-beta` (5-Dom)** | `@ 90.00%` | `null` (Test ceiling `88.00% < 90.00%`) | `—` |

![Strict Pareto Dominance Curves and Domain Breakdown](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_pareto/results/fig_v2_4_pareto_dominance.png)

---

## 3. Per-Domain Breakdown (`v2.3.1 Primary_WinWin`)

| Domain (`N`) | `v2.2` Acc | `v2.3.0-beta` Acc | **`v2.3.1` Acc** | `v2.3.1` E2E ms | Speedup vs TextMAS | Instant HSRM | Prefill Fast-Accept | Repair Rate | Rescue Rate | Fixed / Broken |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GSM8K (`100`)** | 83.00% | **86.00%** | 82.00% | `1836.20` | 1.60× | 58.0% | 18.0% | 24.0% | 16.0% | `10` / `2` |
| **MATH-500 (`100`)** | 64.00% | **71.00%** | 66.00% | `5762.35` | 0.80× | 2.0% | 33.0% | 65.0% | 48.0% | `20` / `2` |
| **v1_p3_mix (`60`)** | 86.67% | **88.33%** | 85.00% | `1209.61` | **2.36×** | 38.3% | 41.7% | 20.0% | 10.0% | `5` / `0` |
| **Task 1B Solve (`120`)** | **100.00%** | **100.00%** | **100.00%** | `336.73` | **6.77×** | 99.2% | 0.8% | 0.0% | 0.0% | `0` / `0` |
| **Task 1B Relay (`120`)** | **100.00%** | **100.00%** | **100.00%** | `687.31` | **1.56×** | — | — | — | — | `0` / `0` |
| **SVAMP OOD (`100`)** | **87.00%** | 86.00% | 84.00% | `688.64` | **4.27×*** | 64.0% | 28.0% | 8.0% | 6.0% | `5` / `0` |

*\*SVAMP OOD speedup measured relative to the TextMAS GSM8K baseline (`2942.56 ms`).*

---

## 4. Controlled Ablations, Prefill AUROC & Hardware Micro-Benchmarks

### 4.1 Disjoint Val Error-Detection ROC-AUC (`N = 190`, `55` Errors)

- `0-ms HSRM only`: **`0.9372`**
- `PARSE 1-Pass Prefill Verdict (p_prefill_valid)`: **`0.9001`**
- `PARSE Answer-Span NLL (ans_mean_nll)`: **`0.8260`**
- `Joint (0.65 * HSRM + 0.35 * PARSE Prefill Verdict)`: **`0.9487`** (`+1.15%p` over HSRM alone)

### 4.2 Ablation A (`Prefill-Only` vs `MASPrism Attention Backtracing`) & Ablation B (`No CoDE-Stop` vs `CoDE-Stop`)

| Configuration | 3-Dom Math Acc | 3-Dom Speedup | 5-Dom Acc | 5-Dom Speedup | SVAMP OOD | Subset / Pool Diagnostic |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v2.3.1 Primary` (MASPrism + CoDE-Stop)** | **76.54%** | 1.59× | **87.80%** | 2.62× | **84.00%** | `53` backtraced diff items: **`75.47%`**; `409`-item pool: **`79.22%`** |
| **Ablation A (`Prefill-Only` Truncation)** | 75.38% (`-1.15%p`) | 1.84× | 87.20% | 2.77× | 83.00% | `53` diff items: `64.15%` (**`MASPrism +11.32%p`**) |
| **Ablation B (`No CoDE-Stop`, Native EOS)** | 76.54% (`0.00%p`) | 1.61× | 87.80% | 2.63× | 84.00% | `409`-item pool: `79.22%` acc, `147.39 -> 145.10 tok` (`-1.55%`), `2637.50 -> 2657.04 ms` (`-0.74%`) |

### 4.3 Latency Micro-Benchmarks & 3-Dom Decomposition (`RTX 5080`)

- **PARSE `B=1` 1-Pass Prefill (including 5-layer full-attention capture):** median **`79.92 ms`** (`mean 80.09 ms`, `min 78.84 ms`, `max 82.12 ms`, mean seq len `208.0`, `<= 100 ms` target met); **`B=8` amortized Val mean:** **`33.91 ms`**.
- **CUDA-Graph Fused (`0-ms HSRM + Pre-Fused W_anchor + cuBLAS H_64 Ternary`, `2000` replays):** **`0.15198 ms` (`151.98 us`, `< 0.25 ms`)**; `Pre-Fused W_anchor @ h + b`: **`68.338 us`** vs un-fused `132.064 us` (`1.93×`); `cuBLAS H_64` (`B=1`): **`8.851 us`**; Active HSRM error gradient: `3.3011 ms`.
- **3-Domain Latency Decomposition (`Primary_WinWin`):** `Qwen-RL = 775.17 ms` + `PARSE Prefill = 24.90 ms` + `Repair+Rescue = 2401.60 ms` = **`3201.66 ms`** (vs `No CoDE-Stop = 3169.80 ms`, `TextMAS NL = 3558.63 ms`).
- **Safety & Leakage Audits:** `zero_digit_prompt_audit clean = True`, `test_overlaps = 0`, `firewall_60 = 60/60 (0% FP)`, `Peak VRAM = 8.6652 GB <= 10.0 GB`.

---

## 5. Qualitative MASPrism & CoDE-Stop Trajectories

From [sample_masprism_codestop.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_pareto/results/sample_masprism_codestop.json):

1. **`prefill_fast_accept` (`gsm8k_test_0616`, gold=`10`):** Qwen drafted `10`; `PARSE` confirmed via 1-pass Prefill with **0 Decode tokens**, preserving exact accuracy without launching Gemma repair.
2. **`repair_agree` (`gsm8k_test_0945`, gold=`17`):** Escalated due to moderate confidence; MASPrism backtraced `symptom=6 -> root_cause=0` (`backtraced=True`), Gemma independently verified `17`, matching `17` cleanly.
3. **`repair_accept` (`svamp_ood_046_chal-641`, gold=`2`):** Qwen failed (`0`), MASPrism backtraced `symptom=2 -> root_cause=0` (`prefix_keep_len=0`, stripping the corrupted prefix completely), and Gemma-4 Base repaired cleanly to **`2` (`fixed=True`)** in `41` tokens.

---

## 6. Honest Limitations & Negative Findings

1. **No Strict Pareto Dominance Over Both `v2.2` and `v2.3.0-beta` (`v2.3.1` Verdict):**
   - While PARSE+MASPrism outperforms `v2.2`'s curve at high speedups (`2.32×–2.60×` 3-dom) and reaches `0.9487` joint Val AUROC, two structural bottlenecks prevented strict dominance over `v2.2 (76.54% @ 2.02×)` and `v2.3.0-beta (80.77% @ 1.43×)`:
     1) **Universal Single-Threshold Ceiling vs Domain-Tuned `v2.3.0-beta`:** Removing domain-specific threshold calibration (`v2.3.0-beta` used separate `tau_fast` on `gsm8k/math500/vr`) forces `GSM8K` and `MATH-500` onto one global `tau_hsrm_instant = 0.84`, raising `MATH-500` repair rate (`65%`) while `GSM8K` settles at `82.0%` (`-4.0%p` vs `v2.3.0-beta 86.0%`).
     2) **Partial Prefix Anchoring vs Independent First-Principles Sculpting on `GSM8K`:** When keeping Qwen prefixes (`prefix_keep_len > 0`) on `GSM8K`, subtle semantic misframings in early steps occasionally still anchor Gemma (`82.0%` vs `v2.3.0-beta 86.0%` independent solving), whereas on `VR` Val prefix preservation lifted Gemma from `27.3%` to `89.3%`.
2. **CoDE-Stop Negligible Latency Gain on Already-Terse Prompts (`-1.55%` Tokens, `-0.74%` Wall Speed):**
   - Initially, a naive repeated-`= RHS` stabilization rule in `CoDEStopProcessor` broke `4/5` Val regressions (`-3.67%p` across the Test pool). Removing that unsafe rule restored `0.00%p` accuracy parity (`79.22%` vs `79.22%` across `409` items), but because the terse ASCII repair prompts already omit post-answer blather natively (`~98%` native EOS), `CoDE-Stop` trimmed only `1.55%` tokens (`147.39 -> 145.10`), slightly outweighed by logit-decoding hook overhead (`2637.50 -> 2657.04 ms`).
3. **Raw Intermediate `<REG>` Token NLL/Margin Failure (`0.3054 / 0.3302` AUROC):**
   - Direct cross-model token NLL/`p_draft/p_top1` on compressed `<REG>` steps (`jame_now: 27-5=22`) fails on Disjoint Val (`0.3054` AUROC) due to Qwen-vs-Gemma spacing and tokenization divergence; framing the exact same 1-pass prefill as a verification prompt (`p_prefill_valid`, `0.9001` AUROC) was necessary to extract reliable cross-model error signals.
4. **CPU-PLE Gemma-4 Decode Wall Time:**
   - Streaming Gemma-4's `5.64 GB` Per-Layer Embeddings from CPU RAM keeps Peak VRAM at `8.67 GB` (`<= 10.0 GB`), at the cost of `~17–19 ms/token` repair decode latency on long `MATH-500` problems (`0.80×` vs TextMAS on `MATH-500`).

---

## 7. Artifact Index

- Core Modules & Tests: [prefill_verifier.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_pareto/prefill_verifier.py), [code_stop.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_pareto/code_stop.py), [eval_v2_4.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_pareto/eval_v2_4.py), [plotting.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_pareto/plotting.py), [test_prefill_and_codestop.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_pareto/tests/test_prefill_and_codestop.py)
- Results & Samples: [v2_4_pareto_eval.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_pareto/results/v2_4_pareto_eval.json), [sample_masprism_codestop.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_pareto/results/sample_masprism_codestop.json), [preflight_report.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_pareto/results/preflight_report.json)
- Figures: [fig_v2_4_pareto_dominance.png](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_pareto/results/fig_v2_4_pareto_dominance.png) ([.pdf](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_pareto/results/fig_v2_4_pareto_dominance.pdf))

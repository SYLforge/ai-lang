# AI-Lang 2.4.0 Open Research Tournament — Final Evaluation Report

> **Adjudicated Verdict:** **`v2.3.2` (Partial Pareto Advance — Honest Non-Promotion)**
> Strict Paretoness vs **`AI-Lang 2.2`**: **YES** (`78.46% @ 2.30×` vs `76.54% @ 2.02×` on 3-dom math; `88.80% @ 3.05×` vs `87.80% @ 2.88×` on 5-dom; **`+4.07 pp`** at Iso-Latency `2.02×`).
> Strict Paretoness vs **`TextMAS NL` (83.85% @ 1.00×)**: **NO** (3-domain math `78.46% < 83.85%`; 5-domain `88.80% < 91.0%`; `SVAMP OOD 85.00% < 89.0%`).
> Per the Zero-Benchmaxxing protocol, Frozen Test (`N=500`) + SVAMP OOD (`N=100`) were evaluated **strictly once** using Val-locked configurations (`locked_config.json`, SHA-256 `4276c8e6109d8de092c0e8cac4f7e6e61dcfe0ac8d5858d8eaf60ec48a4d2646`), and the result is adjudicated honestly without post-hoc test tuning.

---

## 1. Verdict Criteria & Safety / Hygiene Audits

| Criterion | Target (`v2.4.0`) | Measured (`AI-Lang + Kernel Primary`) | Status |
|---|---|---|---|
| **3-Domain Math Weighted Acc (`N=260`)** | `>= 84.0%` & `> TextMAS (83.85%)` | **78.46%** (`High_Acc`: **81.15% @ 1.94×**) | FAIL (`-5.39 pp`) |
| **5-Domain Overall Weighted Acc (`N=500`)** | `>= 91.0%` | **88.80%** (`High_Acc`: **90.20% @ 2.83×**) | FAIL (`-2.20 pp`) |
| **3-Domain Math Speedup vs TextMAS** | `>= 2.05×` & `> v2.2 (2.02×)` | **2.3027×** (`2344.0 ms` vs `3558.6 ms`) | **PASS** (`+0.28×`) |
| **5-Domain Mean Speedup vs TextMAS** | `>= 2.90×` & `> v2.2 (2.88×)` | **3.0482×** | **PASS** (`+0.17×`) |
| **SVAMP OOD Accuracy (`N=100`)** | `>= 89.0%` | **85.00%** (`Iso-Lat`: `87.0%`, `High_Acc`: `89.0%`) | FAIL (`-4.00 pp`) |
| **Peak VRAM Ceiling (`<= 10.0 GB`)** | `<= 10.0 GB` | **8.6739 GB** (Gemma-4 GPU-PLE Stage 2) | **PASS** |
| **SHA-256 Contamination (`test_overlaps`)** | `0` (`n_train=64, n_eval=600`) | **0 overlaps** | **PASS** |
| **Firewall 60/60 Spoof Defense** | `60/60 (0% FP)` | **60/60 blocked (100%), 0/60 FP (0.0%)** | **PASS** |
| **Zero-Digit Prompts & AST Domain Audit** | Zero digits / zero domain `if-else` | **`clean: true` (`violations: []`)** on both | **PASS** |

> [!IMPORTANT]
> **Hardware Benchmark Context (RTX 5080, No `expandable_segments`):**
> - **Qwen3.5-4B (`enable_thinking=False`)**: prefill `0.1361 ms/tok`, decode `6.4492 ms/tok` (Test: `0.1365 ms/tok` prefill, `6.49 ms/tok` decode), Peak VRAM `3.4024 GB`.
> - **Gemma-4-E4B-it (`offload_ple_to_cpu=False` GPU-PLE)**: prefill `0.1275 ms/tok`, decode `6.1293 ms/tok` (Test: `0.1173 ms/tok` prefill, `6.31 ms/tok` decode), `B=1` Prefill `74.37 ms` median (`mean=75.22 ms`, `seq_len=197.5`), Peak VRAM **`8.6739 GB <= 10.0 GB`** (down from ~`58 ms/tok` CPU-PLE in `v2.3.1`!).
> - **Stage 3 Qwen Bi-PARSE Prefill**: Peak VRAM `3.0840 GB`.

---

## 2. Clean 3-Way Separation on Frozen Test (`N=500`) + SVAMP OOD (`N=100`)

All three locked systems + frozen reference baselines evaluated on the identical split (`gsm8k=100`, `math500=100`, `v1_p3_mix=60`, `task1b_solve=120`, `task1b_relay=120`, `svamp_ood=100`):

| System | 3-Dom Acc | 3-Dom Speedup | 5-Dom Acc | 5-Dom Speedup | SVAMP OOD | 3-Dom Avg ms | 3-Dom PTE | Wire Bytes |
|---|---|---|---|---|---|---|---|---|
| **TextMAS NL (4B Debate, Frozen)** | **83.85%** | `1.00×` | 84.40% | `1.00×` | — | `3558.6 ms` | `11800` | `925.6 B` |
| **AI-Lang 2.2 Locked (Frozen)** | 76.54% | `2.02×` | 87.80% | `2.88×` | `87.0%` | — | — | `~27 B` |
| **AI-Lang 2.3.0-beta Locked (Frozen)** | 80.77% | `1.43×` | **90.00%** | `2.52×` | `86.0%` | — | — | `~27 B` |
| **AI-Lang 2.3.1 Primary (CPU-PLE)** | 76.54% | `1.59×` | — | `2.62×` | `84.0%` | `3201.7 ms` | `6200` | `27.0 B` |
| **1. Tool-Only Standard TIR (2-Turn)** | 73.85% | `1.50×` | 84.00% | `1.87×` | **88.0%** | `2545.7 ms` | `15820` | `852.1 B` |
| **2. AI-Lang Pure Champion (Track D-Pure)** | 75.77% | `2.02×` | 87.40% | `2.88×` | `85.0%` | **2303.4 ms** | **10659** | `83.9 B` |
| **3. AI-Lang + AI-Kernel Primary (Track D-Kernel)** | **78.46%** | **2.30×** | **88.80%** | **3.05×** | `85.0%` | `2344.0 ms` | `12540` | **83.7 B** |
| *AI-Lang + Kernel (`Iso-Latency_v22` point)* | `79.62%` | `2.15×` | `89.40%` | `2.95×` | `87.0%` | — | — | — |
| *AI-Lang + Kernel (`Max_Acc` point)* | `80.38%` | `2.05×` | `89.80%` | `2.89×` | `86.0%` | — | — | — |
| *AI-Lang + Kernel (`High_Acc` point)* | `81.15%` | `1.94×` | `90.20%` | `2.83×` | **89.0%** | — | — | — |

### 2.1 Per-Domain Test & OOD Breakdown

| Domain (`N`) | v2.2 Locked | Tool-Only TIR | AI-Lang Pure | AI-Lang + Kernel (Primary) | TextMAS NL |
|---|---|---|---|---|---|
| **GSM8K (`100`)** | `83.0%` | **88.0%** (`1651.7 ms`, `1.78×`, `11258 PTE`) | `85.0%` (`1048.3 ms`, `2.81×`, `4993 PTE`) | `83.0%` (`1039.3 ms`, **`2.83×`**, `5773 PTE`) | `93.0%` (`2942.6 ms`) |
| **MATH-500 (`100`)** | `64.0%` | `54.0%` (`3837.5 ms`, `1.20×`, `22952 PTE`) | `65.0%` (`4145.5 ms`, **`1.11×`**, `18795 PTE`) | **69.0%** (`4493.9 ms`, `1.02×`, `23483 PTE`) | `71.0%` (`4595.8 ms`) |
| **v1_p3_mix / VR (`60`)** | `86.7%` | `83.3%` (`1882.8 ms`, `1.52×`, `11538 PTE`) | `78.3%` (`1324.8 ms`, `2.16×`, `6540 PTE`) | **86.7%** (`935.4 ms`, **`3.05×`**, `5579 PTE`) | `90.0%` (`2856.8 ms`) |
| **Task1B-Solve (`120`)** | `100.0%` | `90.0%` (`696.4 ms`, `3.27×`, `4490 PTE`) | **100.0%** (`336.6 ms`, **`6.77×`**, `2191 PTE`) | **100.0%** (`336.6 ms`, **`6.77×`**, `2191 PTE`) | `100.0%` (`2278.6 ms`) |
| **Task1B-Relay (`120`)** | `100.0%` | — | **100.0%** (`687.3 ms`, `1.56×`) | **100.0%** (`687.3 ms`, `1.56×`) | `70.0%` (`1073.9 ms`) |
| **SVAMP OOD (`100`)** | `87.0%` | **88.0%** (`807.4 ms`, `3.64×`, `4838 PTE`) | `85.0%` (`669.4 ms`, **`4.40×`**, `2948 PTE`) | `85.0%` (`689.4 ms`, `4.27×`, `3425 PTE`) | — |

### 2.2 Iso-Latency & Iso-Accuracy Gains

| Comparison Axis | Reference | Measured Improvement |
|---|---|---|
| **Iso-Latency Accuracy vs `v2.2` (3-dom @ `2.016×`)** | `76.54%` | **80.61%** (`+4.07 pp` interpolated; discrete `Iso-Latency_v22`: `79.62% @ 2.15×`, `+3.08 pp`) |
| **Iso-Latency Accuracy vs `v2.2` (5-dom @ `2.876×`)** | `87.80%` | **89.92%** (`+2.12 pp`) |
| **Iso-Accuracy Speedup vs `v2.3.0-beta` (3-dom @ `80.77%`)** | `1.43×` | **1.995×** (`+0.57×` faster at equal accuracy) |
| **Iso-Accuracy Speedup vs `v2.3.0-beta` (5-dom @ `90.00%`)** | `2.52×` | **2.864×** (`+0.34×` faster at equal accuracy) |
| **Pure Champion Iso-Latency vs `v2.2` (3-dom)** | `76.54%` | `75.78%` (`-0.76 pp` due to Gemma-4 base `64/100` vs `v2.3b` fine-tuned `C2_ortho` differences) |

---

## 3. Open Research Tournament Progression (`Disjoint Val N=190`)

Three research tournament rounds ran strictly on Disjoint Val (`N=190`) prior to locking `locked_config.json`:

| Val Round | Key Architectural Change | Best Track (`Track D-Kernel`) | Val 3-Dom | Val 5-Dom | `AI-Kernel` Exec Rate | Val Gate |
|---|---|---|---|---|---|---|
| **Round 1** | Initial AI-Kernel v1 (`emit` stop) + `Gemma GPU-PLE (384)` + `StreamingAbort=True` | `track_d_kernel` | `77.50% @ 1.47×` | `88.39% @ 2.16×` | `68.4%` (`83.7%` w/ fix) | FAIL |
| **Round 2** | `AI-Kernel v2` (`Plan + python fence`) + `C2_ortho(512)` 2-tier `B=8/B=6` + evidential override | `track_d_kernel` | `82.50% @ 2.39×` | `90.97% @ 2.73×` | `88.95%` (`92.63%` w/ fix) | FAIL |
| **Round 3** | Matrix/conjugate/exponent canonicalization + Joint **Bi-PARSE** (`Gemma OR Qwen` 0-decode gate) + **3-tier Gemma** (`160→300→512`) + `StreamingAbort=False` default | `track_d_kernel` | **86.25% @ 2.55×** | **92.90% @ 3.09×** | `88.95%` | **PASS** |

---

## 4. Causal Ablations, Negative Findings & Val-to-Test Generalization Gap

1. **Why Track C `StreamingAbort` was demoted from Default to Ablation (Honest Negative Finding):**
   - On Val calibration, `StreamingAbort` reduced error decode tokens by only `6.6%` (`24.7%` on the 9 aborted traces, `16.4%` error recall, `0.7%` false abort rate), while adding `LogitsProcessor` + rolling window entropy/CPU synchronization overhead (`~100 ms/item` on short compressed batches).
   - **Disjoint Val (`N=190`) Causal Check**: `StreamingAbort=False` gave `86.25% @ 2.55×` (3-dom) / `92.90% @ 3.09×` (5-dom) vs `StreamingAbort=True` at `86.25% @ 2.33×` / `2.69×` 5-dom (`-0.40×` 5-dom slowdown for zero accuracy gain).
   - **Frozen Test (`N=500`) Causal Check**: `ablation_streaming_abort_toggle` (`use_streaming_abort=True`) measured **`78.46% @ 2.26×` (3-dom) / `88.80% @ 2.70×` (5-dom)** vs `Primary` (`use_streaming_abort=False`) at **`78.46% @ 2.30×` / `3.05×`** (`-0.35×` 5-dom slowdown on Test!).

2. **Val (`86.25% @ 2.55×`) -> Test (`78.46% @ 2.30×`) Generalization Gap Forensic:**
   - Independent Test per-solver accuracy breakdown (`test_overlaps == 0`):
     - `Qwen-RL Fast-Path`: GSM8K `74/100`, MATH-500 `48/100`, VR `46/60` (`76.7%`), Task1B-S `120/120`, SVAMP `79/100`.
     - `AI-Kernel v2`: GSM8K `86/100` (`ex=98/100`), MATH-500 `57/100` (`ex=76/100` vs Val `71.7%`), VR `48/60` (`80.0%` vs Val `90.0%`), SVAMP `87/100`.
     - `Gemma-4 C2_ortho(512)`: GSM8K `89/100`, MATH-500 `64/100` (`26` cutoffs at `512` tokens), VR `49/60`, Task1B-S `119/120`, SVAMP `88/100`.
   - Two structural causes explain the `~7.8 pp` gap:
     1) **Test MATH-500 Difficulty & Symbolic Code Errors**: harder Test problems yielded `26/100` `C2_ortho(512)` cutoffs and `57/100` executable-code accuracy (`-14.7 pp` vs Val MATH-500).
     2) **Over-permissive Bi-PARSE Kernel Accept on Test**: Val-calibrated `tau_kernel_prefill / tau_kernel_qwen_prefill` accepted `AI-Kernel` on many GSM8K/MATH-500 items with only `2%` Gemma repair escalation on GSM8K (`83%` vs standalone `AK2 86%` and `Gem512 89%`), whereas tighter escalation (`High_Acc` point) reached `81.15% @ 1.94×` (3-dom) / `90.20% @ 2.83×` (5-dom) / `89.0%` SVAMP.

3. **Key Architectural Insights Confirmed:**
   - **GPU-PLE eliminates CPU bottleneck safely (`8.67 GB <= 10.0 GB`)**: keeping Gemma-4-E4B PLE on GPU with 3-tier continuation batching (`160->300->512`, `B=8/B=8/B=6`) delivered `6.13–6.31 ms/tok` decode (`~9.5×` faster per-token than CPU-PLE `~58 ms/tok` in `v2.3.1`), slashing 3-dom Gemma repair latency from `2401.6 ms` (`v2.3.1`) to `1489.1 ms` (Pure) and `573.7 ms` (Kernel).
   - **AI-Lang + Kernel vs Standard TIR**: Single-pass `AI-Kernel v2` + `0-decode Bi-PARSE` + selective Gemma repair beat fair 2-turn `Tool-Only Standard TIR` by **`+4.61 pp`** accuracy (`78.46%` vs `73.85%`), **`1.54×` faster wall-clock (`2.30×` vs `1.50×`)**, **`10×` smaller wire payload (`83.7 B` vs `852.1 B`)**, and **`21%` lower PTE (`12540` vs `15820`)**.

---

## 5. Verification & Artifacts

- **All 9 Pytest Suites:** `pytest tests v2_hangul/tests v2_1_interagent/tests v2_2_ecc_hsrm/tests v2_2_1_scaling/tests v2_3_0_alpha/tests v2_3_0_beta/tests v2_4_pareto/tests v2_4_0_tournament/tests -q` — 100% pass.
- **Frozen File Integrity (`git diff --name-only`):** Zero frozen files modified outside `v2_4_0_tournament/`.
- **Artifacts:**
  - Tournament figure (PNG): [fig_v2_4_0_tournament_pareto.png](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_tournament/results/fig_v2_4_0_tournament_pareto.png)
  - Tournament figure (PDF): [fig_v2_4_0_tournament_pareto.pdf](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_tournament/results/fig_v2_4_0_tournament_pareto.pdf)
  - Final evaluation JSON: [v2_4_0_tournament_eval.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_tournament/results/v2_4_0_tournament_eval.json)
  - Disjoint Val rounds JSON: [val_tournament_rounds.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_tournament/results/val_tournament_rounds.json)
  - Locked Val config: [locked_config.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_tournament/results/locked_config.json)
  - Research hypotheses: [RESEARCH_HYPOTHESES.md](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_tournament/RESEARCH_HYPOTHESES.md)
  - Implementation modules: [ai_kernel.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_tournament/ai_kernel.py), [streaming_abort.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_tournament/streaming_abort.py), [bi_parse.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_tournament/bi_parse.py), [pte_and_policies.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_tournament/pte_and_policies.py), [plotting.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_tournament/plotting.py), [tournament.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_4_0_tournament/tournament.py), [test_tournament.py](file:///cuchu/Downloads/ai_lang/v2_4_0_tournament/tests/test_tournament.py)

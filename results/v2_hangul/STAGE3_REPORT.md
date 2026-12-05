# AI-Lang 2.0 Stage 3 Report: OPLoRA + Compositional Hangul Jamo + OPSD + EP-GRPO/CISPO/SymPy NS-PRM

> Every metric below is parsed verbatim from executed JSON logs ([`stage3_math_breakthrough.json`](stage3_math_breakthrough.json), [`stage0_language_map.json`](stage0_language_map.json), [`stage2_5_rl_evolved.json`](stage2_5_rl_evolved.json), and [`stage2_5_ko_en_fairness.json`](stage2_5_ko_en_fairness.json)). Frozen v1 assets (`src/ai_lang/`, `results/phase*.json`, `paper/main.tex`) and Stage 0–2.5 logs remain completely untouched. `MATH-500` contamination is verified at **`0 / 500`** (`final_overlap_count = 0`).
>
> **Evaluation Checkpoint Note:** Following two permitted Stage 3 design iterations (`Attempt 1` aborted post-Phase 3B; `Attempt 2` redesigned and completed Phases 3A, 3B, and 3C-1), `Phase 3C-2` (`Gates=UNFROZEN`) was explicitly skipped per user request, and final evaluation (4-domain single-pass inference + 4-way causal audit + uniform FPRM sweep `k ∈ {0, 1, 2, 4}`) was executed directly on the saved **`Qwen3.5-4B_Stage3_3C1`** checkpoint.

![Stage 3 Math Breakthrough Summary](fig_v2_6_stage3_math_breakthrough.png)

---

## 1. Executive Verdict Against Stage 3 Go/No-Go Criteria

| Gate | Target Criterion | Observed Stage 3 Result (`k=1` Official) | Best Uniform Depth (`k=0` FPRM Bypassed) | Status |
|---|---|---|---|---|
| **GSM8K Acc & Speed** | `>= 82.0%` AND `>= 1.8x` faster than `Text-CoT LoRA (1,450.9ms)` (`>= 3.5x` vs `EN-1024 3,087.2ms`) | **`73.0%`** (`63.96 tok`, **`806.2ms`**, **`1.80x`** vs Text-CoT, **`3.83x`** vs EN-1024) | **`77.0%`** (`62.54 tok`, **`766.3ms`**, **`1.89x`** vs Text-CoT, **`4.03x`** vs EN-1024) | **PASS Latency (`1.80x / 3.83x`); MISS Acc (`-9.0%p` at `k=1`, `-5.0%p` at `k=0` vs `82%`)** |
| **MATH-500 Acc & Speed** | `>= 55.0%` AND faster than `Text-CoT LoRA (1,732.4ms)` | **`48.0%`** (`120.08 tok`, **`1,467.1ms`**, **`1.18x`** vs Text-CoT, **`3.33x`** vs EN-1024) | **`51.0%`** (`124.45 tok`, **`1,518.9ms`**, **`1.14x`** vs Text-CoT) | **PASS Latency (`1.18x`); MISS Acc (`-7.0%p` at `k=1`; `-1.0%p` shy of Text-CoT `52%` at `k=0`)** |
| **Multi-Domain Non-Regression** | `task1b_solve >= 99.0%`, `v1_p3_mix >= 78.0%` | `task1b_solve = 96.7%` (`477.1ms`); `v1_p3_mix = 76.7%` (`812.2ms`, `+8.4%p` over Text-CoT `68.3%`) | `task1b_solve = 97.5%` (`527.9ms`) | **MISS Targets (`-2.3%p` T1B at `k=1` / `-1.5%p` at `k=0`; `-1.3%p` P3Mix)** |
| **4-Way Causal Audit (All 4 Domains)** | `cross_swap >= +30%p`, `perm_shuffle >= +15%p`, `pat_control_gap >= +20%p` | `swap`: **`+44.0%p to +92.5%p`** (4/4 PASS)<br>`shuf`: **`+35.0%p to +79.2%p`** (4/4 PASS)<br>`pat_gap`: `+47.5%p` (T1B), `+52.0%p` (GSM8K), `+68.3%p` (P3Mix), `+19.0%p` (`math500`) | At `k=0`: `math500` `pat_gap = +22.0%p` | **PASS `swap` & `shuf` (4/4); `math500` `pat_gap` `-1.0%p` shy at `k=1` (`+22.0%p` at `k=0`)** |
| **Compositional Atom Util (`/24`)** | `>= 50.0%` active utilization across `Op(16) + Role(8)` | `v1_p3_mix = 50.0%` (`12/24`), `task1b_solve = 37.5%` (`9/24`), `math500 = 37.5%` (`9/24`), `gsm8k = 33.3%` (`8/24`) | `math500 k=0 = 50.0%` (`12/24`) | **PARTIAL (`v1_p3_mix` & `math500@k0` hit `50.0%`; T1B/GSM8K `33–37.5%`)** |
| **`OPLoRA` Orthogonality & Purity** | `max_rho_k < 1e-5`, `MATH-500` overlap `= 0/500`, VRAM `<= 14.5 GB` | Init `0.0`, Final **`2.54e-15`**, Overlaps **`0/500`**, Peak VRAM **`6.27 GB`**, Pytest **22/22 PASS** | Same | **STRICT PASS** |

---

## 2. Attempt 1 $\to$ Attempt 2 Redesign Trajectory

### 2.1 Attempt 1 (`task-1440`, Aborted After Phase 3B)
- **Setup:** 2-epoch SFT (`N=2,970`) with `12%` privileged teacher conditioning, higher OPSD learning rate (`1.5e-5`), noisy teacher-rollout sampling (`temp=0.60`), and FP32 LM head active during inference evaluation.
- **Observed Telemetry (`task-1440` log):**
  - `Phase 3A Pre-OPSD`: `gsm8k = 0.730 (59.6 tok, 880.2ms)`, `math500 = 0.520 (91.9 tok, 1,371.7ms)`, `v1_p3_mix = 0.833 (66.3 tok, 839.4ms)` (`VRAM = 4.72 GB`). **Achieved exact `Text-CoT LoRA` parity on `MATH-500` (`52.0%`) and Stage-best `v1_p3_mix` (`83.3%`) right after Phase 3A!**
  - `Phase 3B Post-OPSD` (`256` steps, `mean_rev_kl = 0.2795`, `VRAM = 5.26 GB`): `gsm8k = 0.700` (`-3.0%p`), `math500 = 0.450` (**`-7.0%p` collapse**), `v1_p3_mix = 0.700` (**`-13.3%p` collapse**).
- **Diagnosis & Aborted Redesign:** Weak privileged conditioning in SFT left the teacher adapter under-calibrated, so high-LR pure Reverse-KL distilled noisy temperature-`0.60` rollouts into mode collapse.

### 2.2 Attempt 2 Fixes (`v2_hangul/stage3_math_breakthrough.py`)
1. Expanded teacher-verified SFT compression cache (`v2_hangul/cache/s3_teacher_compressed.json`: `gsm8k 2,030/2,100 = 96.7%`, `math_train 1,269/1,650 = 76.9%`, `0` overlaps with `MATH-500`), scaling SFT to `N=3,120` over `3 epochs` with **`25%` privileged Pass-3 conditioning** (`16/16 = 1.000` teacher sanity check!).
2. Implemented `folded_oplora_eval` + temporary BF16 eval head context for fast apples-to-apples inference while enforcing strict **FP32 LM Head** during OPSD & EP-GRPO training.
3. Stabilized OPSD (`lr=5e-6`, `temp=0.40`, `M=50` periodic sync `[0, 50, 100, 150, 200]`, verified CE stabilization term, automatic `-1.5%p` rollback guard) + SymPy warmup eliminating cold-import timeouts (`sympy_timeouts = 0` across `5,487` RL equations).

---

## 3. Attempt 2 Phase-by-Phase Telemetry & Single-Pass Benchmarks

### 3.1 Training Progression (`Pre-OPSD` $\to$ `Post-OPSD` $\to$ `Post-Phase 3C-1`)

| Phase / Condition | `gsm8k` Acc (`tok`, `ms`) | `math500` Acc (`tok`, `ms`) | `v1_p3_mix` Acc (`tok`, `ms`) | Notes |
|---|---|---|---|---|
| **Stage 2.5 (`T=1`, prior SOTA)** | `0.740` (`58.1t`, `663.7ms`) | `0.460` (`104.1t`, `1,423.0ms`) | — (`T=4`: `0.750`, `718.4ms`) | Baseline without OPLoRA / Compositional Jamo / SymPy |
| **Attempt 2 Phase 3A (SFT, `T=1`)** | `0.740` (`60.3t`, `660.2ms`) | `0.470` (`103.1t`, `1,238.5ms`) | **`0.800`** (`67.8t`, `696.5ms`) | `3,120` disjoint SFT, `OPLoRA layers=128`, `VRAM=4.59 GB` |
| **Attempt 2 Phase 3B (OPSD, `T=1`)** | `0.710` (`56.1t`, `617.1ms`) | `0.470` (`96.4t`, `1,297.0ms`) | **`0.800`** (`64.7t`, `704.6ms`) | `teacher_sanity=1.000`, `rollout_ok=324/472`, `mean_rev_kl=0.2863`, no rollback |
| **Attempt 2 Phase 3C-1 (`k=1` Official)** | `0.730` (`64.0t`, `806.2ms`) | **`0.480`** (`120.1t`, `1,467.1ms`) | `0.767` (`71.1t`, `812.2ms`) | `320 x G=6`, `sym=3,215/5,487 (to=0)`, `silent_rescued=187`, `VRAM=6.27 GB` |
| **Attempt 2 Phase 3C-1 (`k=0` Uniform)** | **`0.770`** (`62.5t`, `766.3ms`) | **`0.510`** (`124.5t`, `1,518.9ms`) | — | Bypassing `FPRM` mid-layer recurrence strictly lifts both benchmarks |

### 3.2 Head-to-Head Comparison Across All Reference Models

| Model / Protocol | Domain | Acc | Tok/Ex | Retry-Adj Tok | Wall-Clock (ms) | Bits/Ex | Speedup vs Text-CoT | Speedup vs EN-1024 | Speedup vs Gemma-4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Gemma-4-E4B-it` (`EN-CoT`) | `task1b_solve` | 0.850 | 260.6 | 306.6 | 2,378.3 | 5,376 | 0.21x | — | 1.00x |
| `Qwen3.5-4B Text-CoT LoRA` | `task1b_solve` | **0.992** | 51.5 | 51.9 | 490.6 | 925 | 1.00x | — | 4.85x |
| `AI-Lang 3.0 (Stage 3, k=1)` | `task1b_solve` | 0.967 | **43.0** | **44.4** | **477.1** | **476** | **1.03x** | — | **4.99x** |
| `AI-Lang 3.0 (Stage 3, k=0)` | `task1b_solve` | 0.975 | 43.7 | 44.8 | 527.9 | 467 | 0.93x | — | 4.51x |
| `Gemma-4-E4B-it` (`EN-CoT`) | `gsm8k` | 0.710 | 270.4 | 380.9 | 2,465.2 | 6,170 | 0.59x | 1.25x | 1.00x |
| `Qwen3.5-4B Text-CoT LoRA` | `gsm8k` | 0.800 | 116.7 | 145.8 | 1,450.9 | 2,093 | 1.00x | 2.13x | 1.70x |
| `Qwen3.5-4B EN-CoT (1024)` | `gsm8k` | **0.930** | 289.0 | 310.7 | 3,087.2 | — | 0.47x | 1.00x | 0.80x |
| `AI-Lang 3.0 (Stage 3, k=1)` | `gsm8k` | 0.730 | 64.0 | 87.6 | 806.2 | 707 | **1.80x** | **3.83x** | **3.06x** |
| `AI-Lang 3.0 (Stage 3, k=0)` | `gsm8k` | **0.770** | **62.5** | **81.2** | **766.3** | **685** | **1.89x** | **4.03x** | **3.22x** |
| `Gemma-4-E4B-it` (`EN-CoT`) | `math500` | 0.190 | 312.2 | 1,643.2 | 2,461.6 | 6,451 | 0.70x | 1.98x | 1.00x |
| `Qwen3.5-4B Text-CoT LoRA` | `math500` | 0.520 | 125.3 | 241.0 | 1,732.4 | 2,318 | 1.00x | 2.82x | 1.42x |
| `Qwen3.5-4B EN-CoT (1024)` | `math500` | **0.690** | 654.7 | 948.9 | 4,882.5 | — | 0.35x | 1.00x | 0.50x |
| `AI-Lang 3.0 (Stage 3, k=1)` | `math500` | 0.480 | **120.1** | 250.2 | **1,467.1** | **1,551** | **1.18x** | **3.33x** | **1.68x** |
| `AI-Lang 3.0 (Stage 3, k=0)` | `math500` | **0.510** | 124.5 | **244.0** | 1,518.9 | 1,634 | 1.14x | 3.21x | 1.62x |
| `Gemma-4-E4B-it` (`EN-CoT`) | `v1_p3_mix` | 0.683 | 289.2 | 423.3 | 2,525.8 | 5,302 | 0.47x | 0.98x | 1.00x |
| `Qwen3.5-4B Text-CoT LoRA` | `v1_p3_mix` | 0.683 | 99.3 | 145.3 | 1,178.3 | 1,569 | 1.00x | 2.09x | 2.14x |
| `Qwen3.5-4B EN-CoT (1024)` | `v1_p3_mix` | **0.817** | 313.7 | 384.1 | 2,464.5 | — | 0.48x | 1.00x | 1.02x |
| `AI-Lang 3.0 (Stage 3, k=1)` | `v1_p3_mix` | **0.767** | **71.1** | **92.7** | **812.2** | **688** | **1.45x** | **3.03x** | **3.11x** |

---

## 4. Pillar-Level Verification & Scientific Findings

### 4.1 Pillar A (`OPLoRA`): Exact Orthogonal Subspace Isolation (`max_rho_k = 2.54e-15`)
- Pre-computed CPU Gram SVD (`k=16`) over `135` target matrices (`max_ortho_err = 1.67e-06`) projected `128` PEFT LoRA modules without creating dense projection matrices.
- Unprojected adapters would have accumulated `unprojected_mean_rho_k = 2.64e-3`, whereas double-sided thin orthogonal projection held post-RL interference strictly to **`max_rho_k = 2.54e-15` (`mean_rho_k = 9.03e-16`)**.

### 4.2 Pillar B (Compositional Hangul Jamo & FPRM Uniform Depth Sweep)
- Replacing the flat 128-codebook (`16.4%–18.8%` utilization in Stage 2.5) with factorized **`Op(16) + Role(8) = 24` dense atoms** raised active atom utilization from ~16% to **`33.3%–50.0%`** (`50.0%` / `12/24` on `v1_p3_mix` and `math500@k0`; `op_util=62.5%` on `math500@k0`), with healthy Zipfian scaling ($\alpha = 2.01–3.28$) and representation dimensionality (`eRank = 9.8–17.5`). Combined bigram syllables remain compact (`6.25%–8.59%` of 128).
- **Critical FPRM Discovery (`k ∈ {0, 1, 2, 4}` Uniform Sweep):**

| `FPRM k_steps` | `task1b_solve` Acc (`ms`) | `gsm8k` Acc (`ms`) | `math500` Acc (`ms`) |
|---|---:|---:|---:|
| **`k = 0` (FPRM bypassed)** | **0.975** (`527.9ms`) | **0.770** (`766.3ms`) | **0.510** (`1,518.9ms`) |
| `k = 1` (Trained RL depth) | 0.967 (`477.1ms`) | 0.730 (`806.2ms`) | 0.480 (`1,467.1ms`) |
| `k = 2` | 0.933 (`471.0ms`) | 0.730 (`759.9ms`) | 0.420 (`1,475.3ms`) |
| `k = 4` | 0.583 (`1,390.2ms`) | 0.490 (`1,613.4ms`) | 0.200 (`1,604.1ms`) |

  - Every domain monotonically degrades as mid-layer damped iterations increase from `k=0 -> 1 -> 2 -> 4` (`gsm8k`: `77% -> 73% -> 73% -> 49%`, `math500`: `51% -> 48% -> 42% -> 20%`). Even uniform mid-layer fixed-point refinement injected residual drift relative to the unmodified Qwen3.5 hidden manifold (`k=0`).

### 4.3 Pillar C & D (`OPSD` + `EP-GRPO+CISPO+SymPy NS-PRM`) & 4-Way Causal Audit

| Domain | Clean (`k=1`) | Ablation Drop ($K \to 0$) | Cross-Swap Drop | Perm-Shuffle Drop | `PaT` Gap | SymPy Step Pass Rate (`eqs`) |
|---|---:|---:|---:|---:|---:|---:|
| `task1b_solve` | 0.967 | +0.250 | **+0.925** | **+0.792** | **+0.475** | 36.0% (`325`) |
| `gsm8k` | 0.730 | +0.530 | **+0.720** | **+0.610** | **+0.520** | **95.6%** (`321`) |
| `math500` | 0.480 | +0.400 | **+0.440** | **+0.350** | +0.190 (`k=0`: **+0.220**) | 31.8% (`314`) |
| `v1_p3_mix` | 0.767 | +0.667 | **+0.733** | **+0.733** | **+0.683** | 58.6% (`249`) |

- **SymPy NS-PRM** verified **`3,215 / 5,487` (`58.6%`)** intermediate equations during Phase 3C-1 RL with **zero (`0`) timeouts** under the strict 100ms guard, and **EP-GRPO rescued `187` silent zero-variance rollout groups**, while **`gsm8k` test traces achieved `95.6%` SymPy equation consistency**.
- Compute totals logged cleanly: `active_params = 62,629,382`, `total_tokens = 6,413,983`, `train_tflops = 2,410.22`, `verifier_calls = 1,920`, `peak_vram_gb = 6.27 GB`.

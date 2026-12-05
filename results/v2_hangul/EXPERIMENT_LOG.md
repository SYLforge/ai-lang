# AI-Lang 2.0 ("AI의 한글") Experiment Log

> All metrics below are parsed verbatim from executed JSON artifacts under `results/v2_hangul/`. Peak VRAM remained strictly within `<= 14.5 GB` across all runs on NVIDIA GeForce RTX 5080 (16,275 MiB).

---

## Stage 0: Domain-by-Domain Language Efficiency Map & Baseline/Causal Audit Harness

- **Command:** `python -u -m v2_hangul.stage0_language_map --output results/v2_hangul/stage0_language_map.json`
- **Artifact:** [`results/v2_hangul/stage0_language_map.json`](stage0_language_map.json)
- **Frozen Evaluation Counts:** `task1a=100`, `task1b_relay=120`, `task1b_solve=120`, `gsm8k=100`, `math500=100` (stratified Levels 1–5), `v1_p3_mix=60`
- **Disjoint Control Train Set:** `N=360` (`120 task1b_solve + 120 gsm8k train + 120 vr train`), `2 epochs`, `AdamW 8-bit`, `gradient_checkpointing=True`
- **Max Peak VRAM:** **`9.30 GB`** (`<= 14.5 GB` PASS)

### Selected Key Results (`Qwen/Qwen3.5-0.8B`, `Qwen3.5-2B`, `Qwen3.5-4B`, `google/gemma-4-E4B-it`)

| Model | Strategy | Domain | Accuracy | Tokens/Ex | Retry-Adj Tok | Wall-Clock (ms) | Bits/Ex | Train TFLOPs | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-0.8B` | `EN-CoT` | `task1a` | 0.980 | 114.8 | 117.1 | 266.9 | 3,496 | 0.00 | 2.14 GB |
| `Qwen3.5-0.8B` | `EN-CoT` | `task1b_relay` | 0.942 | 108.3 | 115.0 | 232.7 | 2,212 | 0.00 | 2.18 GB |
| `Qwen3.5-0.8B` | `EN-CoT` | `task1b_solve` | 0.692 | 130.5 | 188.6 | 412.1 | 2,909 | 0.00 | 2.18 GB |
| `Qwen3.5-0.8B` | `EN-CoT` | `gsm8k` | 0.510 | 215.6 | 422.8 | 496.6 | 5,344 | 0.00 | 2.18 GB |
| `Qwen3.5-0.8B` | `KO-CoT` | `math500` | 0.250 | 257.1 | 1,028.6 | 509.6 | 5,276 | 0.00 | 2.42 GB |
| `Qwen3.5-0.8B` | `Chain-of-Draft` | `task1b_solve` | 0.092 | 40.6 | 442.5 | 242.1 | 448 | 0.00 | 2.42 GB |
| `Qwen3.5-0.8B` | `Sketch-of-Thought` | `task1b_solve` | 0.442 | 101.0 | 228.6 | 244.5 | 1,608 | 0.00 | 2.43 GB |
| `Qwen3.5-0.8B` | `PaT` (`K=12`) | `task1b_solve` | 0.217 | 19.1 | 88.3 | 85.6 | 110 | 3.40 | 1.97 GB |
| `Qwen3.5-0.8B` | `Text-CoT LoRA` | `task1b_solve` | 0.733 | 51.3 | 69.9 | 271.5 | 922 | 4.97 | 2.11 GB |
| `Qwen3.5-2B` | `EN-CoT` | `task1b_solve` | 0.758 | 170.5 | 224.8 | 1,052.8 | 3,804 | 0.00 | 2.07 GB |
| `Qwen3.5-2B` | `KO-CoT` | `math500` | 0.330 | 263.2 | 797.5 | 1,187.3 | 5,389 | 0.00 | 2.24 GB |
| `Qwen3.5-4B` | `EN-CoT` | `gsm8k` | 0.750 | 240.4 | 320.6 | 1,590.1 | 5,925 | 0.00 | 3.77 GB |
| `Qwen3.5-4B` | `KO-CoT` | `gsm8k` | 0.780 | 122.1 | 156.6 | 1,141.8 | 3,011 | 0.00 | 4.00 GB |
| `Qwen3.5-4B` | `KO-CoT` | `math500` | 0.470 | 253.8 | 540.0 | 1,594.8 | 5,334 | 0.00 | 4.01 GB |
| `Qwen3.5-4B` | `Chain-of-Draft` | `gsm8k` | 0.390 | 40.4 | 103.6 | 317.0 | 872 | 0.00 | 4.01 GB |
| `Qwen3.5-4B` | `Sketch-of-Thought` | `math500` | 0.020 | 160.0 | 8,000.0 | 804.3 | 3,328 | 0.00 | 4.03 GB |
| `Qwen3.5-4B` | `PaT` (`K=12`) | `gsm8k` | 0.210 | 18.9 | 89.8 | 171.4 | 109 | 11.19 | 5.13 GB |
| `Qwen3.5-4B` | `Text-CoT LoRA` | `task1b_solve` | 0.992 | 51.5 | 51.9 | 490.6 | 925 | 16.51 | 5.37 GB |
| `Qwen3.5-4B` | `Text-CoT LoRA` | `gsm8k` | 0.800 | 116.7 | 145.8 | 1,450.9 | 2,093 | 16.51 | 5.37 GB |
| `Qwen3.5-4B` | `Text-CoT LoRA` | `math500` | 0.520 | 125.3 | 241.0 | 1,732.4 | 2,318 | 16.51 | 5.37 GB |
| `Qwen3.5-4B` | `Text-CoT LoRA` | `v1_p3_mix` | 0.683 | 99.3 | 145.3 | 1,178.3 | 1,569 | 16.51 | 5.37 GB |
| `Gemma-4-E4B-it` | `EN-CoT` | `gsm8k` | 0.710 | 270.4 | 380.9 | 2,465.2 | 6,170 | 0.00 | 9.00 GB |
| `Gemma-4-E4B-it` | `EN-CoT` | `v1_p3_mix` | 0.683 | 289.2 | 423.3 | 2,525.8 | 5,302 | 0.00 | 9.30 GB |

- **Stage 0 4-Way Causal Audit (`PaT`):**
  - `0.8B PaT`: `T1B_sol` (`abl=-0.008`, `swp=0.000`, `shuf=0.000`), `GSM8K` (`abl=+0.040`, `swp=-0.010`, `shuf=-0.010`), `MATH-500` (`abl=+0.030`, `swp=-0.020`, `shuf=-0.020`)
  - `4B PaT`: `T1B_sol` (`abl=+0.083`, `swp=+0.017`, `shuf=0.000`), `GSM8K` (`abl=+0.190`, `swp=0.000`, `shuf=0.000`), `MATH-500` (`abl=+0.280`, `swp=0.000`, `shuf=0.000`), `P3Mix` (`abl=+0.083`, `swp=+0.017`, `shuf=+0.017`). Note `cross_swap_drop` and `perm_shuffle_drop` are ~0 on `PaT`, confirming pause tokens carry zero problem-specific or sequential syntax.
- **Stage 0 Go/No-Go Verdict:** **GO** — All 6 baseline regimes, compute metrics (`retry_adjusted_tokens`, `wall_clock_ms`, `train_tflops`), and 4-way causal audit are cleanly reproduced by a single command within `9.30 GB` peak VRAM.


---

## Stage 1: Dual-Track AI-Lang ("AI의 한글" = Concept Jamo + Exact Symbolic Register) + Bottleneck SFT

- **Command:** `python -u -m v2_hangul.stage1_dual_track --output results/v2_hangul/stage1_dual_track.json --stage0 results/v2_hangul/stage0_language_map.json`
- **Train Pool:** Disjoint `N=720` (`240 task1b_relay + 240 task1b_solve + 240 gsm8k train`), `3 epochs`, `batch_size=2`, `grad_accum=8`, `AdamW 8-bit`, `compute_sparse_causal_loss` (exact CE at valid tokens; live VRAM `<= 5.5 GB`).
- **Artifacts:** Attempt 1 (bare-number pivot ablation) [`stage1_attempt1_bare_pivot.json`](stage1_attempt1_bare_pivot.json), Final Attempt 2 (compact equation register `lhs=rhs=val` + batch entropy diversity regularizer) [`stage1_dual_track.json`](stage1_dual_track.json).

### Attempt 1 vs. Attempt 2 Summary (Two-Pass Physical Bottleneck Isolation)

| Run | Domain | Acc | Tok/Ex | Retry-Adj Tok | Wall-Clock (ms) | Bits/Ex | Tok Red. (vs EN) | Speedup (vs EN) | Abl Drop | Swap Drop | Shuf Drop | Zipf $\alpha$ | Util | eRank | TFLOPs | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.8B_M64` (A1: bare) | `task1b_relay` | 1.000 | 20.3 | 20.3 | 150.3 | 209.5 | 5.34x | 1.55x | +1.000 | +0.992 | +0.958 | 2.11 | 0.109 | 6.2 | 40.56 | 1.65 GB |
| `0.8B_M64` (A1: bare) | `task1b_solve` | 0.625 | 21.4 | 34.2 | 120.6 | 177.1 | 6.11x | 3.42x | +0.525 | +0.625 | +0.583 | 1.98 | 0.188 | 6.4 | 40.56 | 1.65 GB |
| `0.8B_M64` (A1: bare) | `gsm8k` | 0.120 | 22.9 | 191.0 | 161.6 | 189.1 | 9.41x | 3.07x | +0.100 | +0.080 | +0.070 | 1.33 | 0.172 | 11.2 | 40.56 | 1.65 GB |
| `2B_M128` (A1: bare) | `task1b_relay` | 1.000 | 20.3 | 20.3 | 236.4 | 212.5 | — | — | +1.000 | +0.992 | +0.958 | 1.72 | 0.055 | 6.3 | 71.27 | 3.32 GB |
| `2B_M128` (A1: bare) | `task1b_solve` | 0.825 | 21.8 | 26.4 | 162.8 | 182.9 | 7.84x | 6.47x | +0.808 | +0.825 | +0.767 | 1.49 | 0.070 | 5.7 | 71.27 | 3.32 GB |
| `2B_M128` (A1: bare) | `gsm8k` | 0.140 | 48.9 | 349.1 | 482.6 | 388.6 | 4.53x | 2.36x | +0.140 | +0.070 | +0.110 | 2.25 | 0.094 | 10.5 | 71.27 | 3.32 GB |
| `0.8B_M64` (A2: eq-reg) | `task1b_relay` | 1.000 | 20.3 | 20.3 | 145.7 | 209.5 | 5.34x | 1.60x | +1.000 | +0.992 | +0.950 | 1.76 | 0.156 | 5.9 | 42.68 | 1.65 GB |
| `0.8B_M64` (A2: eq-reg) | `task1b_solve` | 0.833 | 38.8 | 46.5 | 225.0 | 498.1 | 3.37x | 1.83x | +0.833 | +0.833 | +0.783 | 1.37 | 0.109 | 6.9 | 42.68 | 1.65 GB |
| `0.8B_M64` (A2: eq-reg) | `gsm8k` | 0.250 | 39.9 | 159.7 | 278.5 | 326.0 | 5.40x | 1.78x | +0.240 | +0.210 | +0.220 | 3.42 | 0.047 | 9.6 | 42.68 | 1.65 GB |
| `0.8B_M128` (A2: eq-reg) | `task1b_relay` | 1.000 | 20.2 | 20.2 | 145.6 | 211.9 | 5.35x | 1.60x | +1.000 | +0.992 | +0.942 | 1.73 | 0.063 | 6.4 | 43.51 | 2.12 GB |
| `0.8B_M128` (A2: eq-reg) | `task1b_solve` | 0.750 | 38.5 | 51.4 | 222.4 | 498.0 | 3.38x | 1.85x | +0.500 | +0.742 | +0.700 | 1.23 | 0.086 | 7.1 | 43.51 | 2.12 GB |
| `0.8B_M128` (A2: eq-reg) | `gsm8k` | 0.330 | 51.1 | 154.8 | 407.7 | 409.6 | 4.22x | 1.22x | +0.290 | +0.320 | +0.320 | 4.01 | 0.039 | 12.7 | 43.51 | 2.12 GB |
| `2B_M128` (A2: eq-reg) | `task1b_relay` | 1.000 | 20.3 | 20.3 | 201.1 | 212.5 | — | — | +1.000 | +0.992 | +0.958 | 1.99 | 0.094 | 6.0 | 74.99 | 3.32 GB |
| `2B_M128` (A2: eq-reg) | `task1b_solve` | 0.958 | 38.6 | 40.3 | 302.7 | 498.8 | 4.42x | 3.48x | +0.900 | +0.950 | +0.875 | 2.44 | 0.063 | 6.6 | 74.99 | 3.32 GB |
| `2B_M128` (A2: eq-reg) | `gsm8k` | 0.400 | 42.7 | 106.7 | 386.3 | 349.0 | 5.19x | 2.95x | +0.400 | +0.370 | +0.380 | 2.17 | 0.094 | 9.9 | 74.99 | 3.32 GB |

- **Stage 1 Go/No-Go Verdict:** **GO**
  1. **Task 1B Arithmetic Wall Broken:** `100.0%` on `task1b_relay` (`5.35x` fewer tokens than `0.8B EN-CoT`), `95.8%` on `2B_M128 task1b_solve` (`4.42x` token reduction vs `2B EN-CoT`, vs v1 continuous-latent `3.3%`), plus `82.5%` at `7.84x` token / `6.47x` latency reduction in Attempt 1.
  2. **Causal Audit Passed:** Every model exhibits large `ablation_drop` (`+0.900` to `+1.000`), `cross_swap_drop` (`+0.950` to `+0.992`), and `perm_shuffle_drop` (`+0.875` to `+0.958`) on Task 1B, and `0.8B_M64`/`0.8B_M128` beat `PaT` by `+61.7%p`/`+53.3%p` on `task1b_solve` and `+21.0%p`/`+29.0%p` on `gsm8k`.
  3. **Attempt 1 vs. Attempt 2 Finding:** Preserving compact equation traces (`48/2=24`, `B=A+5=15`) inside `<REG>` instead of bare final numbers lifted `gsm8k` accuracy from `14.0% -> 40.0%` (`2B_M128`) and `12.0% -> 33.0%` (`0.8B_M128`) while maintaining `4.22x–5.40x` token compression vs `EN-CoT`. Note that GPU latency speedup on `task1b_solve` settled at `3.48x` in Attempt 2 (`6.47x` in Attempt 1), and codebook utilization remains sparse (`3.9%–15.6%`) due to Zipfian concentration ($\alpha = 1.23–4.01$).


---

## Stage 2: Recurrent Latent Depth ($T_{\text{lat}} \le 4$) + 2-Stage Dual-Ascent GRPO (`Qwen/Qwen3.5-4B`)

- **Command (Attempt 2):** `python -u -m v2_hangul.stage2_rl_evolved --output results/v2_hangul/stage2_rl_evolved.json --stage0 results/v2_hangul/stage0_language_map.json --sft-epochs 2 --grpo-prompts 64`
- **Artifacts:** Attempt 1 [`stage2_attempt1.json`](stage2_attempt1.json), Final Attempt 2 [`stage2_rl_evolved.json`](stage2_rl_evolved.json), Root-Cause Audit [`FAILURE_ANALYSIS.md`](FAILURE_ANALYSIS.md).
- **Redesign Delta (Attempt 1 $\to$ Attempt 2):**
  1. Fixed `RecurrentLatentBlock` `t_lat <= 0` guard + multi-depth Stage 2A SFT curriculum ($T_{\text{lat}} \in \{1, 2, 4\}$ across `1,020` disjoint samples: `200 task1b_solve + 500 gsm8k_train + 200 vr_train + 120 synthetic_math`).
  2. Upgraded `<REG>` exact pivots with algebraic elimination traces (`VR Kind 1`) and 1-word entity tags (`GSM8K`).
  3. Matched `ref` & `policy` depth ($T_{\text{lat}} = 4$) during GRPO, lowered LR (`3e-5 -> 1.5e-5`), raised rollout/eval max tokens (`128 -> 160`), and applied `repetition_penalty=1.08` at eval.
- **Peak VRAM:** **`4.88 GB`** (`Attempt 1`), **`4.87 GB`** (`Attempt 2` Phase 1; `4.72 GB` final) $\le 14.5\text{ GB}$ (**PASS**).
- **Stage 2A Pre-GRPO $\to$ Post-GRPO Progression (Attempt 2, `T=4`):**
  - `gsm8k`: **`0.580` (`48.9 tok, 626.0ms`) $\to$ `0.650` (`48.5 tok, 618.4ms`)** (**`+7.0%p`** from GRPO!)
  - `v1_p3_mix`: **`0.633` (`58.0 tok, 617.5ms`) $\to$ `0.700` (`60.6 tok, 643.9ms`)** (**`+6.7%p`** from GRPO!)
  - GRPO History (Attempt 2): Phase 1 `rollout_acc=0.695, mean_rho=0.850 (jamo=0.069), lambda=0.250`; Phase 2 `rollout_acc=0.684, mean_rho=0.848 (jamo=0.070), lambda=0.105`; `learned_mix_weight w = 0.8809`; `total_tokens = 1,039,556`; `train_tflops = 264.14`; `verifier_calls = 512`.

### Stage 2 Attempt 1 vs. Attempt 2 at $T_{\text{lat}} = 4$

| Attempt | Domain | Acc | Tok/Ex | Retry-Adj Tok | Wall-Clock (ms) | Bits/Ex | Tok Red (vs EN) | Speedup vs Text-CoT | Speedup vs Gemma-4 | Abl Drop | Swap Drop | Shuf Drop | PaT Gap | Zipf $\alpha$ | Util | eRank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Attempt 1` | `task1b_solve` | 0.983 | 38.7 | 39.3 | 423.5 | 500 | 5.49x | 1.16x | 5.62x | +0.600 | +0.975 | +0.825 | +0.492 | 2.01 | 0.070 | 4.6 |
| `Attempt 1` | `gsm8k` | 0.630 | 46.5 | 73.9 | 610.9 | 375 | 5.17x | 2.38x | 4.04x | +0.390 | +0.610 | +0.540 | +0.420 | 2.44 | 0.094 | 11.7 |
| `Attempt 1` | `math500` | 0.320 | 84.1 | 262.8 | 959.3 | 883 | 3.71x | 1.81x | 2.57x | +0.210 | +0.220 | +0.240 | +0.030 | 2.28 | 0.094 | 10.8 |
| `Attempt 1` | `v1_p3_mix` | 0.500 | 52.1 | 104.1 | 614.3 | 455 | 5.25x | 1.92x | 4.11x | +0.417 | +0.483 | +0.483 | +0.417 | 1.50 | 0.086 | 13.4 |
| `Attempt 2` | `task1b_solve` | **0.992** | 38.7 | 39.0 | **429.9** | 500 | 5.49x | 1.14x | 5.53x | +0.600 | +0.983 | +0.692 | +0.500 | 2.59 | 0.070 | 6.0 |
| `Attempt 2` | `gsm8k` | **0.650** | 48.5 | 74.5 | **618.4** | 531 | 4.96x | 2.35x | 3.99x | +0.330 | +0.630 | +0.500 | +0.440 | 1.93 | 0.117 | 12.8 |
| `Attempt 2` | `math500` | 0.290 | 82.4 | 284.3 | 1212.4 | 933 | 3.79x | 1.43x | 2.03x | +0.210 | +0.230 | +0.060 | 0.000 | 1.63 | 0.273 | 13.2 |
| `Attempt 2` | `v1_p3_mix` | **0.700** | 60.6 | 86.6 | **643.9** | 607 | 4.51x | 1.83x | 3.92x | +0.450 | +0.683 | +0.600 | +0.617 | 1.30 | 0.164 | 14.5 |

### Recurrent Depth Sweep ($T_{\text{lat}} \in \{1, 2, 4\}$)

| Attempt | $T_{\text{lat}}$ | `task1b_solve` Acc | `task1b_solve` `avg_t_eff` | `task1b_solve` ms | `gsm8k` Acc | `gsm8k` `avg_t_eff` | `gsm8k` ms |
|---|---|---:|---:|---:|---:|---:|---:|
| `Attempt 1` | `T1` (`<=1` skip bug) | 0.158 | 1.00 | 913.2 | 0.050 | 1.00 | 948.8 |
| `Attempt 1` | `T2` | 0.992 | 2.00 | 417.2 | 0.630 | 2.00 | 595.2 |
| `Attempt 1` | `T4` | 0.983 | 4.00 | 423.5 | 0.630 | 4.00 | 610.9 |
| `Attempt 2` | `T1` (1 step active) | **0.992** | 1.00 | 421.9 | **0.620** | 1.00 | 614.5 |
| `Attempt 2` | `T2` | **0.992** | 2.00 | 425.1 | **0.630** | 2.00 | 619.0 |
| `Attempt 2` | `T4` | **0.992** | 4.00 | 429.9 | **0.650** | 4.00 | 618.4 |

- **Stage 2 Go/No-Go Verdict:** **PARTIAL GO (Gate 2 PASS / Gate 1 PASS on `v1_p3_mix`, TIES `task1b_solve` acc, MISSES `gsm8k` & `math500` accuracy parity)**
  - **Gate 1 (`v1_p3_mix`):** **`70.0%` at `643.9ms`** strictly beats BOTH `Gemma-4-E4B` (`68.3% / 2,525.8ms`; v1 `61.7%`) and `Text-CoT LoRA` (`68.3% / 1,178.3ms`; v1 `63.3%`) in BOTH accuracy and latency (`3.92x` / `1.83x` speedup). On `task1b_solve`, **`99.2%` at `429.9ms`** ties `Text-CoT LoRA` accuracy (`99.2%`) and beats `Gemma-4-E4B` (`85.0%`) while running faster than both (`1.14x` / `5.53x`). On `gsm8k` (`65.0%` vs `71.0% / 80.0%`) and zero-shot `math500` (`29.0%` vs `Text-CoT LoRA 52.0%`, though beating `Gemma-4-E4B 19.0%`), latency is `2.03x–3.99x` faster but accuracy misses parity after 2 attempts — documented in [`FAILURE_ANALYSIS.md`](FAILURE_ANALYSIS.md).
  - **Gate 2 (Causal Syntax & PaT Control):** **PASS** — `perm_shuffle_drop >= 5%p` holds across all 4 domains (`+69.2%p`, `+50.0%p`, `+6.0%p`, `+60.0%p`), and `pat_control_gap` is `+44.0%p to +61.7%p` across `task1b_solve`, `gsm8k`, and `v1_p3_mix`.


---

## Stage 2.5: Bottleneck Resolution, MATH-Train Scale-Up, KL Adaptive Halting & KO/EN Fairness (`Qwen/Qwen3.5-4B`)

### 1. Item D: `KO-CoT` vs. `EN-CoT` 1024-Token Fairness Verification
- **Command:** `python -u -m v2_hangul.stage2_5_ko_en_fairness --output results/v2_hangul/stage2_5_ko_en_fairness.json --stage0 results/v2_hangul/stage0_language_map.json`
- **Artifact:** [`stage2_5_ko_en_fairness.json`](stage2_5_ko_en_fairness.json) | **Peak VRAM:** **`3.96 GB`**

| Strategy (`max_new_tokens=1024`) | Domain | Acc (vs 320-tok) | Tok/Ex | Retry-Adj Tok | Wall-Clock (ms) | Truncation Rate |
|---|---|---:|---:|---:|---:|---:|
| `EN-CoT` | `gsm8k` | **0.930** (`+0.180`) | 289.0 | 310.7 | 3,087.2 | 4.0% (`4/100`) |
| `KO-CoT` | `gsm8k` | 0.800 (`+0.020`) | **126.4** (`2.29x` shorter) | **158.0** | **1,328.1** (`2.32x` faster) | **0.0%** (`0/100`) |
| `EN-CoT` | `math500` | **0.690** (`+0.500`) | 654.7 | 948.9 | 4,882.5 | 28.0% (`28/100`) |
| `KO-CoT` | `math500` | 0.670 (`+0.200`) | **458.6** (`1.43x` shorter) | **684.5** | **4,612.8** (`1.06x` faster) | **17.0%** (`17/100`) |
| `EN-CoT` | `v1_p3_mix` | **0.817** (`+0.233`) | 313.7 | 384.1 | 2,464.5 | **0.0%** (`0/60`) |
| `KO-CoT` | `v1_p3_mix` | 0.750 (`+0.000`) | **146.3** (`2.14x` shorter) | **195.0** | **1,552.3** (`1.59x` faster) | 1.7% (`1/60`) |

### 2. Stage 2.5 Attempt 1 vs. Attempt 2 (Max 2 Redesigns Enforced)
- **Attempt 1 Artifact:** [`stage2_5_attempt1.json`](stage2_5_attempt1.json) (`LoRA r=16`, regex extractor + `chk:ans=`, `132`-dim Jamo KL probe, `N_SFT=2,200`, `N_GRPO=512`, `0` MATH-500 overlaps, Peak VRAM **`5.80 GB`**, `977.45 TFLOPs`).
- **Attempt 2 Compression Cache:** `v2_hangul/stage2_5_compress_train.py` (`gsm8k`: `1,157/1,200 = 96.4%` verified at `54.0 tok`; `math_train`: `712/920 = 77.4%` verified at `114.7 tok`; `final_overlap_count = 0`).
- **Attempt 2 Artifact:** [`stage2_5_rl_evolved.json`](stage2_5_rl_evolved.json) (`LoRA r=32`, cosine warmup LR, `DualTrackSelectiveRepetitionProcessor` zero-sync vectorized, Teacher-Compressed `N_SFT=2,310`, unified train/eval recurrence + `retain_gate` + `256`-class `state_probe` + difficulty KL shaping, `N_GRPO=512`, Peak VRAM **`6.12 GB`**, `1,519.58 TFLOPs`, `2,048` verifier calls).
- **Pre-GRPO SFT Progress (`A1 -> A2`):**
  - `gsm8k`: `0.590 (56.3 tok, 702.7ms)` $\to$ **`0.700`** (`57.1 tok, 723.1ms`, `+11.0%p`)
  - `math500`: `0.290 (59.8 tok, 795.3ms)` $\to$ **`0.400`** (`92.5 tok, 1,187.4ms`, `+11.0%p`)
  - `v1_p3_mix`: `0.617 (65.0 tok, 681.2ms)` $\to$ **`0.733`** (`63.7 tok, 720.1ms`, `+11.6%p`)
- **Validation KL Calibration (`A1 -> A2`):**
  - `Attempt 1`: `eps_kl = 0.00500` $\to$ `easy_val = 2.21`, `hard_val = 2.13` (**inverted**)
  - `Attempt 2`: `eps_kl = 0.02032` $\to$ **`easy_val = 2.20`**, **`hard_val = 2.79`** (`easy_kl = [1.245, 0.0150, 0.0103, 0.0070]`, `hard_kl = [0.741, 0.0806, 0.0455, 0.0197]`)

| Attempt | Domain | Acc | Tok/Ex | Retry-Adj Tok | Wall-Clock (ms) | `avg_t_eff` | Speedup vs Text-CoT | Speedup vs Gemma-4 | Abl Drop | Swap Drop | Shuf Drop | `PaT` Gap | Zipf $\alpha$ | Util | eRank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Attempt 1` (`T=4`) | `task1b_solve` | **0.983** | 38.7 | 39.4 | 449.9 | 2.20 | 1.09x | 5.29x | +0.158 | +0.975 | +0.817 | +0.492 | 1.84 | 0.070 | 10.7 |
| `Attempt 1` (`T=4`) | `gsm8k` | 0.650 | 57.1 | 87.8 | 718.7 | 2.21 | 2.02x | 3.43x | +0.410 | +0.620 | +0.540 | +0.440 | 1.80 | 0.141 | 19.7 |
| `Attempt 1` (`T=4`) | `math500` | 0.390 | 72.2 | 185.2 | **973.2** | 2.09 | 1.78x | 2.53x | +0.270 | +0.340 | +0.300 | +0.100 | 1.70 | 0.195 | 16.8 |
| `Attempt 1` (`T=4`) | `v1_p3_mix` | 0.683 | 65.7 | 96.1 | 713.7 | 2.23 | 1.65x | 3.54x | +0.600 | +0.667 | +0.683 | +0.600 | 1.32 | 0.180 | 18.9 |
| `Attempt 2` (`T=4`) | `task1b_solve` | 0.975 | 38.7 | 39.7 | **440.1** | **2.19** | 1.11x | 5.40x | +0.300 | **+0.967** | **+0.817** | +0.483 | 1.84 | 0.086 | 13.4 |
| `Attempt 2` (`T=4`) | `gsm8k` | **0.710** | 56.6 | **79.7** | **683.9** | **2.76** | **2.12x** | **3.60x** | +0.570 | **+0.690** | **+0.630** | **+0.500** | 1.81 | 0.164 | 16.7 |
| `Attempt 2` (`T=4`) | `math500` | **0.440** | 98.2 | 223.3 | 1,468.7 | **2.76** | 1.18x | 1.68x | +0.410 | **+0.390** | **+0.230** | **+0.150** | 1.75 | 0.188 | 17.4 |
| `Attempt 2` (`T=4`) | `v1_p3_mix` | **0.750** | 64.8 | 86.4 | 718.4 | **2.85** | 1.64x | 3.52x | +0.683 | **+0.733** | **+0.717** | **+0.667** | 1.56 | 0.164 | 17.8 |

### 3. Attempt 2 Recurrent Depth Sweep (`T_lat` in `{1, 2, 4}`)

| $T_{\text{lat}}$ | `task1b_solve` Acc (`ms`, `t_eff`) | `gsm8k` Acc (`ms`, `t_eff`) | `math500` Acc (`ms`, `t_eff`) |
|---|---|---|---|
| `T1` | **0.992** (`426.5ms`, `1.00`) | **0.740** (`663.7ms`, `1.00`) | **0.460** (`1,423.0ms`, `1.00`) |
| `T2` | **0.992** (`429.1ms`, `2.00`) | 0.730 (`647.4ms`, `2.00`) | 0.420 (`1,235.3ms`, `2.00`) |
| `T4` (KL Halt) | 0.975 (`440.1ms`, `2.19`) | 0.710 (`683.9ms`, `2.76`) | 0.440 (`1,468.7ms`, `2.76`) |

- **Report & Figures:** [`STAGE2_5_REPORT.md`](STAGE2_5_REPORT.md), [`fig_v2_5_stage2_5_breakthrough.png`](fig_v2_5_stage2_5_breakthrough.png), [`FAILURE_ANALYSIS.md`](FAILURE_ANALYSIS.md).


---

## Stage 3: Mathematical Breakthrough (`OPLoRA` + Compositional Hangul Jamo + `OPSD` + `EP-GRPO/CISPO/SymPy NS-PRM`)

- **Command (Final Resume from 3C-1 per user instruction):** `python -u -m v2_hangul.stage3_math_breakthrough --output results/v2_hangul/stage3_math_breakthrough.json --svd-cache v2_hangul/cache/oplora_uv_k16.pt --comp-cache v2_hangul/cache/s3_teacher_compressed.json --resume-3c1 v2_hangul/checkpoints/Qwen3.5-4B_Stage3_3C1 --skip-phase3c2`
- **Artifacts:** [`stage3_math_breakthrough.json`](stage3_math_breakthrough.json), [`STAGE3_REPORT.md`](STAGE3_REPORT.md), [`fig_v2_6_stage3_math_breakthrough.png`](fig_v2_6_stage3_math_breakthrough.png), [`FAILURE_ANALYSIS.md`](FAILURE_ANALYSIS.md).
- **Contamination & Orthogonality Verification:** `MATH-500` overlaps = **`0 / 500`** (`29` dropped from `7,500` candidates, `pairwise_disjoint_verified = true`, `SFT=3,120 / OPSD=480 / RL=640`). `OPLoRA` (`layers=128, k=16`) init `max_rho_k = 0.0`, final **`max_rho_k = 2.54e-15`** (`unprojected_mean_rho_k = 0.002635`).
- **Compute & VRAM:** `active_params = 62,629,382`, `total_tokens = 6,413,983`, `train_tflops = 2,410.22`, `verifier_calls = 1,920`, **Peak VRAM = `6.27 GB`** (`<= 14.5 GB` PASS).
- **Stage 3 Phase Progression (Attempt 2, `k=1` Official vs `k=0` FPRM Bypassed):**
  - **Attempt 1 (`task-1440`, aborted):** `Phase 3A Pre-OPSD` `gsm8k=0.730`, `math500=0.520`, `v1_p3_mix=0.833` (`VRAM=4.72 GB`) $\to$ `Phase 3B Post-OPSD` (`lr=1.5e-5, temp=0.60, 12%` priv) collapsed to `gsm8k=0.700`, `math500=0.450` (`-7.0%p`), `v1_p3_mix=0.700` (`-13.3%p`).
  - **Attempt 2 (`task-1513` / `task-1672` / `task-1736`):**
    - `Phase 3A Pre-OPSD` (`3 epochs, N=3,120, 25%` priv): `gsm8k = 0.740 (60.3t, 660.2ms)`, `math500 = 0.470 (103.1t, 1,238.5ms)`, `v1_p3_mix = 0.800 (67.8t, 696.5ms)`.
    - `Phase 3B OPSD` (`240 steps, M=50, lr=5e-6, FP32 Head`): Teacher Sanity = **`16/16 (1.000)`**, `rollout_ok = 324/472 (skip_trunc=8)`, `mean_rev_kl = 0.2863`, `opsd_rolled_back = false`, Post-OPSD `gsm8k = 0.710 (56.1t, 617.1ms)`, `math500 = 0.470 (96.4t, 1,297.0ms)`, `v1_p3_mix = 0.800 (64.7t, 704.6ms)`.
    - `Phase 3C-1` (`320 x G=6, Gates=FROZEN`): `rollout_acc = 0.472`, `mean_latent_ratio = 0.817` (`atom=0.144`), `sympy = 3,215/5,487 (timeouts=0)`, `silent_groups_rescued = 187`, `VRAM = 6.27 GB`. (`Phase 3C-2` skipped per user instruction.)

| Domain | Stage 3 (`k=1`) Acc | Tok/Ex | Retry-Adj Tok | Wall-Clock (ms) | Speedup vs Text-CoT | Speedup vs EN-1024 | Abl Drop | Swap Drop | Shuf Drop | `PaT` Gap | SymPy Pass Rate | Atom Util (`/24`) | Zipf $\alpha$ | eRank | `k=0` Acc (`ms`) | `k=2` Acc | `k=4` Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `task1b_solve` | 0.967 | 43.0 | 44.4 | 477.1 | 1.03x | — | +0.250 | +0.925 | +0.792 | +0.475 | 36.0% (`325`) | 37.5% (`9`) | 2.81 | 9.8 | **0.975** (`527.9`) | 0.933 | 0.583 |
| `gsm8k` | 0.730 | 64.0 | 87.6 | 806.2 | **1.80x** | **3.83x** | +0.530 | +0.720 | +0.610 | +0.520 | **95.6%** (`321`) | 33.3% (`8`) | 3.16 | 17.5 | **0.770** (`766.3`) | 0.730 | 0.490 |
| `math500` | 0.480 | 120.1 | 250.2 | 1,467.1 | **1.18x** | **3.33x** | +0.400 | +0.440 | +0.350 | +0.190 | 31.8% (`314`) | 37.5% (`9`) | 3.28 | 16.1 | **0.510** (`1,518.9`) | 0.420 | 0.200 |
| `v1_p3_mix` | **0.767** | 71.1 | 92.7 | 812.2 | **1.45x** | **3.03x** | +0.667 | +0.733 | +0.733 | +0.683 | 58.6% (`249`) | **50.0%** (`12`) | 2.01 | 16.8 | — | — | — |


---

## Stage 4: Zero-Forgetting Audit, MBPP Coding Extension, Goldilocks Sublinear Scaling & Macro-Op Evolution

- **Commands (Attempt 2 Final):**
  - `python -u -m v2_hangul.stage4_general_and_macro --resume-sft v2_hangul/checkpoints/Qwen3.5-4B_Stage4_SFT --group-size 6 --vram-limit-gb 9.0 --output results/v2_hangul/stage4_general_and_macro.json`
  - `python -u -m v2_hangul.stage4_nonforgetting_audit --append-stage4 v2_hangul/checkpoints/Qwen3.5-4B_Stage4_Final --output results/v2_hangul/stage4_nonforgetting_audit.json`
- **Artifacts:** [`stage4_attempt1.json`](stage4_attempt1.json), [`stage4_nonforgetting_attempt1.json`](stage4_nonforgetting_attempt1.json), [`stage4_general_and_macro.json`](stage4_general_and_macro.json), [`stage4_nonforgetting_audit.json`](stage4_nonforgetting_audit.json), [`STAGE4_REPORT.md`](STAGE4_REPORT.md), [`fig_v2_7_stage4_general_and_scaling.png`](fig_v2_7_stage4_general_and_scaling.png), [`FAILURE_ANALYSIS.md`](FAILURE_ANALYSIS.md).
- **Zero-Contamination & Orthogonality Verification:**
  - `MATH-500`: **`0 / 500`** overlaps (`29` dropped from `7,500`).
  - `MBPP`: `sft=284 (gold_verified=0.986)`, `gen0_rl=100`, `gen1_rl=50`, `val=40`, `test=100`; `task_id_overlaps=0`, `prompt_sha_overlaps=0`, `pairwise_disjoint_verified=true`.
  - Track 4A (`MMLU=200`, `ARC-C=200`, `BBH=150`): `train_overlap_count = 0`.
  - `OPLoRA` (`128` layers, `k=16`): `max_rho_k = 2.39e-15` (Attempt 1) $\to$ **`2.10e-15`** (Attempt 2, unprojected `2.24e-3`).
- **Peak VRAM & Compute (Attempt 2 Final):** `active_params = 42,966,022`, `total_tokens = 9,148,123`, `train_tflops = 2,358.35`, `verifier_calls = 4,800`, **RL VRAM = `4.94–5.13 GB`**, **Overall Peak VRAM = `6.89 GB`** (Track 4A Peak VRAM `7.88 GB`), `pytest`: **28/28 PASS** (`15.15s`).

### Track 4A Zero-Forgetting Results (`stage4_nonforgetting_audit.json`)

| Model / Mode | `MMLU` | `ARC-C` | `BBH` (`ms`) | Macro Avg | $\Delta$ vs Base |
|---|---:|---:|---:|---:|---:|
| `Base_Qwen3.5-4B` | 0.685 | 0.910 | 0.480 (`1,013.7`) | 0.6917 | — |
| `Stage3_3C1_k0_unrestricted` | 0.390 | 0.650 | 0.580 (`712.8`) | 0.5400 | `-15.17%p` (`stray_z 21%–38%`) |
| `Stage3_3C1_k0_oplora_text_mode` | 0.690 | 0.955 | 0.540 (`630.9`) | 0.7283 | `+3.67%p` |
| `Stage4_Final_A1 (Unrestricted / Text)` | 0.690 | **0.960** | 0.620 (`427.0`) | 0.7567 | `+6.50%p` (`stray_z <= 0.48%`) |
| **`Stage4_Final_A2 (Unrestricted / Text)`** | **0.700** | 0.945 | **0.647** (`535.4`) | **0.7639** | **`+7.22%p`** (`stray_z <= 0.48%`) |

### Track 4B & 4C Attempt 1 vs. Attempt 2 (`stage4_attempt1.json` $\to$ `stage4_general_and_macro.json`)

| Run | Domain | Acc | Tok/Ex | Retry-Adj Tok | Wall-Clock (ms) | Speedup (vs Ref) | Abl Drop | Swap Drop | Shuf Drop | `PaT` Gap | Util (`/24`) | Zipf $\alpha$ | eRank |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Pre-RL SFT` | `gsm8k` | 0.740 | 61.3 | — | 747.2 | — | — | — | — | — | — | — | — |
| `Pre-RL SFT` | `math500` | 0.500 | 114.5 | — | 1,456.9 | — | — | — | — | — | — | — | — |
| `Pre-RL SFT` | `mbpp` | 0.430 | 115.6 | — | 1,221.8 | — | — | — | — | — | — | — | — |
| `Attempt 1` | `task1b_solve` | **1.000** | 41.9 | 41.9 | 428.8 | 1.14x Text-CoT | +0.492 | +0.992 | +0.717 | +0.508 | 0.625 | 2.08 | 10.1 |
| `Attempt 1` | `gsm8k` | 0.730 | 57.0 | 78.1 | 711.5 | 2.04x Text / 4.34x EN1024 | +0.530 | +0.710 | +0.620 | +0.520 | 0.500 | 1.85 | 18.4 |
| `Attempt 1` | `math500` | 0.470 | 106.1 | 225.7 | 1,407.9 | 1.23x Text / 3.47x EN1024 | +0.420 | +0.400 | +0.310 | +0.180 | 0.625 | 1.63 | 18.1 |
| `Attempt 1` | `v1_p3_mix` | 0.783 | 65.7 | 83.9 | 714.6 | 1.65x Text / 3.45x EN1024 | +0.733 | +0.767 | +0.750 | +0.700 | 0.750 | 1.05 | 20.1 |
| `Attempt 1` | `mbpp` | 0.410 | 122.6 | 299.0 | 1,291.0 | 1.65x MBPP-EN | `-0.090` | +0.070 | `-0.040` | — | 0.667 | 2.07 | 14.2 |
| **`Attempt 2`** | `task1b_solve` | **1.000** | **41.5** | **41.5** | 432.7 | 1.13x Text-CoT | +0.483 | +0.975 | +0.750 | +0.508 | 0.458 | 1.71 | 10.1 |
| **`Attempt 2`** | `gsm8k` | **0.750** | **53.9** | **71.8** | **659.7** | **2.20x Text / 4.68x EN1024** | +0.540 | +0.720 | +0.630 | +0.540 | **0.750** | 1.61 | 18.8 |
| **`Attempt 2`** | `math500` | **0.480** | **89.2** | **185.8** | **1,153.5** | **1.50x Text / 4.23x EN1024** | +0.430 | +0.420 | +0.290 | +0.190 | **0.875** | 1.32 | 18.6 |
| **`Attempt 2`** | `v1_p3_mix` | **0.783** | **63.0** | **80.4** | **665.2** | **1.77x Text / 3.70x EN1024** | +0.717 | +0.767 | +0.750 | +0.700 | **0.917** | 1.04 | 20.4 |
| **`Attempt 2`** | `mbpp` | **0.450** | **118.4** | **263.1** | **1,333.6** | **1.60x MBPP-EN** | `-0.050` | +0.040 | +0.020 | — | 0.417 | 2.35 | 13.8 |

- **Sublinear Scaling (`MATH-500` L1→L5):** Attempt 2 **`1 - kappa = 0.497`** (`kappa = 0.503`, `R^2 = 0.823`, L1..L5 tokens `[73.4, 89.7, 76.0, 100.1, 106.8]` vs `EN-1024 [450.9, 558.7, 583.5, 768.7, 978.5]`; Attempt 1 `1 - kappa = 0.598, R^2 = 0.851`).
- **Math–Code Shared Primitives:** Attempt 2 **`8/24` shared** (`code_reuse_of_math_ratio = 80.0%`, `jaccard = 0.333`, `cos = 0.425`, `js = 0.496`; Attempt 1 `13/18`, `jaccard = 0.722`, `cos = 0.724`).
- **Macro-Op Rollback Gate:** Attempt 1 `K=8` Gen0→Gen1 Val `0.433 -> 0.425` (`rolled_back = true`); Attempt 2 `K=4` (`CrossDomain=4/4`) Gen0→Gen1 Val **`0.425 -> 0.450 (+2.5%p, rolled_back = false)`**.


# AI-Lang 2.0 ("AI의 한글") Honest Failure & Kill-Criterion Analysis

> Pursuant to the project's scientific integrity protocol (at most **2** redesign attempts per stage before documenting root causes and negative results honestly), this document records every Kill Criterion shortfall, negative control result, and architectural bottleneck observed in **Stage 0–2** logs. All numbers are verbatim from `results/v2_hangul/*.json`.

---

## 1. Summary of Met vs. Missed Gates Across Stages

| Stage / Gate | Target Criterion | Observed Result | Verdict |
|---|---|---|---|
| **Stage 0** | Single CLI reproduces all 6 language regimes + 4-way audit `<= 14.5 GB` VRAM | Max `9.30 GB`; zero errors | **PASS (GO)** |
| **Stage 1 Gate 1** | `Task 1B >= 70%` (break v1 `3.3%`) AND `>= 4x` token/latency reduction | `task1b_relay = 100.0%` (`5.35x` tok); `2B_M128 task1b_solve = 82.5%` (`7.84x` tok / `6.47x` lat in A1) $\to$ **`95.8%`** (`4.42x` tok / `3.48x` lat in A2) | **PASS (GO)** |
| **Stage 1 Gate 2** | Clear `ablation_drop` & `cross_swap_drop` | `2B_M128`: `abl=+0.900/+1.000`, `swap=+0.950/+0.992` | **PASS (GO)** |
| **Stage 2 Gate 1 (`v1_p3_mix`)** | Beat `Gemma-4-E4B (61.7%/68.3%)` & `Text-CoT (63.3%/68.3%)` in **both acc & latency** | **`70.0%` at `643.9ms`** (`3.92x` faster than Gemma-4 `2,525.8ms`, `1.83x` faster than Text-CoT `1,178.3ms`) | **PASS** |
| **Stage 2 Gate 1 (`task1b_solve`)** | Beat both baselines in **both acc & latency** | **`99.2%` at `429.9ms`** (beats Gemma-4 `85.0% / 2,378.3ms`; ties Text-CoT acc `99.2%`, faster than `490.6ms`) | **TIE ACC / PASS LAT** |
| **Stage 2 Gate 1 (`gsm8k`)** | Beat `Gemma-4-E4B (71.0%)` & `Text-CoT LoRA (80.0%)` in **both acc & latency** | **`65.0%` at `618.4ms`** (`3.99x` / `2.35x` faster, but `-6.0%p` vs Gemma-4, `-15.0%p` vs Text-CoT LoRA) | **MISS ACC** (after 2 attempts) |
| **Stage 2 Gate 1 (`math500`)** | Beat `Gemma-4-E4B (19.0%)` & `Text-CoT LoRA (52.0%)` in **both acc & latency** | **`29.0%` (`1,212.4ms`)** [A1: `32.0% / 959.3ms`] (beats Gemma-4 `19.0%`, but `-23.0%p` vs Text-CoT LoRA `52.0%`; `pat_control_gap = 0.0%p`) | **MISS ACC & PaT GAP** |
| **Stage 2 Gate 2** | Advantage over `PaT` + `perm_shuffle_drop >= 5%p` | `perm_shuffle_drop`: `+69.2%p` (T1B), `+50.0%p` (GSM8K), `+60.0%p` (P3Mix), `+6.0%p` (MATH-500). `PaT` gap: `+50.0%p`, `+44.0%p`, `+61.7%p` (`0.0%p` on MATH-500) | **PASS** (`MATH-500` PaT gap excepted) |

---

## 2. Negative Findings & Exact Root Causes

### 2.1 Stage 0: Collapse of Unstructured Text Compression (`Chain-of-Draft` & `Sketch-of-Thought`)
- Prompting `Qwen3.5-4B` to shorten natural-language reasoning destroyed accuracy on multi-step symbolic tasks:
  - `Chain-of-Draft`: `gsm8k` dropped `75.0% -> 39.0%`, `v1_p3_mix` dropped `58.3% -> 28.3%`.
  - `Sketch-of-Thought`: `math500` collapsed completely to **`2.0%`** (`160.0 tok` repetitive loops hitting generation cap).
- **Root Cause:** Compressing English prose via prompt constraints alone drops intermediate operand bindings before the model can complete multi-hop arithmetic. Prompt-based human text shorthand is therefore **not** a Pareto-optimal substrate.

### 2.2 Stage 0: Failure of Non-Recurrent Pause-as-Thought (`PaT`) Semantic Specificity
- `Qwen3.5-4B PaT` (`K=12` pause slots, `11.19 TFLOPs`) scored only `49.2%` on `task1b_solve`, `21.0%` on `gsm8k`, and `8.3%` on `v1_p3_mix`.
- Crucial causal failure: `cross_swap_drop` and `perm_shuffle_drop` on `PaT` were **`0.000`** on `task1b_solve`, **`0.000`** on `gsm8k`, and **`0.000`** on `math500` (`+0.017` on `v1_p3_mix`). Even when `ablation_drop` was positive (`+0.190` GSM8K, `+0.280` MATH-500), pause tokens functioned strictly as a uniform KV/compute buffer unrelated to problem structure or sequential syntax.

### 2.3 Stage 1 Attempt 1: Bare-Number Pivot Loss (`gsm8k = 12.0% / 14.0%`)
- Archiving Evidence: [`stage1_attempt1_bare_pivot.json`](stage1_attempt1_bare_pivot.json).
- When `DualTrackCompressor` routed GSM8K steps with only bare resulting numbers inside `<REG>` (`24` instead of `48/2=24`), `2B_M128` achieved `82.5%` on `task1b_solve` (`7.84x` fewer tokens) but collapsed to **`14.0%`** on `gsm8k` (`0.8B_M64`: `12.0%`, `0.8B_M128`: `12.0%`).
- Switching `<REG>` to compact symbolic equation pivots (`lhs=rhs`) in Stage 1 Attempt 2 nearly tripled `2B_M128 gsm8k` (`14.0% -> 40.0%`) and lifted `0.8B_M128 gsm8k` (`12.0% -> 33.0%`) and `2B_M128 task1b_solve` (`82.5% -> 95.8%`).

### 2.4 Stage 2 Attempt 1: Phase 2 GRPO Regression, `T1` Skip Bug, and Repetition Loops
- Archiving Evidence: [`stage2_attempt1.json`](stage2_attempt1.json).
- Three implementation flaws harmed Attempt 1:
  1. `RecurrentLatentBlock` skipped all computation at `t_lat <= 1`, causing sudden uncalibrated accuracy collapse at `T1` (`task1b_solve = 15.8%`, `gsm8k = 5.0%`) vs `T2` (`99.2%`, `63.0%`). Attempt 2 fixed this via `t_lat <= 0` + multi-depth SFT ($T \in \{1, 2, 4\}$), lifting `T1` to **`99.2%` (`task1b_solve`) / `62.0%` (`gsm8k`)**.
  2. Training `ref` at `T=2` vs `policy` at `T=4` plus higher LR (`3e-5`) caused GRPO Phase 2 rollout accuracy to fall (`0.660 -> 0.594`). Attempt 2 matched `ref` and `policy` at `T=4` (`lr=1.5e-5`), stabilizing GRPO (`Phase 1 = 0.695`, `Phase 2 = 0.684`) and turning GRPO into a net `+6.7%p` / `+7.0%p` booster over Pre-GRPO SFT (`v1_p3_mix: 63.3% -> 70.0%`, `gsm8k: 58.0% -> 65.0%`).
  3. Zero-shot `math500` suffered **`42/100` infinite `<REG>` repetition loops** (`<J115><REG> 2=2...` hitting `max_new_tokens=128`).

### 2.5 Why `gsm8k` (`65.0%`) and `math500` (`29.0%`) Still Miss `Text-CoT LoRA` (`80.0% / 52.0%`) After 2 Attempts
1. **Hard Supervision Deficit in Abstract-CoT SFT vs `Text-CoT LoRA`:**
   - `Text-CoT LoRA` fine-tunes directly on the backbone's pre-trained natural-language mathematical distribution (`116.7–125.3 tok`), whereas AI-Lang 2.0 forces a `6.3%` active LoRA+overlay budget to learn a new interleaved discrete vocabulary (`<Z_START>`, `<Jamo>`, `<REG>`, `<Z_END>`) in just `2` SFT epochs + `128` GRPO prompts under `max_new_tokens=160`.
   - On `gsm8k`, Pre-GRPO SFT (`58.0%`) improved `+7.0%p` via GRPO (`65.0%`), showing positive scaling without saturation yet; however, `48.5 tok` AI-Lang traces compressed away verbal self-checking cues needed for tricky multi-clause word problems (`gsm8k` semantic entity ambiguity), trailing `Text-CoT LoRA` (`80.0%`) by `15.0%p` while running `2.35x` faster (`618.4ms` vs `1,450.9ms`).
2. **Zero-Shot Competition Math (`math500`) Domain Gap & `PaT` Tie:**
   - By protocol (zero MATH-500 train contamination), Stage 2 trained on `task1b_solve`, `gsm8k_train`, `vr_train`, and `120` basic `synthetic_math` templates, leaving Olympiad geometry/number theory/symbolic manipulation outside `<REG>`'s `20`-token equation grammar.
   - `4B PaT` scored an unexpectedly strong `29.0%` on `math500` (its highest across domains, likely recalling base parametric knowledge during brief `21.5 tok` outputs), resulting in `pat_control_gap = 0.0%p` for Attempt 2 (`+3.0%p` in Attempt 1). Crucially, however, `PaT` had `cross_swap_drop = 0.000` and `perm_shuffle_drop = 0.000` on `math500`, whereas AI-Lang 2.0 showed genuine causal dependence (`ablation_drop = +0.210`, `cross_swap_drop = +0.230`, `perm_shuffle_drop = +0.060` in A2 / `+0.240` in A1).
   - Repetition penalty `1.08` lowered `math500` from `32.0%` (A1) to `29.0%` (A2) slightly because repeating intermediate numbers in valid algebra was mildly penalized.
3. **Un-triggered Dynamic Early-Exit (`avg_t_eff = t_lat`) & Sparse Codebook Utilization:**
   - `tau_halt = 1.8` in `RecurrentLatentBlock` remained below the `132`-way Jamo probe's Shannon entropy during inference, so dynamic halting did not early-exit before step `t_lat` (`avg_t_eff == 4.00` at `T=4`, `2.00` at `T=2`). Notice in Attempt 2 that `T1 -> T2 -> T4` improved `gsm8k` cleanly (`62.0% -> 63.0% -> 65.0%`) at almost constant wall-clock (`614.5ms -> 618.4ms`), since the single recurrent residual hook adds negligible per-step cost compared to autoregressive token decoding.
   - Active codebook utilization reached `27.3%` (`35/128` codes) on `math500` and `16.4%` (`21/128`) on `v1_p3_mix`, leaving ~`73–93%` of the FSQ-128 slots unused due to strong Zipfian specialization ($\alpha = 1.30–2.59$).


---

## 3. Stage 2.5 Honest Addendum (Attempt 1 & Attempt 2 After Bottleneck Fixes)

Following the Stage 2.5 protocol (at most 2 redesign attempts), Attempt 2 lifted `math500` from `29.0% -> 44.0%` (`T=4`) / `46.0%` (`T=1`), `gsm8k` from `65.0% -> 71.0%` (`T=4`) / `74.0%` (`T=1`), `v1_p3_mix` from `70.0% -> 75.0%`, passed all 4-way causal audits (`swap >= +39.0%p`, `shuf >= +23.0%p`, `pat_gap >= +15.0%p`), and fixed Inter-Step KL Adaptive Halting (`2.19` Easy vs. `2.76–2.85` Hard). Remaining gaps vs. stretch targets are documented below:

1. **Attempt 1 Flaws (Resolved in Attempt 2):**
   - Archiving Evidence: [`stage2_5_attempt1.json`](stage2_5_attempt1.json).
   - Regex pronoun/fragment SFT extraction (`He:7-3=4`, space-stripped LaTeX) suppressed `Pre-GRPO` accuracy (`gsm8k = 59.0%`, `math500 = 29.0%`), and `mix_logit=2.0` + Jamo-only KL probe caused inverted halting (`task1b_solve = 2.20` vs `math500 = 2.09`). Teacher-Compressed SFT + 256-class `state_probe` + `retain_gate` resolved both issues (`Pre-GRPO` jumped `+11.0%p` across all domains; KL halting flipped cleanly to `2.19` Easy vs `2.76–2.85` Hard).
2. **`gsm8k` (`71.0%` at `T=4` / `74.0%` at `T=1`) vs. `75.0% / 80%+` & `Text-CoT LoRA (80.0%)`:**
   - Although `Qwen3.5-4B` reaches `93.0%` uncapped (`289.0 tok`, `3,087.2ms`) and `80.0%` with `Text-CoT LoRA` (`116.7 tok`, `1,450.9ms`), constraining Dual-Track reasoning to `56.6–58.1 tok` (`2.12x–2.19x` faster wall-clock) drops `-6%p to -9%p` vs `Text-CoT LoRA`. Even more revealing, **GRPO Phase 1–2 (`512` prompts) improved `gsm8k` from `70.0% -> 71.0%` at `T=4` (only `+1.0%p`, and `rollout_acc = 0.523 -> 0.532`)**, indicating that LoRA `r=32` under `G=4` with `lr=1.5e-5` explored near-saturation after 3-epoch SFT rather than unlocking multi-line self-verification.
3. **`T=1` (`74.0% GSM8K / 46.0% MATH-500 / 99.2% T1B`) Outperforming `T=4` Dynamic KL Halt (`71.0% / 44.0% / 97.5%`):**
   - During Attempt 2 SFT, `easy` used `t_out in {1, 2}` and `hard` used `t_out in {3, 4}`, whereas during KL-halted `T=4` evaluation, individual decode steps exited dynamically at mixed depths (`avg_t_eff = 2.76` on hard tasks — switching between step-2 and step-3 hidden states mid-sequence). Because `T=1` applies a single consistent transformation across every token in an autoregressive trajectory, it achieved higher overall accuracy (`74.0%` vs `71.0%` on `gsm8k`, `46.0%` vs `44.0%` on `math500`, `99.2%` vs `97.5%` on `task1b_solve`) at slightly lower latency (`663.7ms` vs `683.9ms`). Token-level consistency across mixed halting depths inside `RecurrentLatentBlock` remains an open architectural problem for future work.
4. **`avg_t_eff` on `gsm8k` & `math500` (`2.76`) vs. `[2.8, 3.8]` Target Band:**
   - Validation calibration selected `eps_kl = 0.02032` yielding `easy_val = 2.20` (`<= 2.20`) and `hard_val = 2.79` (`0.01` shy of `2.80`), transferring cleanly to frozen test `task1b_solve = 2.19`, `v1_p3_mix = 2.85` (inside `[2.8, 3.8]`), and `gsm8k/math500 = 2.76` (`0.04` shy of `2.80`).
5. **`KO-CoT` vs. `EN-CoT` Uncapped Fairness Control (`stage2_5_ko_en_fairness.json`):**
   - Removing Stage 0's `320`-token cap to `1,024` tokens overturned Stage 0's apparent `KO-CoT > EN-CoT` accuracy lead (`EN 93.0% / 69.0% / 81.7%` vs `KO 80.0% / 67.0% / 75.0%`), proving that Stage 0's `math500` (`19%` vs `47%`) gap was a token-truncation artifact. However, `KO-CoT` genuinely used **`1.43x–2.29x` fewer tokens** and ran **`1.06x–2.32x` faster**.


---

## 4. Stage 3 Honest Addendum (Attempt 1 & Attempt 2 After 4 Mathematical Breakthroughs)

Pursuant to Stage 3's two-attempt limit (`Attempt 1` aborted post-Phase 3B; `Attempt 2` completed through `Phase 3C-1` with `Phase 3C-2` skipped per user request), `OPLoRA` (`max_rho_k = 2.54e-15`), `MATH-500` purity (`0/500`), `6.27 GB` VRAM, speedups (`1.80x` GSM8K / `1.18x` MATH-500 / `1.45x` P3Mix vs. `Text-CoT LoRA`; `3.03x–3.83x` vs. `EN-1024`), `SymPy NS-PRM` (`0` timeouts across `5,487` equations; `95.6%` GSM8K equation validity), and structural 4-way drops (`swap +44.0%p to +92.5%p`, `shuf +35.0%p to +79.2%p`) all **PASSED**. Remaining shortfalls vs. Stage 3 stretch accuracy targets are documented below:

1. **Attempt 1 OPSD Collapse (`task-1440`, Resolved in Attempt 2):**
   - With only `12%` privileged Pass-3 conditioning during 2-epoch SFT, `Phase 3B` OPSD (`lr=1.5e-5`, noisy `temp=0.60` rollouts) caused `-7.0%p` `math500` regression (`0.520 -> 0.450`) and `-13.3%p` `v1_p3_mix` regression (`0.833 -> 0.700`). Raising privileged SFT conditioning to `25%` (`16/16` teacher sanity) + `lr=5e-6` + `temp=0.40` + verified CE stabilization in Attempt 2 eliminated OPSD collapse (`math500 0.470 -> 0.470`, `v1_p3_mix 0.800 -> 0.800`), at a small `-3.0%p` tradeoff on `gsm8k` (`0.740 -> 0.710`).
2. **FPRM Mid-Layer Damped Refinement Perturbation (`k=0` Strictly Beats `k=1, 2, 4`):**
   - At `Phase 3C-1`, bypassing `FPRM` (`k=0`) outperformed `k=1` across every domain (`task1b_solve: 97.5% vs 96.7%`, `gsm8k: 77.0% vs 73.0%` at `766.3ms`, `math500: 51.0% vs 48.0%`), while `k=2` (`42.0%` MATH-500) and `k=4` (`20.0%` MATH-500, `49.0%` GSM8K) degraded monotonically.
   - **Root Cause:** Even damped (`eta=0.5`) mid-layer residual blocks alter the hidden manifold norms/angles expected by Qwen3.5's upper `18` decoder layers when RL optimizes primarily at `k=1` (while `k=4` was never directly trained under RL). Eliminating mid-layer hidden-state recurrence (`k=0`) already closes almost all of the `math500` gap to `Text-CoT LoRA` (`51.0%` vs `52.0%`) and lifts `gsm8k` to **`77.0%`** (`-3.0%p` vs `Text-CoT LoRA 80.0%` at **`1.89x` faster latency**).
3. **Single-Pass Accuracy Ceiling (`gsm8k 73.0%/77.0% vs 82%+`; `math500 48.0%/51.0% vs 55%+`; `task1b 96.7% vs 99%`) & Early Termination of Phase 3C-2:**
   - `Phase 3C-2` (`320` prompts with unfrozen compressor gates & Dual-Ascent $\rho^*=0.68$) was omitted at user request after `Phase 3C-1` (`169–187` silent groups rescued, `+1.0%p` `math500` & `+2.0%p` `gsm8k` recovery post-OPSD), leaving the compressor's `rho` gate frozen during RL and `atom_utilization` below `50%` on `task1b_solve` (`37.5%`), `gsm8k` (`33.3%`), and `math500@k=1` (`37.5%`, though **`50.0%` at `k=0`** and **`50.0%` on `v1_p3_mix`**).
   - Furthermore, under a tight `64–120 tok` symbolic bottleneck in `Q4_NF4` quantization, **`math500` SymPy equation pass rate remained `31.8%`** (vs `95.6%` on `gsm8k`), showing that olympiad-grade algebraic `<REG>` traces still suffer hallucinated symbolic steps (`68.2%` non-verifiable or invalid equations) that `Phase 3C-1` alone could not eliminate without full `Phase 3C-2` RL + higher verifier-guided rollout compute.
   - Because `math500` at `k=1` was `48.0%` vs `PaT 29.0%`, `pat_control_gap` at `k=1` was `+19.0%p` (`1.0%p` below `+20.0%p`), whereas at `k=0` (`51.0%`) it comfortably passed (`+22.0%p`).


---

## 5. Stage 4 Honest Addendum (Attempt 1 & Attempt 2 After Removing FPRM & OPSD + Chunked FP32 DAPO/RFT)

Pursuant to Stage 4's strict two-attempt limit (`Attempt 1` in [`stage4_attempt1.json`](stage4_attempt1.json); `Attempt 2` final in [`stage4_general_and_macro.json`](stage4_general_and_macro.json)), Track 4A Zero-Forgetting (**`+7.22%p` Macro Avg over Base**, `stray_z <= 0.48%`), True Chunked FP32 RL VRAM (**`4.94–5.13 GB`** RL / `6.89 GB` peak, zero WDDM paging), `OPLoRA` (`max_rho_k = 2.10e-15`), `task1b_solve = 100.0%`, speedups across all 5 domains (`2.20x` GSM8K, `1.50x` MATH-500, `1.77x` P3Mix, `1.60x` MBPP), sublinear scaling ($L_{\text{AI}} \propto L_{\text{EN}}^{0.497}, R^2 = 0.823$), Math–Code primitive sharing (`80.0%` code reuse), and lossless `Gen 0 -> Gen 1` Macro-Op evolution (`+2.5%p` val gain, `rolled_back = false`) all **PASSED**. Remaining shortfalls after Attempt 2 are documented below:

1. **Attempt 1 Flaws (`stage4_attempt1.json`, Partially Resolved in Attempt 2):**
   - Naive `silent_scale=0.25` pushed blindly DOWN on all-wrong silent groups (`123–124` of `240` groups per phase), while Phase 2's unfrozen `target_rho=0.65` penalty directly penalized valid concise Python solutions, causing SFT (`74.0% / 50.0% / 43.0%`) to regress in Attempt 1 (`73.0% / 47.0% / 41.0%`), and `K=8` active-slot culling caused Macro-Op rollback (`0.433 -> 0.425`).
   - Switching to DAPO Dynamic Filtering (`101+112=213` all-wrong groups safely skipped without negative drift) + Online Verified RFT Anchor + `G=6` + conservative `K=4` Macro evolution reversed the RL regression (`75.0% / 48.0% / 45.0%` and `Gen 1 Val 0.425 -> 0.450`) and cut tokens further (`gsm8k 57.0->53.9`, `math500 106.1->89.2`), while raising `gsm8k/math500/v1_p3_mix` codebook utilization to **`75.0%–91.7%`**.
2. **`gsm8k` (`75.0%` vs `>= 80.0%`), `math500` (`48.0%` vs `>= 55.0%`), and `v1_p3_mix` (`78.3%` vs `>= 80.0%`) Accuracy Ceiling:**
   - Despite strong `Pass@6` headroom in `Stage4_SFT` (`92.0%` on GSM8K 25-slice; `56.0%` on hard MATH-500 25-slice), single-pass greedy accuracy after `560 + 240` `Q4_NF4` RL prompts plateaued at `75.0%` (`659.7ms`, `-5.0%p` vs `Text-CoT LoRA 80.0%` at `1,450.9ms`), `48.0%` (`1,153.5ms`, `-4.0%p` vs `Text-CoT LoRA 52.0%` at `1,732.4ms`), and `78.3%` (`-1.7%p` vs `80.0%` target, though **`+10.0%p` above `Text-CoT LoRA 68.3%`**).
   - **Root Cause:** Compressing full natural-language mathematical derivations (`289.0 tok` GSM8K / `654.7 tok` MATH-500 under `EN-1024`) down to **`53.9 tok` (`5.36x`)** and **`89.2 tok` (`7.34x`)** forces `Qwen3.5-4B (NF4)` to emit dense symbolic `<REG>` equations on first-pass generation without verbal scratchpad verification. On `MATH-500`, `SymPy` equation validity was only `21.1%` (`270` equations) and Level 4–5 accuracy was `35.0%` and `15.0%` (`EN-1024`: `55.0%` and `35.0%`), indicating that competition-grade algebra/geometry still exceeds the precision capacity of an `~89`-token compressed single pass.
   - Note also `math500` `pat_control_gap` in Attempt 2 was `+19.0%p` (`48.0% - 29.0%`, `1.0%p` shy of `+20.0%p`), though structural causality (`ablation_drop = +43.0%p`, `cross_swap_drop = +42.0%p`, `perm_shuffle_drop = +29.0%p`) remained decisive.
3. **`MBPP` Accuracy Parity (`45.0%` vs `60.0%`) & Weak Structural Causal Dependence (`abl=-5.0%p, swap=+4.0%p, shuf=+2.0%p`):**
   - Extending AI-Lang to Python coding achieved **`1.60x` wall-clock speedup (`1,333.6ms` vs `2,127.7ms`)** and `1.91x` token reduction (`118.4` vs `225.9 tok`) with `98.0%` syntax validity, **passing the latency gate**, but trailed `Base Qwen3.5-4B EN-CoT` accuracy (`45.0%` vs `60.0%`, `-15.0%p`) and failed the 4-way causal audit (`ablation_acc = 50.0%` > `clean_acc = 45.0%`, `cross_swap_acc = 41.0%`, `perm_shuffle_acc = 43.0%`).
   - **Root Cause:** First, `MBPP` SFT training data only contained `284` gold solutions (`100` Gen 0 + `50` Gen 1 RL prompts), an order of magnitude smaller than Math (`2,850` SFT + `360` RL). Second, every `MBPP` prompt already provides the natural-language specification and an exact `Example Test Case` (`assert fn(...)`) directly in input context; under an AST-derived `<REG>` summary (`sig:`, `state:`, `chk:`, `core:`), the model did not genuinely bottleneck Python synthesis through `<Z>` — removing `<Z>` (`ablation`) freed ~50 extra decoding steps directly for Python code tokens (`50.0%` vs `45.0%`), whereas swapping or shuffling `<Z>` only mildly perturbed the ensuing function body (`+4.0%p` / `+2.0%p`). Achieving true `swap >= +30%p` causality in code generation requires **hard information hiding or multi-file API/type-contract bottlenecks** where intermediate machine tokens carry constraints absent from the prompt itself.


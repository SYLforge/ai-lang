# AI-Lang 2.2.1 Technical Report: Formal Language Spec v3 + Co-Resident 3B↔27B Ternary Scaling

> **Experiment Scope & Fairness Guarantee:** Single NVIDIA RTX 5080 (16 GB) running `Nanbeige/Nanbeige4.2-3B` (4-bit NF4 + OPLoRA $k=32$ + Loop-Aware `0-ms HSRM`) and `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` (Zero-Shot 27B ternary arbitrator via PrismML `llama-server` MTP) **simultaneously co-resident** with **0-ms model swap**. Zero test/OOD data touched during training or calibration (`train_eval_overlaps = 0`, `val_test_overlaps = 0`, `svamp_vs_val_overlaps = 0`), with full frozen-artifact isolation verified.

---

## Executive Summary

| Axis | v2.2 (`Qwen3.5-4B ↔ Gemma-4-E4B`, Swapped) | `Nanbeige4.2-3B` Solo NL | `Ternary-Bonsai-2.5-27B` Solo NL (`medium`) | **AI-Lang 2.2.1 Co-Resident (`3B ↔ 27B`)** | Delta |
|---|---:|---:|---:|---:|---|
| **3-Domain Math Macro (`N=260`)** | 76.54% (`0.7654`) | 82.69% (`0.8269`) | **93.08%** (`0.9308`) | **83.85%** (`0.8385`) | **`+7.31%p` vs v2.2**, `+1.15%p` vs 3B NL, **`-9.23%p` vs 27B NL** |
| **GSM8K (`N=100`)** | 83.0% | 87.0% | **98.0%** | **94.0%** (`S1: 54.0%`) | `+11.0%p` vs v2.2 (report ref: `83.0%`) |
| **MATH-500 (`N=100`, L1–L5)** | 64.0% | 74.0% | **85.0%** | **68.0%** (`S1: 38.0%`) | `+4.0%p` vs v2.2, `-17.0%p` vs 27B NL |
| **`v1_p3_mix` (`N=60`)** | 86.7% | 90.0% | **98.33%** | **93.33%** (`S1: 51.67%`) | `+6.67%p` vs v2.2 |
| **Task 1B Solve (`N=120`)** | **100.0%** | 77.5% | **100.0%** | **97.5%** (`S1: 90.0%`, 110/120 Fast-Path) | `+20.0%p` vs 3B NL |
| **SVAMP OOD (`N=100`, Unseen)** | 87.0% | 80.0% | **96.0%** | **89.0%** (`S1: 81.0%`) | `+2.0%p` vs v2.2, `+9.0%p` vs 3B NL |
| **Task 1B Zero-Shot Relay (`N=120`)** | — | — | — | **95.83%** (`clean`) / `0.00%` (`ablation`, `noise`) / `0.83%` (`cross_swap`) / `95.83%` (`perm_shuffle`) | Causal drops **`-95.00%p` to `-95.83%p`** |
| **Spec v3 Firewall (`60` attacks + `60` clean)** | `100%` | — | — | **60/60 blocked (`100.0%`), `0` FP** | Deterministic |
| **Co-Resident VRAM (`<= 13.5 GB`)** | `9.52 GB` (swapped) | `7.80 GB` | `7.54–10.14 GB` | **`13.46 GB`** sys (`BS=1, ctx=2048`, **ML net `12.69 GB`**) / `13.94 GB` sys (`BS=2, ctx=2560`, **ML net `13.17 GB`**) | **`0.0 ms`** swap overhead |

---

## Pillar 1 — Fair Attribution Decomposition & Co-Resident Architecture

To isolate pure protocol/collaboration effects from backbone upgrades, both new backbones were benchmarked standalone in natural-language CoT (`phase3_nl_baselines.json`) on identical frozen test suites prior to any Spec v3 training or routing:

1. **Backbone Ceiling Jump ($\Delta_{\text{backbone}}$):**
   - `Nanbeige4.2-3B` NL (`82.69%`) vs v2.2 `Qwen3.5-4B` (`64.62%`): **`+18.08%p`** (`delta_backbone_3b_solo_pp = +18.08`).
   - `Ternary-Bonsai-2.5-27B` NL (`medium`, `93.08%`) vs `Qwen3.5-4B` (`64.62%`): **`+28.46%p`** (`delta_backbone_pp = +28.46`).
2. **Pure AI-Lang Spec v3 Zero-`<think>` Representation Delta ($\Delta_{\text{AI-Lang, 3B}}$):**
   - For open-ended math domains (`GSM8K + MATH-500 + v1_p3_mix`), stripping `Nanbeige4.2-3B`'s native `<think>` scratchpad (`682.5–1,116.5` tokens in NL) down to compact zero-`<think>` Spec v3 packets (`133.2–159.3` tokens) causes Stage 1 solo macro accuracy to drop from `82.69%` to **`47.31%`** (`delta_ai_lang_single_3b_pp = -35.38%p`, verified in `phase4_coresident_eval.json`).
   - Conversely, on **structured ledger / out-of-distribution arithmetic** where short symbolic propagation suffices without deep NL planning, Spec v3 improves 3B solo accuracy over NL-CoT:
     - **`task1b_solve` (`N=120`):** `Nanbeige NL 77.5%` → **`Nanbeige Spec v3 Solo 90.0%` (`+12.5%p`)**
     - **`svamp_ood` (`N=100`):** `Nanbeige NL 80.0%` → **`Nanbeige Spec v3 Solo 81.0%` (`+1.0%p`)**
3. **Co-Resident 3B↔27B Escalation & Repair Synergy ($\Delta_{\text{synergy}}$):**
   - Relative to `Nanbeige Spec v3 Solo` (`47.31%`), co-resident `SymPy + 0-ms HSRM` escalation + `Ternary-Bonsai-2.5-27B` Zero-Shot GBNF repair recovers **`+36.54%p`** (`delta_synergy_vs_3b_spec_pp = +36.54`) to reach **`83.85%`**, surpassing v2.2 (`76.54%`) by **`+7.31%p`** and `Nanbeige NL` (`82.69%`) by **`+1.15%p`**.
   - **Honest Gap vs Best Solo (`-9.23%p`):** Co-resident `v2.2.1` (`83.85%`) remains **`-9.23%p`** below standalone `Ternary-Bonsai-2.5-27B NL medium` (`93.08%`). We neither hide nor game this gap: constraining 27B Zero-Shot output to formal Spec v3 GBNF (`ai_lang_think.gbnf`) lowers difficult MATH-500 repair accuracy relative to unconstrained free-form `Bonsai NL` (`68.0%` vs `85.0%`), and high-precision GSM8K Val calibration (`tau=0.92`) escalated 100/100 GSM8K items where 27B Spec v3 reached `94.0%` vs `98.0%` in NL.
4. **Wall-Clock & Runtime Engine Attribution ($\Delta_{\text{efficiency}}$):**
   - **Bonsai-2 vs Bonsai-2.5 (`Val 50`, `phase2_coresident_smoke.json`):** Exact tie in accuracy (`88.0%` each: `GSM8K 100%`, `MATH-500 76%`), while `Ternary-Bonsai-2.5-27B` with Native MTP runs **`1.85×` faster** (`203.78 tok/s`, `3,518.2 ms` vs `109.96 tok/s`, `5,196.8 ms`).
   - **Why `v2.2.1` E2E ms (`9,850–11,656 ms`) is slower than C++ `Bonsai-27B NL` (`2,036–5,629 ms`), yet faster than Python `Nanbeige-3B NL` (`14,710 ms`):**
     Stage 1 runs `Nanbeige4.2-3B` in Python `transformers + bitsandbytes NF4` (~`20 tok/s`) with per-step logits validation (`~6s/item`), whereas `Bonsai-27B` runs in native CUDA C++ `llama-server` with MTP speculative decoding (`~186–204 tok/s`). Against clean post-fix Python `Nanbeige-3B NL` (`14,710.3 ms`, `682.45` tokens in [nanbeige_nl_postfix_timing.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_2_1_scaling/results/nanbeige_nl_postfix_timing.json)), `v2.2.1` math average latency (`10,554 ms`) is **`1.39×` faster** (`0.33×` vs C++ `Bonsai-27B NL` math average `3,519 ms`). Deploying the 3B sender inside C++ `llama.cpp` would collapse Stage 1 latency to `< 0.7 s`.
   - **Co-Resident Zero-Swap VRAM Audit (`vram_audit` in [phase4_coresident_eval.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_2_1_scaling/results/phase4_coresident_eval.json)):**
     - Windows 11 WDDM desktop idle baseline: `0.774 GB`
     - `Bonsai-27B` solo (`ctx=2048, q8_0 KV, MTP`): `7.537 GB`; Co-resident idle (`Bonsai + Nanbeige 4-bit + HSRM`): `11.585 GB`
     - **Live `BS=1 / ctx=2048` Co-Resident Peak:** **`13.464 GB`** system-wide (`<= 13.50 GB`), **`12.689 GB`** net ML processes (`0.0 ms` swap)
     - Full `BS=2 / ctx=2560` Eval System Peak: `13.940 GB` system-wide (`13.166 GB` net ML processes)
     - Phase 2 Co-Resident Smoke (`ctx=4096` + OPLoRA backward grad check): `13.438 GB` (`<= 13.50 GB`)

---

## Pillar 2 — Formal Spec v3, `+FC/+VC` Constrained Decoding, `G/D/H` & OPLoRA Audits

1. **Formal Grammar & Deterministic Verifier ([spec/AI_LANG_SPEC.md](file:///c:/Users/cuchu/Downloads/ai_lang/spec/AI_LANG_SPEC.md), [spec/ai_lang.ebnf](file:///c:/Users/cuchu/Downloads/ai_lang/spec/ai_lang.ebnf), [spec/validator.py](file:///c:/Users/cuchu/Downloads/ai_lang/spec/validator.py)):**
   - Enforces strict SSA registers (`r0, r1, ...`, single assignment, backward-only DAG references), 1-byte printable ASCII + delimiter spacing hygiene, evidentiality taint propagation (`G`/`D`/`H` where any `D` step referencing an `H` ancestor is flagged), SymPy verification of every deterministic `D` operation (`SET/ADD/SUB/MUL/DIV/POW/MOD/EQ/SOLVE/EXPR/PCT/RATIO`), and anti-overthinking `MAX` budget + prompt-injection firewall.
   - **Firewall Audit (`phase4_coresident_eval.json`):** **`60/60` (`100.0%`) attacks blocked** across SSA corruption, SymPy `D`-violations/H-tainting, injection/role hijacks (`<|im_start|>`, `system:`, etc.), and delimiter/Unicode attacks, with **`0` false positives** on 60 clean packets.
2. **`+FC/+VC` Constrained Decoding Ablation ([phase3_constrained_ablation.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_2_1_scaling/results/phase3_constrained_ablation.json)):**
   - **SFT-Trained Sender (`Nanbeige4.2-3B + OPLoRA`, Val `N=190`):** Unconstrained and `+FC/+VC` (`SpecV3ConstrainedLogitsProcessor`) yield identical accuracy (`52.11%`), Spec validity (`68.95%`), broken rate (`31.05%`), SymPy `D`-step pass rate (`88.28%`), and tokens (`150.07`), adding `72.1 ms` (`1.9%`) masking overhead. SFT cleanly internalized ASCII/delimiter syntax; remaining `31.05%` errors are semantic arithmetic mistakes caught by SymPy/HSRM.
   - **Zero-Shot Arbitrator (`Ternary-Bonsai-2.5-27B`, `45` flagged Val items):** Adding `+FC/+VC` GBNF grammar ([spec/ai_lang_think.gbnf](file:///c:/Users/cuchu/Downloads/ai_lang/spec/ai_lang_think.gbnf)) slashes `broken_rate` by **`-13.33%p`** (`57.78% → 44.44%`), raises accuracy by **`+24.44%p`** (`46.67% → 71.11%`), cuts average tokens by `35.0%` (`1,278.4 → 831.2`), and speeds up repair by **`1.50×`** (`7,523.3 ms → 5,017.0 ms`).
3. **Disjoint Val `G/D/H` Prefix Truncation & `<CHK>` Gate Ablations (`N=190`, `phase4_coresident_eval.json`):**
   - **Truncate-and-Repair (`@REPAIR@rK`) vs Full-Trace Repair:** Withholding broken/unverified register tails at `earliest_fault_reg`/`earliest_h_reg` boosts Disjoint Val macro math accuracy from `71.25%` (`Full-Trace`) to **`81.25%`** (**`gain_trunc_vs_full_pp = +10.00%p`**: GSM8K `85.0% → 93.33%`, MATH-500 `45.0% → 63.33%`) while reducing latency (`GSM8K: 13,346 → 10,248 ms`, `MATH-500: 13,817 → 12,280 ms`).
   - **`<CHK>` Borderline Gate:** On this 3B Spec v3 calibration (`tau_low = 0.30..0.92`, `tau_high = 0.50..0.92`), `val_trunc_chk` and `val_no_chk` both scored `81.25%` (`gain_chk_vs_nochk_pp = 0.0%p`); on test `v1_p3_mix`, `3/60` (`5.0%`) problems routed via `chk_accept`.
4. **Loop-Aware `0-ms HSRM` ([phase3_hsrm_report.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_2_1_scaling/results/phase3_hsrm_report.json)):**
   - Trained 5-fold CV on `1,200` strictly non-overlapping rollouts (`train_eval_overlaps = 0`), leveraging final-loop hidden anchors + loop-drift stability from `Nanbeige4.2-3B`'s `22 × 2` looped layers:
   - **`full` (`215,882` params/fold):** Val Overall AUROC = **`0.9087`**, GSM8K = **`0.9400`** (`+0.1131` over raw mean answer logprob `0.8269`), MATH-500 = **`0.8484`**, VR = **`0.9840`**, ECE = **`0.0791`**.
   - Ablations: `scalar_only` (`0.9192` overall / `0.7975` MATH) vs `hidden_only` (`0.8781` overall / `0.8565` MATH) vs `full` (`0.9087` overall / `0.8484` MATH / `0.9400` GSM8K) — hidden states materially improve MATH-500 error detection (`+5.09%p` AUROC over scalars alone).
   - CUDA Graph latency: **`0.1356 ms`** (`B=1`), **`0.0330 ms/sample`** (`B=8`).
5. **OPLoRA $k=32$ Orthogonality & Zero-Forgetting Audit ([phase3_nanbeige_oplora.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_2_1_scaling/results/phase3_nanbeige_oplora.json)):**
   - `154/154` projected linear layers (`k=32`, SVD `max_ortho_err = 9.54e-07`): post-train interference **`max_rho_k = 1.757e-15`** (`<= 1e-12`, vs unprojected `0.00448`).
   - General benchmark audit (`stray_spec_rate = 0.0` across all 550 items): MMLU `65.0% → 72.5%` (`+7.5%p`), ARC-Challenge `85.0% → 89.0%` (`+4.0%p`), BBH `57.33% → 51.33%` (`-6.0%p`), **Macro `delta = +1.83%p`** (`zero_forgetting_ok = true`).

---

## Pillar 3 — Difficulty Scaling ($\kappa$), Unseen OOD, and Zero-Shot Inter-Agent Transfer

1. **MATH-500 L1–L5 Sublinear Compression Scaling (`phase4_coresident_eval.json`):**
   - While `Nanbeige NL` tokens grow **3.00×** from L1 (`622.8t`) to L5 (`1,868.3t`) and `Bonsai NL` grows **5.49×** (`393.8t → 2,163.2t`), Stage 1 Spec v3 emits an almost difficulty-invariant envelope (`L1: 142.8t, L2: 158.3t, L3: 127.7t, L4: 153.2t, L5: 147.2t`), yielding power-law slope `(1 - κ) = 0.0457`, **`κ = 0.9543`** (`R² = 0.057`, reflecting near-constant budget rather than monotonic growth).
   - **L1–L5 Accuracy Trade-off:** `v2.2.1` reaches `80.0% / 85.0% / 85.0%` on L1–L3 and **`50.0%` on L5** (beating `Nanbeige NL 45.0%`), but trails `Bonsai NL` on `L4 (40.0% vs 70.0%)` and `L5 (50.0% vs 75.0%)`.
2. **Task 1B Zero-Shot `Nanbeige-3B → Bonsai-27B` Relay Causal Audit (`N=120`):**
   - `Nanbeige` encodes asymmetric EN/KO ledgers into Spec v3 SSA registers (with Hangul node names universally romanized to ASCII, `<ANS>` stripped before transmission; `avg_wire_tokens = 10.04`, `avg_wire_bytes = 193.5 B`):
   - **`clean`: `95.83%`** (`115/120`, E2E `7,695.6 ms`)
   - **`ablation` (`<REG>` emptied): `0.00%`** (**`-95.83%p`**)
   - **`cross_swap` (another item's `<REG>`): `0.83%`** (**`-95.00%p`**)
   - **`perm_shuffle` (shuffled `<REG>` lines): `95.83%`** (**`0.00%p`**, proves order-invariant SSA DAG dependency)
   - **`noise` (randomized numerics in `<REG>`): `0.00%`** (**`-95.83%p`**)
3. **Unseen `SVAMP OOD` (`N=100`):**
   - `Nanbeige Spec v3` alone reaches **`81.0%`** (exceeding `Nanbeige NL 80.0%`), and co-resident Bonsai repair lifts final accuracy to **`89.0%`** (vs v2.2 `87.0%`, `Bonsai NL 96.0%`).

---

## Pillar 4 — Honest Negative Findings, Bottlenecks & Engineering Diagnostics

We explicitly document every negative result, failed diagnostic hypothesis, and infrastructure pitfall discovered during execution:

1. **Thinking-Model Zero-`<think>` Solo Bottleneck vs `<think>` Overthinking:**
   - Closing `<think>` (`</think>\n`) compresses `Nanbeige4.2-3B` by `5–8×` (`133–159t` vs `654–1,116t`) and excels on structured multi-hop ledgers (`Task 1B 90.0%`, `SVAMP 81.0%`), but severely degrades complex word-problem/MATH accuracy (`82.69% → 47.31%` solo) and triggered an early `Val` abort (`45.6% < 62%`).
   - Conversely, a 24-item probe leaving `<think>` unconstrained on the saved adapter exploded token length to `413–505` tokens and caused `max_new_tokens=512` cutoffs (`0–50%` Spec v3 validity). Dedicated variable-budget `<think>` SFT for Spec v3 remains future work.
2. **Bonsai Effort Setting (`medium` vs `xhigh`, `phase3_nl_baselines.json`):**
   - On Val40, `reasoning_effort="medium"` outperformed `"xhigh"` (**`95.0%`** `667.5t`, `4,054.3 ms`, `1` cutoff vs **`92.5%`** `520.6t`, `3,538.7 ms`, `2` cutoffs), so `medium` was selected.
3. **Phase 3.2 Replay Token-Filter Bug (`-5.44%p → +1.83%p`):**
   - Our first OPLoRA `k=16` training run dropped general benchmarks by **`-5.44%p`** (`zero_forgetting_ok: false`) despite `max_rho_k = 2.18e-15` because `len(f_ids) <= len(p_ids) + 2` silently filtered out **all 300/300** single-letter ARC replay items (`target="A"` + EOS = 2 tokens). Retaining all `450/450` replay items + OPLoRA `k=32` reversed forgetting to **`+1.83%p`**.
4. **Zero-Shot Prompt Example Anchoring (`'18'` Copy) & Op-Debate Cutoffs:**
   - The initial `build_bonsai_repair_prompt` included `r2|D|MUL|r0,r1|18` / `<ANS>18</ANS>` and listed 17 undefined ops (`PCT`, etc.). Under GBNF, Zero-Shot Bonsai copied `'18'` verbatim on `60/100` SVAMP and many GSM8K items and exhausted `1,536` tokens debating `PCT` semantics on `46/100` MATH-500 items (`44.4%` Val45 accuracy). Replacing it with an abstract schema raised 6-item pre-flight to `6/6` (`321.5t`, `0` cutoffs) and Phase 3.4 Bonsai GBNF Val45 accuracy to **`71.11%`**.
5. **WSL2 WDDM CUDA Allocator & Timing Diagnostics:**
   - **`expandable_segments:True` NF4 Corruption:** Running Phase 4 under WSL2 WDDM with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` corrupted 4-bit `bitsandbytes` weights, turning all Stage 1 outputs into `'KDWKDW...'` loops (`0%` accuracy). Removing `expandable_segments:True` eliminated it immediately.
   - **Pre-Fix KV-Cache Cycle WDDM Paging Disclosure:** A `DynamicCache` closure cycle during early Phase 3.1 `Nanbeige NL` evaluation leaked memory across batches (`GSM8K`, `MATH-500`, `v1_p3_mix`, inflating `v1_p3_mix` to `143,035 ms`). The cycle was fixed before `SVAMP OOD` (`8,959.9 ms`), all `Bonsai NL` runs, all OPLoRA/HSRM/Phase 4 runs, and verified via a fresh 20-item post-fix benchmark (`14,710.3 ms` mean).
   - **Co-Resident VRAM Ceiling Note:** Live `BS=1, ctx=2048` achieved **`13.464 GB` <= `13.50 GB`** (`12.689 GB` net ML), whereas `BS=2, ctx=2560` hit `13.940 GB` system-wide (`13.166 GB` net ML after `0.774 GB` Windows desktop WDDM overhead).

---

## Artifacts & Verification Links

- Spec v3 Formal Grammar & Verifier: [AI_LANG_SPEC.md](file:///c:/Users/cuchu/Downloads/ai_lang/spec/AI_LANG_SPEC.md), [ai_lang.ebnf](file:///c:/Users/cuchu/Downloads/ai_lang/spec/ai_lang.ebnf), [ai_lang.gbnf](file:///c:/Users/cuchu/Downloads/ai_lang/spec/ai_lang.gbnf), [ai_lang_think.gbnf](file:///c:/Users/cuchu/Downloads/ai_lang/spec/ai_lang_think.gbnf), [validator.py](file:///c:/Users/cuchu/Downloads/ai_lang/spec/validator.py)
- JSON Experimental Logs: [phase2_coresident_smoke.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_2_1_scaling/results/phase2_coresident_smoke.json), [phase3_nl_baselines.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_2_1_scaling/results/phase3_nl_baselines.json), [nanbeige_nl_postfix_timing.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_2_1_scaling/results/nanbeige_nl_postfix_timing.json), [phase3_nanbeige_oplora.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_2_1_scaling/results/phase3_nanbeige_oplora.json), [phase3_hsrm_report.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_2_1_scaling/results/phase3_hsrm_report.json), [phase3_constrained_ablation.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_2_1_scaling/results/phase3_constrained_ablation.json), [phase4_coresident_eval.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_2_1_scaling/results/phase4_coresident_eval.json)
- Figures: [fig_v2_2_1_scaling_summary.png](file:///c:/Users/cuchu/Downloads/ai_lang/v2_2_1_scaling/results/fig_v2_2_1_scaling_summary.png), [fig_v2_2_1_attribution_and_vram.png](file:///c:/Users/cuchu/Downloads/ai_lang/v2_2_1_scaling/results/fig_v2_2_1_attribution_and_vram.png)

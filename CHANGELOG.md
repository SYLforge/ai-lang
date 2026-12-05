# Changelog

All notable releases and verified milestones of **AI-Lang** are documented in this file. Metrics are taken directly from executed evaluation JSON artifacts without rounding alterations beyond display precision.

---

## [2.2.0] - 2026-12-06

### Added
- **`0-ms HSRM` (`v2_2_ecc_hsrm/hsrm.py`, `sanz7/ai-lang-2.2-hsrm-probe`):** Zero-overhead hidden-state reward probe capturing single-buffer fp16 residual representations from full-attention layers `(15, 23, 31)` at 4 anchors (`prompt_end`, `<Z_END>`, `answer_mean`, `last_token`) fused with 24 scalar features (`188,234` params/fold, 5-fold CUDA Graph ensemble `941,170` total, `0.1259 ms` at `B=1` / `0.0272 ms` at `B=8`). Lifts Disjoint Val GSM8K AUROC from `0.6989` (raw answer logprob) / `0.756` (`v2.1.1` scalar gate) to **`0.8622`** (`0.9372` Overall Val AUROC, `0.9767` MATH-500, `0.9570` VR, `0.0980` ECE).
- **`<CHK_BWD>` ECC Parity (`v2_2_ecc_hsrm/evidentiality_and_ecc.py`):** Deterministic 0-ms domain sanity checks (`empty/NaN`, negative pure counts, fractional discrete counts) plus compact backward-substitution parity verification (`<= 40` tokens emitting `SYNDROME=0/1`) in `[tau_low, tau_high)`.
- **Evidentiality-Guided `Exact Truncate-and-Repair`:** Colon-aware parser tagging `<REG>` reasoning steps as `[OBS]`/`[GIV]`, `[DER]`, or `[HYP]`, truncating strictly before the first `[HYP]` step `#s` and withholding downstream `[HYP]` steps and candidate answers during Gemma-4 repair (`127/141 = 90.07%` completion rate on Disjoint Val).
- **Strict Zero-Leakage & OOD Evaluation (`v2_2_ecc_hsrm/data_and_audit.py`):** SHA-256 deduplication across `1,200` HSRM train rollouts (`500` GSM8K train, `500` MATH-lighteval train, `200` VR train), `190` Disjoint Val items, and `2,469+` forbidden eval items (`train_eval_overlaps = 0`, `val_test_overlaps = 0`, `svamp_vs_val_overlaps = 0`), plus unseen `ChilleD/SVAMP` OOD evaluation (`N=100`).
- **Release Assets & Documentation:** Added [`results/v2_2_ecc_hsrm/V2_2_REPORT.md`](results/v2_2_ecc_hsrm/V2_2_REPORT.md), [`results/v2_2_ecc_hsrm/EXPERIMENT_LOG.md`](results/v2_2_ecc_hsrm/EXPERIMENT_LOG.md), [`results/v2_2_ecc_hsrm/FAILURE_ANALYSIS.md`](results/v2_2_ecc_hsrm/FAILURE_ANALYSIS.md), [`assets/fig_v2_2_ecc_hsrm_breakthrough.png`](assets/fig_v2_2_ecc_hsrm_breakthrough.png), and `v2_2_ecc_hsrm/tests/test_v2_2_ecc_hsrm.py`.

### Changed (Verified Deltas vs `v2.1.1`)
- **3-Domain Weighted Math Macro (`N=260`):** `73.08%` -> **`76.54%`** (`+3.46%p`; `3/3` synergy wins vs `Qwen3.5 Solo 64.62%` and `Gemma-4 Solo 60.38%`).
- **`GSM8K` (`N=100`):** `80.0%` -> **`83.0%`** (`+3.0%p`; `2.46x` speedup, `32.71x` wire token cut, `80.96x` byte cut vs TextMAS `93.0%`).
- **`MATH-500` (`N=100`):** `58.0%` -> **`64.0%`** (`+6.0%p`; `1.33x` speedup, `19.30x` wire token cut, `43.10x` byte cut vs TextMAS `71.0%`).
- **`v1_p3_mix` (`N=60`):** **`86.67%`** (`= v2.1.1`; `2.26x` speedup, `22.55x` wire token cut, `245.13x` byte cut vs TextMAS `90.0%`).
- **Unseen `ChilleD/SVAMP` OOD (`N=100`):** `82.0%` -> **`87.0%`** (`+5.00%p`; Qwen Solo `79.0%`, Gemma Solo `73.0%`).
- **Global 5-Domain Efficiency vs TextMAS:** `2.84x` -> **`2.88x`** (`2.8762x`) E2E speedup, **`12.83x`** wire token reduction, **`26.69x`** packed wire byte reduction (`9.52 GB` peak VRAM, sequential 4-bit NF4).
- **Disjoint Validation Ablations (`N=190`):** Evidentiality Truncate-and-Repair (`81.03%`) outperformed Full-Trace Repair (`80.38%`, `+0.64%p`) and No `<CHK_BWD>` (`80.38%`, `+0.64%p`).
- **Security & Causal Audits:** `Task 1B Solve = 100.0%` (`6.77x` speedup), `Task 1B Relay = 100.0%` (`ablation = 0.0%`, `cross_swap = 0.83%`, `perm_shuffle = 88.33%`, `noise = 0.0%`), `DiscretePacketFirewall = 60/60 (100.0%)` blocked, `0` clean false positives.

### Known Limitations
- Passed `12/15` original stretch Go/No-Go targets; narrow misses on `Macro >= 79.0%` (`76.54%`), `GSM8K >= 84.0%` (`83.0%`), and `v1_p3_mix >= 88.0%` (`86.67%`).
- `11/55` `MATH-500` repairs (`576` tokens) and `3` `GSM8K` repairs (`256` tokens) timed out prior to `Answer:` and fell back to Qwen candidates.
- Full-feature HSRM (`0.8622` GSM8K Val AUROC, `0.0980` ECE) slightly trailed `hidden_only` (`0.8750` GSM8K Val AUROC, `0.1291` ECE) on single-domain GSM8K AUROC while winning Overall AUROC (`0.9372`) and ECE.

---

## [2.1.1] - 2026-12-05

### Added & Improved
- Selective 3-stage heterogeneous collaboration (`v2_1_interagent/v2_1_1_gate_and_arb.py`, `v2_1_1_eval.py`): Fast-Path `SymPy` + calibrated scalar confidence gate (`tau_conf`), anchoring-free independent `Gemma-4` `<Z>` generation, and contrastive `<REG>` diff arbitration.
- Reached `73.08%` 3-domain math macro (`GSM8K 80.0%`, `MATH-500 58.0%`, `v1_p3_mix 86.67%`), `82.0%` unseen `SVAMP` OOD, and `2.84x` 5-domain speedup (`8.67 GB` peak VRAM).

---

## [2.1.0] - 2026-12-05

### Added
- Heterogeneous zero-shot Dual-Track interlingua between `Qwen/Qwen3.5-4B` (Gated DeltaNet) and strictly isolated `google/gemma-4-E4B-it` (SWA+PLE) with `OPLoRA` (`max rho_k = 4.66e-15`), `Task 1B Relay = 100.0%` (`swap_drop = +99.2%p`), and `DiscretePacketFirewall` (`60/60` attacks blocked).

---

## [2.0.0] - 2026-12-05

### Added
- Single-model Dual-Track protocol (`Op(16) x Role(8) + <REG>`) on `Qwen/Qwen3.5-4B` (`sanz7/ai-lang-2.0-qwen3.5-4b`), pure `k=0` `OPLoRA k=16`, chunked FP32 `EP-GRPO/CISPO`, Goldilocks sublinear scaling ($L_{\text{AI}} \propto L_{\text{EN}}^{0.497}$, `9.16x` MATH-500 L5), and zero-forgetting general intelligence (`+7.22%p` MMLU/ARC-C/BBH).

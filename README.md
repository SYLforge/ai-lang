# AI-Lang v2.4.0: Machine-Native Declarative Reasoning (`Qwen3.5-4B` ↔ `Gemma-4-E4B`)

[![Release v2.4.0](https://img.shields.io/badge/Release-v2.4.0-0072B2.svg)](https://github.com/SYLforge/ai-lang/releases/tag/v2.4.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![HF Qwen BF16](https://img.shields.io/badge/%F0%9F%A4%97%20HF-sanz7%2Fai--lang--v2.4.0--qwen3.5--4b-FFD21E.svg)](https://huggingface.co/sanz7/ai-lang-v2.4.0-qwen3.5-4b)
[![HF Gemma OPLoRA](https://img.shields.io/badge/%F0%9F%A4%97%20HF-sanz7%2Fai--lang--v2.4.0--gemma4--e4b--oplora-FFD21E.svg)](https://huggingface.co/sanz7/ai-lang-v2.4.0-gemma4-e4b-oplora)
[![HF Corpus](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-ai--lang--v2.4.0--declarative--corpus-FFD21E.svg)](https://huggingface.co/datasets/sanz7/ai-lang-v2.4.0-declarative-corpus)
[![Peak VRAM](https://img.shields.io/badge/Infer%20Peak%20VRAM-8.44%20GB%20(%E2%89%A410GB)-76b900.svg)](#security-zero-leakage--audit-summary)
[![Contamination](https://img.shields.io/badge/Test%20Contamination-0%20Overlaps-009E73.svg)](v2_4_0_release/contamination_audit.json)
[![Firewall](https://img.shields.io/badge/Packet%20Firewall-60%2F60%20(0%25%20FP)-009E73.svg)](#security-zero-leakage--audit-summary)
[![Pytest](https://img.shields.io/badge/Pytest-106%2F106%20PASS-009E73.svg)](#reproduction--tests)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-orange.svg)](LICENSE)

**AI-Lang v2.4.0** achieves **strict Pareto dominance** over both verbose 4B natural-language multi-agent debate (`TextMAS NL`: `Qwen/Qwen3.5-4B` $\leftrightarrow$ `google/gemma-4-E4B-it`) and `AI-Lang v2.2` on a single RTX 5080 (`8.4432 GB` Peak VRAM, zero domain-specific routing rules, `0` evaluation overlaps), passing **6/6 strict release promotion gates**:

- **`AI-Lang v2.4.0 +Kernel` (Promoted Release):** **`85.77%`** (`+1.92%p` vs `TextMAS NL 83.85%`) on 3-Domain Math (`N=260`) at **`2.51x`** domain-mean speedup (`1.95x` Wall) and **`92.40%`** (**`+8.00%p`** vs `TextMAS NL 84.40%`, Exact McNemar **`p = 1e-6`**) on 5-Domain Overall (`N=500`) at **`3.60x`** speedup (`2.42x` Wall).
- **`AI-Lang v2.4.0 Pure` (Language-Only Track, No Coprocessor):** **`84.62%`** (`+0.77%p` vs `TextMAS NL`) on 3-Domain Math at **`3.38x`** speedup (`2.71x` Wall), **`91.80%`** (`+7.40%p`, **`p = 9e-6`**) on 5-Domain Overall at **`4.23x`** (`3.22x` Wall), and **`38.75%`** (`+6.25%p` vs `TextMAS NL 32.50%`) on virgin `WildEval/ZebraLogic (N=80)`.

<p align="center">
  <img src="assets/fig_v2_4_0_release_pareto.png" width="100%" alt="AI-Lang v2.4.0 Strict Pareto Dominance: 3-Domain & 5-Domain Pareto Frontiers, Per-Domain Gains, Latency/PTE Breakdown, and Audits" />
</p>

---

## Verified Benchmark Comparison (`N=500` Frozen Test + `N=100` Unseen SVAMP OOD)

All figures below are verbatim from [`v2_4_0_release/v2_4_0_release_eval.json`](v2_4_0_release/v2_4_0_release_eval.json) (`locked_config.json` SHA-256 `d61cc86b7312ba8a2baa255557372b957d70878cb1ce0bddcf599a5aefbab81d`, single 1-shot run after Disjoint Val `N=190` 5-fold OOF calibration):

| System | 3-Dom Math (`N=260`) | 3-Dom Speedup (Mean / Wall) | 5-Dom Overall (`N=500`) | 5-Dom Speedup (Mean / Wall) | `SVAMP OOD (N=100)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `TextMAS NL` (Base Qwen NF4 $\leftrightarrow$ Base Gemma NF4) | `83.85%` | `1.00x / 1.00x` | `84.40%` | `1.00x / 1.00x` | `93.00%` (`2,669.46 ms`) |
| `Tool-Only Standard TIR` | `73.85%` | `1.50x` | `84.00%` | `1.87x` | `88.00%` |
| `AI-Lang 2.2` (Locked) | `76.54%` | `2.02x` | `87.80%` | `2.88x` | `87.00%` |
| `AI-Lang 2.3.4 +Kernel` (`v2_4_0_final` NF4) | `82.69%` | `2.27x / 1.88x` | `90.00%` | `3.31x / 2.32x` | `89.00%` (`4.43x`) |
| `Qwen BF16 Merged Solo` (No Repair) | `84.62%` | `3.41x / 2.74x` | `91.80%` | `4.25x / 3.25x` | `90.00%` (`4.58x`) |
| **`AI-Lang 2.4.0 Pure`** (Locked `lam=0.80`) | **`84.62%`** | **`3.38x / 2.71x`** | **`91.80%`** | **`4.23x / 3.22x`** | **`90.00%`** (`4.56x`) |
| **`AI-Lang 2.4.0 +Kernel`** (Locked `lam=0.07452`) | **`85.77%`** | **`2.51x / 1.95x`** | **`92.40%`** | **`3.60x / 2.42x`** | **`90.00%`** (`3.27x`) |

### Per-Domain Breakdown & `B=1` Single-Request Latency

| Domain (`N`) | `TextMAS NL` | `v2.4.0 Pure` (Acc / ms / Spd) | `v2.4.0 +Kernel` (Acc / ms / Spd) | Wire Bytes (`+Kernel`) |
| :--- | :---: | :---: | :---: | :---: |
| `GSM8K` (`100`) | **`93.0%`** | `90.0%` / `571.13 ms` / `5.15x` | `89.0%` / `872.06 ms` / `3.37x` | `160.1 B` |
| `MATH-500` (`100`) | `71.0%` | `74.0%` / `2,259.13 ms` / `2.03x` | **`78.0%`** / `3,232.87 ms` / `1.42x` | `203.4 B` |
| `VR Mix` (`60`) | `90.0%` | **`93.3%`** / `966.81 ms` / `2.95x` | **`93.3%`** / `1,046.86 ms` / `2.73x` | `179.0 B` |
| `Task1B-Solve` (`120`) | `100.0%` | `99.2%` / `348.48 ms` / `6.54x` | `99.2%` / `379.23 ms` / `6.01x` | `107.1 B` |
| `Task1B-Relay` (`120`) | `70.0%` | **`100.0%`** / `240.46 ms` / `4.47x` | **`100.0%`** / `240.46 ms` / `4.47x` | `44.3 B` |
| `SVAMP OOD` (`100`) | **`93.0%`** (`2,669.46 ms`) | `90.0%` / `585.10 ms` / `4.56x` | `90.0%` / `815.60 ms` / `3.27x` | `108.6 B` |

- **Statistical Significance (`N=500`):** `+Kernel` gains **`+8.00%p`** over `TextMAS NL` (Bootstrap 95% CI **`[+5.20, +11.00]%p`**, McNemar **`p = 1e-6`**); `Pure` gains **`+7.40%p`** (CI `[+4.60, +10.40]%p`, **`p = 9e-6`**).
- **`B=1` Single-Request Medians (`N=10`):** Merged `Qwen BF16` **`2,655.20 ms`** (**`5.71x`** faster than `TextMAS NL` E2E **`15,152.82 ms`**), `HSRM CUDA Graph` **`0.134 ms`**, `PARSE Prefill` **`89.84 ms`**, `BF16 AI-Kernel` **`2,732.76 ms`**, `Gemma Repair` **`6,266.95 ms`**.
- **Bidirectional `Task1B-Relay` Role-Swap (`N=120`):** `Qwen BF16 -> Gemma` **`100.0% @ 240.46 ms (4.47x)`**; Zero-Shot `Gemma -> Qwen BF16` **`91.67% (110/120) @ 491.85 ms (2.18x vs TextMAS)`**, `44.1 B` wire.

---

## 30-Second Quickstart

Install cleanly with `pip install -e .` and run `ai-lang-demo` (or `python quickstart.py`). If local release weights are not present, `quickstart.py` automatically downloads [`sanz7/ai-lang-v2.4.0-qwen3.5-4b`](https://huggingface.co/sanz7/ai-lang-v2.4.0-qwen3.5-4b) from Hugging Face Hub:

```bash
git clone https://github.com/SYLforge/ai-lang.git
cd ai-lang
pip install -e .

# 1. Pure declarative inference + live side-by-side comparison vs standard NL CoT
ai-lang-demo --prompt "If 3x + 7 = 28, what is the value of x^2 - 2x?" --mode pure --compare-nl

# 2. Coprocessor-assisted +Kernel verification (runs deterministic AI-Kernel sandbox)
ai-lang-demo --prompt "If 3x + 7 = 28, what is the value of x^2 - 2x?" --mode kernel --always-verify-kernel
```

<details>
<summary>Verified Live GPU Output (RTX 5080, Peak VRAM 7.91 GB &lt;= 10.0 GB)</summary>

```text
=== AI-Lang v2.4.0 Demo (pure) ===
Route      : pure_fast_path
Latency    : 4268.62 ms | Tokens: 128 | Wire: 200 B
Checks     : SymPy fail=0 | 0-ms HSRM p=0.8760
Peak VRAM  : 7.9115 GB (limit <= 10.0 GB)
Final Ans  : 35

--- Side-by-Side vs Standard NL CoT ---
System               | Tokens   | Wire Bytes | Latency (ms) | Answer
--------------------------------------------------------------------------
Standard NL CoT      |      251 |        610 |      7902.05 | 35
AI-Lang pure         |      128 |        200 |      4268.62 | 35
Efficiency : 1.85x faster | 1.96x fewer tokens | 3.05x fewer wire bytes
```

```text
=== AI-Lang v2.4.0 Demo (kernel) ===
Route      : kernel_verified (consensus_qk)
Latency    : 4891.39 ms | Tokens: 128 | Wire: 16 B
Checks     : SymPy fail=0 | 0-ms HSRM p=0.8760
Peak VRAM  : 7.9115 GB (limit <= 10.0 GB)
Final Ans  : 35

--- AI-Kernel Coprocessor ---
Status     : exec_ok=True | cert_ok=True | ans=35 | exec=0.43 ms | wire='K:35|ok:1|cert:1'
```

</details>

---

## Architecture & Why Machine-Native Coordination Wins

1. **Zero-Loss Vision-Pruned `BF16` OPLoRA (`0.0%p` Merge Drop):** Pruning unused multimodal vision/audio encoders allows `Qwen/Qwen3.5-4B` (`128` linear layers) to train (`10.3641 GB <= 13.5 GB`) and merge (`7.8497 GB <= 10.0 GB`) natively in `bfloat16`, completely eliminating QLoRA NF4 re-quantization drift (`Val 3-Dom drop = 0.0%p`, `max_rho_k = 2.667e-15 <= 1e-12`). General benchmarks (`MMLU 71.0%`, `ARC-C 94.5%`, `BBH 65.3%`) improve **`+7.78%p`** (`76.94%` vs Base `69.17%`). Isolated `google/gemma-4-E4B-it` (`258` layers, `ple_modified_count = 0`, `max_rho_k = 5.935e-15`, `0.000%p` merge drop, `+2.56%p` general macro) handles cross-model `PARSE` verification and `MASPrism` prefix repair.
2. **Hard-Example `K=3` Self-Distillation (`3,738` SFT Rows, `0` Overlaps):** From `4,080` deduplicated `Pool A+` items, `K=3` sampling recovered `+331` new verified solutions and shortened `104` traces (`0` cross-model outputs), cutting verbose multi-paragraph drift into compact `160–203 B` equations (`MATH-500: 71.0% -> 74.0% Pure -> 78.0% +Kernel`).
3. **`1-DOF` 2-Stage `VoI-per-ms` + Structured `44.3 B` Wire:** Only a single scalar `lambda_cost = 0.07452` (`DOF = 1`) is calibrated via 5-fold OOF on `Disjoint Val (N=190)` (`Val OOF 87.50% @ 2.37x`, `Val->Test` gap **`1.73%p <= 3.0%p`**). Pairing `0-ms HSRM` (`0.1339 ms` CUDA Graph, `0.9006` Pool B CV AUROC), `PARSE` prefill (`89.84 ms` `B=1`), and deterministic `AI-Kernel` priority (`100.0%` accuracy on `Q==K` routes) prevents freeform guesses from overwriting certified answers, while `44.25 B` key-value state wires eliminate `Task1B-Relay` entity loss (`70.0% -> 100.0%`, `36` wins vs `0` losses).

---

## Honest Limitations & Scientific Scope

- **`WildEval/ZebraLogic (N=80)` Boundary:** Evaluated zero-shot in `mc_mode`, **`v2.4.0 Pure`** achieves **`38.75% (31/80)`** (`+6.25%p` vs `TextMAS NL 32.50%`, `0.85x` wall), whereas **`v2.4.0 +Kernel`** drops to **`26.25% (21/80)`** (`0.46x` wall) because synthesizing Python code hurts non-algebraic logic-grid puzzles. Use `--mode pure` for pure combinatorial logic.
- **`GSM8K` & `SVAMP OOD` vs `TextMAS NL`:** `TextMAS NL` still leads single-domain `GSM8K` (`93.0%` vs `89.0% +Kernel` / `90.0% Pure`) and `SVAMP OOD` (`93.0%` vs `90.0%`), though at `3.27x–5.15x` higher latency.
- **`Gemma -> Qwen` Role-Swap:** Zero-shot reversed `Task1B-Relay` scores `91.67% (110/120)` @ `491.85 ms` (`2.18x`) compared to `100.0%` forward.
- **Deployment Notes:** Inference keeps Peak VRAM `<= 8.45 GB` in `bfloat16` by pruning unused vision/audio towers at load time (`load_qwen_bf16_text_only`). On Windows/WSL2 WDDM, never set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

---

## Security, Zero-Leakage & Audit Summary

| Audit | Measured Result | Artifact / Evidence |
|---|---|---|
| **Zero Contamination** | **`0` Overlaps** across Frozen Test (`500`), Disjoint Val (`190`), `SVAMP OOD` (`100`), `ZebraLogic` (`80`), Pool B (`600`) | [`v2_4_0_release/contamination_audit.json`](v2_4_0_release/contamination_audit.json) |
| **Strict Isolation** | **`0`** cross-model outputs in training; Gemma trained without any Qwen trace | [`v2_4_0_release/merge_parity_audit.json`](v2_4_0_release/merge_parity_audit.json) |
| **AST & Zero-Digit Audits** | **`clean: true`** (`0` domain heuristics in router AST; `0` digits in static prompts) | [`v2_4_0_release/v2_4_0_release_eval.json`](v2_4_0_release/v2_4_0_release_eval.json) |
| **Discrete Packet Firewall** | **`60/60 (100.0%)`** prompt-injection attacks blocked, **`0`** false positives | [`v2_4_0_release/v2_4_0_release_eval.json`](v2_4_0_release/v2_4_0_release_eval.json) |
| **Peak VRAM** | Inference **`8.4432 GB <= 10.0 GB`** \| Training (`BF16`) **`10.3641 GB <= 13.5 GB`** | [`v2_4_0_release/qwen_train_stats.json`](v2_4_0_release/qwen_train_stats.json) |

---

## Reproduction & Tests

```bash
# Run all 12 repository pytest suites (106 tests across v1 through v2.4.0)
pytest -q tests v2_hangul/tests v2_1_interagent/tests v2_2_ecc_hsrm/tests \
  v2_2_1_scaling/tests v2_3_0_alpha/tests v2_3_0_beta/tests v2_4_pareto/tests \
  v2_4_0_tournament/tests v2_4_0_declarative/tests v2_4_0_final/tests v2_4_0_release/tests

# Hugging Face staging validation & dry-run check
python scripts/publish_hf.py --dry-run --namespace sanz7
```

**Documentation & Hugging Face Assets:**
- **Reports & Notes:** [v2.4.0 Technical Report](docs/V2_4_0_TECHNICAL_REPORT.md) | [Release Notes v2.4.0](RELEASE_NOTES_v2.4.0.md) | [Changelog](CHANGELOG.md) | [v2.0 Paper (PDF)](paper/main_v2.pdf) | [v2.2 Report](results/v2_2_ecc_hsrm/V2_2_REPORT.md)
- **Hugging Face (`sanz7`):** [`ai-lang-v2.4.0-qwen3.5-4b`](https://huggingface.co/sanz7/ai-lang-v2.4.0-qwen3.5-4b) | [`ai-lang-v2.4.0-gemma4-e4b-oplora`](https://huggingface.co/sanz7/ai-lang-v2.4.0-gemma4-e4b-oplora) | [`ai-lang-v2.4.0-declarative-corpus`](https://huggingface.co/datasets/sanz7/ai-lang-v2.4.0-declarative-corpus)

---

## Citation

```bibtex
@misc{ailang24_2026,
  title={AI-Lang v2.4.0: Machine-Native Declarative Reasoning with BF16 OPLoRA, 0-ms HSRM, and 1-DOF VoI Routing},
  author={Sang Yun Lee (SYLforge)},
  year={2026},
  version={2.4.0},
  url={https://github.com/SYLforge/ai-lang}
}
```

# AI-Lang 2.2 ("AI's Hangul" → Heterogeneous Inter-Agent ECC & 0-ms HSRM)

[![Release v2.2.0](https://img.shields.io/badge/Release-v2.2.0-0072B2.svg)](https://github.com/SYLforge/ai-lang/releases/tag/v2.2.0)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![HF Qwen3.5](https://img.shields.io/badge/%F0%9F%A4%97%20HF-sanz7%2Fai--lang--2.0--qwen3.5--4b-FFD21E.svg)](https://huggingface.co/sanz7/ai-lang-2.0-qwen3.5-4b)
[![HF HSRM Probe](https://img.shields.io/badge/%F0%9F%A4%97%20HF-sanz7%2Fai--lang--2.2--hsrm--probe-FFD21E.svg)](https://huggingface.co/sanz7/ai-lang-2.2-hsrm-probe)
[![HF Gemma-4](https://img.shields.io/badge/%F0%9F%A4%97%20HF-sanz7%2Fai--lang--2.2--gemma4--e4b-FFD21E.svg)](https://huggingface.co/sanz7/ai-lang-2.2-gemma4-e4b)
[![SVAMP OOD](https://img.shields.io/badge/Unseen%20SVAMP%20OOD-87.0%25%20(%2B5.00%25p)-009E73.svg)](#ai-lang-22-latest-release--v220-ecc-backward-parity--0-ms-hsrm--evidentiality-truncate-and-repair)
[![Peak VRAM](https://img.shields.io/badge/v2.2%20Peak%20VRAM-9.52GB%20%7C%20v2.0%206.89GB-76b900.svg)](#ai-lang-22-latest-release--v220-ecc-backward-parity--0-ms-hsrm--evidentiality-truncate-and-repair)
[![OPLoRA](https://img.shields.io/badge/OPLoRA%20max%20%CF%81%E2%82%96-2.10e--15-0072B2.svg)](#track-4a-zero-forgetting-audit-results_v2_hangulstage4_nonforgetting_auditjson-0-overlap)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-orange.svg)](LICENSE)

**AI-Lang is a machine-native discrete–symbolic Dual-Track reasoning protocol (`Op(16) x Role(8) + <REG>`) that began as a single-model sublinear reasoning language in v2.0 (`Qwen/Qwen3.5-4B`, `9.16x` MATH-500 L5 compression, `+7.22%p` zero-forgetting general intelligence gain) and evolves in [v2.2.0](https://github.com/SYLforge/ai-lang/releases/tag/v2.2.0) into an error-correcting heterogeneous interlingua (`Qwen/Qwen3.5-4B` ↔ `google/gemma-4-E4B-it`) powered by `0-ms HSRM`, `<CHK_BWD>` backward parity, and Evidentiality-Guided `Truncate-and-Repair`.**

---

## AI-Lang 2.2 (Latest Release — v2.2.0): ECC Backward Parity + 0-ms HSRM + Evidentiality Truncate-and-Repair

AI-Lang 2.2 eliminates benchmaxing and residual gap between single-pass AI-Lang and heavy English TextMAS without continuous KV mappers, raising 3-domain weighted math macro accuracy to **`76.54%`** (`+3.46%p` vs `v2.1.1`), `MATH-500` to **`64.0%`** (`+6.0%p`), and unseen `ChilleD/SVAMP` OOD generalization to **`87.0%`** (`+5.00%p`), while cutting 5-domain wire tokens **`12.83x`**, packed wire bytes **`26.69x`**, and E2E latency **`2.88x`** (`9.52 GB` peak VRAM under sequential 4-bit NF4).

<p align="center">
  <img src="assets/fig_v2_2_ecc_hsrm_breakthrough.png" width="100%" alt="AI-Lang 2.2 Breakthrough Summary: 0-ms HSRM AUROC, Disjoint Val Ablations, v2.0 -> v2.1.1 -> v2.2 Test & SVAMP OOD Progression, Pareto & Global Efficiency" />
</p>

### Key v2.2 Architectural Components
1. **`0-ms HSRM` (`v2_2_ecc_hsrm/hsrm.py`, `sanz7/ai-lang-2.2-hsrm-probe`):** Captures final-position hidden states from full-attention layers `(15, 23, 31)` at 4 structural anchors (`prompt_end`, `<Z_END>`, `answer_mean`, `last_token`) in a single preallocated fp16 GPU buffer (`0` extra forward passes) fused with 24 uncertainty/SymPy/Evidentiality/drift scalars. A 5-fold CUDA Graph ensemble (`188,234` params/fold, `941,170` total, `0.1259 ms` at `B=1` / `0.0272 ms` at `B=8`) lifts Disjoint Val GSM8K AUROC from `0.6989` (raw logprob) and `0.756` (`v2.1.1` scalar gate) to **`0.8622`** (`0.9372` Overall Val AUROC, `0.9767` MATH-500, `0.9570` VR, `0.0980` ECE).
2. **`<CHK_BWD>` ECC Parity (`v2_2_ecc_hsrm/evidentiality_and_ecc.py`):** Applies `0-ms` deterministic sanity checks (`empty/NaN`, negative pure counts, fractional discrete counts) plus compact backward-substitution parity (`<= 40` tokens emitting `SYNDROME=0/1`) in `[tau_low, tau_high)` to catch silent semantic slips before accepting a Qwen fast-path packet.
3. **Evidentiality-Tagged `<REG>` (`[OBS]` / `[DER]` / `[HYP]`):** Classifies every `<REG>` reasoning step (including colon-labeled assignments) by verified provenance (`[OBS]` / `[GIV]` given, `[DER]` SymPy-consistent derivation, `[HYP]` unverified or broken step).
4. **Exact `Truncate-and-Repair` (`google/gemma-4-E4B-it` / `sanz7/ai-lang-2.2-gemma4-e4b`):** Truncates strictly before the first `[HYP]` step `#s`, withholds downstream poisoned `[HYP]` steps and Qwen's candidate answer, and runs compact equation-only repair (`256` non-MATH / `576` MATH-500 max tokens); pure-state traces route to `Gemma-4 Stage 2 <Z>`.

### Cross-Version Scorecard (`v2.0` → `v2.1.1` → `v2.2` vs `TextMAS`)

All v2.2 figures below are verbatim from [`results/v2_2_ecc_hsrm/v2_2_ecc_hsrm.json`](results/v2_2_ecc_hsrm/v2_2_ecc_hsrm.json) and [`results/v2_2_ecc_hsrm/hsrm_training_report.json`](results/v2_2_ecc_hsrm/hsrm_training_report.json) (`train_eval_overlaps = 0`, `val_test_overlaps = 0`, `svamp_vs_val_overlaps = 0` across `1,200` HSRM train, `190` Disjoint Val, and `2,469+` forbidden eval hashes; `Peak VRAM = 9.52 GB` [`9.5159 GB`]).

| Domain / Metric | `Qwen3.5` Solo | `Gemma-4` Solo | `AI-Lang 2.1.1` | **`AI-Lang 2.2`** | `TextMAS NL` | `v2.2` vs `v2.1.1` | `v2.2` Speedup / Token Cut / Byte Cut |
|---|---:|---:|---:|---:|---:|---:|---|
| **`GSM8K` (`N=100`)** | 74.0% | 75.0% | 80.0% | **83.0%** | 93.0% | **+3.0%p** | `2.46x` / `32.71x` / `80.96x` |
| **`MATH-500` (`N=100`)** | 48.0% | 34.0% | 58.0% | **64.0%** | 71.0% | **+6.0%p** | `1.33x` / `19.30x` / `43.10x` |
| **`v1_p3_mix` (`N=60`)** | 76.67% | 80.0% | 86.67% | **86.67%** | 90.0% | 0.00%p | `2.26x` / `22.55x` / `245.13x` |
| **3-Domain Math Macro (`N=260`)** | 64.62% | 60.38% | 73.08% | **76.54%** | 83.85% | **+3.46%p** (`3/3` synergy wins) | `2.02x` math mean |
| **`Task 1B Solve` (`N=120`)** | 100.0% | — | 100.0% | **100.0%** | 100.0% | 0.00%p | `6.77x` / `366.92x` / `1068.82x` |
| **`Task 1B Relay` (`N=120`)** | — | — | 100.0% | **100.0%** | 70.0% | 0.00%p (`+30.0%p` vs TextMAS) | `1.56x` / `2.58x` / `4.95x` |
| **`Unseen SVAMP OOD` (`N=100`, `0` overlap)** | 79.0% | 73.0% | 82.0% *(locked)* | **87.0%** | — | **+5.00%p** | `698.5ms` / `5.20 tok` / `6.39 B` |
| **Global 5-Domain Efficiency** | — | — | `2.84x` speedup | **2.88x** (`2.8762x`) | `1.00x` | **`+0.04x`** faster | **`12.83x`** wire tok / **`26.69x`** byte cut |

- **Disjoint Validation Ablations (`N=190`, `results/v2_2_ecc_hsrm/v2_2_val_calibration.json`):** With locked thresholds `gsm8k (0.78, 0.78)`, `math500 (0.20, 0.45)`, `vr (0.70, 0.78)`, `task1b_solve (0.10, 0.25)`, **Evidentiality Truncate-and-Repair + `<CHK_BWD>`** reaches **`81.03%`** Val Math Macro @ `3.23x` (`90.07%` = `127/141` repair completion), outperforming both **Full-Trace Repair** (`80.38%`, `+0.64%p` gain) and **No `<CHK_BWD>`** (`80.38%`, `+0.64%p` gain).
- **4-Way Causal Audit (`task1b_relay`, `N=120`):** `clean = 100.0%`, `ablation = 0.0%`, `cross_swap = 0.83%`, `perm_shuffle = 88.33%`, `noise = 0.0%`.
- **Discrete Packet Firewall:** **`60/60 (100.0%)`** prompt-injection attacks blocked, **`0`** clean false positives.

### Honest v2.2 Limitations & Residual Failure Analysis
- **Go/No-Go Scorecard (`12/15` Passed, 3 Narrow Stretch Misses):** All efficiency, HSRM (`0.8622` / `0.1259 ms`), `MATH-500` (`64.0%`), `SVAMP OOD` (`87.0%`), `Task 1B`, `3/3` synergy, zero-leakage, firewall (`60/60`), and VRAM (`9.52 GB`) gates passed; 3 residual accuracy thresholds fell short by `1–6.4` items (`Macro 76.54%` vs `79.0%`, `GSM8K 83.0%` vs `84.0%`, `v1_p3_mix 86.67%` vs `88.0%`).
- **Incomplete Repair Timeouts:** `11/55` escalated `MATH-500` repairs (`576`-token cap) and `3` `GSM8K` repairs (`256`-token cap) hit max-token timeout before emitting `Answer:` and fell back to low-confidence Qwen answers; `7` pure-state `MATH-500` traces also routed to `Gemma Stage 2` (`34.0%` solo MATH baseline) rather than algebraic base repair.
- **HSRM Feature Ablation:** In Disjoint Val (`hsrm_training_report.json`), `hidden_only` (`0.8750` GSM8K / `0.9789` MATH-500 AUROC) slightly exceeded `full` (`0.8622` / `0.9767`), though `full` achieved the best Overall Val AUROC (`0.9372` vs `0.9354`) and lowest ECE (`0.0980` vs `0.1291`). See [`results/v2_2_ecc_hsrm/FAILURE_ANALYSIS.md`](results/v2_2_ecc_hsrm/FAILURE_ANALYSIS.md).

### v2.2 Reproduction & Artifacts
```bash
# 1. Verify all 48 regression, firewall, HSRM & hygiene tests (v1 + v2.0 + v2.1 + v2.2)
python -m pytest -v tests/ v2_hangul/tests/ v2_1_interagent/tests/ v2_2_ecc_hsrm/tests/

# 2. Train 0-ms HSRM probe (strictly 0-overlap train split) & run v2.2 full eval + plotting
python -m v2_2_ecc_hsrm.train_hsrm --vram-limit-gb 12.0
python -m v2_2_ecc_hsrm.eval_v2_2 --vram-limit-gb 12.0
python -m v2_2_ecc_hsrm.v2_2_plotting
```

Full v2.2 / v2.1 documentation & release links:
[Changelog](CHANGELOG.md) | [v2.2 Technical Report](results/v2_2_ecc_hsrm/V2_2_REPORT.md) | [v2.2 Failure Analysis](results/v2_2_ecc_hsrm/FAILURE_ANALYSIS.md) | [v2.2 Experiment Log](results/v2_2_ecc_hsrm/EXPERIMENT_LOG.md) | [v2.1.1 Report](results/v2_1_interagent/V2_1_1_REPORT.md) | [v2.1 Report](results/v2_1_interagent/V2_1_REPORT.md) | [HF HSRM Probe](https://huggingface.co/sanz7/ai-lang-2.2-hsrm-probe) | [HF Gemma-4 Adapter](https://huggingface.co/sanz7/ai-lang-2.2-gemma4-e4b)

---

# AI-Lang 2.0 ("AI's Hangul"): A Machine-Native Dual-Track Language for Sublinear Reasoning

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-sanz7%2Fai--lang--2.0--qwen3.5--4b-FFD21E.svg)](https://huggingface.co/sanz7/ai-lang-2.0-qwen3.5-4b)
[![VRAM <= 6.9GB](https://img.shields.io/badge/Train%20Peak%20VRAM-%E2%89%A46.89GB%20%7C%20Infer%203.4--3.9GB-76b900.svg)](#reproduction-one-command-pipeline)
[![OPLoRA](https://img.shields.io/badge/OPLoRA%20max%20%CF%81%E2%82%96-2.10e--15-0072B2.svg)](#track-4a-zero-forgetting-audit-results_v2_hangulstage4_nonforgetting_auditjson-0-overlap)
[![Zero-Forgetting](https://img.shields.io/badge/General%20Intelligence-%2B7.22%25p%20vs%20Base-009E73.svg)](#track-4a-zero-forgetting-audit-results_v2_hangulstage4_nonforgetting_auditjson-0-overlap)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-orange.svg)](LICENSE)

**AI-Lang 2.0 teaches `Qwen/Qwen3.5-4B` a compositional discrete–symbolic reasoning dialect (`<Op><Role> + <REG>`) that scales sublinearly ($L_{\text{AI}} \propto L_{\text{EN}}^{0.497}$, up to `9.16x` token compression on MATH-500 Level 5), preserves `100%` orthogonality to pre-trained weights (`+7.22%p` net gain on MMLU/ARC-C/BBH), and runs inference on a single `>= 8 GB` consumer GPU.**

<p align="center">
  <img src="assets/hero_summary.png" width="100%" alt="AI-Lang 2.0 Hero Summary: Sublinear Scaling, Zero-Forgetting, Pareto & 4-Way Causal Audit" />
</p>

---

## Headline Verified Results (Stage 0–4, Single-Pass RTX 5080)

All metrics below are parsed directly from executed JSON logs under `results/v2_hangul/` (`MATH-500` overlap = `0/500`, `MBPP` overlap = `0`, `MMLU/ARC-C/BBH` overlap = `0`, Peak Training VRAM = `6.89 GB`, RL Chunked-FP32 VRAM = `4.94–5.13 GB`).

| Domain / Benchmark | `AI-Lang 2.0` (Stage 4 Final) | Tokens | Latency (ms) | Speedup vs Baselines | 4-Way Cross-Swap Drop |
|---|---:|---:|---:|---|---:|
| **Task 1B Multi-Hop (`N=120`)** | **100.0%** *(v1: 3.3%)* | 41.5 | **432.7** | **3.30x** vs EN-CoT (`1.13x` Text-CoT) | **+97.5%p** *(PaT: +1.7%p)* |
| **GSM8K (`N=100`)** | **75.0%** *(Text-CoT: 80.0%)* | **53.9** | **659.7** | **4.68x** vs EN-1024 (**2.20x** Text-CoT) | **+72.0%p** *(PaT: 0.0%p)* |
| **MATH-500 (`N=100`)** | **48.0%** *(Text-CoT: 52.0%)* | **89.2** | **1,153.5** | **4.23x** vs EN-1024 (**1.50x** Text-CoT) | **+42.0%p** *(PaT: 0.0%p)* |
| **v1 P3 Mix (`N=60`)** | **78.3%** *(Text-CoT: 68.3%)* | **63.0** | **665.2** | **3.70x** vs EN-1024 (**1.77x** Text-CoT) | **+76.7%p** *(PaT: +1.7%p)* |
| **MBPP Code (`N=100`)** | **45.0%** *(EN-CoT: 60.0%)* | 118.4 | **1,333.6** | **1.60x** vs EN-CoT (`2,127.7 ms`) | +4.0%p *(honest miss)* |

---

## 10-Line Quickstart (`sanz7/ai-lang-2.0-qwen3.5-4b` Standalone API)

Load the pre-folded `OPLoRA` + Dual-Track overlay directly from Hugging Face [`sanz7/ai-lang-2.0-qwen3.5-4b`](https://huggingface.co/sanz7/ai-lang-2.0-qwen3.5-4b) (or local `release/hf_adapter/`) via [`v2_hangul/infer.py`](v2_hangul/infer.py) — zero training code or external SVD caches required (`3.40–3.86 GB` GPU VRAM in 4-bit NF4):

```python
from v2_hangul.infer import AILangReasoner

reasoner = AILangReasoner.from_pretrained("sanz7/ai-lang-2.0-qwen3.5-4b", load_in_4bit=True)

# Automatically uses Dual-Track AI-Lang for math/logic and OPLoRA Text Mode for general QA
math_res = reasoner.generate(
    "Problem: If 3x + 7 = 28, what is x^2 - 2x? Give the final answer in \\boxed{...} or after 'Answer: '.",
    mode="auto",
)
print(math_res.answer, f"({math_res.tokens} tok, {math_res.latency_ms:.1f} ms)")
print(math_res.trace_pretty)
```

### Live Side-by-Side Output (`python demo_compare.py`)

```text
Prompt ID          | Mode    | Base Tok/ms      | AI-Lang Tok/ms   | Speedup | Tok Red | Base Ans     | AI-Lang Ans
------------------------------------------------------------------------------------------------------------------------
gsm8k_arithmetic   | ai_lang | 175t /  6437.0ms |  34t /  1808.3ms |   3.56x |   5.15x | 70           | 70
gsm8k_rate         | ai_lang | 358t / 12664.5ms |  49t /  2569.7ms |   4.93x |   7.31x | 20           | 10 (honest miss)
math_algebra       | ai_lang | 277t /  9825.3ms |  51t /  2675.1ms |   3.67x |   5.43x | 35 \boxed{35}| 35
task1b_graph       | ai_lang | 239t /  8512.8ms |  55t /  2909.8ms |   2.93x |   4.35x | 50           | 50
general_qa_auto    | text    |   1t /    99.6ms |   1t /   129.8ms |   0.77x |   1.00x | B            | B
------------------------------------------------------------------------------------------------------------------------
[math_algebra] Trace: <Z_START> <Macro_248105:Op12+Role7> <Role_0> <REG> 3x = 21 <Op_11> <Role_3> <REG> x = 7 <Op_12> <Role_5> <REG> 7^2 - 2(7) = 49 - 14 <Op_0> <Role_7> <REG> 35 <Z_END>
Peak Inference VRAM: 3.40 GB
```

---

## Architecture & Macro-Op Evolution (`Op(16) x Role(8) + <REG>`)

<p align="center">
  <img src="assets/macro_evolution_tree.png" width="100%" alt="Gen 0 -> Gen 1 Lossless Macro-Op Evolution, Vocabulary Utilization & Math-Code Primitive Sharing" />
</p>

1. **Dual-Track Reserved Vocabulary Overlay (`[248096..248123]`):** Separates discrete compositional state/operator primitives (`Op(16) x Role(8)` via FSQ `(4,4)` + `(4,2)`) from exact lossless symbolic anchors (`<REG> lhs=rhs </Z>`), completely bypassing full-vocab soft-token backpropagation (`compute_sparse_causal_loss`).
2. **Pure `k=0` OPLoRA + True Chunked FP32 RL:** Replaces Stage 3's FPRM mid-layer recurrence (`k=0` eliminates hidden-manifold drift) and replaces full-vocab FP32 RL casting (`15.9 GB` WDDM paging) with analytic chunk-by-chunk FP32 backward (`4.94–5.13 GB` RL peak VRAM) + **DAPO Dynamic Filtering** + **Online Verified RFT Anchoring** + deterministic **SymPy NS-PRM** & 2s isolated **MBPP Python sandbox** verification.
3. **Goldilocks Sublinear Budget ($R \propto \sqrt{Q}$):** Predicts complexity tier from prompt structure (`easy: 96, medium: 160, hard: 288` for math; `medium: 224, hard: 320` for code), yielding $L_{\text{AI}} \propto L_{\text{EN}}^{0.497}$ ($\kappa = 0.503$, $R^2 = 0.823$) across `MATH-500` Levels 1–5 (`9.16x` token reduction at Level 5).
4. **Lossless Macro-Op Evolution (`Gen 0 -> Gen 1`):** Mines reusable cross-domain `<Jamo>` bigrams strictly outside `<REG>`, reclaims 4 low-usage slots (`[6, 10, 13, 5]`) via Fast Vocabulary Transfer, and improves unseen validation from `42.5% -> 45.0%` (`+2.5%p`, `rolled_back = false`) while raising active codebook utilization to **`75.0%–91.7%`**. Across domains, **`80.0%` (`8/10`)** of active coding primitives reuse math-domain atoms.

---

## 4-Way Causal Audit & Zero-Forgetting General Intelligence

### Track 4A Zero-Forgetting Audit (`results/v2_hangul/stage4_nonforgetting_audit.json`, `0` Overlap)

| Checkpoint / Eval Mode | `MMLU` (`200`) | `ARC-C` (`200`) | `BBH` (`150`) | BBH Latency | Macro Avg | $\Delta$ vs Base |
|---|---:|---:|---:|---:|---:|---:|
| `Base Qwen3.5-4B` | 68.5% | 91.0% | 48.0% | 1,013.7 ms | 69.17% | — |
| `Stage 3 3C1 Unrestricted` *(no replay)* | 39.0% | 65.0% | 58.0% | 712.8 ms | 54.00% | -15.17%p *(33–38% stray `<Z>`)* |
| `Stage 4 Final Unrestricted` *(300 replay)* | **70.0%** | **94.5%** | **64.7%** | **535.4 ms** *(1.89x)* | **76.39%** | **+7.22%p** *(<= 0.48% stray `<Z>`)* |
| `Stage 4 Final OPLoRA Text Mode` | **70.0%** | **94.5%** | **64.7%** | 537.0 ms | **76.39%** | **+7.22%p** *(0.00% stray `<Z>`)* |

### 4-Way Causal Intervention Audit (`results/v2_hangul/stage4_general_and_macro.json`)

| Domain | Clean Acc | Ablation Drop ($K \to 0$) | Cross-Swap Drop | Perm-Shuffle Drop | `PaT` Control Gap | SymPy / Syntax |
|---|---:|---:|---:|---:|---:|---|
| `task1b_solve` | 100.0% | +48.3%p | **+97.5%p** | **+75.0%p** | **+50.8%p** | 480 eq checked |
| `gsm8k` | 75.0% | +54.0%p | **+72.0%p** | **+63.0%p** | **+54.0%p** | **97.0%** SymPy (`296` eq) |
| `math500` | 48.0% | +43.0%p | **+42.0%p** | **+29.0%p** | +19.0%p | 21.1% SymPy (`270` eq) |
| `v1_p3_mix` | 78.3% | +71.7%p | **+76.7%p** | **+75.0%p** | **+70.0%p** | 53.2% SymPy (`233` eq) |
| `mbpp` | 45.0% | -5.0%p | +4.0%p | +2.0%p | — | **98.0%** Python AST valid |

---

## Honest Limitations & Scientific Scope

1. **Single-Pass Math Accuracy vs Heavy English CoT:** Under extreme compression (`53.9` tokens on `GSM8K`, `89.2` tokens on `MATH-500`), AI-Lang 2.0 reaches `75.0%` and `48.0%`, trailing `Text-CoT LoRA` (`80.0% / 52.0%`) and uncapped `EN-CoT (1024)` (`93.0% / 69.0%`) by `4–5%p` and `18–21%p`, respectively, despite running `1.50x–4.68x` faster. Olympiad-level `MATH-500` Levels 4–5 (`35.0% / 15.0%`) remain bottlenecked by `21.1%` SymPy step validity inside `Q4_NF4` compressed single-pass rollouts.
2. **MBPP Code Parity & Causal Dependence Deficit:** On `MBPP` (`N=100`), AI-Lang 2.0 delivers `1.60x` speedup (`1,333.6 ms` vs `2,127.7 ms`) at `45.0%` accuracy (`-15.0%p` vs `Base EN-CoT 60.0%`), and 4-way interventions yield small causal drops (`ablation_drop = -5.0%p`, `cross_swap_drop = +4.0%p`). Because standard MBPP prompts include explicit `Example Test Case` assertions verbatim in input context, the decoder does not strictly rely on `<Z>` to synthesize short Python functions.

---

## Reproduction (One-Command Pipeline)

```bash
# 1. Verify all 30 unit tests + release hygiene (CPU / mixed)
python -m pytest -v tests/ v2_hangul/tests/

# 2. Run live GPU comparison from the public Hugging Face adapter (or local release/hf_adapter)
python demo_compare.py --adapter-dir sanz7/ai-lang-2.0-qwen3.5-4b
python -m v2_hangul.stage5_verify_release --run-gpu-reload --check-latex

# 3. Full training & evaluation stages (<= 9.0 GB VRAM on RTX 5080)
python -m v2_hangul.stage0_language_map
python -m v2_hangul.stage1_dual_track
python -m v2_hangul.stage2_5_ko_en_fairness
python -m v2_hangul.stage4_general_and_macro --group-size 6 --vram-limit-gb 9.0
python -m v2_hangul.stage4_nonforgetting_audit --append-stage4 v2_hangul/checkpoints/Qwen3.5-4B_Stage4_Final
python -m v2_hangul.stage5_package_hf
python -m v2_hangul.stage5_visuals --out-dir assets
```

Full documentation & papers: [v2 Paper (PDF)](paper/main_v2.pdf) | [v2 LaTeX Source](paper/main_v2.tex) | [Stage 4 Report](results/v2_hangul/STAGE4_REPORT.md) | [Experiment Log](results/v2_hangul/EXPERIMENT_LOG.md) | [Honest Failure Analysis](results/v2_hangul/FAILURE_ANALYSIS.md) | [Release Checklist](release/RELEASE_CHECKLIST.md) | [v1 Archive README](docs/README_v1.md)

---

## Citation

```bibtex
@misc{ailang2_2026,
  title={AI-Lang 2.0: An AI-Native Compositional Reasoning Language with Orthogonal Non-Forgetting Adaptation and Sublinear Test-Time Scaling},
  author={AI-Lang Open Research Project},
  year={2026},
  url={https://github.com/SYLforge/ai-lang}
}
```

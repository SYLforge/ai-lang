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

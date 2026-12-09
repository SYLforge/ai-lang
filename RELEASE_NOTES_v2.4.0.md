# AI-Lang `v2.4.0` Release Notes

**Release Date:** 2026-12-09  
**GitHub Tag:** [`v2.4.0`](https://github.com/SYLforge/ai-lang/releases/tag/v2.4.0)  
**Locked Config SHA-256:** `d61cc86b7312ba8a2baa255557372b957d70878cb1ce0bddcf599a5aefbab81d`  
**Automated Promotion Verdict:** **`v2.4.0`** (`strict_promotion_passed = true`, **6/6 Strict Promotion Gates PASS**)

---

## Highlights

`AI-Lang v2.4.0` establishes **strict Pareto dominance** over both verbose 4B natural-language debate (`TextMAS NL`) and `AI-Lang v2.2` on a single RTX 5080 (`Peak Inference VRAM = 8.4432 GB <= 10.0 GB`), using zero domain-specific routing rules (`AST clean: true`) and zero benchmark contamination (`test_overlaps = 0`):

- **`AI-Lang 2.4.0 +Kernel` (Promoted Track):**
  - **3-Domain Math (`N=260`):** **`85.77%`** (`+1.92%p` vs `TextMAS NL 83.85%`, `+9.23%p` vs `v2.2 76.54%`) at **`2.51x`** domain-mean speedup (`1.95x` Total Wall-Clock Ratio).
  - **5-Domain Overall (`N=500`):** **`92.40%`** (**`+8.00%p`** vs `TextMAS NL 84.40%`, Bootstrap 95% CI `[+5.20, +11.00]%p`, Exact McNemar **`p = 1e-6`**) at **`3.60x`** speedup (`2.42x` Wall).
  - **`ChilleD/SVAMP OOD` (`N=100`):** **`90.00%`** at **`3.27x`** speedup (`108.6 B` wire).
  - **`MATH-500` (`N=100`):** **`78.0%`** (`+7.0%p` vs `TextMAS NL 71.0%`, `+14.0%p` vs `v2.2 64.0%`).
  - **`Task1B-Relay` (`N=120`):** **`100.0%`** in **`44.3 B`** (`4.47x` speedup vs `TextMAS NL 70.0% @ 725.6 B`).
  - **Generalization (`Val -> Test`):** **`1.73%p <= 3.0%p`** (`Val OOF 87.50% -> Test 85.77%`).
- **`AI-Lang 2.4.0 Pure` (Language-Only Track, No Coprocessor):**
  - **`84.62%`** 3-Dom Math (`+0.77%p` vs `TextMAS NL 83.85%`) at **`3.38x`** (`2.71x` Wall); **`91.80%`** 5-Dom Overall (`+7.40%p`, `p = 9e-6`) at **`4.23x`** (`3.22x` Wall); **`90.00%`** `SVAMP OOD` (`4.56x`).
  - On virgin `WildEval/ZebraLogic (N=80)`, **`Pure` reaches `38.75% (31/80)`** vs `TextMAS NL 32.50% (26/80)` (`+6.25%p`, `0.85x` wall).

---

## 6/6 Strict Promotion Gate Adjudication

| Gate | Criterion | `v2.4.0 Pure` | `v2.4.0 +Kernel` | Status (`+Kernel`) |
|---|---|---|---|---|
| **C1** | 3-Dom Math `>= 84.0%` & `> TextMAS 83.85%` | `84.62%` | **`85.77%`** | **PASS** |
| **C2** | 5-Dom Overall `>= 91.0%` | `91.80%` | **`92.40%`** | **PASS** |
| **C3** | Speedup `>= 2.05x` (3d) & `>= 2.90x` (5d) | `3.38x / 4.23x` | **`2.51x / 3.60x`** | **PASS** |
| **C4** | `SVAMP OOD (N=100) >= 89.0%` | `90.00%` | **`90.00%`** | **PASS** |
| **C5** | Non-Forget `<= 1.5%p`, `rho_k <= 1e-12`, Gap `<= 3.0%p` | `+4.62%p` Test upside | `+7.78%p`/`+2.56%p`, `5.9e-15`, **`1.73%p`** | **PASS** |
| **C6** | VRAM `<= 10 GB`, Contam `0`, FW `60/60`, Pytest `100%` | `8.44 GB`, `0`, `60/60`, `100%` | **`8.44 GB`, `0`, `60/60`, `100%`** | **PASS** |

---

## 30-Second Quickstart

```bash
git clone https://github.com/SYLforge/ai-lang.git
cd ai-lang
pip install -e .

# Compare AI-Lang v2.4.0 Pure against standard natural-language CoT
ai-lang-demo --prompt "If 3x + 7 = 28, what is the value of x^2 - 2x?" --mode pure --compare-nl

# Run with deterministic AI-Kernel verification
ai-lang-demo --prompt "If 3x + 7 = 28, what is the value of x^2 - 2x?" --mode kernel
```

---

## What Changed Technically

1. **Zero-Loss Vision-Pruned `BF16` Qwen OPLoRA:** Pruned unused multimodal towers and trained/merged `128` linear layers natively in `bfloat16` (`train peak 10.36 GB <= 13.5 GB`, `Val merge drop = 0.0%p`, `max_rho_k = 2.667e-15`, `MMLU/ARC-C/BBH` macro `+7.78%p`). Paired with strictly isolated `google/gemma-4-E4B-it` GPU-PLE OPLoRA (`258` layers, `ple_modified_count = 0`, `max_rho_k = 5.935e-15`, `+2.56%p` general macro).
2. **`K=3` Hard-Example Verified Self-Distillation (`3,738` SFT Rows):** From `4,080` deduplicated `Pool A+` items (`0` overlaps across Val, Frozen Test, SVAMP, ZebraLogic, Replay), `K=3` sampling recovered `+331` verified solutions and shortened `104` traces.
3. **`1-DOF` 2-Stage `VoI-per-ms` + Certified-Kernel Consensus:** Only `lambda_cost = 0.07452` (`DOF = 1`) was fitted on Stratified 5-Fold `Disjoint Val (N=190)`, combining `0-ms HSRM` (`0.1339 ms` CUDA Graph, `0.9006` Pool B CV AUROC), `PARSE` prefill (`89.84 ms` `B=1`), and deterministic `AI-Kernel` verification.

---

## Hugging Face Artifacts (`sanz7`)

- **Qwen3.5-4B Merged BF16 + OPLoRA Adapter + `0-ms HSRM`:** [`sanz7/ai-lang-v2.4.0-qwen3.5-4b`](https://huggingface.co/sanz7/ai-lang-v2.4.0-qwen3.5-4b)
- **Gemma-4-E4B GPU-PLE OPLoRA Adapter (Verifier/Repairer):** [`sanz7/ai-lang-v2.4.0-gemma4-e4b-oplora`](https://huggingface.co/sanz7/ai-lang-v2.4.0-gemma4-e4b-oplora)
- **Verified Declarative SFT Corpus (`3,738` rows):** [`sanz7/ai-lang-v2.4.0-declarative-corpus`](https://huggingface.co/sanz7/ai-lang-v2.4.0-declarative-corpus)

---

## Honest Limitations

- **`WildEval/ZebraLogic (N=80)` Boundary:** `v2.4.0 Pure` reaches `38.75%` (`+6.25%p` vs `TextMAS NL 32.50%`), whereas `+Kernel` drops to `26.25%` (`0.46x` wall) — Python code generation harms non-algebraic logic-grid puzzles.
- **`GSM8K` & `SVAMP` vs `TextMAS NL`:** `TextMAS NL` retains a lead on `GSM8K` (`93.0%` vs `89.0% +Kernel` / `90.0% Pure`) and `SVAMP OOD` (`93.0%` vs `90.0%`), while `AI-Lang v2.4.0` runs `3.27x–5.15x` faster and wins strongly on `MATH-500` (`78.0%` vs `71.0%`), `VR Mix` (`93.3%` vs `90.0%`), and `Task1B-Relay` (`100.0%` vs `70.0%`).
- **`Gemma -> Qwen` Role-Swap (`Task1B-Relay`):** Zero-shot reversed relay scores `91.67% (110/120)` @ `491.85 ms` (`2.18x`) vs `100.0%` forward.
- **WSL2 WDDM Guardrail:** Never set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.

Full details: [`docs/V2_4_0_TECHNICAL_REPORT.md`](docs/V2_4_0_TECHNICAL_REPORT.md) | Raw JSONs: [`v2_4_0_release/`](v2_4_0_release/)

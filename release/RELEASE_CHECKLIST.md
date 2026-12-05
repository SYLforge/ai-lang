# AI-Lang 2.0 Stage 5 Release & Verification Checklist

Every check below reflects directly executed tool output after final edits on Stage 5 release artifacts. Frozen v1 assets (`src/ai_lang/`, `results/phase*.json`, `paper/main.tex`, `README.md`) and Stage 0–4 artifacts (`results/v2_hangul/*.json`, `results/v2_hangul/*.md`, `results/v2_hangul/fig_v2_*.png`) remain unmodified.

---

## 1. Visual Assets (`assets/`)
- [x] `assets/hero_summary.png` + `.pdf` (300 DPI, Okabe-Ito colorblind-safe palette): Panel A Sublinear Scaling Law ($1 - \kappa = 0.497$, $\kappa = 0.503$, $R^2 = 0.823$, Level 5 `9.16x`); Panel B Zero-Forgetting Audit (`+7.22%p` Macro Avg, `OPLoRA max_rho_k = 2.10e-15`, `stray_z <= 0.48%`); Panel C Speed–Accuracy Pareto & 4-Way Cross-Swap Comparison vs `PaT`.
- [x] `assets/macro_evolution_tree.png` + `.pdf` (300 DPI): Gen 0 -> Gen 1 4-slot reclamation & cross-domain Macro-Op promotion (`42.5% -> 45.0%`, `+2.5%p`, `rolled_back = false`), codebook utilization growth (`16.4% -> 91.7%`), and Math–Code `8/24` shared-atom grid (`80.0%` code reuse of math).
- [x] Both PNGs visually inspected at full resolution with zero text clipping or overlap.

## 2. Pre-Folded Hugging Face Package (`release/hf_adapter/`)
- [x] `v2_hangul/stage5_package_hf.py` folded `OPLoRA (k=16)` orthogonal projections $(U_k, V_k)$ directly into all **`128`** LoRA layers (`256` tensors, zero vision/visual keys).
- [x] Direct folded orthogonality audit: **`folded_max_rho_k = 2.20e-15`** (`< 1e-6` PASS; unfolded would be `2.24e-3`).
- [x] Required bundle files verified: `adapter_model.safetensors`, `adapter_config.json`, `dual_track_overlay.safetensors` (`[28, 2560]` FP32), `ai_lang_config.json`, `macro_ops.json`, `tokenizer_overlay.json`, `requirements.txt`, `LICENSE` (Apache-2.0), and YAML Model Card `README.md`.

## 3. Standalone Universal Inference API & Live GPU Demo (`v2_hangul/infer.py`, `demo_compare.py`)
- [x] `v2_hangul/infer.py` has zero dependencies on training scripts or raw SVD caches; exposes `AILangReasoner` with `mode="ai_lang" | "text" | "auto"`.
- [x] `demo_compare.py` executed live on GPU (`release/demo_compare_log.txt`, `release/demo_compare_results.json`):
  - Peak Inference VRAM: **`3.40 GB`**
  - Reasoning speedups vs `Base EN-CoT`: **`2.93x–4.93x`** faster wall-clock latency (`4.35x–7.31x` token reduction)
  - Automatic routing on general QA (`general_qa_auto`): routed to **`text`** with **`0` stray `<Z>` tokens** (`Output: B`).

## 4. Isolated Clean-Reload Subprocess Verification (`release/clean_reload_verification.json`)
- [x] Fresh Python subprocess importing ONLY `v2_hangul.infer` loaded `release/hf_adapter/` cleanly without any training code or `stage4_state.pt`:
  - **Peak VRAM:** **`3.86 GB`** (`<= 7.0 GB` PASS)
  - **`gsm8k` (first 10 frozen test items):** **`8 / 10 (80.0%)`**, `50.5` avg tokens, `919.2 ms` avg latency
  - **`task1b_solve` (first 10 frozen test items):** **`10 / 10 (100.0%)`**, `40.1` avg tokens, `610.8 ms` avg latency
  - **General MC QA (`2` items, `mode="auto"`):** **`100.0%`**, `modes = ["text", "text"]`, **`stray_z_tokens = 0`**.

## 5. GitHub Docs, v2 Manuscript & Pre-Publish Integrity
- [x] Root `README.md` (AI-Lang 2.0, with v1 README archived cleanly to `docs/README_v1.md`) and root `LICENSE` (Apache-2.0) prepared with verbatim Stage 0–4 metrics, polished `hero_summary.png`, quickstart snippet (`sanz7/ai-lang-2.0-qwen3.5-4b`), honest limitations (`gsm8k_rate` honest miss labeled), and generic reproduction commands.
- [x] GitHub public repository: `https://github.com/SYLforge/ai-lang` | Hugging Face Hub adapter: `https://huggingface.co/sanz7/ai-lang-2.0-qwen3.5-4b`.
- [x] `paper/main_v2.tex` + `paper/references_v2.bib` upgraded to submission-ready quality (matching `paper/main.tex` format, 19 pages, full derivations, 2 algorithms, 10 verbatim Stage 0–4 + trace + appendix tables, 6 vector PDF figures, honest negative findings, and 39/39 web-verified citations).
- [x] Compiled `paper/main_v2.pdf` cleanly via `pdflatex` + `bibtex` (0 errors, 0 BibTeX warnings, 0 undefined citations/references) and visually inspected all rendered PDF pages (zero clipping, zero float overlap, crisp margins).
- [x] `validate_latex_manuscript`: balanced braces (`0`), matched environments (`47`), all included figures present (`6/6`), all BibTeX keys resolved (`39/39`), `refs_checked = 20` (`missing_refs = 0`), `unescaped_ampersands = 0`, `markdown_artifacts = 0`.
- [x] Release hygiene audit (`scan_release_hygiene` + full-repo text scan): **`0` violations** (zero local paths, API tokens, or personal emails across all public files).
- [x] Full unit test suite (`python -m pytest -v tests/ v2_hangul/tests/`): verified passing **100% (`30/30`)**.

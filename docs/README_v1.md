# AI-Lang: Stratified Vector Communication, Glass-Box Interpretability & Mutual Co-Evolution

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.11+cu128](https://img.shields.io/badge/PyTorch-2.11%2Bcu128-ee4c2c.svg)](https://pytorch.org/)
[![VRAM Budget](https://img.shields.io/badge/VRAM-%E2%89%A414.5GB%20RTX%205080-76b900.svg)](#hardware--reproducibility)
[![Unit Tests](https://img.shields.io/badge/tests-10%2F10%20passed-brightgreen.svg)](tests/)

**AI-Lang** is a research-grade open-source framework and protocol exploring a native **AI-to-AI neural language** that communicates via compact, structured vectors rather than English or Korean text, while providing a **Glass-Box Interpreter** at the human boundary and a **Split-Graph Dual-LoRA Mutual Co-Evolution** engine designed to run end-to-end on a single **16 GB VRAM consumer GPU** (verified on NVIDIA RTX 5080 at `<= 11.83 GB`).

---

## Architecture Overview

```mermaid
flowchart LR
    X["Sender Context / Teacher Trace"] --> S["Sender + Speaker Slots (M=4)"]
    S --> BN["Per-Slot BatchNorm + Slot Orthogonality"]
    BN --> FSQ["Stratum 1: FSQ (8,8,8,5,5) | 12,800 Codes (13.64 b/pkt)"]
    BN --> RES["Stratum 2: SIGReg Continuous Residual (d=32, int4/int8/none)"]
    FSQ --> WIRE["AI-Lang Wire Packet (54.6 - 1,142.6 bits)"]
    RES --> WIRE
    WIRE --> INJ["Contiguous In-Turn Injection + Flow Head (4-Step Heun)"]
    INJ --> RX["Receiver / Student Answer"]
    WIRE --> GB["Glass-Box Interpreter (F1=0.880, AnsRec=78.8%)"]
    INJ -.->|"Epistemic Uncertainty & Blind-Spot Feedback"| S
```

### Core Innovations
1. **3-Stratum Wire Protocol (`src/ai_lang/protocol/`):**
   - **Stratum 1 (Discrete AI Vocabulary):** Finite Scalar Quantization (`levels=[8,8,8,5,5]`, $12{,}800$ codes, $13.64$ bits/packet) with exact lossless byte serialization (`AILangPacket.to_bytes` / `from_bytes`).
   - **Stratum 2 (Anti-Collapse Continuous Manifold + Rectified Flow):** LeJEPA Sketched Isotropic Gaussian Regularization (`SIGRegLoss`, $O(N)$ Epps-Pulley test in `float32`) prevents dimensional collapse (`eRank = 23.25/32` vs. `3.33/32` for raw MSE), paired with a 4-step Conditional Rectified Flow Matching head (`RectifiedFlowHead`) for residual reconstruction and epistemic uncertainty estimation.
   - **Stratum 3 (Contiguous In-Turn Injection & Glass-Box Interpreter):** Splices decoded AI-Lang vectors directly into turn context with zero padding holes (fixing Gated DeltaNet / mRoPE corruption on `Qwen3.5`) and provides human-auditable packet decoding.
2. **Posterior Collapse Cure (`src/ai_lang/protocol/codec.py`):** Per-Slot `BatchNorm1d`, affine-free `FSQ-BatchNorm (1.4 * BN(logits))`, Slot Orthogonality, Symmetric InfoNCE, 1-Epoch Frozen-Receiver Warmup, and independent gradient clipping lift intra-family communication from `14.0%` collapse to **`82.0%`** ($\Delta_{\text{zero}} = +0.700$).
3. **Split-Graph Dual-LoRA Mutual Co-Evolution (`scripts/run_phase2_mutual.py`, `scripts/run_phase3_scale_4b.py`):** Detached boundary leaf (`t_slots_leaf.grad`) enables exact cross-adapter gradient flow under gradient checkpointing while Student Flow epistemic uncertainty curates blind-spot curricula + STaR/ReST replay for the Teacher.

---

## Verified Empirical Results (100% Verbatim from `results/*.json`)

### 1. Phase 1: Communication Spectrum (`Qwen/Qwen3.5-2B` -> `Qwen/Qwen3.5-0.8B`, Bilingual EN+KO Task 1A, 200 Eval Samples)

| Tier / Protocol | Wire Bits | Compression vs. NL | Accuracy | EN / KO Acc | $\Delta_{\text{zero}}$ | Effective Rank | Latency / Sample |
|---|---:|---:|---:|---:|---:|---:|---:|
| No-Comm Floor | 0.0 | — | 3.3% | — | — | — | 39.2 ms |
| Tier 0: NL Standard (EN+KO) | 2,460.5 | 1.0× | 91.7% | 100.0% / 85.0% | — | — | 304.8 ms |
| Tier 1: Shorthand (Telegraphic) | 236.4 | 10.4× | 50.8% | — | — | — | 76.4 ms |
| Tier 2: Raw MSE (`M=4`, `bf16`) | 2,048.0 | 1.20× | 34.0% | 45.0% / 23.0% | +0.230 | 3.33 / 32 | 22.3 ms |
| Tier 3: Pure FSQ (`M=2`, `none`) | 27.3 | **90.2×** | 23.5% | 34.0% / 13.0% | +0.110 | — | 22.3 ms |
| **Tier 3: Pure FSQ (`M=4`, `none`)** | **54.6** | **45.1×** | **69.0%** | 88.0% / 50.0% | **+0.610** | — | **21.7 ms (14.0×)** |
| Tier 4: AI-Lang (`M=4`, `int4`) | 630.6 | 3.90× | 59.5% | 67.0% / 52.0% | +0.450 | 23.21 / 32 | 21.8 ms |
| **Tier 4: AI-Lang (`M=4`, `int8`)** | **1,142.6** | **2.15×** | **82.0%** | **100.0%** / 64.0% | **+0.700** | **23.25 / 32** | **21.9 ms (13.9×)** |
| Tier 4: AI-Lang (`M=8`, `int8`) | 2,285.2 | 1.08× | 68.0% | 86.0% / 50.0% | +0.555 | 28.90 / 32 | 22.0 ms |
| Cross-Arch (`MiniCPM5-1B` -> `Qwen0.8B`) | 1,142.6 | 2.15× | 14.0% | 22.0% / 6.0% | +0.005 | 8.43 / 32 | 15.2 ms |

- **Glass-Box Interpreter (`tier4_ailang_m4_int8`):** **`token_f1 = 0.880`**, **`answer_recovery = 78.8%`**, with continuous analog proximity (`23 -> 25`, `30 -> 31`, `77 -> 77` exact) and spontaneous cross-lingual alignment in quick calibration ([`results/phase1_quick_scenario.json`](results/phase1_quick_scenario.json): Korean `궤도 / 재시작 / 긴급` decoded directly to English `ORBIT / REBOOT / CRITICAL`).
- **Honest Limits:** Cross-architecture zero-warmup transfer (`MiniCPM5-1B` -> `Qwen3.5-0.8B`, `14.0%`) and Task 1B high-entropy multi-hop arithmetic (`10.8%` FSQ / `3.3%` AI-Lang vs. `75.8%` NL) remain open challenges below the Shannon bit wall.

<p align="center">
  <img src="results/fig1_rate_distortion.png" width="49%" alt="Rate-Distortion Frontier" />
  <img src="results/fig2_manifold_and_causal.png" width="49%" alt="Manifold & Causal Audit" />
</p>
<p align="center">
  <img src="results/fig4_topsim_and_interpreter.png" width="49%" alt="TopSim & Interpreter" />
  <img src="results/fig6_shannon_and_bilingual.png" width="49%" alt="Shannon & Bilingual" />
</p>

### 2. Phase 2: Small Teacher <-> Small Student Mutual Co-Evolution (`Qwen/Qwen3.5-0.8B`, 60 Held-Out VR+GSM8K Tasks)

| Round | AI-Lang Student | Teacher-Guided AI-Lang | Co-Evolved Teacher | Student Tokens | Text-CoT Control | Control Latency |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 41.7% | 41.7% | 41.7% | 269.9 | 41.7% | 1,326.0 ms |
| 1 | 50.0% | 51.7% | 51.7% | 187.3 | 55.0% | 1,266.3 ms |
| 2 | **60.0%** | 55.0% | **60.0%** | 198.1 | 45.0% (+15.0pt lead) | 1,283.5 ms |
| 3 | 55.0% | **58.3%** (`dZero=+0.050`) | 56.7% | **163.5 (-39.4%)** | **60.0%** | 1,268.1 ms |

<p align="center">
  <img src="results/fig3_mutual_evolution.png" width="85%" alt="Mutual Co-Evolution" />
</p>

### 3. Phase 3: Scaling to 4B vs. `google/gemma-4-E4B-it` (4-bit NF4, 60 Held-Out VR+GSM8K Tasks, `<= 9.10 GB` VRAM)

| Model / Method | Overall | Verifiable Reasoning | GSM8K | Avg Tokens | Latency | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `google/gemma-4-E4B-it` (Baseline Target) | 61.7% | 56.7% | 66.7% | 277.1 | 2,518.0 ms | 8.97 GB |
| `Qwen/Qwen3.5-4B` Base | 58.3% | 50.0% | 66.7% | 275.6 | 1,611.7 ms | 3.68 GB |
| `Qwen/Qwen3.5-4B + Text-CoT LoRA` | 63.3% | 60.0% | 66.7% | 97.4 | **1,309.9 ms** | 6.37 GB |
| `Qwen/Qwen3.5-4B + AI-Lang Student` (Self-Flow) | 55.0% | 56.7% | 53.3% | 199.9 | 2,090.9 ms | 9.10 GB |
| **Co-Evolved `Qwen/Qwen3.5-4B` Teacher (Flow Curric.)** | **80.0%** | **73.3%** | **86.7%** | — | — | 9.10 GB |

<p align="center">
  <img src="results/fig5_4b_vs_gemma4.png" width="85%" alt="4B Scale-Up vs Gemma 4 E4B" />
</p>

---

## Quickstart & Reproduction

### 1. Environment Setup (WSL2 Linux ext4 + RTX 5080 CUDA 12.8+)
```bash
bash scripts/setup_wsl_env.sh
source .venv/bin/activate
pytest -v
```

### 2. Inspect AI-Lang Wire Serialization (CLI Demo)
```bash
python -m ai_lang.cli --num-packets 4 --residual-dim 64 --residual-dtype int8
```

### 3. Reproduce Full GPU Experiments (`<= 14.5 GB` VRAM Guard)
```bash
# Phase 1: 5-Tier Communication Spectrum + Cross-Arch + Multi-Hop Shannon Boundary
python scripts/run_phase1_spectrum.py --mode full --task both --output results/phase1_spectrum.json

# Phase 2: Small Teacher <-> Small Student Mutual Co-Evolution + Matched Control
python scripts/run_phase2_mutual.py --mode full --output results/phase2_mutual.json

# Phase 3: 4B Scale-Up vs google/gemma-4-E4B-it
python scripts/run_phase3_scale_4b.py --train-samples 160 --eval-samples 60 --output results/phase3_scale_4b.json

# Render All 6 Publication Figures (PNG 300 DPI + PDF)
python -m ai_lang.eval.plotting \
  --phase1 results/phase1_spectrum.json \
  --phase2 results/phase2_mutual.json \
  --phase3 results/phase3_scale_4b.json \
  --out-dir results
```

---

## Repository Structure
- `src/ai_lang/protocol/` — `fsq.py`, `sigreg.py`, `flow_head.py`, `packet.py`, `codec.py`
- `src/ai_lang/models/` — `backbone.py` (2026 CausalLM + Multimodal text-decoder support, contiguous in-turn injection, stale `rope_deltas` fix)
- `src/ai_lang/eval/` — `tasks.py`, `causal_audit.py`, `info_theory.py`, `plotting.py`
- `src/ai_lang/training/` — `vram_utils.py`
- `scripts/` — `run_phase1_spectrum.py`, `run_phase2_mutual.py`, `run_phase3_scale_4b.py`, `setup_wsl_env.sh`
- `paper/` — `main.tex`, `references.bib`, `RESEARCH_LOG.md`
- `results/` — Executed JSON logs and `fig1..fig6.{png,pdf}`
- `tests/` — 10 unit tests covering FSQ bit math, SIGReg uncollapse, Flow Matching, codec modes, and `rope_deltas` cleanup

## Citation
```bibtex
@misc{ailang2026,
  title={AI-Lang: Stratified Vector Communication, Glass-Box Interpretability, and Mutual Co-Evolution for Small Language Models},
  author={AI-Lang Open Research Project},
  year={2026}
}
```

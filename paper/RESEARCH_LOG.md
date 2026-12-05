# AI-Lang Experimental Research Log (Chronological Discovery Record)

All experiments were executed locally on **NVIDIA GeForce RTX 5080 (16,303 MiB VRAM, Blackwell `sm_120`, WSL2 Ubuntu-24.04)** under a strict `<= 14.5 GB` PyTorch `max_memory_allocated` ceiling (`check_vram_guard(14.5)`). All numerical values below match the saved JSON artifacts verbatim.

---

## 1. Environment & Hardware Engineering Findings
- **Windows WDDM VRAM Spill Cliff:** Reserving `> 15.0 GB` on Windows-hosted RTX 5080 triggers shared-memory spill to host RAM, creating a 4–5x slowdown. Keeping `Qwen/Qwen3.5-2B` in BF16 with `gradient_checkpointing=True` + `enable_input_require_grads()` (and avoiding slow 4-bit NF4 on the 2B sender) dropped peak allocation to **9.57–11.83 GB** while running ~3x faster than NF4.
- **Native Triton / FLA Compilation:** Installing `gcc`, `g++`, and `python3.12-dev` in WSL2 allowed `flash-linear-attention==0.6.0` + `triton==3.6.0` to compile natively for `sm_120` Gated DeltaNet layers.

---

## 2. Phase 1 Diagnostic Iterations (Root-Causing & Solving Collapse)

| Iteration | Setup & Root Cause Diagnosed | Outcome (`tier4_ailang_m4_int8` / Key Signal) | JSON Artifact |
|---|---|---|---|
| **Iter 1** (Qwen3 baseline sanity) | Frozen 0-token Sender prefill on multi-hop arithmetic + prompt leaked target query (NL shortcutted `"42"` in `16.3` bits). | `1.7%` AI-Lang accuracy (Sender had not computed intermediate values). | [`results/phase1_quick.json`](../results/phase1_quick.json) |
| **Iter 2** (`Qwen3.5` middle-hole bug) | Pre-BOS prefix injection on left-padded batches created `[1..1, 0..0, 1..1]` padding holes, corrupting Gated DeltaNet & mRoPE. | Fixed via **Contiguous In-Turn Slot Injection** (`forward_in_turn_ailang` right-pad, `generate_in_turn_ailang` left-pad). | — |
| **Iter 3** (`Qwen3.5` posterior collapse) | Global `clip_grad_norm_` starved Codec (`lora` norm `562` vs `codec` `21`), shared BN over `B*M` + unnormalized FSQ logits caused `unique_codes=1` (`delta_zero=+0.01`). | Fixed via Per-Slot `BatchNorm1d`, affine-free `FSQ-BatchNorm (1.4 * BN)`, Slot Orthogonality, Symmetric InfoNCE, **1-epoch Frozen-Rx Warmup**, and independent clipping. | — |
| **Iter 4** (`phase1_quick_scenario.json`, 100 eval) | First healthy quick calibration run on `Qwen/Qwen3.5-2B -> 0.8B` Task 1A. | **`50.0%`** acc, `delta_zero=+0.350`, `eRank=21.09`, `unique_codes=288`, Glass-Box `F1=0.733` / `AnsRec=50.0%`. Discovered spontaneous **`궤도 -> ORBIT`**, **`재시작 -> REBOOT`**, **`긴급 -> CRITICAL`** translation! | [`results/phase1_quick_scenario.json`](../results/phase1_quick_scenario.json) |
| **Iter 5 (Final Full Spectrum)** | `800` train / `200` eval bilingual Task 1A (`9` epochs), `600/120` Task 1B, + `MiniCPM5-1B -> Qwen3.5-0.8B`. | **`tier3_fsq_only_m4` = 69.0% at 45.1x compression & 14.0x speedup**; **`tier4_ailang_m4_int8` = 82.0% (100% EN, 100% Sector/Action/Priority, 28% Metric), `eRank=23.25` (7.0x vs `raw_mse` 3.33), `delta_zero=+0.700`, Glass-Box `F1=0.880` / `AnsRec=78.8%`**. Honest negatives: Cross-Arch `14.0%`, Task 1B `10.8% / 3.3%`. | [`results/phase1_spectrum.json`](../results/phase1_spectrum.json) |

---

## 3. Phase 2 Iterations (Solving mRoPE, CoT Truncation & Cross-Adapter Graphs)

1. **Bug 1 (`task-475`): Stale `rope_deltas` + CoT Truncation + WDDM Spill:**
   - Calling `generate()` at batch size 8 cached `self.rope_deltas` (`shape[0]=8`) inside `Qwen3_5Model`, crashing subsequent trailing batches (`batch_size=1 < 8`) in `apply_rotary_pos_emb`. Fixed cleanly in `src/ai_lang/models/backbone.py` via `_reset_stale_rope_deltas(model)`.
   - `max_new_tokens=128` truncated `Qwen3.5-0.8B` CoT mid-equation (`3.3%` artifact); raising to `320` immediately restored genuine Round 0 baseline (**`41.7%`**).
2. **Bug 2 (`task-556`): Detached `t_slots` + Terse Teacher SFT Regression:**
   - Extracting `t_slots` under `torch.no_grad()` starved `LoRA-Teacher` and `speaker_slots`; training Teacher LoRA only on terse `ex.rationale` dropped Teacher `38.8% -> 23.7%`.
   - Fixed with **Split-Graph End-to-End Dual-LoRA** (`t_slots_leaf = t_slots.detach().requires_grad_(True)` -> `t_slots.backward(t_grad)`) and **Teacher STaR/ReST Replay** (`solved_replay + hard_pairs`).
3. **Bug 3 (`task-628`): Conflicting 0-CoT Digit Target vs Unified Thought Planner:**
   - Forcing Student to emit arbitrary 2–5 digit math answers in `16` tokens with `0-CoT` collided with CoT execution (`Relay=0.000`), even while Teacher jumped **`41.7% -> 56.7%`** and Student compressed tokens `269.9 -> 179.0`.
   - Removing the conflicting 0-CoT head produced the clean **Phase 2 Full Run (`task-661`)** in [`results/phase2_mutual.json`](../results/phase2_mutual.json):
     - **Round 0:** Teacher `41.7%` (`269.9` tok, `1,338.9 ms`), Student `41.7%` (`1,303.2 ms`), Text-CoT Control `41.7%`.
     - **Round 2 Peak:** Student **`60.0%`** (`+18.3 pts`, `198.1` tok), Teacher **`60.0%`** (`187.1` tok), vs Round 2 Control `45.0%` (**+15.0 pts** ahead).
     - **Round 3 Final:** Guided Student **`58.3%`** (`162.5` tok, `1,152.7 ms`, `delta_zero=+0.050`, `delta_shuffle=+0.050`), Student **`55.0%`** (`163.5` tok = **-39.4% token compression**, `1,148.6 ms`), Teacher **`56.7%`** (`182.4` tok), Control `60.0%` (`169.7` tok, `1,268.1 ms`), `VRAM <= 2.53 GB`.

---

## 4. Phase 3: 4B Scale-Up vs. `google/gemma-4-E4B-it` (`task-702`)

Executed cleanly in 4-bit NF4 across all 4 systems on identical `60` held-out tasks (`30` Verifiable Reasoning + `30` GSM8K, `160` train tasks) in [`results/phase3_scale_4b.json`](../results/phase3_scale_4b.json):

| System | Overall | VR | GSM8K | Avg Tok | Latency | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| `google/gemma-4-E4B-it` | 61.7% | 56.7% | 66.7% | 277.1 | 2,518.0 ms | 8.97 GB |
| `Qwen/Qwen3.5-4B` Base | 58.3% | 50.0% | 66.7% | 275.6 | 1,611.7 ms | 3.68 GB |
| `Qwen/Qwen3.5-4B + Text-CoT LoRA` | 63.3% | 60.0% | 66.7% | 97.4 | 1,309.9 ms | 6.37 GB |
| `Qwen/Qwen3.5-4B + AI-Lang Student` | 55.0% | 56.7% | 53.3% | 199.9 | 2,090.9 ms | 9.10 GB |
| **Co-Evolved `Qwen3.5-4B` Teacher (Flow Curric.)** | **80.0%** | **73.3%** | **86.7%** | — | — | 9.10 GB |

- **Key Takeaway:** Student Flow epistemic uncertainty & blind-spot feedback combined with STaR/ReST self-discovery (`72.5%` R1, `70.0%` R2) lifted the Co-Evolved 4B Teacher to **80.0%** (**+18.3 pts** over `google/gemma-4-E4B-it`, **+16.7 pts** over `Text-CoT LoRA`), while 4B AI-Lang Student alignment (`55.0%`, `delta_shuffle=+0.100`, `eRank=17.82/32`) highlights the sample-efficiency gap of continuous-prefix decoding on just 160 training examples.

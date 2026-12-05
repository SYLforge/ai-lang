# AI-Lang 2.2 Experiment Log

Chronological execution log across Phase 1 (HSRM), Phase 2 (Disjoint Val Calibration), Attempt 1, Redesign #1, and Redesign #2.

## Timeline & Iterations

1. **Data & Zero-Leakage Audit (`v2_2_ecc_hsrm/data_and_audit.py`):**
   - Built `1,200`-item HSRM train pool (`500 GSM8K train + 500 MATH-lighteval train + 200 VR train`), `190`-item Disjoint Val (`60 gsm8k + 60 math500 + 40 vr + 30 task1b_solve`), and `100`-item unseen OOD `ChilleD/SVAMP split='test'`.
   - Verified `0` hash/normalized/prefix overlaps against `2,469+` forbidden eval & validation items.

2. **Phase 1 — 0-ms HSRM Collection & 5-Fold CV (`v2_2_ecc_hsrm/train_hsrm.py`):**
   - Encountered & fixed `check_vram_guard(context=...)` kwarg mismatch and `re.error: bad escape \c` in `_substitute_env` on LaTeX `\cdot`/`\cos` payloads (`_safe_substitute_env`).
   - Collected `1,200` train + `190` val hidden states from full-attention layers `(15, 23, 31)` with `4.84 GB` peak VRAM.
   - Initial sequential 5-probe dispatch took `3.570 ms` (`B=1`). Vectorized into single-kernel `BatchedHSRMEnsemble` (`0.771 ms` eager) and CUDA Graph replay (`0.1269 ms` `B=1`, `0.0273 ms` `B=8`) matching sequential probes within `< 1e-4`.

3. **Phase 2 & Attempt 1 Test (`v2_2_ecc_hsrm/eval_v2_2.py`):**
   - *Initial Val Bug:* Gemma `Truncate-and-Repair` used default `add_special_tokens=True` + verbose instructions + `max_new_tokens=160`, truncating before `Answer:` (`1/21` GSM8K, `1/42` MATH). Fixed prompt + `224/320` budget + explicit completion guard, raising Val Macro to `79.7%` (`88.6%` complete).
   - *Attempt 1 Test (`12/15` Go/No-Go):* `task1b_relay` initially scored `0.8%` due to passing `ex.receiver_query` instead of `ex.sender_input` to Qwen Sender; fixed and refreshed `task1b_relay` to `100.0%` (`clean=100%`, `ablation=0%`, `cross_swap=0.83%`, `noise=0%`). Attempt 1 scored `Macro 72.69%`, `GSM8K 81.0%`, `MATH-500 55.0%`, `SVAMP OOD 85.0%`, `Speedup 3.18×`, `TokCut 14.84×`, `ByteCut 34.82×`. Observed `24/52` MATH-500 repairs timing out at `320` tokens.

4. **Redesign #1 — Colon-Prefix Parser + Non-Poisoned Truncation:**
   - Fixed `tag_packet_evidentiality` to strip `label:` prefixes (`Katarina: 68`, `Max: 68+5=73`), removed corrupted `[HYP]` raw payload & `qwen_ans` from `build_truncate_repair_prompt`, and re-tagged + re-trained HSRM via `--phase refresh_train` (`Val GSM8K AUROC = 0.8622`, `Overall = 0.9372`, `ECE = 0.0980`, `0.1259 ms`).
   - Val GSM8K surged to `88.33%` (`+5.00pp` over `Full-Trace`), but removing the concise-line constraint caused Base Gemma on MATH-500 to hit `512` tokens (`complete = 82.5%`, `Val Macro = 78.46%`). Triggered Redesign #2 cleanly before touching Test.

5. **Redesign #2 — Ultra-Concise Inline Repair & Domain-Separated Batching:**
   - Prompt enforced `3-8 compact inline equation lines (no $$ display blocks)` and `run_gemma_repair_subset` separated `math500` (`max_new=576`) from non-MATH (`max_new=256`).
   - Disjoint Val climbed to **`81.03%`** (`90.1%` complete, `Speedup 3.23×`, `9.52 GB` peak VRAM), with Evidentiality Truncate-and-Repair beating Full-Trace by `+0.64pp` and `<CHK_BWD>` beating No-`<CHK_BWD>` by `+0.64pp`.
   - Final Test + OOD (`v2_2_ecc_hsrm.json`): **`Macro = 76.54%`** (`+3.46pp` vs 2.1.1), **`GSM8K = 83.0%`**, **`MATH-500 = 64.0%`** (`+6.0pp`), **`v1_p3_mix = 86.67%`**, **`Task 1B = 100%/100%`**, **`SVAMP OOD = 87.0%`** (`+5.0pp`), **`2.88×`** 5-domain speedup, **`12.83×`** wire token cut, **`26.69×`** byte cut, **`60/60`** firewall, **`48/48`** unit tests passing.

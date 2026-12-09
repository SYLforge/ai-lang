# AI-Lang 2.4.0 Open Research Tournament: Phase 0 Disjoint Val Telemetry Dissection & Hypotheses

> **Zero-Leakage Guarantee:** All measurements and error diagnoses in this document come strictly from **Disjoint Val (`N = 190`: `gsm8k=60`, `math500=60`, `vr=40`, `task1b_solve=30`)** and frozen RTX 5080 hardware micro-benchmarks. **Zero** Frozen Test (`N=500`) or `SVAMP OOD (N=100)` items were inspected.

---

## 1. Disjoint Val (`N = 190`) Forensic Baseline Matrix

### 1.1 Fast-Path (`Qwen3.5-4B` RL) Accuracy, Length, and Error Separability
| Val Domain (`N`) | Qwen-RL Acc (Hits) | OK Tokens (Mean / p90) | OK Latency (ms) | OK Mean HSRM / PARSE | ERR Tokens (Mean / p90) | ERR Latency (ms) | ERR Mean HSRM / PARSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gsm8k` (`60`) | 73.3% (`44/60`) | `54.9 / 72.1` | `562.6` | `0.783 / 0.548` | `59.1 / 75.5` | `633.4` | `0.473 / 0.069` |
| `math500` (`60`) | 50.0% (`30/60`) | `76.7 / 120.4` | `849.7` | `0.596 / 0.590` | **`125.3 / 184.1`** | **`1431.1`** | `0.136 / 0.033` |
| `vr` (`40`) | 77.5% (`31/40`) | `66.4 / 76.0` | `494.2` | `0.841 / 0.830` | **`75.1 / 80.2`** | **`671.7`** | `0.448 / 0.032` |
| `task1b_solve` (`30`) | **100.0%** (`30/30`) | `42.1 / 57.2` | `366.1` | `0.895 / 0.880` | — (`0` errors) | — | — |
| **3-Dom Math (`160`)** | **65.62%** (`105/160`) | — | — | — | — (`55` errors) | — | — |

- Joint `0-ms HSRM + PARSE 1-Pass Prefill` achieves **`0.9487` ROC-AUC** on Disjoint Val error detection (`0.977` MATH-500, `0.957` VR, `0.871` GSM8K).

### 1.2 Cached Solver Recovery & Oracle Ceiling on Disjoint Val (`N = 190`)
| Val Domain (`N`, Qwen Err) | `v2.3b C2_ortho` | `v2.3.1 MASPrism` | `v2.3b C3_Py (Qwen-Base)` | `PureUnion` (`Qwen + C2 + MASPr`) | `AllUnion` (`Pure + C3 + Res`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `gsm8k` (`60`, `16` err) | `45/53` (`84.9%`), fix `10/16`, `2077 ms` | `47/60` (`78.3%`), fix `9/16`, `2043 ms` | `10/17` (`58.8%`), fix `9/16`, `1382 ms` | `56/60` (`93.3%`) | **`58/60` (`96.7%`)** |
| `math500` (`60`, `30` err) | `42/59` (`71.2%`), fix `16/30`, `4880 ms` | `40/60` (`66.7%`), fix `14/30`, `5596 ms` | `8/32` (`25.0%`), fix `6/30`, `1849 ms` | `49/60` (`81.7%`) | `49/60` (`81.7%`) |
| `vr` (`40`, `9` err) | `12/24` (`50.0%`), fix `1/9`, `2183 ms` | `28/39` (`71.8%`), fix `2/9`, `2078 ms` | `5/13` (`38.5%`), fix `3/9`, `1444 ms` | `33/40` (`82.5%`) | **`34/40` (`85.0%`)** |
| **3-Dom Math (`160`, `55` err)** | — | — | — | **`138/160` (`86.25%`)** | **`141/160` (`88.12%`)** |

---

## 2. Top-3 Accuracy Loss Causes & Top-3 Latency Bottlenecks

### Top-3 Accuracy Loss Causes
1. **Over-Compressed Qwen-RL on `MATH-500` (`50.0%`) & Crippled Prior `C3_Py` (`25.0%`, `exec_ok = 40.6%`):**
   - Prior `C3_Py` spent `295.0 tok` per item writing verbose `# comments` and boilerplate, triggering `max_new_tokens` cutoffs/`no_stdout`/`IndentationError`, and lacked built-in radix/symbolic/constraint helpers (e.g., `to_base`, `smt_solve`, canonical `Rational` output).
2. **Simultaneous State-Update Corruption on `VR` (`Qwen 77.5%`, `C2_ortho 50.0%`, `C3_Py 38.5%`):**
   - Natural-language Gemma-4 (`C2_ortho`) frequently loses track of coupled variable updates (`1/9` errors fixed), and sequential code (`B = B + 3; A = A - 1`) breaks simultaneous assignment specifications (`A, B = B + 3, A - 1`).
3. **Single-Threshold & Unarbitrated Cross-Model Overwriting (`GSM8K` / `VR`):**
   - `v2.3.1` relied on a single scalar `rep_conf` when `Qwen != Gemma`, dropping `GSM8K` to `78.3%` Val (`82.0%` Test) and `VR` to `70.0%` Val (`85.0%` Test). Even with `GPU-PLE`, Track A projection alone peaks at **`76.88% @ 2.26x`** on Val — missing the `85.0%` Val accuracy gate.

### Top-3 Latency Bottlenecks
1. **CPU-Offloaded PLE on Gemma-4 (`18.7–20.5 ms/tok` vs Verified GPU-PLE `6.67 ms/tok`):**
   - `load_gemma4_text_4bit(offload_ple_to_cpu=False)` allocates `9.032 GB`, peaks at **`9.533 GB <= 10.0 GB`** at `B=8 (320+256)` (**`6.67 ms/tok`**, **`3.07x` faster** than `20.5 ms/tok` CPU-PLE), and `9.363 GB` at `B=4 (384+512)` (`13.48 ms/tok`). `v2.3.0-beta` / `v2.3.1` paid a 3x speed tax on every Gemma repair token.
2. **Routing Heavy `MATH-500` Escalations Straight to Slow Gemma Decode (`272–318 tok -> 4,880–5,596 ms`):**
   - `TextMAS` baseline on `MATH-500` is `4,595.80 ms`; escalating `52–65%` of `MATH-500` to multi-second Gemma decoding pulls 3-dom speedup down to `1.43x–1.59x`. Meanwhile `Qwen3.5-4B Base` runs at **`~6.3 ms/tok`** (`3x` faster than CPU-PLE Gemma).
3. **Doomed `Qwen-RL` Rollout Tail Waste (`math500 ERR = 125.3 tok / 1431 ms` vs `OK = 76.7 tok / 850 ms`, `+68.4%` longer; `vr ERR = 75.1 tok` vs `OK = 66.4 tok`):**
   - Incorrect Qwen-RL derivations ramble through dead-end search before failing `HSRM`/`PARSE`.

---

## 3. Four Tournament Tracks & Falsifiable Hypotheses

| Track | Architecture & Core Mechanism | Expected Val Win-Win Lever | Disjoint Val Target |
| :--- | :--- | :--- | :--- |
| **Track A (`AI-Lang Pure` Full Fusion)** | `0-ms HSRM` + `34 ms PARSE` fast-accept + `MASPrism` root-cause prefix + `Active HSRM Gradient Suppression` + `Gemma-4 GPU-PLE` (`6.67 ms/tok` dynamic `B=8/6/4`) + length-sorted batching. | Speedups recover to `>= 2.25x` via GPU-PLE, while testing pure-neural accuracy ceiling (`~77–81%`). | `Sp3 >= 2.20x`, pure baseline reference. |
| **Track B (`AI-Lang + AI-Kernel` vs `Tool-Only Standard TIR`)** | Concise comment-free `Qwen3.5-4B Base` (`enable_thinking=False`, `StopEmitProcessor`) + `< 2 ms` deterministic `ai_kernel.py` (`SymPy`, exact `smt_solve` MILP/Diophantine/SAT, $\mathbb{F}_p$ Schwartz-Zippel identity cert, `DimQty` unit check, `to_base`/`from_base`, SSA simultaneous binding, `emit()` canonicalization) with `0` KV-cache re-prefill (`K:<ans>\|ok\|cert` 1-line return) vs fair 2-turn `Tool-Only Standard TIR`. | Fixes `VR` simultaneous mutation & `MATH-500` algebraic execution failures at **`~6.3 ms/tok`**, cutting `PTE` and latency vs multi-turn `TIR`. | Kernel `exec_ok >= 85%`, beats `Tool-Only TIR` in Acc, Wall ms, and `PTE`. |
| **Track C (`Streaming Early-Abort`)** | Zero-extra-pass `StreamingAbortProcessor` monitors rolling top-1 probability, margin, Shannon entropy, and 6-gram loops step-by-step on `Qwen-RL`; aborts doomed non-`Answer:` trajectories early before escalation. | Cuts wasted doomed-rollout tokens by **`>= 50%`** (`~500–700 ms` saved on doomed MATH-500/VR) with `<= 3%` false aborts on correct traces. | Wasted token reduction `>= 50%` on aborted traces, `0%p` net accuracy drop. |
| **Track D-Pure (`AI-Lang Pure Champion`)** | Track A (`GPU-PLE` + `MASPrism` + `Active HSRM` + Track C `StreamingAbort`) + **`Qwen-Base Pure-Neural`** + **`Bi-PARSE PoE`** (`0`-decode bidirectional cross-architecture Verification Prefill scores disagreements between `Qwen-RL`, `Qwen-Base`, and `Gemma-4 GPU-PLE`). | Recovers `PureUnion` (`86.25%` ceiling) safely on `GSM8K`/`VR`/`MATH-500` without overwriting valid `Qwen` traces, zero Python tools. | Beats `v2.2` (`76.54% @ 2.02x`) & pushes pure-neural parity toward `83%+`. |
| **Track D-Kernel (`AI-Lang + AI-Kernel Champion`)** | Asymmetric Fast-First Cross-Modal Cascade: (1) `Qwen-RL` + `StreamingAbort` -> `0-ms HSRM` fast-accept; (2) Flagged items hit `Qwen-Base AI-Kernel` SSA (`~600–900 ms`, `6.3 ms/tok`) + `< 2 ms` Cert (optional 1-shot syntax micro-repair on `exec_ok=False`); (3) **Stage 2 Zero-Decode Gate**: `Gemma GPU-PLE PARSE` (`~30 ms`) scores both `Qwen-RL` and `AI-Kernel` with `0` decode tokens; (4) `Gemma-4 GPU-PLE` (`MASPrism` + `Active HSRM`) decodes **ONLY** on tiny ~15–20% uncertified/rejected residual; (5) `Bi-PARSE PoE` arbitrates any remaining split. | Explores exact `<2 ms` verification + `3x` `Qwen` speed advantage + `0`-decode Gemma Prefill gate so both `Val 3-dom Acc >= 85.0%` AND `Val 3-dom >= 2.10x` / `5-dom >= 2.95x` are broken simultaneously! | **`Val Acc3 >= 85.0%`**, **`Sp3 >= 2.10x`**, **`Sp5 >= 2.95x`**. |

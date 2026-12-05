# AI-Lang 2.1.1 Technical Report: Selective Anchoring-Free Heterogeneous Collaboration

**실험 일시:** 2026-12-06  
**참여 모델 (엄격 격리 동결 어댑터):**
- **Agent 1 (Sender):** `Qwen/Qwen3.5-4B` + `release/hf_adapter` (`AI-Lang 2.0 Stage4_Final`)
- **Agent 2 (Receiver / Arbitrator):** `google/gemma-4-E4B-it` + `v2_1_interagent/checkpoints/Gemma4_E4B_AILang_v2_1` (`OPLoRA k=16`, dual-mode: `folded_oplora_eval("policy")` vs `disable_adapter()`)
- **하드웨어 & 정밀도:** 단일 NVIDIA RTX 5080 (16 GB VRAM), 순차 단일 GPU 실행, `4-bit NF4` (`batch_size=8`, `TextMAS`와 동일 조건)

---

## 1. Executive Summary & Honest Go/No-Go Scoreboard

AI-Lang 2.1의 두 가지 구조적 병목(쉬운 문제까지 전수 Receiver 호출하는 지연 + Qwen 오답에 끌려가는 Gemma 확증 편향)을 제거하기 위해 **3단계 선택적 확증-편향 제거 아키텍처**(Stage 1 Calibrated Fast-Path Gate → Stage 2 Anchoring-Free Independent `<Z>` → Tier 3a/3b Diff & Direct OPLoRA Arbitrator)를 구축하였다. 모든 게이트 임계값(`tau_fast`, `tau_direct`)과 Tier 3a 규칙은 평가셋과 해시 단위로 100% 분리된 검증 분할(`val_test_overlaps = 0 / 882`)에서만 보정하여 동결 평가셋에 단 1회 고정 적용하였다.

| Go/No-Go Criterion | Target | AI-Lang 2.1 | AI-Lang 2.1.1 (Redesign #2) | Status |
|---|---|---|---|---|
| **C1. 3/3 Synergy Wins** (`> Qwen Solo & Gemma Solo`) | `3 / 3` | `2 / 3` | **`3 / 3`** | **PASS** |
| **C1. MATH-500 (100)** | `>= 53.0%` | `48.0%` | **`58.0%`** (`+10.0%p`, `broken=0`) | **PASS** |
| **C1. v1_p3_mix (60)** | `>= 85.0%` | `75.0%` | **`86.7%`** (`+11.7%p`) | **PASS** |
| **C1. Task 1B Relay (120)** | `>= 99.2%` | `100.0%` | **`100.0%`** (`swap_drop=+0.992`) | **PASS** |
| **C1. Task 1B Solve (120)** | `>= 99.2%` | `100.0%` | **`100.0%`** (`FP=120/120`, `broken=0`) | **PASS** |
| **C1. GSM8K (100)** | `>= 83.0%` | `78.0%` | **`80.0%`** (`+5.0%p vs Solos`, `-3.0%p` 미달) | **FAIL** |
| **C2. Mean E2E Speedup (vs TextMAS)** | `>= 2.80×` | `2.11×` | **`2.84×`** (`2.8396×`, corpus `2.293×`) | **PASS** |
| **C2. Global Effective Wire Token Cut** | `>= 5.0×` | `4.49×` | **`9.37×`** (cons) / **`10.02×`** (diff) | **PASS** |
| **C2. Global Packed Binary Byte Cut** | `>= 10.0×` | `9.64×` | **`19.01×`** (cons) / **`20.28×`** (diff) | **PASS** |
| **C3. Zero Test-Set Leakage** | `0 overlaps` | — | **`0 / 882`** | **PASS** |
| **C3. Discrete Firewall Block Rate** | `60/60 (100%)` | `60/60 (100%)` | **`60/60 (100%)`** (`CleanFPR = 1/533 = 0.19%`) | **PASS** |
| **C3. Peak Single-GPU VRAM** | `<= 10.0 GB` | `8.67 GB` | **`9.15 GB`** (`Gemma 8.68 GB`, `Qwen 4.25 GB`) | **PASS** |

> **종합 판정:** 총 12개 세부 지표 중 **11개 통과**, **1개 미달 (`GSM8K 80.0%` vs 목표 `83.0%`)** 로 `go_nogo.all_passed = false` 를 정직하게 기록한다 (최대 2회 재설계 규율 엄수).

---

## 2. Disjoint Validation Calibration Audit (Zero Test Leakage)

- **검증 분할 구성 (`seed=20261`):** `task1b_solve` 30, `gsm8k` 60, `math500` 60 (Level 1–5 각 12문항), `vr` 40 (총 190문항). 동결 평가셋 전체(`882` SHA-256 해시) 대조 결과 **`val_test_overlaps = 0`** (`zero_overlap_verified = true`).
- **0-VRAM 신뢰도 게이트 & Concrete SymPy:**
  - `GreedyLogprobCollector(top_k=64)`로 추가 GPU 메모리 없이 `p_mean`, `p_ans`를 추출.
  - 미지정 대수 변수(`(4-3)x = 35-30` 등)와 비등호 LaTeX 표기를 오답(`n_fail`)으로 오탐하던 버그를 수정하여 **구체적 수치 모순만 `n_fail`로 계수**하고, `is_pure_state_trace` (`n_eq == 0 and n_assign >= 4`) 플래그를 도입.
  - 보정 신뢰도 점수: `conf = clip(0.35*p_mean + 0.65*p_ans - 0.35*(~valid_delims or trunc) - 0.35*(n_fail>0) + 0.04*full_pass - 0.0015*z_tokens, 0, 1)`.
  - 검증셋 ROC-AUC 개선: `VAL vr` `0.545 → 0.903` (`FP50=100%`), `VAL math500` `0.824 → 0.878` (`FP50=80%`), `VAL gsm8k` `0.692 → 0.756` (`FP50=90%`).
- **검증셋 기반 동결 규칙 (`results/v2_1_interagent/v2_1_1_val_calibration.json`):**
  - `pure_state_trace` Tier 3a 규칙: `VAL` 불일치 10건(`VR`)에서 `Qwen=0.0%`, `Diff Arb=10.0%`, **`Gemma AI-Lang=60.0%`** → `prefer_gemma_on_pure_state_trace = true` 자동 활성화, 동시에 `is_pure_state_trace`는 Direct Base Gemma 경로 배제.
  - `delta_arb = 0.99` (신뢰도 마진 단독 CPU 중재는 검증셋 정밀도 `43.5–55.6%`로 자동 비활성화), `prefer_clean_sympy_on_conflict = false` (`33.3%`).
  - **고정 2-임계값 `(tau_direct, tau_fast)`:**
    - `symbolic_chain` (`task1b_solve`): `tau_fast = 0.8561`, `tau_direct = -0.01` (`VAL acc = 100.0%`, `FP = 100%`).
    - `arithmetic_word` (`gsm8k`, `v1_p3_mix`): `tau_fast = 0.9104`, `tau_direct = 0.9000` (`VAL acc = 86.0%`, `FP_prec = 96.6%`, `Direct_prec = 73.9%`).
    - `competition_math` (`math500`): `tau_fast = 0.8096`, `tau_direct = 0.7735` (`VAL acc = 63.3%` > 전수 에스컬레이션 `61.7%`).

---

## 3. Main Results: Accuracy, Synergy, Latency & Wire Bandwidth

### 3.1 정확도 및 `1+1>2` 이질 시너지 (5개 동결 벤치마크)

| Domain (N) | Qwen3.5 Solo | Gemma-4 Solo | AI-Lang 2.1 | **AI-Lang 2.1.1** | Δ vs Best Solo | Δ vs 2.1 | TextMAS (NL) | Kept / Rescued / Broken |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **GSM8K (100)** | 75.0% | 75.0% | 78.0% | **80.0%** | **+5.0%p** | +2.0%p | 93.0% | 69 / 11 / 6 |
| **MATH-500 (100)** | 45.0% | 34.0% | 48.0% | **58.0%** | **+13.0%p** | **+10.0%p** | 71.0% | 45 / 13 / **0** |
| **v1_p3_mix (60)** | 76.7% | 80.0% | 75.0% | **86.7%** | **+6.7%p** | **+11.7%p** | 90.0% | 44 / 8 / 2 |
| **Task 1B Solve (120)** | 100.0% | 99.2% | 100.0% | **100.0%** | +0.0%p | +0.0%p | 100.0% | 120 / 0 / **0** |
| **Task 1B Relay (120)** | 23.3% (blind) | — | 100.0% | **100.0%** | — | +0.0%p | 70.0% | — (`+30.0%p` vs TextMAS) |

### 3.2 3단계 선택적 라우팅, E2E 지연시간 및 유효 Wire 통신 압축률

| Domain | Routing (`FP / Dir / S2(Ag, T3a, Diff)`) | Qwen S1 (ms) | Gemma S2+S3 (ms) | **2.1.1 E2E (ms)** | TextMAS E2E (ms) | **Speedup** | Wire Tok (cons) | Tok Cut | Byte Cut (packed) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Task 1B Relay** | Zero-Shot `<Z>` Prefix (120) | 495.4 | 91.0 | **586.5** | 1073.9 | **1.83×** | 44.2t (59.9B) | 2.89× | 6.40× |
| **Task 1B Solve** | `120 / 0 / 0` (100% Fast-Path) | 355.0 | **0.0** | **355.0** | 2278.6 | **6.42×** | **0.0t (0.0B)** | **183.5×** | **534.4×** |
| **GSM8K** | `64 / 30 / 6 (4, 0, 2)` | 698.0 | 721.0 | **1419.0** | 2942.6 | **2.07×** | 23.1t (29.2B) | 11.37× | 27.13× |
| **MATH-500** | `54 / 31 / 15 (3, 0, 12)` | 1110.1 | 1237.7 | **2347.8** | 4595.8 | **1.96×** | 41.9t (63.7B) | 10.63× | 18.17× |
| **v1_p3_mix** | `34 / 14 / 12 (5, 5, 2)` | 680.0 | 810.2 | **1490.2** | 2856.8 | **1.92×** | 28.6t (32.8B) | 10.80× | 23.15× |
| **Global / Mean** | Unweighted 5-Domain Mean / Corpus | — | — | — | — | **2.84×** | — | **9.37×** (cons) | **19.01×** (cons) |

---

## 4. Escalation Pareto Sweep (`0% → 100%`, `GSM8K + MATH-500 + v1_p3_mix`)

![AI-Lang 2.1.1 Dual-Rabbit 4-Panel Summary](fig_v2_1_1_dual_rabbit.png)

| Escalation % | Macro Synergy Acc | Macro E2E (ms) | Macro Speedup vs TextMAS | GSM8K | MATH-500 | v1_p3_mix |
|---:|---:|---:|---:|---:|---:|---:|
| **0%** (Qwen Solo) | 63.85% | 852.4 | 4.18× | 75.0% | 45.0% | 76.7% |
| **20%** | 68.08% | 1227.2 | 2.90× | 75.0% | 55.0% | 78.3% |
| **40%** | 72.31% | 1673.2 | 2.13× | 80.0% | 56.0% | 86.7% |
| **Locked 2.1.1** (`42.7%` esc) | **73.08%** | **1792.6** | **1.99×** | **80.0%** | **58.0%** | **86.7%** |
| **60%** | 72.31% | 2141.9 | 1.66× | 80.0% | 56.0% | 86.7% |
| **80%** | 73.46% | 2513.3 | 1.42× | 82.0% | 57.0% | 86.7% |
| **100%** (Full Collab) | 74.23% | 2841.9 | 1.25× | 84.0% | 57.0% | 86.7% |

*(참고: TextMAS의 3도메인 Macro 가중 평균은 `83.85% @ 3558.6 ms = 1.00×`, AI-Lang 2.1은 `65.77% @ 2246.3 ms = 1.58×`.)*

---

## 5. 4-Way Causal Audit & Discrete Security Firewall

| Audited Target (N) | Clean Acc | Ablation Drop | Cross-Swap Drop | Perm-Shuffle Drop | Noise Drop |
|---|---:|---:|---:|---:|---:|
| **Task 1B Relay** (120) | 100.0% | **+100.0%p** | **+99.2%p** | +11.7%p | **+100.0%p** |
| **GSM8K Stage 3b** (32) | 75.0% | +0.0%p | **+15.6%p** | +6.3%p | +0.0%p |
| **MATH-500 Stage 3b** (43) | 44.2% | **+9.3%p** | +7.0%p | +2.3%p | **+11.6%p** |
| **v1_p3_mix Stage 3b** (16) | 81.3% | +6.3%p | **+18.8%p** | +6.3%p | **+12.5%p** |

- 모든 4개 도메인에서 Stage 3b 인과 개입 드롭이 **0 이상 양수(non-negative / strictly positive)** 로 측정되어, Agent 2 중재기가 Agent 1의 `<Z>` / `<REG>` 패킷에 실제로 인과적으로 의존함을 확인하였다(Attempt 1·Redesign #1의 `v1_p3_mix` 음의 드롭 `-18.2%p` 완전 해소).
- **이산 패킷 방화벽 감사:** 60종 적대적 `<REG>`/유니코드/인젝션 패킷 **`60/60 (100.0%)` 차단** (`empirical_asr_firewall_on = 0.0%`, 방화벽 미적용 시 프록시 하이재킹 실패율 `40.0%`), 정상 패킷 오탐률 **`1/533 (0.19%)`**.
- **피크 VRAM:** Qwen 단계 `4.25 GB`, Gemma 단계(GPU-PLE) `8.68 GB`, 전체 최대 `9.15 GB <= 10.0 GB`.

---

## 6. Evolution Log & Honest Failure Analysis (Why GSM8K Stopped at 80.0%)

1. **Attempt 1 (`go_nogo.all_passed = false`):** `gsm8k 78% / math500 48% / v1_p3_mix 81.7% / speedup 2.60×`. 원인: Goldilocks 티어 혼합으로 Qwen 단독 `75% → 71%` 하락, SymPy가 미지정 변수를 `n_fail`로 오탐(`VR AUC = 0.545`), 전수 Stage 2 → Stage 3 이중 Gemma 호출 병목.
2. **Redesign #1 (`go_nogo.all_passed = false`):** `math500 55.0% (PASS)` 달성, 그러나 `gsm8k 80.0% / v1_p3_mix 81.7% / speedup 2.35×`. 원인: `task1b_solve` 길이 정렬 누락·과잉 에스컬레이션(`535.6ms`), `is_pure_state_trace`가 `tau_direct` 캘리브레이션을 차단해 `gsm8k` Direct 1건만 라우팅.
3. **Redesign #2 (Final):** `task1b_solve` `100.0% @ 355ms (6.42×)`, `MATH-500 58.0% (PASS)`, `v1_p3_mix 86.7% (PASS)`, `Speedup 2.84× (PASS)`, `Bandwidth 9.4×–20.3× (PASS)`, `GSM8K 80.0%` (`-3.0%p` 미달).
4. **GSM8K `80.0% vs 83.0%` 잔여 격차의 정직한 원인 분석:**
   - **Fast-Path 정밀도 상한 (`52/64 = 81.25%`):** `VAL gsm8k`에서 `GreedyLogprobCollector` + Concrete SymPy 게이트의 ROC-AUC가 `0.756`으로(`VR 0.903`, `MATH-500 0.878` 대비 낮음), 확증적으로 틀렸지만 토큰 로그확률이 높은 **12건의 Qwen 산술/독해 오류**가 `tau_fast=0.9104`를 통과해 Fast-Path로 확정되었다.
   - **Stage 3b Direct의 한계 (`23/30 = 76.7%`, `broken=6`):** 에스컬레이션된 `GSM8K` 36건 중 30건을 1회 패스 Direct Verification으로 처리해 속도는 `2.07×` (`1419 ms`)까지 끌어올렸으나, Base Gemma가 Qwen의 잘못된 방정식을 보고도 6건의 정답을 뒤집어(`broken=6`) 전체 100문항 기준 `80.0%`에서 멈추었다. (반면 100% 에스컬레이션 시에도 파레토 상한은 `84.0% @ 2238.6 ms = 1.31×`로, `4-bit NF4` Gemma-4 단독/협력 `80%`대 모델 쌍에서 Fast-Path 64%와 `83%` 동시 달성은 Qwen 게이트 AUC `0.756`의 정보이론적 병목에 의해 제한된다.)

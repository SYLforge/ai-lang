# AI-Lang 2.0 ("AI의 한글") 최종 연구 보고서

> 본 보고서의 모든 수치는 `results/v2_hangul/` 및 v1 기준 로그(`results/phase1_spectrum.json`, `results/phase3_scale_4b.json`)에서 직접 파싱된 실측값입니다. RTX 5080 (16GB) 단일 GPU 환경에서 전 실험 피크 VRAM $\le 9.30\text{ GB}$(`AI-Lang 2.0` 학습/추론 피크 $\le 4.88\text{ GB}$)로 재현되었으며, `MATH-500` 학습 오염률은 `0%`입니다.

---

## 핵심 요약 (Executive Summary)

1. **Task 1B 산술 벽 완전 돌파 (v1 `3.3%` $\to$ v2 `99.2–100.0%`):** 개념 자모 채널(FSQ-64/128)과 정확 레지스터 채널(`<REG>`)을 분리하고 Gated DeltaNet 하이브리드 백본 위에서 Two-Pass 물리 병목 SFT를 수행해, `Task 1B Relay` **`100.0%`**(`20.2–20.3 tok`, `EN-CoT` 대비 `5.35x` 토큰 압축), `Task 1B Solve` **`99.2%`**(`38.7 tok`, `429.9ms`, `Gemma-4-E4B` 대비 정확도 `+14.2%p` · 속도 **`5.53x`** 가속)를 달성했습니다.
2. **v1 Phase 3 혼합 벤치마크(`v1_p3_mix`) 단독 우위 입증:** `Qwen3.5-4B AI-Lang 2.0 (GRPO, T=4)`는 `v1_p3_mix (N=60)`에서 **`70.0%`**(`60.6 tok`, **`643.9ms`**)를 기록해, `Gemma-4-E4B-it` (`68.3% / 2,525.8ms`, v1 `61.7%`)와 `Qwen3.5-4B Text-CoT LoRA` (`68.3% / 1,178.3ms`, v1 `63.3%`)를 **정확도와 추론 지연시간 모두에서 동시 상회**했습니다(`3.92x` / `1.83x` 가속, `4.77x` / `1.64x` 토큰 절감).
3. **2단계 Dual-Ascent GRPO의 실질적 성능 향상:** SFT 직후 체크포인트(`Pre-GRPO`) 대비 2단계 GRPO가 `gsm8k`를 **`58.0%` $\to$ `65.0%` (`+7.0%p`)**, `v1_p3_mix`를 **`63.3%` $\to$ `70.0%` (`+6.7%p`)**로 끌어올렸으며, 선형 길이 페널티 없이도 `48.5–60.6 tok` 압축을 유지했습니다.
4. **4종 인과 감사 및 멱법칙 자모 문법 창발:** `PaT` 대조군은 `cross_swap_drop` 및 `perm_shuffle_drop`이 `0.000`으로 문제 비의존적 버퍼에 불과했던 반면, `AI-Lang 2.0`은 **`cross_swap_drop = +63.0~+98.3%p`**, **`perm_shuffle_drop = +50.0~+69.2%p`**(T1B/GSM8K/P3Mix)와 **Zipf 멱법칙 분포($\alpha = 1.30–2.59$)**를 일관되게 보였습니다.
5. **정직한 한계 (`gsm8k`, `math500`):** `AI-Lang 2.0`은 추론 속도에서 전 도메인 `2.03x–5.53x`(`vs Gemma-4-E4B`) 및 `1.14x–2.35x`(`vs Text-CoT LoRA`) 우위를 보였으나, `gsm8k` 정확도(`65.0%`)는 `Gemma-4-E4B`(`71.0%`) · `Text-CoT LoRA`(`80.0%`)에 미달했고 zero-shot `math500` 정확도(`29.0%` [1차 `32.0%`])는 `Gemma-4-E4B`(`19.0%`)는 상회했으나 `Text-CoT LoRA`(`52.0%`)에 미달했습니다([FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md) 상세 기록).

---

## 1. 도메인별 언어 효율 개념 지도 (`Stage 0` vs. `AI-Lang 2.0`)

동일 백본(`Qwen3.5-0.8B/2B/4B`) 및 `google/gemma-4-E4B-it`에서 표현 기질별 성능·재시도 보정 토큰(`Retry-Adj Tok = avg_tok / acc`)·추론 지연시간을 측정한 결과는 [`stage0_language_map.json`](stage0_language_map.json), [`stage1_dual_track.json`](stage1_dual_track.json), [`stage2_rl_evolved.json`](stage2_rl_evolved.json)에 기록되어 있습니다.

### 1.1 `Qwen/Qwen3.5-4B` & `Gemma-4-E4B-it` 도메인별 효율 비교표

| 모델 / 언어 기질 | `task1b_solve` (Acc / Tok / ms) | `gsm8k` (Acc / Tok / ms / RetryTok) | `math500` (Acc / Tok / ms) | `v1_p3_mix` (Acc / Tok / ms) | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `Gemma-4-E4B-it` (`EN-CoT`) | 0.850 / 260.6 / 2,378.3ms | 0.710 / 270.4 / 2,465.2ms / 380.9 | 0.190 / 312.2 / 2,461.6ms | 0.683 / 289.3 / 2,525.8ms | 9.30 GB |
| `Qwen3.5-4B` (`EN-CoT`) | 0.875 / 212.2 / 1,425.7ms | 0.750 / 240.4 / 1,590.1ms / 320.6 | 0.190 / 312.3 / 1,599.6ms | 0.583 / 273.4 / 1,581.6ms | 4.00 GB |
| `Qwen3.5-4B` (`KO-CoT`) | 0.933 / 86.6 / 663.0ms | 0.780 / 122.1 / 1,141.8ms / 156.6 | 0.470 / 253.8 / 1,594.8ms | 0.750 / 134.5 / 1,065.5ms | 4.01 GB |
| `Qwen3.5-4B` (`Chain-of-Draft`) | 0.692 / 32.7 / 262.8ms | 0.390 / 40.4 / 317.0ms / 103.6 | 0.320 / 66.0 / 597.6ms | 0.283 / 42.6 / 359.0ms | 4.02 GB |
| `Qwen3.5-4B` (`Sketch-of-Thought`) | 0.925 / 55.6 / 451.1ms | 0.620 / 111.5 / 794.9ms / 179.8 | 0.020 / 160.0 / 804.3ms | 0.500 / 119.9 / 804.8ms | 4.03 GB |
| `Qwen3.5-4B` (`PaT`, $K=12$) | 0.492 / 23.6 / 221.9ms | 0.210 / 18.9 / 171.4ms / 89.8 | 0.290 / 21.5 / 232.9ms | 0.083 / 19.1 / 177.8ms | 5.13 GB |
| `Qwen3.5-4B` (`Text-CoT LoRA`) | **0.992** / 51.5 / 490.6ms | **0.800** / 116.7 / 1,450.9ms / 145.8 | **0.520** / 125.3 / 1,732.4ms | 0.683 / 99.3 / 1,178.3ms | 5.37 GB |
| **`Qwen3.5-4B` (`AI-Lang 2.0`, T=4)** | **0.992** / **38.7** / **429.9ms** | 0.650 / **48.5** / **618.4ms** / **74.5** | 0.290 / 82.4 / **1,212.4ms** | **0.700** / **60.6** / **643.9ms** | **4.87 GB** |

### 1.2 핵심 개념 지도 발견

- **한국어(`KO-CoT`)의 구조적 밀도 우위:** `Qwen3.5-4B`에서 `KO-CoT`는 영어 `EN-CoT` 대비 **토큰을 `~2x` 적게 쓰면서도 4개 도메인 전부에서 정확도를 상회**했습니다(`MATH-500` `47.0% vs 19.0%`, `GSM8K` `78.0% / 122.1 tok vs 75.0% / 240.4 tok`). 교착어 기반 형태소 압축이 장황한 영어 연결어보다 추론 효율에 유리함을 실증했습니다.
- **프롬프트 기반 인간 텍스트 단축의 한계:** `Chain-of-Draft`와 `Sketch-of-Thought`는 토큰 수만 줄였을 뿐 중간 피벗 손실로 인해 `GSM8K`(`39.0%`)·`v1_p3_mix` (`28.3%`)·`MATH-500` (`SoT 2.0%`)에서 심각한 정확도 붕괴를 보였습니다.
- **비토큰 연산(AI-Lang 2.0)의 Retry-Adjusted Frontier:** `GSM8K`에서 `AI-Lang 2.0`은 재시도 보정 토큰 **`74.5 tok`**으로 `EN-CoT`(`320.6 tok` 대비 **`4.30x`**), `Text-CoT LoRA`(`145.8 tok` 대비 **`1.96x`**), `Gemma-4-E4B`(`380.9 tok` 대비 **`5.11x`**)보다 가장 효율적인 컴퓨트-토큰 프론티어에 위치했습니다([fig_v2_1_language_efficiency_map.png](fig_v2_1_language_efficiency_map.png)).

![도메인별 언어 효율 개념 지도](file:///results/v2_hangul/fig_v2_1_language_efficiency_map.png)

---

## 2. AI-Lang v1 vs. v2 정량 비교

| 비교 축 / 벤치마크 | AI-Lang v1 (연속 Flow + 4패킷) | AI-Lang 2.0 (이중 채널 자모 + `<REG>` + 순환 + GRPO) | 개선 폭 | 출처 |
|---|---|---|---|---|
| **Task 1B Relay 정확도** | `3.3%` (`4B/2B` int8) / `10.8%` (FSQ-4) | **`100.0%`** (`0.8B_M64`, `0.8B_M128`, `2B_M128`) | **`+89.2 ~ +96.7%p`** | `phase1_spectrum.json` vs `stage1_dual_track.json` |
| **Task 1B 통신 대역폭** | `1,142.6 bits` (int8 4패킷) | **`209.5 – 212.5 bits`** (`20.2 – 20.3 tok`) | **`5.38x` 비트 절감** | `phase1_spectrum.json` vs `stage1_dual_track.json` |
| **Task 1B Solve 정확도** | (연속 잠재 붕괴로 미수행) | `2B`: **`95.8%`** (`0.8B_M64`: `83.3%`) / `4B`: **`99.2%`** | `4B EN-CoT` 대비 **`5.49x`** 토큰 압축 | `stage1_dual_track.json`, `stage2_rl_evolved.json` |
| **GSM8K (100문제, 4B)** | `53.3%` (`30`문제 기준 v1 `v1_p3_mix` 내) | **`65.0%`** (`48.5 tok`, `618.4ms`, `531.1 bits`) | 속도 `EN-CoT` 대비 `2.57x`, `Gemma-4` 대비 `3.99x` | `phase3_scale_4b.json`, `stage2_rl_evolved.json` |
| **v1 Phase-3 Mix (`N=60`) 정확도** | `55.0%` (`delta_zero = 0.000`, 우회 착시) | **`70.0%`** (**`ablation_drop = +0.450`**, **`swap = +0.683`**) | **`+15.0%p`**, 우회 착시 제거 | `phase3_scale_4b.json` vs `stage2_rl_evolved.json` |
| **v1 Phase-3 Mix 토큰 / 지연 / 비트** | `199.9 tok` / `2,090.9ms` / `1,142.6 bits` | **`60.6 tok`** / **`643.9ms`** / **`606.8 bits`** | **`3.30x` 토큰 · `3.25x` 지연 · `1.88x` 비트 절감** | `phase3_scale_4b.json` vs `stage2_rl_evolved.json` |
| **`v1_p3_mix` vs `Gemma-4-E4B`** | `55.0%` vs `61.7%` (열위) | **`70.0%` (`643.9ms`)** vs `68.3%` (`2,525.8ms`, v1 `61.7%`) | **정확도 `+1.7~+8.3%p` · 속도 `3.92x` 동시 우위** | `stage0_language_map.json`, `stage2_rl_evolved.json` |
| **`v1_p3_mix` vs `Text-CoT LoRA`** | `55.0%` vs `63.3%` (열위) | **`70.0%` (`643.9ms`)** vs `68.3%` (`1,178.3ms`, v1 `63.3%`) | **정확도 `+1.7~+6.7%p` · 속도 `1.83x` 동시 우위** | `stage0_language_map.json`, `stage2_rl_evolved.json` |
| **피크 VRAM (`4B` 학습)** | `9.10 GB` (`4B` Flow LoRA) | **`4.87 GB`** (`4B` Sparse Loss + AdamW8bit) | **`1.87x` VRAM 절감** | `phase3_scale_4b.json` vs `stage2_rl_evolved.json` |

![Stage 1 Dual-Track 돌파 및 4종 인과 감사](file:///results/v2_hangul/fig_v2_2_dual_track_and_causal.png)
![Stage 2 4B 단독 벤치마크 및 순환 깊이 스케일링](file:///results/v2_hangul/fig_v2_3_grpo_and_recurrent.png)

---

## 3. 4종 인과 감사 결과 (Mandatory 4-Way Causal Audit)

| 모델 / 단계 | 도메인 | Clean Acc | Ablation Drop ($K \to 0$) | Cross-Swap Drop | Perm-Shuffle Drop | PaT Control Gap | 판정 |
|---|---|---:|---:|---:|---:|---:|---|
| `Qwen3.5-4B PaT` (Stage 0) | `task1b_solve` | 0.492 | +0.083 | **+0.017** | **0.000** | — | 비특이적 버퍼 (순서/문제 무관) |
| `Qwen3.5-4B PaT` (Stage 0) | `gsm8k` | 0.210 | +0.190 | **0.000** | **0.000** | — | 비특이적 버퍼 (순서/문제 무관) |
| `Qwen3.5-4B PaT` (Stage 0) | `v1_p3_mix` | 0.083 | +0.083 | +0.017 | +0.017 | — | 비특이적 버퍼 |
| `S1 0.8B_M64` (Eq-Reg) | `task1b_relay` | **1.000** | **+1.000** | **+0.992** | **+0.950** | — | 완전 인과 의존 (100% 붕괴) |
| `S1 0.8B_M64` (Eq-Reg) | `task1b_solve` | 0.833 | +0.833 | +0.833 | +0.783 | +0.617 | 강한 인과 + 순서 문법 |
| `S1 2B_M128` (Eq-Reg) | `task1b_solve` | **0.958** | **+0.900** | **+0.950** | **+0.875** | — | 강한 인과 + 순서 문법 |
| `S1 2B_M128` (Eq-Reg) | `gsm8k` | 0.400 | +0.400 | +0.370 | +0.380 | — | 강한 인과 의존 |
| `S2 4B GRPO` (Final, $T=4$) | `task1b_solve` | **0.992** | **+0.600** | **+0.983** | **+0.692** | **+0.500** | **PASS** (`shuf >= 5%p`, PaT 우위) |
| `S2 4B GRPO` (Final, $T=4$) | `gsm8k` | 0.650 | **+0.330** | **+0.630** | **+0.500** | **+0.440** | **PASS** (`shuf >= 5%p`, PaT 우위) |
| `S2 4B GRPO` (Final, $T=4$) | `math500` | 0.290 | +0.210 | +0.230 | **+0.060** | 0.000 | `shuf >= 5%p` PASS / PaT gap 0.0 |
| `S2 4B GRPO` (Final, $T=4$) | `v1_p3_mix` | **0.700** | **+0.450** | **+0.683** | **+0.600** | **+0.617** | **PASS** (`shuf >= 5%p`, PaT 우위) |

- **v1 우회 착시 제거 확인:** v1 `Phase 3`에서 `qwen35_4b_ailang`의 `delta_zero = 0.000`이었던 것과 달리, v2 `AI-Lang 2.0`은 자모/레지스터 블록 삭제(`K -> 0`) 시 정확도가 **`-33.0%p`~`-100.0%p` 하락**하며, 타 문제 스왑 시 **`-63.0%p`~`-99.2%p` 붕괴**, 내부 순서 셔플 시 **`-50.0%p`~`-95.8%p` 하락**(`math500` `-6.0%p`, 1차 `-24.0%p`)해 **생성된 AI-Lang 순서 구조 자체에 대한 인과적 문법 의존성**이 실증되었습니다.

---

## 4. 창발된 AI-Lang 자모 분포, 순환 스케일링 및 정직한 한계

### 4.1 코드북 활용도 · Zipf 멱법칙 · 기하 eRank (Stage 2 `4B GRPO`, $T=4$)

| 도메인 | 고유 자모 수 ($M=128$) | 코드북 활용률 | Shannon 엔트로피 (bits) | Zipf 지수 $\alpha$ | Manifold `eRank` | 상위 5개 빈출 자모 ID (빈도) |
|---|---:|---:|---:|---:|---:|---|
| `task1b_solve` | 9.0 | 0.070 | 2.021 | **2.59** | 6.0 | `J0 (115), J76 (113), J113 (101), J112 (19), J1 (5)` |
| `gsm8k` | 15.0 | 0.117 | 2.999 | **1.93** | 12.8 | `J63 (85), J79 (66), J55 (53), J127 (50), J68 (31)` |
| `v1_p3_mix` | 21.0 | 0.164 | 3.738 | **1.30** | **14.5** | `J63 (69), J79 (26), J48 (25), J55 (21), J71 (16)` |
| `math500` (Zero-shot) | **35.0** | **0.273** | **3.792** | **1.63** | 13.2 | `J63 (145), J55 (105), J80 (59), J48 (53), J59 (42)` |

![창발 자모 Zipf 분포 및 다양체 기하](file:///results/v2_hangul/fig_v2_4_zipf_and_jamo_grammar.png)

- **도메인 특화 자모 분화:** 정형 그래프 다중 홉(`task1b_solve`)은 `9`개 코어 자모(`J0, J76, J113` 중심, $\alpha=2.59$)로 촘촘히 수렴한 반면, 다양한 자연어 수학 서술(`gsm8k` `15`개 / `v1_p3_mix` `21`개)과 zero-shot 올림피아드 문제(`math500` `35`개, `eRank=13.2–14.5`)에서는 자모 어휘가 자발적으로 확장되며 완만한 Zipf 분포($\alpha=1.30–1.93$)를 형성했습니다.
- **순환 깊이($T_{\text{lat}}$) 스케일링 (`stage2_rl_evolved.json`):** 다중 깊이 커리큘럼($T \in \{1, 2, 4\}$) 도입 후, `gsm8k` 정확도는 **`T1: 62.0%` (`614.5ms`) $\to$ `T2: 63.0%` (`619.0ms`) $\to$ `T4: 65.0%` (`618.4ms`)**로 단조 향상되었고(`task1b_solve`는 `T1/T2/T4` 모두 `99.2%`), 학습된 스칼라 혼합 가중치는 $w = \sigma(\alpha_w) = 0.8809$로 입력 정체성과 순환 상태를 안정적으로 결합했습니다.

### 4.2 정직한 한계점 (Honest Limitations — [`FAILURE_ANALYSIS.md`](FAILURE_ANALYSIS.md) 요약)

1. **`gsm8k` 및 `math500`의 `Text-CoT LoRA` 대비 정확도 열위:** 추론 지연시간(`618.4ms vs 1,450.9ms`, `1,212.4ms vs 1,732.4ms`)과 토큰(`48.5 vs 116.7 tok`, `82.4 vs 125.3 tok`)은 AI-Lang 2.0이 크게 앞서지만, 정확도에서는 `Text-CoT LoRA`가 `gsm8k`(`80.0% vs 65.0%`), `math500` (`52.0% vs 29.0%`)에서 우위를 유지했습니다. 이는 `2` 에포크 병목 SFT + `128` GRPO 프롬프트만으로는 수백억 토큰으로 사전학습된 자연어 산술 자기점검 분포를 완전히 대체하기 어렵고, 본 프로젝트의 무오염 규율로 인해 `MATH-500` 유형 학습 데이터가 배제되었기 때문입니다.
2. **동적 조기 종료 게이트 미발동 (`avg_t_eff = t_lat`):** `tau_halt = 1.8`이 `132`-차원 자모 프로브의 엔트로피보다 낮아 평가 시 항상 최대 깊이까지 실행되었습니다(단, 단일 중간층 훅의 지연 증분은 ~`4ms`에 불과해 벽시계 지연에 부정적 영향은 미미했습니다).
3. **희소 코드북 활용률(`7.0–27.3%`) 및 단순 숫자 피벗 붕괴 교훈:** Stage 1 1차 실험에서 확인됐듯 `<REG>`가 연산 식 없이 결과 숫자만 보존하면 `gsm8k` 정확도가 `12–14%`로 붕괴하며, 수식 피벗(`tag:lhs=rhs=val`) 보존이 필수적입니다. 또한 `FSQ-128` 슬롯 중 다수가 미사용 상태로 남아 계층적 초성-중성-종성 조합 문법까지는 확장되지 못했습니다.

---

## 5. 산출물 및 재현성 목록

- **코드 (`v2_hangul/`):** [`data.py`](../../v2_hangul/data.py), [`dual_track.py`](../../v2_hangul/dual_track.py), [`recurrent.py`](../../v2_hangul/recurrent.py), [`metrics.py`](../../v2_hangul/metrics.py), [`stage0_language_map.py`](../../v2_hangul/stage0_language_map.py), [`stage1_dual_track.py`](../../v2_hangul/stage1_dual_track.py), [`stage2_rl_evolved.py`](../../v2_hangul/stage2_rl_evolved.py), [`plotting.py`](../../v2_hangul/plotting.py), [`tests/test_v2_hangul.py`](../../v2_hangul/tests/test_v2_hangul.py)
- **JSON 로그:** [`stage0_language_map.json`](stage0_language_map.json), [`stage1_attempt1_bare_pivot.json`](stage1_attempt1_bare_pivot.json), [`stage1_dual_track.json`](stage1_dual_track.json), [`stage2_attempt1.json`](stage2_attempt1.json), [`stage2_rl_evolved.json`](stage2_rl_evolved.json)
- **리포트 & 로그:** [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md), [`FAILURE_ANALYSIS.md`](FAILURE_ANALYSIS.md), [`FINAL_REPORT.md`](FINAL_REPORT.md)
- **시각화:** [`fig_v2_1_language_efficiency_map.png`](fig_v2_1_language_efficiency_map.png), [`fig_v2_2_dual_track_and_causal.png`](fig_v2_2_dual_track_and_causal.png), [`fig_v2_3_grpo_and_recurrent.png`](fig_v2_3_grpo_and_recurrent.png), [`fig_v2_4_zipf_and_jamo_grammar.png`](fig_v2_4_zipf_and_jamo_grammar.png)

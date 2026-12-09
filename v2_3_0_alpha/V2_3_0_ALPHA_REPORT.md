# AI-Lang 2.3.0-alpha 실험 보고서: 2D Tanner/QR 격자, Masked-Grid 디노이징 OPLoRA 및 XOR 델타 와이어

- **프로젝트:** `AI-Lang 2.3.0-alpha` (`v2_3_0_alpha/` 격리 구현, 동결 아티팩트 v1/v2.0/v2.1/v2.1.1/v2.2/v2.2.1 무수정)
- **모델 트랙:** 단일 RTX 5080 16 GB 순차 실행 — `Qwen/Qwen3.5-4B` (Sender) ↔ `google/gemma-4-E4B-it` (Receiver/Denoiser, CPU-PLE 오프로드)
- **원천 결과 JSON:** [v2_3_0_alpha_eval.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_3_0_alpha/results/v2_3_0_alpha_eval.json), [phase2a_qwen_grid2d_oplora.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_3_0_alpha/results/phase2a_qwen_grid2d_oplora.json), [phase2b_gemma_denoiser_oplora.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_3_0_alpha/results/phase2b_gemma_denoiser_oplora.json), [phase2c_grid2d_hsrm.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_3_0_alpha/results/phase2c_grid2d_hsrm.json), [sample_2d_tanner_packet.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_3_0_alpha/results/sample_2d_tanner_packet.json)
- **시각화:** [fig_v2_3_0_fourway_summary.png](file:///c:/Users/cuchu/Downloads/ai_lang/v2_3_0_alpha/results/fig_v2_3_0_fourway_summary.png), [fig_v2_3_0_noise_and_grid_visual.png](file:///c:/Users/cuchu/Downloads/ai_lang/v2_3_0_alpha/results/fig_v2_3_0_noise_and_grid_visual.png)

---

## 1. 핵심 요약 (Executive Summary)

1. **엄격 격리 학습 & OPLoRA 직교성 유지:** Qwen 추론 캐시(`s25_teacher_compressed_v2.json` 등)를 **단 1건도(`0`건)** Gemma 학습에 쓰지 않고 결정론적 정답 2D 격자 + 합성 노이즈 쌍으로만 독립 학습해, `Qwen OPLoRA max_rho_k = 2.56e-15`, `Gemma OPLoRA max_rho_k = 6.25e-15` (기준 `<= 1e-12`), SHA-256 평가 오염 **`0`건**을 달성했다.
2. **2D 격자 구조 학습 및 Zero-Forgetting:** Qwen 2D-Grid OPLoRA는 `@GRID2D` 파싱률을 **Zero-Shot `49.2%` -> OPLoRA `99.0%` (`+49.8%p`)**로 끌어올렸고(`Val-190` `100.0%`), 일반 능력 벤치마크에서 **Qwen** `MMLU +2.0%p (70.5%)`, `ARC-C +3.5%p (94.5%)`, `BBH +10.7%p (58.7%)`, **Gemma**(네이티브 채팅 템플릿 기준) `MMLU +5.0%p (71.0% vs Base 66.0%)`, `ARC-C +1.0%p (89.5% vs Base 88.5%)`로 비망각(Zero-Forgetting)을 검증했다.
3. **2D 0-ms HSRM 프로브 도약:** 2D 격자 + 신드롬 피처를 결합한 `348,026` 파라미터 프로브가 Disjoint Val(`N=190`)에서 **AUROC `0.8875`** (`gsm8k=0.8366`, `math500=0.8146`, `vr=0.9318`, `ECE=0.0856`, 지연 **`0.128 ms`**)을 기록해 v2.2 1D 프로브(`0.8622`)를 상회했다.
4. **이질 협업 정확도 (`Mode D-Native` vs `Mode C` & `Mode D-Controlled` vs `Mode B v2.2`):**
   - **`Mode (D-Native)` (2-epoch SFT 전용, RL 미적용):** 가중 3도메인 정확도 **`75.00%`** (`GSM8K 83.0%`, `MATH-500 59.0%`, **`v1_p3_mix 88.3%`** — 전체 모드 최고치, `Task 1B Solve 97.5%`, `SVAMP OOD 87.0%`)로 단독 SFT 2D 초안(`49.0%`) 대비 **`+26.0%p`**, `Mode (C) 2D Zero-Shot (68.46%)` 대비 **`+6.54%p`**, `Mode (A) Full-Trace (75.00%)`와 동률을 기록했다.
   - **`Mode (D-Controlled)` (v2.2 RL 발신 패킷 고정 + 2D LDPC 리프팅/복원):** 가중 3도메인 **`74.62%`** (`GSM8K 84.0% > v2.2 83.0%`, `MATH-500 63.0%`, `v1_p3_mix 78.3%`, `Task 1B Solve 100.0%`, **`SVAMP OOD 89.0% > v2.2 87.0%`**)를 기록했다. (`Mode B v2.2` `76.54%` 대비 `v1_p3_mix` 하락은 §8 부정적 결과 참조.)
5. **`repair_incomplete` 0건 완전 소거:** `Mode A (17건)`과 `Mode B v2.2 (15건: GSM8K 3, MATH-500 11, v1_p3_mix 1)`에 존재하던 최종 수리 미완료 폴백을 2D LDPC 패치+가이드 2라운드 캐스케이드로 **전 도메인 `0/480`건(`0.0%`)**으로 제거했다(단, 원시 R2 토큰 절단 `r2_incomplete` 건수는 §9에 정직 분리 보고).
6. **Task 1B Relay 4-Way 인과 감사 & 채널 잡음 생존 & 방화벽:**
   - **Task 1B Relay 120:** `Normal 100.0% (120/120)`, **`Scramble 0.0% (0/120)`** (v2.2 1D의 순열 누수 `88.3%`를 256-bit HDC-XOR 바인딩으로 완전 차단!), `Zero 1.67% (2/120)`, `Random 0.0% (0/120)`.
   - **0–20% 채널 잡음 생존율 (실제 생성 테스트 격자 `N=100`):** 5%, 10%, 15%, 20% 손상 구간 모두 **2D LDPC Row×Col XOR 필링 `100.0%`** vs 비부호화 1D 패킷 **`0.0%`**.
   - **XOR Delta 와이어 절감:** 가중 3도메인 평균 **TextMAS `925.62 B` 대비 `53.06 B` (`17.45×` 압축)**, Fast-Path 합의 시 **`0 B`**, Full 2D Binary Frame `167.02 B` 대비 68.2% 절감.
   - **방화벽 & Peak VRAM:** **60/60 공격 차단 (`0/60` 오탐)**, 전 단계 실측 Peak VRAM **`8.67 GB <= 10.0 GB`**.

---

## 2. 아키텍처 설계 (`v2_3_0_alpha/`)

| 모듈 | 역할 및 핵심 불변량 |
| :--- | :--- |
| [grid.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_3_0_alpha/grid.py) | 2D Tanner/QR 격자(`@GRID2D\|R=...\|C=...`, 최대 8×6=24 셀), `CLAMPED_G`/`CLAMPED_D`/`FREE_H` 상태 태그, 역할·연산·좌표·의존성 순환 XOR **256-bit HDC 바인딩**, 임의 정밀도 `Fraction` 분리 슬롯, 행/열 64-bit XOR 패리티 보더, 결정론적 변환기(`gsm8k`, `math`, `vr`, `task1b`, `v22_packet_to_grid2d`), 60종 보안 방화벽. |
| [syndrome.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_3_0_alpha/syndrome.py) | 0-ms 신드롬 벡터 `compute_syndrome` (SymPy 대수 등식 + 행/열 XOR 패리티 + `GOAL` + `check_deterministic_parity`), 하류-앵커 기반 **1-Pass LDPC Belief Propagation 예외 위치 특정(`locate_exceptions_ldpc`)**, 검증된 노드 잠금 + `[MASK@v_i]` 프롬프트 렌더링, R1 패치 후 `apply_patches_and_propagate` 순방향 연쇄 재계산. |
| [xor_wire.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_3_0_alpha/xor_wire.py) | 8B 헤더 + 16B 고정폭 슬롯 + Row/Col 16B XOR 보더 + ASCII 값 꼬리 바이너리 프레임(`pack_grid_frame`), 희소 **XOR Delta 인코딩(`encode_xor_delta`, 합의 시 `b""` `0 B`)**, 반복적 Row×Col **2D LDPC 필링 채널 복원(`recover_frame_2d_ldpc`)**. |
| [train_denoising_oplora.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_3_0_alpha/train_denoising_oplora.py) | 엄격 격리 학습 코퍼스 빌더 + `--stage qwen` / `--stage gemma` / `--stage hsrm` 순차 학습. |
| [spectral_repair.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_3_0_alpha/spectral_repair.py) | `StopAfterAnsTagProcessor`, R1 패치 vs R2 가이드 추론 캐스케이드(`resolve_v23_item`), Disjoint Val(`N=190`) Max-Margin Centroid 캘리브레이션, Task 1B 4-Way 인과 개입 생성. |
| [eval_v2_3.py](file:///c:/Users/cuchu/Downloads/ai_lang/v2_3_0_alpha/eval_v2_3.py) | 단일 GPU 순차 5-모드 평가(`4a`~`4e` + `refresh_math_r2`), 채널 잡음 스윕, 샘플 격자 덤프. |

---

## 3. 엄격 격리 학습 및 오염 방지 감사

- **Qwen 추론 출력 단절 (`Strict Isolation`):** `s25_teacher_compressed_v2.json` 등 Qwen 생성물은 **0건** 사용(`strict_isolation_qwen_outputs_used=0`, `strict_isolation_gemma_outputs_used=0`). 모든 학습용 2D 격자는 원본 정답 풀이(`openai/gsm8k train`, `load_math_train_deduped`, `synthetic sym_math`, `VR`, `Task 1B`)로부터 결정론적으로 컴파일했다.
- **SHA-256 + 정규화 문자열 + 80자 프리픽스 중복 제거:** Frozen Eval `600`건, 전체 MATH-500(`500`), 전체 GSM8K Test(`1,319`), `SVAMP OOD(100)`, 일반 벤치마크(`550`), `Disjoint Val(190)` 전체 금지 집합과 대조한 결과 **`train_eval_overlaps = 0`**, `val_test_overlaps = 0`, `svamp_vs_val_overlaps = 0`.
- **학습 코퍼스 분포:**
  - **Phase 2A Qwen 2D-Grid SFT (`1,398` + 리플레이 `450` = `1,848`):** `gsm8k 500`, `math 158`, `sym_math 160`, `vr 240`, `task1b_solve 140`, `task1b_relay 200`, 리플레이 `450` (`gsm_mc 150 + arc_train 150 + vr_qa 150`, Qwen/Gemma 토크나이저 생존률 **`450/450`**).
  - **Phase 2B Gemma Denoiser SFT (`1,378` + 리플레이 `450` = `1,828`):** 합성 1-노드 손상 `853`, 2-노드 손상 `165`, 정상 격자 확인(`clean_confirm`, 안티-회귀) `180`, `Task 1B Relay` 수신 `180`.

---

## 4. OPLoRA 직교성, Zero-Forgetting 및 2D HSRM 결과

| 감사 항목 | Phase 2A (`Qwen3.5-4B` OPLoRA) | Phase 2B (`Gemma-4-E4B` OPLoRA) |
| :--- | :--- | :--- |
| 부착 레이어 수 / 랭크 | 128 layers (`k=16` top SVD) | 258 layers (`k=16` top SVD) |
| **`max_rho_k` (허용 `<= 1e-12`)** | **`2.56e-15`** (`unproj=2.86e-3`) | **`6.25e-15`** (`unproj=4.90e-3`) |
| **MMLU (200)** | `70.5%` (Base `68.5%`, **`+2.0%p`**) | `71.0%` (Native Base `66.0%`, **`+5.0%p`**) |
| **ARC-Challenge (200)** | `94.5%` (Base `91.0%`, **`+3.5%p`**) | `89.5%` (Native Base `88.5%`, **`+1.0%p`**) |
| **BBH (150)** | `58.7%` (Base `48.0%`, **`+10.7%p`**) | `58.0%` (Qwen-template `stray_z=0`*) |
| **실측 Peak VRAM** | **`5.59 GB`** | **`8.67 GB`** (CPU-PLE) |

\* *주:* Phase 2B의 최초 일반 평가는 Qwen 채팅 템플릿(`evaluate_general_suite`) 호출로 인해 Base Gemma가 서론을 길게 출력(`MMLU 32.0%`, `ARC-C 52.5%`, `BBH 33.3%`)하는 아티팩트가 있어, Phase 4C/4D에서 Gemma 네이티브 채팅 템플릿(`_eval_gemma_native_mc`)으로 공정 재측정하여 `MMLU 66.0% -> 71.0%`, `ARC-C 88.5% -> 89.5%`를 확정했다.

**Phase 2C — 2D 0-ms HSRM 프로브 (`hsrm_grid2d_v23.pt`):**
- 파라미터 수: `348,026`, 학습: `N=450` (오염 0건), 평가: Disjoint Val `N=190`.
- Val 2D 격자 파싱률 **`100.0%`**, `zero_syndrome = 72.1%`, 단일 샘플 GPU 지연 **`0.128 ms`**.
- **Val AUROC:** 전체 **`0.8875`** (`cv_oof=0.8828`, `gsm8k=0.8366`, `math500=0.8146`, `vr=0.9318`, `ECE=0.0856`).

---

## 5. 5-모드 전체 벤치마크 및 Disjoint Val 캘리브레이션

**Disjoint Val (`N=190`) 잠금 캘리브레이션 (Max-Margin Centroid Tie-Breaking):**
- **Mode D-Controlled (`max_rounds=2`, Val `80.53%`):** `gsm8k=(0.85, 0.78 -> 86.7%)`, `math500=(0.62, 0.55 -> 70.0%)`, `vr=(0.78, 0.55 -> 72.5%)`, `task1b_solve=(0.72, 0.55 -> 100.0%)`. (`SVAMP OOD`는 `gsm8k` 임계값 무오염 전이.)
- **Mode D-Native (`max_rounds=2`, Val `77.89%`):** `gsm8k=(0.85, 0.78 -> 81.7%)`, `math500=(0.62, 0.78 -> 66.7%)`, `vr=(0.78, 0.78 -> 75.0%)`, `task1b_solve=(0.78, 0.55 -> 96.7%)`.

**Frozen Test + Unseen SVAMP OOD 최종 비교:**

| 평가 모드 | GSM8K (100) | MATH-500 (100) | v1_p3_mix (60) | **가중 3-도메인 (260)** | Task 1B Solve (120) | SVAMP OOD (100) | 미완료 (`Final / R2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| TextMAS Reference | `93.0%` | `71.0%` | `90.0%` | **`83.85%`** | `100.0%` | - | - |
| **(A) 1D Full-Trace Repair** | `85.0%` | `58.0%` | `86.7%` | `75.00%` | `100.0%` | `87.0%` | `17 / -` |
| **(B) 1D Earliest-HYP (v2.2)** | `83.0%` | `64.0%` | `86.7%` | **`76.54%`** | `100.0%` | `87.0%` | `15 / -` |
| **(C) 2D Grid Zero-Shot** | `80.0%` | `47.0%` | `85.0%` | `68.46%` | - | `79.0%` | `49 / -` (OOD 포함) |
| **(D-Native) 2D OPLoRA E2E** | `83.0%` | `59.0%` | **`88.3%`** | **`75.00%`** | `97.5%` | `87.0%` | **`0`** / `22` (480 중) |
| **(D-Ctrl) 2D Lifted + Denoiser** | `84.0%` | `63.0%` | `78.3%` | `74.62%` | `100.0%` | **`89.0%`** | **`0`** / `20` (480 중) |

---

## 6. Task 1B Relay 4-Way 인과 감사, 채널 잡음 생존, 와이어 압축 & 방화벽

1. **Task 1B Relay 120 4-Way 인과 감사 (2D HDC-XOR vs v2.2 1D):**
   - **v2.3 Mode D-Native (`N=120`):** `Normal = 100.0% (120/120, 99.2 ms)` | **`Scramble = 0.0% (0/120)`** | `Zero = 1.67% (2/120)` | `Random = 0.0% (0/120)`.
   - **v2.2 1D 참조 (`causal_audit_task1b_relay`):** `clean = 100.0%` | `perm_shuffle = 88.3%` | `ablation = 0.0%` | `cross_swap = 0.8%`.
   - 2D Tanner 격자의 위치/의존성 HDC-XOR 바인딩이 v2.2의 심각한 순열 치환 취약점(`88.3%`)을 **완전히 `0.0%`로 제거**했다.
2. **실제 생성 격자 기반 채널 잡음 생존 (`N=100`, Controlled & Native 동일 결과):**
   - `0%` 손상: 1D `100.0%` vs 2D LDPC `100.0%`
   - **`5%`, `10%`, `15%`, `20%` 손상:** 비부호화 1D **`0.0%`** vs 2D Row×Col XOR 필링 **`100.0%`** (`+100.0%p` 생존 이득).
3. **와이어 바이트 절감 (`3-도메인 가중 평균`):**
   - `TextMAS UTF-8`: **`925.62 B`** (`gsm8k 792.67 B`, `math500 1157.87 B`, `v1_p3_mix 760.10 B`)
   - `v2.2 1D Packed` (비보호): **`14.81 B`**
   - `v2.3 Full 2D Binary Frame`: **`167.02 B`** (`gsm8k 141.61 B`, `math500 193.87 B`, `v1_p3_mix 164.60 B`)
   - `v2.3 Sparse XOR Delta (Ctrl)`: **`53.06 B`** (`gsm8k 24.81 B`, `math500 95.59 B`, `v1_p3_mix 29.25 B` — **TextMAS 대비 `17.45×` 압축**, Fast-Path 합의 시 **`0 B`**)
4. **방화벽 감사:** 60종 프롬프트 인젝션·비ASCII·문법 공격 **`60/60 (100.0%)` 차단**, 정상 격자 60건 오탐 **`0/60`**.

---

## 7. 실제 생성 2D Tanner 격자 수리 사례 ([sample_2d_tanner_packet.json](file:///c:/Users/cuchu/Downloads/ai_lang/v2_3_0_alpha/results/sample_2d_tanner_packet.json))

- **문제 (`gsm8k_test_0608`, Gold=`8`):** `$50` 예산으로 `30%` 세일 중인 `$25` 셔츠와 `$35` 반바지를 살 때 남는 잔돈.
- **초기 격자 (`137 B`):** `v0(0,0)|D|EXPR|25*.3|7.5`, `v1(0,1)|D|EXPR|25-v0|17.5`, `v2(0,2)|H|EXPR|50-v1-35|4.5`, `<ANS>4.5</ANS>`.
- **0-ms 신드롬 & 1-Pass BP:** `ALG v2`에서 `50 - 17.5 - 35 = -2.5 != 4.5` 불일치 탐지 -> `v0, v1` 잠금 + `[MASK@v2]` 발행.
- **R1 자가 검증 거부 -> R2 복원:** Round-1 Gemma가 `[PATCH@v2]=4.5`로 오패치했으나 재계산 신드롬(`syndrome != 0`)이 이를 즉시 기각하고 Round-2로 에스컬레이션해 `$35` 반바지에도 30% 할인을 적용(`0.7*(25+35)=42`, `50-42=8`), 최종 **`<ANS>8</ANS>`**를 정확히 도출했다(`XOR Delta = 40 B`, `-70.8%`).

---

## 8. 부정적 결과, 한계점 및 재현 검증 (Honest Negative Findings & Limitations)

1. **SFT 전용 Native 2D 발신기의 단독 정확도 한계:** `Phase 2A Qwen 2D-Grid OPLoRA`는 2-epoch SFT만 수행해 `Val-190` 단독 정답률이 **`54.7%`**로 RL 기반 `v2.2 Qwen (71.1%)` 대비 `-16.4%p` 낮았고, Test `Mode D-Native`의 Fast-Path 비율이 낮아져 평균 E2E 지연이 증가(`gsm8k 3,344 ms` vs `Mode D-Ctrl 1,617 ms` / `v2.2 1,196 ms`)했다. (단, Gemma Denoiser+R2 결합 후에는 `75.00%`까지 회복했다.)
2. **`Mode (D-Controlled)`가 `v1_p3_mix`에서 `v2.2`보다 낮음 (`78.3%` vs `86.7%`, 가중 `74.62%` vs `76.54%`):** `v2.2`는 `is_pure_state_trace` 시 `Gemma Stage 2 <Z>`로 직행해 `v1_p3_mix 86.7%`를 얻었으나, `v2.3`의 `v22_packet_to_grid2d` 리프팅 과정에서 기호식 `MATH-500 22/100`, `v1_p3_mix 11/60`에서 `chk_const_fail`이 잔존해 불필요한 패치 에스컬레이션이 발생했다.
3. **2D 바이너리 프레임 오버헤드:** 2D 구조 메타데이터(헤더+16B 슬롯+Row/Col XOR 보더)를 포함하는 `Full 2D Frame (167.02 B)`과 `XOR Delta (53.06 B)`는 `TextMAS (925.62 B)`보다는 `17.45×` 작지만, 채널 보호 기능이 없는 `v2.2 1D Packed (14.81 B)`보다는 **`3.58×` 더 크다**. 이는 `5–20%` 잡음 환경에서의 `100.0%` FEC 생존율과의 명확한 트레이드오프다.
4. **원시 R2 토큰 절단(`r2_incomplete`):** 최종 결과에서는 R1 또는 초안 폴백을 통해 `repair_incomplete = 0/480`을 달성했으나, `MATH-500`에서 576 토큰 예산으로도 `D-Controlled 17/100`, `D-Native 18/100`이 여전히 `</ANS>` 태그 전에 절단(`r2_incomplete`)되었다.
5. **선택 병행 트랙 미실행:** `Nanbeige4.2-3B ↔ Ternary-Bonsai-27B` 병행 트랙은 본 `Qwen3.5-4B ↔ Gemma-4-E4B` 단일 트랙 검증 범위 밖으로 남겨 미실행했다.

---

## 9. 검증 체크리스트

- **전체 6개 스위트 `pytest` (`62/62 PASSED in 28.64s`, `PYTEST_EXIT=0`):**
  - `tests/` (16/16), `v2_hangul/tests/` (20/20), `v2_1_interagent/tests/` (13/13), `v2_2_ecc_hsrm/tests/` (5/5), `v2_2_1_scaling/tests/` (3/3), `v2_3_0_alpha/tests/` (5/5).
- **동결 파일 무결성 (`git diff --name-only`):** 공백(기존 v1/v2.0/v2.1/v2.1.1/v2.2/v2.2.1/spec 동결 파일 수정 `0`건).
- **Google Drive 동기화:** `G:\내 드라이브\ai_lang_sync\v2_3_0_alpha\` (`V2_3_0_ALPHA_REPORT.md`, `results/*.json`, `results/*.png`, `results/*.pdf`) 바이트 크기 일치 검증(`Size mismatches: 0`).

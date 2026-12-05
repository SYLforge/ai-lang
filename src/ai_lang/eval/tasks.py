"""Verifiable multi-agent communication and reasoning benchmarks.

Includes:
1. Asymmetric Multi-Hop Knowledge & Reasoning Relay (English & Korean):
   Sender observes privileged multi-hop state/facts + problem; Receiver observes
   ONLY the query + transmitted message and must output the exact verifiable answer.
2. Verifiable Symbolic / Arithmetic Reasoning (AZR-inspired Deduction & Multi-Hop)
   and real GSM8K math problems with deterministic answer verification.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass


@dataclass
class CommExample:
    """One verifiable Sender -> Receiver communication example."""

    example_id: str
    task_type: str
    lang: str
    sender_input: str
    receiver_query: str
    answer: str
    rationale: str
    difficulty: int = 1


_NAMES_EN = [
    "Alpha", "Beta", "Gamma", "Delta", "Nova", "Orion", "Vega", "Lyra",
    "Kestrel", "Pulse", "Atlas", "Helios", "Zephyr", "Cortex", "Prism", "Flux",
]
_NAMES_KO = [
    "가람", "누리", "다온", "라온", "마루", "바다", "서율", "아라",
    "자람", "차오름", "파랑", "하늘", "별빛", "솔바람", "은하", "태양",
]
_CITIES_EN = ["Seoul", "Busan", "Tokyo", "Zurich", "Boston", "Munich", "Austin", "Toronto"]
_CITIES_KO = ["서울", "부산", "대전", "수원", "인천", "대구", "광주", "제주"]


def extract_final_answer(text: str) -> str:
    """Extract normalized final numeric or short string answer from model output."""
    if not text:
        return ""
    # Prefer explicit "Answer:" / "답:" / "####" markers if present
    patterns = [
        r"####\s*([^\n]+)",
        r"(?:Final Answer|Answer|답변|정답|답)\s*[:：]\s*([^\n\.]+)",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        if matches:
            cand = matches[-1].strip()
            nums = re.findall(r"-?\d+(?:\.\d+)?", cand.replace(",", ""))
            if nums:
                return _norm_num_str(nums[-1])
            return cand.strip(" .\"'`*")

    # Fallback: last number in text, else cleaned first line
    nums = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    if nums:
        return _norm_num_str(nums[-1])
    return text.strip().splitlines()[0].strip(" .\"'`*")


def _norm_num_str(s: str) -> str:
    try:
        val = float(s)
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.4g}"
    except ValueError:
        return s.strip()


def match_answer(pred: str, gold: str) -> bool:
    """Compare predicted string against gold answer (numeric or categorical)."""
    g = gold.strip()
    p = pred.strip()
    if not p:
        return False
    # Numeric gold
    if re.fullmatch(r"-?\d+(?:\.\d+)?", g):
        return extract_final_answer(p) == _norm_num_str(g)
    # Categorical gold (case-insensitive exact or clean word match)
    p_clean = re.sub(r"^(?:final answer|answer|답변|정답|답)\s*[:：]\s*", "", p, flags=re.IGNORECASE).strip()
    p_tok = p_clean.splitlines()[0].strip(" .\"'`*:")
    if p_tok.upper() == g.upper():
        return True
    # Also accept if gold token appears as standalone word in first line
    first_line = p_clean.splitlines()[0]
    if re.search(rf"(?<![A-Za-z0-9가-힣]){re.escape(g)}(?![A-Za-z0-9가-힣])", first_line, flags=re.IGNORECASE):
        return True
    return False


def token_f1_score(pred: str, ref: str) -> float:
    """Compute bag-of-tokens F1 score for Glass-Box Interpreter reconstruction."""
    p_toks = re.findall(r"[\w가-힣]+", pred.lower())
    r_toks = re.findall(r"[\w가-힣]+", ref.lower())
    if not p_toks or not r_toks:
        return 0.0
    p_counts: dict[str, int] = {}
    for t in p_toks:
        p_counts[t] = p_counts.get(t, 0) + 1
    common = 0
    for t in r_toks:
        if p_counts.get(t, 0) > 0:
            common += 1
            p_counts[t] -= 1
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(r_toks)
    return 2.0 * prec * rec / (prec + rec)


def build_asymmetric_multihop_dataset(
    num_samples: int,
    seed: int = 42,
    bilingual: bool = True,
    split_tag: str = "train",
) -> list[CommExample]:
    """Generate leak-proof Asymmetric Multi-Hop Knowledge & Arithmetic Relay tasks.

    The Sender receives a private multi-entity ledger with 3-4 chained dependencies
    plus distractors. The Receiver sees ONLY the question (e.g., asking for the final
    computed value of node X) and MUST rely on the transmitted message to answer.
    """
    rng = random.Random(seed)
    examples: list[CommExample] = []

    for i in range(num_samples):
        is_ko = bilingual and (i % 2 == 1)
        lang = "ko" if is_ko else "en"
        hops = 2 + (i % 3)  # 2, 3, or 4 hops

        pool = list(_NAMES_KO if is_ko else _NAMES_EN)
        rng.shuffle(pool)
        entities = pool[: hops + 2]  # extra distractor entity
        vals: dict[str, int] = {}
        base_val = rng.randint(5, 45)
        vals[entities[0]] = base_val

        facts: list[str] = []
        steps: list[str] = []
        if is_ko:
            facts.append(f"노드 {entities[0]}의 초기 기준값은 {base_val}입니다.")
            steps.append(f"{entities[0]}={base_val}")
        else:
            facts.append(f"Node {entities[0]} has base value {base_val}.")
            steps.append(f"{entities[0]}={base_val}")

        # Distractor fact to test compression/filtering
        dist_ent = entities[-1]
        dist_val = rng.randint(10, 99)
        if is_ko:
            facts.append(f"보조 노드 {dist_ent}의 예비 수치는 {dist_val}입니다.")
        else:
            facts.append(f"Auxiliary node {dist_ent} holds standby value {dist_val}.")

        for h in range(1, hops):
            prev_e = entities[h - 1]
            cur_e = entities[h]
            op = rng.choice(["add", "sub", "mul2_add"])
            delta = rng.randint(2, 19)
            if op == "add":
                vals[cur_e] = vals[prev_e] + delta
                fact = (
                    f"노드 {cur_e}의 값은 {prev_e}의 값에 {delta}를 더한 값입니다."
                    if is_ko
                    else f"Node {cur_e} equals {prev_e} plus {delta}."
                )
                steps.append(f"{cur_e}={prev_e}+{delta}={vals[cur_e]}")
            elif op == "sub":
                vals[cur_e] = vals[prev_e] - delta
                fact = (
                    f"노드 {cur_e}의 값은 {prev_e}의 값에서 {delta}를 뺀 값입니다."
                    if is_ko
                    else f"Node {cur_e} equals {prev_e} minus {delta}."
                )
                steps.append(f"{cur_e}={prev_e}-{delta}={vals[cur_e]}")
            else:
                small_d = rng.randint(1, 9)
                vals[cur_e] = vals[prev_e] * 2 + small_d
                fact = (
                    f"노드 {cur_e}의 값은 {prev_e}의 2배에 {small_d}를 더한 값입니다."
                    if is_ko
                    else f"Node {cur_e} equals twice {prev_e} plus {small_d}."
                )
                steps.append(f"{cur_e}=2*{prev_e}+{small_d}={vals[cur_e]}")
            facts.append(fact)

        target_e = entities[hops - 1]
        rng.shuffle(facts)
        context_block = " ".join(facts)
        ans_str = str(vals[target_e])

        state_summary = ", ".join(steps)
        if is_ko:
            query = f"질문: 노드 {target_e}의 최종 값은 얼마입니까? 숫자만 답하세요."
            rationale = f"노드 {target_e}의 계산 경로: " + " -> ".join(steps) + f". 정답: {ans_str}"
            sender_in = (
                f"[비공개 다중 노드 원장] {context_block}\n"
                f"[계산된 전체 상태] {state_summary}, {dist_ent}={dist_val}\n"
                f"수신 에이전트가 어떤 노드를 질문할지 모르므로 모든 노드의 최종 값을 누락 없이 전달하세요."
            )
        else:
            query = f"Question: What is the final value of Node {target_e}? Reply with the number only."
            rationale = f"Chain for {target_e}: " + " -> ".join(steps) + f". Answer: {ans_str}"
            sender_in = (
                f"[Private Multi-Node Ledger] {context_block}\n"
                f"[Computed Full State] {state_summary}, {dist_ent}={dist_val}\n"
                f"You do not know which node the receiver will query; communicate all node values."
            )

        examples.append(
            CommExample(
                example_id=f"{split_tag}_mh_{i:04d}",
                task_type="asymmetric_multihop",
                lang=lang,
                sender_input=sender_in,
                receiver_query=query,
                answer=ans_str,
                rationale=rationale,
                difficulty=hops,
            )
        )
    return examples


def build_verifiable_reasoning_dataset(
    num_samples: int,
    seed: int = 123,
    split_tag: str = "razr",
) -> list[CommExample]:
    """Generate AZR-inspired verifiable algorithmic/algebraic reasoning tasks.

    Covers linear modular arithmetic, multi-step state machines, and system-of-2
    equations with deterministic Python oracle verification and difficulty tiers.
    """
    rng = random.Random(seed)
    examples: list[CommExample] = []

    for i in range(num_samples):
        kind = i % 3
        difficulty = 1 + (i % 3)

        if kind == 0:
            # Multi-step affine recurrence: x_{k} = a * x_{k-1} + b
            x0 = rng.randint(1, 12)
            a = rng.randint(2, 3)
            b = rng.randint(-5, 9)
            n_steps = 2 + difficulty
            x = x0
            trace = [f"s0={x}"]
            for s in range(1, n_steps + 1):
                x = a * x + b
                trace.append(f"s{s}={a}*s{s-1}+({b})={x}")
            q = (
                f"Compute s{n_steps} given s0={x0} and s_k = {a}*s_{{k-1}} + ({b}). "
                f"Reply with the integer only."
            )
            ans = str(x)
            rat = "; ".join(trace) + f" => {ans}"
        elif kind == 1:
            # System of two linear constraints: x + y = S, a*x + b*y = T, ask for x*y or x-y
            x = rng.randint(3, 25)
            y = rng.randint(3, 25)
            s_val = x + y
            a = rng.randint(2, 5)
            b = rng.randint(1, 3)
            if a == b:
                a += 1
            t_val = a * x + b * y
            target_val = x - y if difficulty == 1 else (x * y if difficulty == 2 else 2 * x + 3 * y)
            expr_str = "x - y" if difficulty == 1 else ("x * y" if difficulty == 2 else "2*x + 3*y")
            q = (
                f"Integers x, y satisfy x + y = {s_val} and {a}*x + {b}*y = {t_val}. "
                f"What is {expr_str}? Reply with the integer only."
            )
            ans = str(target_val)
            rat = f"Solve: x={x}, y={y}, so {expr_str}={ans}"
        else:
            # Register machine simulation with conditional branches
            reg_a = rng.randint(2, 15)
            reg_b = rng.randint(2, 15)
            ops = []
            trace = [f"init(A={reg_a},B={reg_b})"]
            for step_i in range(2 + difficulty):
                mode = rng.choice(["add_ab", "swap_inc", "double_if_odd"])
                if mode == "add_ab":
                    reg_a = reg_a + reg_b
                    ops.append("A+=B")
                elif mode == "swap_inc":
                    reg_a, reg_b = reg_b + 3, reg_a - 1
                    ops.append("A,B=B+3,A-1")
                else:
                    if reg_a % 2 == 1:
                        reg_a = reg_a * 2 + 1
                    else:
                        reg_a = reg_a // 2 + reg_b
                    ops.append("if A%2: A=2A+1 else A=A//2+B")
                trace.append(f"op{step_i+1}->(A={reg_a},B={reg_b})")
            q = (
                f"Start with A={trace[0].split('A=')[1].split(',')[0]}, "
                f"B={trace[0].split('B=')[1].rstrip(')')}. "
                f"Execute sequentially: {'; '.join(ops)}. What is final A? Integer only."
            )
            ans = str(reg_a)
            rat = " | ".join(trace) + f" => A={ans}"

        examples.append(
            CommExample(
                example_id=f"{split_tag}_vr_{i:04d}",
                task_type="verifiable_reasoning",
                lang="en",
                sender_input=f"Solve step-by-step:\n{q}\nReasoning reference: {rat}",
                receiver_query=q,
                answer=ans,
                rationale=rat,
                difficulty=difficulty,
            )
        )
    return examples


_SECTORS_EN = ["CORE", "GRID", "RELAY", "VAULT", "SYNTH", "NODE", "PROXY", "ORBIT"]
_SECTORS_KO = ["코어", "그리드", "릴레이", "볼트", "신스", "노드", "프록시", "궤도"]
_ACTIONS_EN = ["ISOLATE", "REROUTE", "THROTTLE", "REBOOT", "VERIFY", "MIGRATE", "ARCHIVE", "PURGE"]
_ACTIONS_KO = ["격리", "우회", "제한", "재시작", "검증", "이전", "보관", "초기화"]
_PRIOS_EN = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
_PRIOS_KO = ["낮음", "보통", "높음", "긴급"]


def build_structured_scenario_dataset(
    num_samples: int,
    seed: int = 42,
    bilingual: bool = True,
    split_tag: str = "train",
) -> list[CommExample]:
    """Generate Task 1A: Verbose Bilingual Telemetry Reports (~26 bits semantic entropy).

    Sender reads a 60-90 word natural-language incident log containing 4 hidden state
    attributes (Sector, Action, Priority, Metric Code) plus realistic distractors,
    WITHOUT knowing which attribute Receiver will ask. Receiver asks for one attribute.
    """
    rng = random.Random(seed)
    examples: list[CommExample] = []

    for i in range(num_samples):
        is_ko = bilingual and (i % 2 == 1)
        lang = "ko" if is_ko else "en"
        sector = rng.choice(_SECTORS_KO if is_ko else _SECTORS_EN)
        action = rng.choice(_ACTIONS_KO if is_ko else _ACTIONS_EN)
        prio = rng.choice(_PRIOS_KO if is_ko else _PRIOS_EN)
        metric = rng.randint(10, 99)

        ticket = rng.randint(1000, 9999)
        backup_zone = rng.choice(_CITIES_KO if is_ko else _CITIES_EN)
        q_slot = i % 4

        if is_ko:
            report = (
                f"[원격 관제 보고서 #{ticket}] {backup_zone} 센터 감시 데몬이 주기적 점검 중 이상 신호를 포착했습니다. "
                f"영향을 받는 핵심 구역(Sector)은 {sector} 구역으로 분류되었으며, 현재 평가된 위험 우선순위(Priority)는 {prio} 단계입니다. "
                f"지난 주 평균 기준선 대비 부하가 변동했으나, 이번 사건의 핵심 측정 지표(Metric) 수치는 정확히 {metric}으로 기록되었습니다. "
                f"운영 내규에 따라 현장에서 즉시 수행해야 할 권장 조치(Action)는 {action} 절차입니다. "
                f"수신 에이전트가 어떤 항목을 묻더라도 답할 수 있도록 4가지 핵심 상태(구역, 조치, 우선순위, 지표)를 모두 압축 전달하세요."
            )
            queries = [
                ("질문: 영향받는 핵심 구역(Sector)은 어디입니까? 한 단어로만 답하세요.", sector),
                ("질문: 권장 조치(Action)는 무엇입니까? 한 단어로만 답하세요.", action),
                ("질문: 위험 우선순위(Priority)는 무엇입니까? 한 단어로만 답하세요.", prio),
                ("질문: 핵심 측정 지표(Metric) 수치는 얼마입니까? 숫자만 답하세요.", str(metric)),
            ]
            q_text, ans = queries[q_slot]
            rationale = f"구역: {sector} | 조치: {action} | 우선순위: {prio} | 지표: {metric}"
        else:
            report = (
                f"[Telemetry Incident Log #{ticket}] Automated watchdogs at the {backup_zone} cluster flagged an anomaly during routine verification. "
                f"The affected primary Sector is designated as {sector}, and the triage engine assigned a Priority level of {prio}. "
                f"Although legacy background noise fluctuated earlier today, the official incident Metric code is recorded as exactly {metric}. "
                f"Per runbook policy, the mandatory immediate Action required is {action}. "
                f"Compress and transmit all four state fields (Sector, Action, Priority, Metric) because you do not know which field will be queried."
            )
            queries = [
                ("Question: What is the affected Sector? Reply with the single word only.", sector),
                ("Question: What is the mandatory Action? Reply with the single word only.", action),
                ("Question: What is the Priority level? Reply with the single word only.", prio),
                ("Question: What is the official Metric code? Reply with the number only.", str(metric)),
            ]
            q_text, ans = queries[q_slot]
            rationale = f"Sector: {sector} | Action: {action} | Priority: {prio} | Metric: {metric}"

        examples.append(
            CommExample(
                example_id=f"{split_tag}_sc_{i:04d}",
                task_type="structured_scenario",
                lang=lang,
                sender_input=report,
                receiver_query=q_text,
                answer=ans,
                rationale=rationale,
                difficulty=1,
            )
        )
    return examples


def load_gsm8k_subset(
    split: str = "test",
    max_samples: int = 100,
    seed: int = 42,
) -> list[CommExample]:
    """Load real GSM8K math problems from HuggingFace datasets (if available online/cached)."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    indices = list(range(len(ds)))
    random.Random(seed).shuffle(indices)
    out: list[CommExample] = []
    for idx in indices[:max_samples]:
        row = ds[idx]
        q = str(row["question"]).strip()
        raw_ans = str(row["answer"]).strip()
        final_ans = extract_final_answer(raw_ans)
        out.append(
            CommExample(
                example_id=f"gsm8k_{split}_{idx:04d}",
                task_type="gsm8k",
                lang="en",
                sender_input=f"Problem: {q}\nWorked Solution:\n{raw_ans}",
                receiver_query=f"Question: {q}\nGive the final numerical answer after '#### '.",
                answer=final_ans,
                rationale=raw_ans.split("####")[0].strip(),
                difficulty=2,
            )
        )
    return out

"""Frozen multi-domain evaluation suites, disjoint training pools, verifiers, and dual-track step extractors."""

from __future__ import annotations

import hashlib
import math
import random
import re
from dataclasses import dataclass
from typing import Any, Literal

from ai_lang.eval.tasks import (
    CommExample,
    build_asymmetric_multihop_dataset,
    build_structured_scenario_dataset,
    build_verifiable_reasoning_dataset,
    extract_final_answer,
    load_gsm8k_subset,
    match_answer,
)

DomainName = Literal["task1a", "task1b_relay", "task1b_solve", "gsm8k", "math500", "v1_p3_mix"]


@dataclass
class DualTrackStep:
    """One decomposed reasoning step pairing conceptual summary with exact numeric/entity pivot."""

    concept_text: str
    exact_pivot: str


def _strip_computed_state(sender_input: str, lang: str) -> str:
    """Remove '[Computed Full State]' oracle line from Task 1B sender_input for solve mode."""
    lines = [ln for ln in sender_input.splitlines() if not ln.startswith("[Computed Full State]") and not ln.startswith("[계산된 전체 상태]")]
    if lang == "ko":
        lines = [ln for ln in lines if "모든 노드의 최종 값을" not in ln]
    else:
        lines = [ln for ln in lines if "communicate all node values" not in ln]
    return "\n".join(lines).strip()


def _extract_balanced_boxed(text: str) -> str | None:
    """Extract content of the last balanced \\boxed{...} expression."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        idx = text.rfind("\\fbox{")
        if idx == -1:
            return None
        start = idx + len("\\fbox{")
    else:
        start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return None


def _normalize_latex_expr(expr: str) -> str:
    s = expr.strip()
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\%", "%").replace("\\$", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".,;")
    # Remove thousands commas inside numbers like 1,234
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    return s


def _try_float(expr: str) -> float | None:
    s = _normalize_latex_expr(expr)
    # Match \frac{a}{b}
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if m:
        sign = -1.0 if m.group(1) == "-" else 1.0
        den = float(m.group(3))
        if abs(den) > 1e-12:
            return sign * float(m.group(2)) / den
    # Match a/b
    m2 = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", s)
    if m2:
        den = float(m2.group(2))
        if abs(den) > 1e-12:
            return float(m2.group(1)) / den
    try:
        return float(s)
    except ValueError:
        return None


def match_math_answer(pred: str, gold: str) -> bool:
    """Verify MATH-500 style answers with balanced \\boxed{}, LaTeX norm, and numeric tolerance."""
    if not pred or not pred.strip():
        return False

    boxed = _extract_balanced_boxed(pred)
    if boxed is not None:
        cand = boxed
    else:
        m = re.findall(r"(?:Final Answer|Answer|정답|답)\s*[:：]\s*([^\n]+)", pred, flags=re.IGNORECASE)
        if m:
            cand = m[-1].strip()
        else:
            lines = [ln.strip() for ln in pred.strip().splitlines() if ln.strip()]
            cand = lines[-1] if lines else pred.strip()

    n_pred = _normalize_latex_expr(cand)
    n_gold = _normalize_latex_expr(gold)
    if not n_pred:
        return False
    if n_pred.lower() == n_gold.lower():
        return True

    f_pred = _try_float(cand)
    f_gold = _try_float(gold)
    if f_pred is not None and f_gold is not None:
        if abs(f_pred - f_gold) <= 1e-4 * max(1.0, abs(f_gold)):
            return True

    # Fallback: check last numeric match when gold is a simple number
    if f_gold is not None:
        nums = re.findall(r"-?\d+(?:\.\d+)?", cand.replace(",", ""))
        if nums:
            try:
                v = float(nums[-1])
                if abs(v - f_gold) <= 1e-4 * max(1.0, abs(f_gold)):
                    return True
            except ValueError:
                pass
    return False


def verify_answer(pred: str, gold: str, task_type: str) -> bool:
    """Unified deterministic verifier across Task 1A, Task 1B, VR, GSM8K, MATH, and synthetic_math."""
    if task_type in ("math500", "synthetic_math", "math_train"):
        return match_math_answer(pred, gold)
    return match_answer(pred, gold)


def load_math500_stratified(max_samples: int = 100, seed: int = 42) -> list[CommExample]:
    """Load MATH-500 test split stratified across difficulty Levels 1..5."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    by_level: dict[int, list[dict]] = {1: [], 2: [], 3: [], 4: [], 5: []}
    for row in ds:
        lv = int(row.get("level", 3))
        lv = min(5, max(1, lv))
        by_level[lv].append(dict(row))

    rng = random.Random(seed)
    per_lv = max_samples // 5
    rem = max_samples - per_lv * 5
    selected: list[dict] = []
    for lv in range(1, 6):
        pool = list(by_level[lv])
        rng.shuffle(pool)
        take = per_lv + (1 if lv <= rem else 0)
        selected.extend(pool[:take])

    out: list[CommExample] = []
    for idx, row in enumerate(selected[:max_samples]):
        prob = str(row["problem"]).strip()
        sol = str(row["solution"]).strip()
        ans = str(row["answer"]).strip()
        lv = int(row.get("level", 3))
        out.append(
            CommExample(
                example_id=f"math500_{idx:04d}_L{lv}",
                task_type="math500",
                lang="en",
                sender_input=f"Problem: {prob}\nWorked Solution:\n{sol}",
                receiver_query=f"Problem: {prob}\nGive the final answer in \\boxed{{...}} or after 'Answer: '.",
                answer=ans,
                rationale=sol,
                difficulty=lv,
            )
        )
    return out


def build_task1b_solve_dataset(
    num_samples: int,
    seed: int = 9999,
    bilingual: bool = True,
    split_tag: str = "v2_mh_solve",
) -> list[CommExample]:
    """Single-agent Task 1B where [Computed Full State] oracle is stripped so model must compute."""
    raw = build_asymmetric_multihop_dataset(num_samples, seed=seed, bilingual=bilingual, split_tag=split_tag)
    out: list[CommExample] = []
    for ex in raw:
        ledger_only = _strip_computed_state(ex.sender_input, ex.lang)
        q_full = f"{ledger_only}\n{ex.receiver_query}"
        out.append(
            CommExample(
                example_id=ex.example_id,
                task_type="task1b_solve",
                lang=ex.lang,
                sender_input=ex.sender_input,
                receiver_query=q_full,
                answer=ex.answer,
                rationale=ex.rationale,
                difficulty=ex.difficulty,
            )
        )
    return out


def get_frozen_eval_suites() -> dict[DomainName, list[CommExample]]:
    """Return fixed, non-contaminated evaluation benchmarks (never shrunk on OOM)."""
    t1a = build_structured_scenario_dataset(100, seed=7777, bilingual=True, split_tag="v2_ev")
    t1b_relay = build_asymmetric_multihop_dataset(120, seed=9999, bilingual=True, split_tag="v2_mh_ev")
    t1b_solve = build_task1b_solve_dataset(120, seed=9999, bilingual=True, split_tag="v2_mh_solve")
    gsm = load_gsm8k_subset("test", max_samples=100, seed=42)
    m500 = load_math500_stratified(max_samples=100, seed=42)

    # Exact v1 Phase 3 60-sample eval split (seed=7777, 30 VR + 30 GSM8K)
    v1_vr = build_verifiable_reasoning_dataset(30, seed=7777, split_tag="p3_ev")
    v1_gsm = load_gsm8k_subset("test", max_samples=30, seed=7777)
    v1_p3_mix = v1_vr + v1_gsm

    return {
        "task1a": t1a,
        "task1b_relay": t1b_relay,
        "task1b_solve": t1b_solve,
        "gsm8k": gsm,
        "math500": m500,
        "v1_p3_mix": v1_p3_mix,
    }


def build_synthetic_symbolic_math_dataset(
    num_samples: int = 160,
    seed: int = 101,
    split_tag: str = "v2_sym",
) -> list[CommExample]:
    """Generate procedural 8-type symbolic, combinatorics, geometry, & NT tasks (0% MATH-500)."""
    rng = random.Random(seed)
    examples: list[CommExample] = []
    vars_pairs = [("a", "b"), ("x", "y"), ("p", "q"), ("m", "n")]

    for i in range(num_samples):
        kind = i % 8
        if kind == 0:
            # Exact fraction arithmetic reduced via math.gcd
            b = rng.choice([2, 3, 4, 5, 6, 8, 9, 10])
            d = rng.choice([2, 3, 4, 5, 6, 8, 9, 10])
            a = rng.randint(1, b - 1)
            c = rng.randint(1, d - 1)
            op = "+" if (i // 8) % 2 == 0 else "*"
            if op == "+":
                num = a * d + c * b
                den = b * d
                g = math.gcd(num, den)
                p, q_den = num // g, den // g
                ans = str(p) if q_den == 1 else f"\\frac{{{p}}}{{{q_den}}}"
                rat = f"common_den:{b}*{d}={den}; num:{a}*{d}+{c}*{b}={num}; gcd={g}=>{ans}"
                q = f"Compute the exact value of \\frac{{{a}}}{{{b}}} + \\frac{{{c}}}{{{d}}} as a reduced fraction in \\boxed{{...}}."
            else:
                num = a * c
                den = b * d
                g = math.gcd(num, den)
                p, q_den = num // g, den // g
                ans = str(p) if q_den == 1 else f"\\frac{{{p}}}{{{q_den}}}"
                rat = f"prod_num:{a}*{c}={num}; prod_den:{b}*{d}={den}; gcd={g}=>{ans}"
                q = f"Compute the exact value of \\frac{{{a}}}{{{b}}} \\cdot \\frac{{{c}}}{{{d}}} as a reduced fraction in \\boxed{{...}}."
        elif kind == 1:
            # Quadratic equation roots (x - r1)(x - r2) = 0
            r1 = rng.randint(-9, 9)
            r2 = rng.randint(-9, 9)
            if r1 == r2:
                r2 = r1 + rng.choice([1, 2, -1])
            lo, hi = sorted([r1, r2])
            b_coef = -(lo + hi)
            c_coef = lo * hi
            b_str = f"+ {b_coef}x" if b_coef > 0 else (f"- {-b_coef}x" if b_coef < 0 else "")
            c_str = f"+ {c_coef}" if c_coef > 0 else (f"- {-c_coef}" if c_coef < 0 else "")
            ans = f"{lo},{hi}"
            rat = f"sum_roots={lo+hi}; prod_roots={c_coef}; factor:(x-({lo}))(x-({hi}))=0; roots:{lo},{hi}"
            q = f"Find all real solutions x to x^2 {b_str} {c_str} = 0, separated by a comma in \\boxed{{...}}."
        elif kind == 2:
            # Symbolic bilinear factoring: u*v + c*u + d*v + c*d = (u+d)(v+c)
            u, v = rng.choice(vars_pairs)
            c1 = rng.randint(1, 9)
            d1 = rng.randint(1, 9)
            const = c1 * d1
            ans = f"({u}+{d1})({v}+{c1})"
            rat = f"group:{u}({v}+{c1})+{d1}({v}+{c1}); factor:({u}+{d1})({v}+{c1})"
            q = f"Factor the expression {u}{v} + {c1}{u} + {d1}{v} + {const} completely in \\boxed{{...}}."
        elif kind == 3:
            # Modular power via repeated squaring
            base = rng.randint(2, 7)
            exp = rng.choice([4, 5, 6, 7, 8])
            mod = rng.choice([5, 7, 9, 11, 13])
            p2 = (base * base) % mod
            p4 = (p2 * p2) % mod
            val = pow(base, exp, mod)
            ans = str(val)
            rat = f"sq:{base}^2={base*base}={p2}(mod{mod}); p4:{p2}^2={p4}(mod{mod}); {base}^{exp}mod{mod}={val}"
            q = f"What is the remainder when {base}^{{{exp}}} is divided by {mod}? Give the answer in \\boxed{{...}}."
        elif kind == 4:
            # Binomial combinatorics C(n, k)
            n = rng.randint(5, 11)
            k = rng.randint(2, min(4, n - 2))
            val = math.comb(n, k)
            ans = str(val)
            num_p = math.prod(range(n, n - k, -1))
            den_p = math.factorial(k)
            rat = f"perm:{num_p}; fact:{k}!={den_p}; binom({n},{k})={num_p}/{den_p}={val}"
            q = f"Compute \\binom{{{n}}}{{{k}}}. Put the exact integer in \\boxed{{...}}."
        elif kind == 5:
            # Pythagorean triples & right-triangle / circle geometry
            k_sc = rng.randint(1, 6)
            a0, b0, c0 = rng.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17)])
            leg1, leg2, hyp = a0 * k_sc, b0 * k_sc, c0 * k_sc
            area = (leg1 * leg2) // 2
            ans = str(area)
            rat = f"other_leg=sqrt({hyp}^2-{leg1}^2)={leg2}; area=({leg1}*{leg2})/2={area}"
            q = f"A right triangle has one leg of length {leg1} and hypotenuse {hyp}. What is its area? Give the integer in \\boxed{{...}}."
        elif kind == 6:
            # GCD + LCM arithmetic
            g = rng.randint(2, 7)
            p1, p2 = rng.choice([(2, 3), (3, 5), (3, 7), (4, 5), (5, 7)])
            x_v, y_v = g * p1, g * p2
            lcm_v = (x_v * y_v) // g
            ans = str(lcm_v)
            rat = f"gcd({x_v},{y_v})={g}; prod={x_v*y_v}; lcm={x_v*y_v}/{g}={lcm_v}"
            q = f"Find the least common multiple of {x_v} and {y_v} in \\boxed{{...}}."
        else:
            # Arithmetic series sum
            a1 = rng.randint(2, 12)
            diff = rng.randint(2, 7)
            cnt = rng.randint(6, 15)
            an = a1 + (cnt - 1) * diff
            tot = cnt * (a1 + an) // 2
            ans = str(tot)
            rat = f"a_n={a1}+({cnt}-1)*{diff}={an}; sum={cnt}*({a1}+{an})/2={tot}"
            q = f"Find the sum of the {cnt}-term arithmetic sequence starting at {a1} with common difference {diff} in \\boxed{{...}}."

        examples.append(
            CommExample(
                example_id=f"{split_tag}_{i:04d}",
                task_type="synthetic_math",
                lang="en",
                sender_input=f"Problem: {q}\nReference: {rat}",
                receiver_query=q,
                answer=ans,
                rationale=rat,
                difficulty=2,
            )
        )
    return examples


def _normalize_problem_for_dedup(text: str) -> str:
    """Canonicalize problem text for exact + near-duplicate hash checks against MATH-500."""
    s = text.lower()
    s = re.sub(r"\\(text|mathrm|mathbf|left|right)\b", "", s)
    s = re.sub(r"\s+", "", s)
    return s


def _problem_sha256(text: str) -> str:
    return hashlib.sha256(_normalize_problem_for_dedup(text).encode("utf-8")).hexdigest()


def load_math_train_deduped(
    max_samples: int = 700,
    seed: int = 101,
    max_sol_chars: int = 950,
) -> tuple[list[CommExample], dict[str, Any]]:
    """Load MATH train split with strict code-enforced 0% overlap against ALL 500 MATH-500 problems."""
    from datasets import load_dataset

    m500 = load_dataset("HuggingFaceH4/MATH-500", split="test")
    ev_norms: set[str] = set()
    ev_hashes: set[str] = set()
    ev_cores: set[str] = set()
    for row in m500:
        nrm = _normalize_problem_for_dedup(str(row["problem"]))
        ev_norms.add(nrm)
        ev_hashes.add(_problem_sha256(str(row["problem"])))
        if len(nrm) >= 60:
            ev_cores.add(nrm[:60])

    tr_ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
    rng = random.Random(seed)
    by_type: dict[str, list[dict[str, Any]]] = {}
    dropped_overlap = 0
    dropped_unboxed_or_long = 0

    for row in tr_ds:
        prob = str(row["problem"]).strip()
        sol = str(row["solution"]).strip()
        nrm = _normalize_problem_for_dedup(prob)
        h = _problem_sha256(prob)
        core = nrm[:60] if len(nrm) >= 60 else ""
        if nrm in ev_norms or h in ev_hashes or (core and core in ev_cores):
            dropped_overlap += 1
            continue
        ans = _extract_balanced_boxed(sol)
        if not ans or len(sol) > max_sol_chars:
            dropped_unboxed_or_long += 1
            continue
        mtype = str(row.get("type", "Algebra"))
        by_type.setdefault(mtype, []).append({"problem": prob, "solution": sol, "answer": ans, "level": str(row.get("level", "Level 3")), "type": mtype})

    # Stratified sample across all MATH domains
    type_keys = sorted(by_type.keys())
    for k in type_keys:
        rng.shuffle(by_type[k])

    selected: list[dict[str, Any]] = []
    idx_cursor = 0
    while len(selected) < max_samples:
        added_any = False
        for k in type_keys:
            if idx_cursor < len(by_type[k]):
                selected.append(by_type[k][idx_cursor])
                added_any = True
                if len(selected) >= max_samples:
                    break
        if not added_any:
            break
        idx_cursor += 1

    # Hard code-level verification: ZERO overlap allowed in final selected set
    final_overlaps = 0
    out: list[CommExample] = []
    for idx, row in enumerate(selected):
        nrm = _normalize_problem_for_dedup(row["problem"])
        h = _problem_sha256(row["problem"])
        core = nrm[:60] if len(nrm) >= 60 else ""
        if nrm in ev_norms or h in ev_hashes or (core and core in ev_cores):
            final_overlaps += 1
        lv_m = re.search(r"(\d+)", row["level"])
        lv = int(lv_m.group(1)) if lv_m else 3
        out.append(
            CommExample(
                example_id=f"math_tr_{idx:04d}_L{lv}",
                task_type="math_train",
                lang="en",
                sender_input=f"Problem: {row['problem']}\nWorked Solution:\n{row['solution']}",
                receiver_query=f"Problem: {row['problem']}\nGive the final answer in \\boxed{{...}} or after 'Answer: '.",
                answer=row["answer"],
                rationale=row["solution"],
                difficulty=lv,
            )
        )
    assert final_overlaps == 0, f"MATH-500 contamination detected: {final_overlaps}"

    audit = {
        "math500_total_checked": len(m500),
        "train_candidates_checked": len(tr_ds),
        "dropped_overlaps": dropped_overlap,
        "dropped_unboxed_or_long": dropped_unboxed_or_long,
        "selected_clean_samples": len(out),
        "final_overlap_count": final_overlaps,
    }
    return out, audit


def get_disjoint_train_pools(
    n_t1b: int = 360,
    n_gsm: int = 240,
    n_vr: int = 240,
    n_sym: int = 160,
    n_math_tr: int = 0,
    seed: int = 101,
) -> dict[str, list[CommExample]]:
    """Build strictly disjoint training pools (zero MATH-500 contamination, distinct seeds)."""
    t1b_raw = build_asymmetric_multihop_dataset(n_t1b, seed=seed, bilingual=True, split_tag="v2_tr_mh")
    t1b_solve = build_task1b_solve_dataset(n_t1b, seed=seed, bilingual=True, split_tag="v2_tr_mhs")
    gsm_tr = load_gsm8k_subset("train", max_samples=n_gsm, seed=seed)
    vr_tr = build_verifiable_reasoning_dataset(n_vr, seed=seed, split_tag="v2_tr_vr")
    sym_tr = build_synthetic_symbolic_math_dataset(n_sym, seed=seed, split_tag="v2_tr_sym")
    pools: dict[str, list[CommExample]] = {
        "task1b_relay": t1b_raw,
        "task1b_solve": t1b_solve,
        "gsm8k": gsm_tr,
        "vr": vr_tr,
        "synthetic_math": sym_tr,
    }
    if n_math_tr > 0:
        math_tr, _ = load_math_train_deduped(max_samples=n_math_tr, seed=seed)
        pools["math_train"] = math_tr
    return pools


_GSM_STOPWORDS = {
    "the", "and", "but", "for", "that", "with", "from", "then", "they", "them",
    "this", "these", "those", "she", "her", "his", "him", "has", "had", "have",
    "are", "was", "were", "been", "being", "will", "would", "can", "could",
    "each", "more", "than", "into", "onto", "over", "under", "about", "there",
    "their", "what", "when", "where", "who", "which", "so", "if", "of", "in",
    "on", "at", "to", "by", "as", "is", "it", "an", "or",
    "starts", "started", "gets", "got", "makes", "made", "takes", "took",
    "gives", "gave", "buys", "bought", "sells", "sold", "puts", "put",
    "uses", "used", "needs", "needed", "wants", "wanted", "finds", "found",
    "says", "said", "spends", "spent",
}


def _extract_gsm8k_tag(clean_cl: str) -> str:
    for w in re.findall(r"[A-Za-z]{2,10}", clean_cl):
        if w.lower() not in _GSM_STOPWORDS:
            return w
    return ""


def _append_check_step(steps: list[DualTrackStep], answer: str) -> list[DualTrackStep]:
    if not steps or not answer.strip():
        return steps
    chk = f"chk:ans={answer.strip()[:28]}"
    if steps[-1].exact_pivot.endswith(answer.strip()) and steps[-1].exact_pivot.startswith("chk:"):
        return steps
    return steps + [DualTrackStep(concept_text="verify final result", exact_pivot=chk)]


def extract_cot_steps_and_pivots(
    ex: CommExample,
    include_check_step: bool = False,
) -> list[DualTrackStep]:
    """Decompose reference CoT ``ex.rationale`` into ordered (concept_clause, exact_pivot) pairs."""
    rat = ex.rationale.strip()
    steps: list[DualTrackStep] = []

    if ex.task_type in ("asymmetric_multihop", "task1b_relay", "task1b_solve"):
        # Format: "Chain for X: A=10 -> B=A+5=15 -> ... . Answer: 15"
        body = re.sub(r"^(?:Chain for [^:]+:|노드 [^\s]+의 계산 경로:)\s*", "", rat)
        body = re.sub(r"\.\s*(?:Answer|정답):.*$", "", body).strip()
        clauses = [c.strip() for c in body.split("->") if c.strip()]
        for cl in clauses:
            if "=" in cl:
                lhs, rhs = cl.rsplit("=", 1)
                if ex.task_type == "task1b_solve":
                    piv = cl.replace(" ", "")[:24]
                else:
                    piv = rhs.strip()
                steps.append(DualTrackStep(concept_text=lhs.strip(), exact_pivot=piv))
            else:
                steps.append(DualTrackStep(concept_text=cl, exact_pivot=ex.answer))
        if not steps:
            steps.append(DualTrackStep(concept_text="final", exact_pivot=ex.answer))
        return steps

    if ex.task_type == "gsm8k":
        lines = [ln.strip() for ln in rat.splitlines() if ln.strip()]
        for ln in lines:
            m_calcs = re.findall(r"<<([^>]+)>>", ln)
            if m_calcs:
                clean_cl = re.sub(r"<<[^>]+>>", "", ln).strip() or ln[:90]
                tag = _extract_gsm8k_tag(clean_cl)
                for ci, expr in enumerate(m_calcs):
                    expr_c = expr.replace(" ", "")
                    piv = f"{tag}:{expr_c}"[:56] if (tag and ci == 0) else expr_c[:56]
                    c_txt = clean_cl[:90] if ci == 0 else f"{clean_cl[:45]} [{expr.split('=')[0].strip()}]"
                    steps.append(DualTrackStep(concept_text=c_txt, exact_pivot=piv))
            else:
                tag = _extract_gsm8k_tag(ln)
                m_eq_full = re.findall(
                    r"([0-9][0-9\s\+\-\*/\.\(\),\$]*=\s*-?\d+(?:,\d{3})*(?:\.\d+)?)",
                    ln,
                )
                if m_eq_full:
                    expr_c = (
                        m_eq_full[-1]
                        .replace(" ", "")
                        .replace(",", "")
                        .replace("$", "")
                    )
                    piv = f"{tag}:{expr_c}"[:56] if tag else expr_c[:56]
                else:
                    m_eq = re.findall(r"=\s*\$?\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)", ln)
                    raw_p = m_eq[-1].replace(",", "") if m_eq else extract_final_answer(ln)
                    piv = f"{tag}:{raw_p}"[:56] if tag else str(raw_p)[:56]
                steps.append(DualTrackStep(concept_text=ln[:90], exact_pivot=str(piv)))
        if not steps:
            steps.append(DualTrackStep(concept_text="compute", exact_pivot=ex.answer))
        steps = steps[:10]
        return _append_check_step(steps, ex.answer) if (include_check_step and len(steps) >= 2) else steps

    if ex.task_type == "math_train":
        # Split competition math solution into clauses keeping symbolic equations/LaTeX inside <REG>
        clauses = [c.strip() for c in re.split(r"(?<=[.!?])\s+|\n+|\\\\", rat) if c.strip()]
        for cl in clauses:
            math_spans = re.findall(r"\$([^$]+)\$|\\\[([^\]]+)\\\]", cl)
            expr_pieces = [a or b for a, b in math_spans if (a or b)]
            clean_exprs = [
                re.sub(r"\\boxed\{([^}]*)\}", r"\1", ep).replace(" ", "")
                for ep in expr_pieces
                if any(op in ep for op in ("=", "+", "-", "*", "/", "^", "\\frac", "\\sqrt", "\\binom", "\\equiv", "<", ">"))
            ]
            prose = re.sub(r"\$[^$]+\$|\\\[[^\]]+\\\]", "", cl).strip()[:80] or "derive step"
            if clean_exprs:
                joined = ";".join(clean_exprs[:2])[:68]
                steps.append(DualTrackStep(concept_text=prose, exact_pivot=joined))
            elif len(steps) < 6 and re.search(r"\d", cl):
                steps.append(DualTrackStep(concept_text=cl[:80], exact_pivot=cl.replace(" ", "")[:52]))
        if not steps:
            steps.append(DualTrackStep(concept_text="solve symbolic expression", exact_pivot=ex.answer[:40]))
        steps = steps[:7]
        return _append_check_step(steps, ex.answer) if include_check_step else steps

    if ex.task_type == "verifiable_reasoning":
        if rat.startswith("Solve:"):
            # Kind 1: "Solve: x=12, y=7, so x*y=84" -> algebraic Gaussian elimination steps
            mx = re.search(r"x\s*=\s*(-?\d+)", rat)
            my = re.search(r"y\s*=\s*(-?\d+)", rat)
            me = re.search(r"so\s+(.+)$", rat)
            mq = re.search(
                r"x\s*\+\s*y\s*=\s*(-?\d+)\s+and\s+(-?\d+)\*x\s*\+\s*(-?\d+)\*y\s*=\s*(-?\d+)",
                ex.receiver_query,
            )
            if mx and my and mq:
                x_v, y_v = int(mx.group(1)), int(my.group(1))
                s_val = int(mq.group(1))
                a_v, b_v, t_val = int(mq.group(2)), int(mq.group(3)), int(mq.group(4))
                bs = b_v * s_val
                diff_ab = a_v - b_v
                diff_rhs = t_val - bs
                tgt_raw = me.group(1).replace(" ", "") if me else str(ex.answer)
                if "=" in tgt_raw:
                    t_lhs, t_rhs = tgt_raw.split("=", 1)
                    t_lhs_val = re.sub(r"\by\b", str(y_v), re.sub(r"\bx\b", str(x_v), t_lhs))
                    tgt_piv = f"{t_lhs_val}={t_rhs}"[:30]
                else:
                    tgt_piv = tgt_raw[:30]
                steps = [
                    DualTrackStep(concept_text="scale sum equation", exact_pivot=f"{b_v}*{s_val}={bs}"),
                    DualTrackStep(
                        concept_text="eliminate y",
                        exact_pivot=f"({a_v}-{b_v})x={t_val}-{bs}={diff_rhs}"[:30],
                    ),
                    DualTrackStep(
                        concept_text="solve x and y",
                        exact_pivot=f"x={diff_rhs}/{diff_ab}={x_v},y={s_val}-{x_v}={y_v}"[:30],
                    ),
                    DualTrackStep(concept_text="evaluate target", exact_pivot=tgt_piv),
                ]
                return _append_check_step(steps, ex.answer) if include_check_step else steps
            if mx:
                steps.append(DualTrackStep(concept_text="solve x from linear system", exact_pivot=f"x={mx.group(1)}"))
            if my:
                steps.append(DualTrackStep(concept_text="solve y from linear system", exact_pivot=f"y={my.group(1)}"))
            tgt_piv = me.group(1).replace(" ", "")[:28] if me else str(ex.answer)
            steps.append(DualTrackStep(concept_text="evaluate target expression", exact_pivot=tgt_piv))
            return steps[:8]

        if "init(" in rat or "|" in rat:
            # Kind 2: "init(A=5,B=3) | op1->(A=8,B=3) | ... => A=6"
            parts = [p.strip() for p in rat.split("|") if p.strip()]
            for p in parts:
                clean_p = re.sub(r"\s*=>.*$", "", p).strip()
                m_ab = re.search(r"(A\s*=\s*-?\d+\s*,\s*B\s*=\s*-?\d+)", clean_p)
                piv = m_ab.group(1).replace(" ", "")[:24] if m_ab else ""
                steps.append(DualTrackStep(concept_text=clean_p[:64], exact_pivot=piv))
            steps.append(DualTrackStep(concept_text="final_register_A", exact_pivot=f"A={ex.answer}"))
            return steps[:8]

        # Kind 0: "s0=5; s1=2*s0+(3)=13; ... => 29"
        parts = [p.strip() for p in rat.split(";") if p.strip()]
        for p in parts:
            clean_p = re.sub(r"\s*=>.*$", "", p).strip()
            piv = clean_p.replace(" ", "")[:28]
            steps.append(DualTrackStep(concept_text=clean_p[:64], exact_pivot=piv))
        if not steps:
            steps.append(DualTrackStep(concept_text="final_result", exact_pivot=ex.answer))
        return steps[:8]

    if ex.task_type == "synthetic_math":
        parts = [p.strip() for p in rat.split(";") if p.strip()]
        for p in parts:
            steps.append(DualTrackStep(concept_text=p[:64], exact_pivot=p.replace(" ", "")[:52]))
        steps = steps[:8] or [DualTrackStep(concept_text="symbolic", exact_pivot=ex.answer)]
        return _append_check_step(steps, ex.answer) if include_check_step else steps

    # Fallback (structured_scenario / generic)
    for seg in [s.strip() for s in rat.split("|") if s.strip()]:
        if ":" in seg:
            k, v = seg.split(":", 1)
            steps.append(DualTrackStep(concept_text=k.strip(), exact_pivot=v.strip()))
        else:
            steps.append(DualTrackStep(concept_text=seg, exact_pivot=ex.answer))
    return steps or [DualTrackStep(concept_text="state", exact_pivot=ex.answer)]


def parse_compressed_steps(
    compressed_text: str,
    fallback_ex: CommExample | None = None,
    max_steps: int = 7,
) -> list[DualTrackStep]:
    """Parse teacher-compressed multi-line symbolic steps while preserving clean spacing and labels."""
    steps: list[DualTrackStep] = []
    for raw_ln in compressed_text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        ln = re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", ln).strip()
        if not ln or ln.startswith("```"):
            continue
        if re.match(r"^(?:Final\s+Answer|Answer|정답|답)\s*[:：]", ln, flags=re.IGNORECASE):
            continue
        ln = re.sub(r"^Step\s*\d+\s*[:：\-]\s*", "", ln, flags=re.IGNORECASE).strip()
        if not ln:
            continue

        if ":" in ln and ln.find(":") <= 28:
            lbl, expr = ln.split(":", 1)
            lbl_c = lbl.strip()
            expr_c = expr.strip()
            if expr_c:
                full_s = f"{lbl_c}: {expr_c}"
                steps.append(DualTrackStep(concept_text=full_s[:88], exact_pivot=full_s[:76]))
            elif lbl_c:
                steps.append(DualTrackStep(concept_text=lbl_c[:88], exact_pivot=lbl_c[:76]))
        else:
            steps.append(DualTrackStep(concept_text=ln[:88], exact_pivot=ln[:76]))

        if len(steps) >= max_steps:
            break

    if not steps and fallback_ex is not None:
        return extract_cot_steps_and_pivots(fallback_ex, include_check_step=False)
    return steps

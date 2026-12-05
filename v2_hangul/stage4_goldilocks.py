"""Stage 4 Track 4B: Goldilocks Window (R propto sqrt(Q)) Budget Predictor & Sublinear Scaling Law."""

from __future__ import annotations

import math
import re
from typing import Any


TIER_BUDGETS: dict[str, int] = {
    "easy": 96,
    "medium": 160,
    "hard": 288,
}

CODE_TIER_BUDGETS: dict[str, int] = {
    "medium": 224,
    "hard": 320,
}

_HARD_MATH_KEYWORDS = (
    "prove",
    "modulo",
    "mod ",
    "remainder",
    "integer",
    "divisible",
    "polynomial",
    "triangle",
    "circle",
    "radius",
    "tangent",
    "probability",
    "permutation",
    "combination",
    "sequence",
    "matrix",
    "eigen",
    "complex",
    "logarithm",
    "inequality",
    "coefficient",
    "\\frac",
    "\\sqrt",
    "\\binom",
    "\\sum",
    "\\prod",
    "\\equiv",
    "^",
)

_HARD_CODE_KEYWORDS = (
    "regex",
    "matrix",
    "sort",
    "binary",
    "tree",
    "graph",
    "sublist",
    "subarray",
    "tuple",
    "dictionary",
    "palindrome",
    "prime",
    "fibonacci",
    "permutation",
    "nested",
    "overlap",
)


def compute_observable_complexity_q(query: str, tokenizer: Any | None = None) -> float:
    """Estimate problem information/complexity Q purely from observable input prompt features."""
    q_low = query.lower()
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        n_tok = float(len(tokenizer.encode(query, add_special_tokens=False)))
    else:
        n_tok = float(len(query.split())) * 1.4

    # Task 1B structured queries always have deterministic fixed-graph structure (easy unless huge)
    is_task1b = ("[graph]" in q_low or "node_" in q_low or "노드_" in q_low) and "problem:" not in q_low
    if is_task1b:
        return max(1.0, 0.03 * n_tok)

    is_code = ("example test case:" in q_low) or ("def " in q_low) or ("assert " in q_low)
    math_hits = sum(1 for kw in _HARD_MATH_KEYWORDS if kw in q_low)
    code_hits = sum(1 for kw in _HARD_CODE_KEYWORDS if kw in q_low) if is_code else 0
    num_tokens = len(re.findall(r"\d+(?:\.\d+)?", query))
    sym_marks = query.count(",") + query.count(";") + 1.5 * query.count("\\") + 1.2 * query.count("$") + 1.4 * query.count("=")

    base_q = 0.06 * n_tok + 0.35 * num_tokens + 0.30 * sym_marks
    if is_code:
        q_score = base_q + 2.2 * code_hits + 4.5
    else:
        q_score = base_q + 3.2 * math_hits
    return float(max(0.5, q_score))


def predict_goldilocks_budget(
    query: str,
    tokenizer: Any | None = None,
) -> tuple[str, int, float]:
    """Map observable Q via R ~ sqrt(Q) into math {96,160,288} and code {224,320} budgets."""
    q_low = query.lower()
    is_code = ("example test case:" in q_low) or ("def " in q_low) or ("assert " in q_low)
    q_val = compute_observable_complexity_q(query, tokenizer=tokenizer)
    r_val = math.sqrt(q_val)
    if is_code:
        tier = "medium" if r_val < 3.4 else "hard"
        return tier, CODE_TIER_BUDGETS[tier], float(r_val)
    if r_val < 2.6:
        tier = "easy"
    elif r_val < 3.3:
        tier = "medium"
    else:
        tier = "hard"
    return tier, TIER_BUDGETS[tier], float(r_val)


def fit_sublinear_scaling_law(
    level_en_tokens: dict[int, float],
    level_ai_tokens: dict[int, float],
) -> dict[str, float]:
    """Fit log(L_AI) = c + (1 - kappa) * log(L_EN) across MATH-500 Levels 1..5."""
    xs: list[float] = []
    ys: list[float] = []
    for lv in sorted(set(level_en_tokens.keys()) & set(level_ai_tokens.keys())):
        en_t = float(level_en_tokens[lv])
        ai_t = float(level_ai_tokens[lv])
        if en_t > 0.0 and ai_t > 0.0:
            xs.append(math.log(en_t))
            ys.append(math.log(ai_t))

    n = len(xs)
    if n < 2:
        return {"one_minus_kappa": 1.0, "kappa": 0.0, "intercept_c": 0.0, "r_squared": 0.0, "n_levels": float(n)}

    mx = sum(xs) / float(n)
    my = sum(ys) / float(n)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx < 1e-12:
        return {"one_minus_kappa": 0.0, "kappa": 1.0, "intercept_c": my, "r_squared": 0.0, "n_levels": float(n)}

    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 1.0
    return {
        "one_minus_kappa": float(slope),
        "kappa": float(1.0 - slope),
        "intercept_c": float(intercept),
        "r_squared": float(r2),
        "n_levels": float(n),
    }

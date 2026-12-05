"""Evidentiality tagging ([GIV]/[DER]/[HYP]), ECC backward parity (<CHK_BWD>), and 3-zone policy calibration."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Literal

import sympy as sp

from v2_1_interagent.protocol import AILangPacketV21
from v2_1_interagent.v2_1_1_gate_and_arb import (
    _check_concrete_equation_sympy,
    clean_answer_text,
)
from v2_hangul.data import verify_answer


EvidTag = Literal["GIV", "DER", "HYP"]

_NUM_LITERAL_RE = re.compile(r"(?<![A-Za-z_])-?\d[\d,]*(?:\.\d+)?")
_PCT_LITERAL_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*%")
_IDENT_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")

_DISCRETE_NOUN_RE = re.compile(
    r"\bhow\s+many\s+(?:more\s+|fewer\s+|total\s+)?(?:people|persons|students|boys|girls|children|kids|apples|oranges|eggs|books|cars|dogs|cats|birds|trees|chairs|tables|tickets|shirts|pencils|pens|toys|marbles|balls|cookies|candies)\b",
    flags=re.IGNORECASE,
)
_FRAC_CONTEXT_RE = re.compile(
    r"\b(?:average|mean|ratio|percent|percentage|fraction|half|quarter|third|per)\b|%",
    flags=re.IGNORECASE,
)
_NONNEG_CONTEXT_RE = re.compile(
    r"\b(?:how\s+many|age|total\s+cost|price|dollars|cents|distance|length|width|height|area|perimeter|volume|students|apples|books|hours|minutes|seconds|speed|rate)\b",
    flags=re.IGNORECASE,
)
_NEG_CONTEXT_RE = re.compile(
    r"\b(?:below\s+zero|negative|loss|lose|lost|debt|deficit|decrease|temperature|drop|difference|coordinates?|slope|minimum|root|roots)\b",
    flags=re.IGNORECASE,
)


def _safe_substitute_env(expr: str, env: dict[str, str]) -> str:
    """Safely substitute bound variables without treating backslashes in LaTeX values as regex escapes."""
    out = expr
    if not env or not out:
        return out
    for k in sorted(env.keys(), key=len, reverse=True):
        val = env[k]
        if len(val) > 128:
            continue
        out = re.sub(
            rf"(?<![\\A-Za-z0-9_]){re.escape(k)}\b",
            lambda _m, r=val: r,
            out,
        )
        if len(out) > 256:
            return out[:256]
    return out


def _extract_grounded_numbers(query: str) -> set[float]:
    nums: set[float] = {0.0, 1.0, 2.0, 10.0, 100.0}
    for m in _NUM_LITERAL_RE.findall(query or ""):
        try:
            v = float(m.replace(",", ""))
            nums.add(v)
            nums.add(abs(v))
        except Exception:
            pass
    for m in _PCT_LITERAL_RE.findall(query or ""):
        try:
            v = float(m)
            nums.add(v)
            nums.add(v / 100.0)
        except Exception:
            pass
    return nums


def _num_is_close_to_set(val: float, ref_set: set[float], tol: float = 1e-3) -> bool:
    for r in ref_set:
        if abs(val - r) <= max(tol, tol * max(1.0, abs(r))):
            return True
    return False


def _try_eval_expr(expr: str) -> float | None:
    try:
        cleaned = expr.replace(",", "").replace("$", "").strip()
        if not cleaned:
            return None
        val = sp.sympify(cleaned)
        if isinstance(val, sp.Basic) and not val.free_symbols:
            f = complex(val.evalf())
            if abs(f.imag) < 1e-7 and math.isfinite(f.real):
                return float(f.real)
    except Exception:
        pass
    return None


@dataclass
class TaggedStep:
    index: int
    raw_payload: str
    tag: EvidTag
    sympy_status: str
    reason: str


@dataclass
class EvidentialityResult:
    tagged_steps: list[TaggedStep]
    earliest_hyp_idx: int | None
    truncate_keep_len: int
    n_giv: int
    n_der: int
    n_hyp: int
    sympy_ok: int
    sympy_fail: int
    answer_consistency: float
    is_pure_state_trace: bool = False

    @property
    def has_hyp(self) -> bool:
        return self.earliest_hyp_idx is not None


def tag_packet_evidentiality(
    pkt: AILangPacketV21,
    query: str,
    ans_str: str = "",
    step_min_logprobs: list[float] | None = None,
    low_logp_threshold: float = -2.2,
) -> EvidentialityResult:
    """Assign 1-token Evidentiality markers [GIV], [DER], [HYP] to every <REG> step cleanly."""
    payloads = pkt.reg_payloads()
    grounded = _extract_grounded_numbers(query)
    derived: set[float] = set()
    env: dict[str, str] = {}

    tagged: list[TaggedStep] = []
    bodies_for_state_check: list[str] = []
    sympy_ok = 0
    sympy_fail = 0
    last_rhs_val: float | None = None

    for idx, raw in enumerate(payloads):
        s = raw.strip()
        step_lp = step_min_logprobs[idx] if (step_min_logprobs is not None and idx < len(step_min_logprobs)) else 0.0
        low_conf = step_lp < low_logp_threshold

        if not s:
            tagged.append(TaggedStep(idx, s, "HYP", "fail", "empty_reg"))
            continue

        # Strip optional leading label prefix like "Katarina: 68" or "Max: 68+5=73"
        colon_lhs: str | None = None
        body = s
        cm = re.match(r"^([^:=+\-*/^\\$<>]{1,28})\s*:\s*(.+)$", s)
        if cm and not re.match(r"^\d+:\d+$", s):
            raw_lbl = cm.group(1).strip()
            cand_body = cm.group(2).strip()
            if cand_body:
                body = cand_body
                if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_ ]*", raw_lbl):
                    colon_lhs = raw_lbl.replace(" ", "_")

        bodies_for_state_check.append(body)
        if "=" not in body and colon_lhs is not None:
            body_parse = f"{colon_lhs}={body}"
        else:
            body_parse = body

        if "=" not in body_parse:
            # Bare expression or note
            val = _try_eval_expr(_safe_substitute_env(body_parse, env))
            if val is not None:
                last_rhs_val = val
                if _num_is_close_to_set(val, grounded):
                    tagged.append(TaggedStep(idx, s, "GIV", "skip", "grounded_bare_value"))
                elif _num_is_close_to_set(val, derived):
                    tagged.append(TaggedStep(idx, s, "DER", "skip", "derived_bare_value"))
                else:
                    tagged.append(TaggedStep(idx, s, "HYP", "skip", "ungrounded_bare_value"))
            else:
                tagged.append(TaggedStep(idx, s, "HYP", "skip", "unparsed_note"))
            continue

        parts = [p.strip() for p in body_parse.split("=") if p.strip()]
        if len(parts) < 2:
            tagged.append(TaggedStep(idx, s, "HYP", "fail", "malformed_equation"))
            continue

        lhs_name = colon_lhs or (parts[0] if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", parts[0]) else None)

        # Simple assignment e.g. x=15 or n=3*4 (or colon-bound "Katarina: 68")
        if len(parts) == 2 and (lhs_name is not None) and (colon_lhs is None or parts[0] == colon_lhs):
            rhs_raw = parts[1]
            rhs_sub = _safe_substitute_env(rhs_raw, env)
            val = _try_eval_expr(rhs_sub)
            has_op = any(ch in rhs_raw for ch in ("+", "-", "*", "/", "^"))

            raw_nums = []
            for nm in _NUM_LITERAL_RE.findall(rhs_raw):
                try:
                    raw_nums.append(float(nm.replace(",", "")))
                except Exception:
                    pass
            all_nums_known = all(_num_is_close_to_set(v, grounded | derived) for v in raw_nums)

            rhs_idents = [tok for tok in _IDENT_TOKEN_RE.findall(rhs_raw) if tok not in {"sqrt", "pi", "abs", "round"}]
            all_idents_known = all(tok in env for tok in rhs_idents)

            if val is not None:
                last_rhs_val = val
                env[lhs_name] = str(val)
                if not has_op and _num_is_close_to_set(val, grounded) and not low_conf:
                    derived.add(val)
                    tagged.append(TaggedStep(idx, s, "GIV", "ok", "problem_premise"))
                    sympy_ok += 1
                elif all_nums_known and all_idents_known and not low_conf:
                    derived.add(val)
                    tagged.append(TaggedStep(idx, s, "DER", "ok", "grounded_assignment"))
                    sympy_ok += 1
                else:
                    derived.add(val)
                    reason = "low_logprob" if low_conf else ("unknown_ident" if not all_idents_known else "ungrounded_literal")
                    tagged.append(TaggedStep(idx, s, "HYP", "skip", reason))
            else:
                env[lhs_name] = f"({rhs_sub})"
                tagged.append(TaggedStep(idx, s, "DER" if (all_nums_known and not low_conf) else "HYP", "skip", "symbolic_assign"))
            continue

        # Chain equation: either "lhs: expr=rhs" (len=2, colon_lhs) or "lhs=expr=rhs" or "expr=rhs"
        if colon_lhs is not None and len(parts) == 2:
            expr_part = parts[0]
            rhs_part = parts[1]
        elif lhs_name is not None and len(parts) >= 3:
            expr_part = parts[1]
            rhs_part = parts[-1]
        else:
            expr_part = parts[-2]
            rhs_part = parts[-1]

        expr_sub = _safe_substitute_env(expr_part, env)
        rhs_sub = _safe_substitute_env(rhs_part, env)
        status = _check_concrete_equation_sympy(expr_sub, rhs_sub)

        if status == "ok":
            sympy_ok += 1
        elif status == "fail":
            sympy_fail += 1

        val = _try_eval_expr(rhs_sub)
        if val is not None:
            last_rhs_val = val
            derived.add(val)
            if lhs_name is not None:
                env[lhs_name] = str(val)
        elif lhs_name is not None:
            env[lhs_name] = f"({rhs_sub})"

        raw_nums = []
        for nm in _NUM_LITERAL_RE.findall(expr_part):
            try:
                raw_nums.append(float(nm.replace(",", "")))
            except Exception:
                pass
        all_nums_known = all(_num_is_close_to_set(v, grounded | derived) for v in raw_nums)

        if status == "fail":
            tagged.append(TaggedStep(idx, s, "HYP", status, "sympy_mismatch"))
        elif low_conf:
            tagged.append(TaggedStep(idx, s, "HYP", status, "low_logprob"))
        elif status == "ok" and all_nums_known:
            tagged.append(TaggedStep(idx, s, "DER", status, "sympy_verified"))
        elif status == "ok":
            tagged.append(TaggedStep(idx, s, "HYP", status, "ungrounded_constant"))
        else:
            tagged.append(TaggedStep(idx, s, "HYP", status, "symbolic_unverified"))

    earliest_hyp = None
    for st in tagged:
        if st.tag == "HYP":
            earliest_hyp = st.index
            break

    n_giv = sum(1 for st in tagged if st.tag == "GIV")
    n_der = sum(1 for st in tagged if st.tag == "DER")
    n_hyp = sum(1 for st in tagged if st.tag == "HYP")

    if earliest_hyp is not None:
        keep_len = earliest_hyp
    else:
        first_der = next((st.index for st in tagged if st.tag == "DER"), len(tagged))
        keep_len = first_der

    ans_val = _try_eval_expr(clean_answer_text(ans_str))
    if ans_val is not None and last_rhs_val is not None:
        ans_cons = 1.0 if abs(ans_val - last_rhs_val) <= max(1e-3, 1e-3 * max(1.0, abs(last_rhs_val))) else 0.0
    else:
        ans_cons = 0.5

    is_pure_state_trace = bool(bodies_for_state_check) and not any(
        any(op in b for op in ("+", "-", "*", "/", "^")) for b in bodies_for_state_check
    )

    return EvidentialityResult(
        tagged_steps=tagged,
        earliest_hyp_idx=earliest_hyp,
        truncate_keep_len=keep_len,
        n_giv=n_giv,
        n_der=n_der,
        n_hyp=n_hyp,
        sympy_ok=sympy_ok,
        sympy_fail=sympy_fail,
        answer_consistency=ans_cons,
        is_pure_state_trace=is_pure_state_trace,
    )


def check_deterministic_parity(query: str, ans_str: str, task_type: str = "gsm8k") -> tuple[bool, str]:
    """Run 0-ms domain-agnostic deterministic parity / boundary checks (no test assumptions)."""
    cleaned = clean_answer_text(ans_str)
    if not cleaned:
        return False, "empty_answer"
    low = cleaned.lower()
    if low in ("nan", "inf", "-inf", "none", "null"):
        return False, "non_finite_answer"

    if task_type == "task1b_solve":
        return True, "ok_code"

    val = _try_eval_expr(cleaned)
    if val is None:
        # Keep symbolic answers in MATH-500 valid
        return True, "ok_symbolic"

    if _NONNEG_CONTEXT_RE.search(query or "") and not _NEG_CONTEXT_RE.search(query or ""):
        if val < -1e-6:
            return False, "negative_count_or_magnitude"

    if _DISCRETE_NOUN_RE.search(query or "") and not _FRAC_CONTEXT_RE.search(query or ""):
        if abs(val - round(val)) > 1e-4:
            return False, "fractional_discrete_count"

    return True, "ok"


SYS_CHK_BWD_V22 = (
    "You are an ECC backward-substitution parity checker. "
    "Check whether the candidate answer satisfies all constraints of the problem via reverse substitution and conservation laws. "
    "Respond concisely in <= 25 tokens ending with SYNDROME=0 (confirmed) or SYNDROME=1 (error detected)."
)


def build_chk_bwd_prompt(query: str, ans_str: str, pkt: AILangPacketV21) -> str:
    payloads = pkt.reg_payloads()
    compact_steps = " | ".join(payloads[-4:]) if payloads else "(none)"
    return (
        f"Problem: {query}\n"
        f"Candidate Answer: {clean_answer_text(ans_str)}\n"
        f"Recent Trace: {compact_steps}\n"
        "Substitute the candidate answer backward into the constraints and verify every condition holds.\n"
        "End with exactly SYNDROME=0 or SYNDROME=1."
    )


def parse_chk_bwd_syndrome(text: str) -> tuple[int, str]:
    s = (text or "").strip()
    m = re.findall(r"SYNDROME\s*=\s*([01])", s, flags=re.IGNORECASE)
    if m:
        val = int(m[-1])
        return val, f"explicit_syndrome_{val}"
    up = s.upper()
    if any(k in up for k in ("CONTRADICT", "INCORRECT", "MISMATCH", "WRONG", "FAIL", "ERROR")):
        return 1, "heuristic_syndrome_1"
    if any(k in up for k in ("CONFIRMED", "CORRECT", "CONSISTENT", "VALID", "MATCHES")):
        return 0, "heuristic_syndrome_0"
    return 1, "ambiguous_escalate_1"


SYS_TRUNC_REPAIR_V22 = (
    "You are an impartial mathematical repair verifier. Do NOT restate or quote the problem. "
    "Be ultra-concise: write 3-8 compact inline equation lines (NO long prose paragraphs, NO multi-line $$ display blocks), "
    "use standard LaTeX for fractions/tuples (e.g. \\frac{a}{b}), and ALWAYS end with 'Answer: <exact numeric or math answer>'."
)


def build_truncate_repair_prompt(
    query: str,
    evid: EvidentialityResult,
    qwen_ans: str,
    syndrome_reason: str = "",
) -> str:
    del qwen_ans, syndrome_reason  # strict truncation: never expose corrupted downstream answer/step
    keep = evid.truncate_keep_len
    prefix_steps = evid.tagged_steps[:keep]
    if prefix_steps:
        prefix_str = " ; ".join(f"#{st.index + 1}[{st.tag}]{st.raw_payload}" for st in prefix_steps)
        trunc_line = f"Truncated At: Step #{keep + 1} failed verification and was removed. Continue from Verified Prefix to finish."
    else:
        prefix_str = "(none)"
        trunc_line = "Truncated At: Step #1 (no verified prefix). Solve independently from scratch."

    return (
        f"Problem: {query}\n"
        f"Verified Prefix: {prefix_str}\n"
        f"{trunc_line}\n"
        "Do NOT repeat the problem or write prose paragraphs. Give 3-8 compact equation lines only (no $$ blocks) "
        "and end immediately with 'Answer: <final>'."
    )


def build_full_repair_ablation_prompt(query: str, pkt: AILangPacketV21, qwen_ans: str) -> str:
    """Ablation prompt WITHOUT Evidentiality prefix/localization (Full-Trace Repair baseline)."""
    payloads = pkt.reg_payloads()
    raw_trace = " ; ".join(f"#{i + 1} {p}" for i, p in enumerate(payloads)) if payloads else "(empty)"
    return (
        f"Problem: {query}\n"
        f"Candidate Trace: {raw_trace}\n"
        f"Candidate Answer: {clean_answer_text(qwen_ans)}\n"
        "Do NOT repeat the problem or write prose paragraphs. Give 3-8 compact equation lines only (no $$ blocks) "
        "and end immediately with 'Answer: <final>'."
    )


def _norm_ans_eq(a: str, b: str, task_type: str) -> bool:
    ca = clean_answer_text(a)
    cb = clean_answer_text(b)
    if not ca or not cb:
        return False
    return verify_answer(ca, cb, task_type) or verify_answer(cb, ca, task_type)


def resolve_v2_2_decision(
    item_rec: dict[str, Any],
    tau_low: float,
    tau_high: float,
    keep_tau: float = 0.0,
    use_chk_bwd: bool = True,
    use_truncate_repair: bool = True,
) -> dict[str, Any]:
    """Direct surgical 3-zone routing: 0-ms HSRM -> <CHK_BWD> parity -> Evidentiality Truncate-and-Repair."""
    del keep_tau  # retained for signature clarity
    p_hsrm = float(item_rec["hsrm_prob"])
    sympy_fail = int(item_rec.get("sympy_fail", 0))
    det_ok = bool(item_rec.get("det_parity_ok", True))
    q_ans = str(item_rec["qwen_ans"])

    # Zone 1: 0-ms HSRM Fast-Path (HSRM already encodes sympy_fail_ratio cleanly)
    if det_ok and p_hsrm >= tau_high:
        return {
            "route": "fast_path_hsrm",
            "final_ans": q_ans,
            "qwen_only_done": True,
            "ran_chk_bwd": False,
            "ran_gemma_s2": False,
            "ran_gemma_repair": False,
        }

    # Zone 2: ECC <CHK_BWD> Backward Parity Gate
    if use_chk_bwd and det_ok and (tau_low <= p_hsrm < tau_high):
        syn = int(item_rec.get("chk_bwd_syndrome", 1))
        if syn == 0 and sympy_fail == 0:
            return {
                "route": "ecc_chk_bwd_accept",
                "final_ans": q_ans,
                "qwen_only_done": True,
                "ran_chk_bwd": True,
                "ran_gemma_s2": False,
                "ran_gemma_repair": False,
            }
        ran_chk = True
    else:
        ran_chk = False

    # Escalation: Pure state traces route to Gemma Stage 2 <Z> (high VR accuracy)
    if bool(item_rec.get("is_pure_state_trace", False)):
        g_ans = str(item_rec.get("gemma_s2_ans", "")).strip()
        return {
            "route": "pure_state_gemma_s2",
            "final_ans": g_ans if g_ans else q_ans,
            "qwen_only_done": False,
            "ran_chk_bwd": ran_chk,
            "ran_gemma_s2": True,
            "ran_gemma_repair": False,
        }

    # Math reasoning escalations route directly to surgical Truncate-and-Repair (or Full-Trace ablation)
    rep_key = "gemma_trunc_ans" if use_truncate_repair else "gemma_full_rep_ans"
    comp_key = "gemma_trunc_complete" if use_truncate_repair else "gemma_full_rep_complete"
    rep_ans = str(item_rec.get(rep_key, "")).strip()
    rep_ok = bool(item_rec.get(comp_key, True)) and bool(rep_ans)
    if rep_ok:
        return {
            "route": "direct_truncate_repair" if use_truncate_repair else "direct_full_repair",
            "final_ans": rep_ans,
            "qwen_only_done": False,
            "ran_chk_bwd": ran_chk,
            "ran_gemma_s2": False,
            "ran_gemma_repair": True,
        }

    return {
        "route": "repair_incomplete_fallback_qwen",
        "final_ans": q_ans,
        "qwen_only_done": False,
        "ran_chk_bwd": ran_chk,
        "ran_gemma_s2": False,
        "ran_gemma_repair": True,
    }


def _eval_domain_records(
    dom_records: list[dict[str, Any]],
    tau_low: float,
    tau_high: float,
    use_chk_bwd: bool = True,
    use_truncate_repair: bool = True,
) -> dict[str, Any]:
    ok_cnt = 0
    qwen_only = 0
    tot_ms = 0.0
    tm_ms = 0.0
    for rec in dom_records:
        dec = resolve_v2_2_decision(
            rec,
            tau_low=tau_low,
            tau_high=tau_high,
            use_chk_bwd=use_chk_bwd,
            use_truncate_repair=use_truncate_repair,
        )
        if verify_answer(dec["final_ans"], str(rec["gold"]), str(rec["task_type"])):
            ok_cnt += 1
        if dec["qwen_only_done"]:
            qwen_only += 1
        lat = float(rec.get("qwen_ms", 1.0))
        if dec["ran_chk_bwd"]:
            lat += float(rec.get("chk_bwd_ms", 0.35 * lat))
        if dec["ran_gemma_s2"]:
            lat += float(rec.get("gemma_s2_ms", 1.2 * lat))
        if dec["ran_gemma_repair"]:
            lat += float(rec.get("gemma_trunc_ms" if use_truncate_repair else "gemma_full_rep_ms", 1.0 * lat))
        tot_ms += lat
        tm_ms += float(rec.get("textmas_ms", 3.5 * float(rec.get("qwen_ms", 1.0))))
    n = max(1, len(dom_records))
    return {
        "acc": float(ok_cnt / n),
        "qwen_only_rate": float(qwen_only / n),
        "speedup": float(tm_ms / max(1e-6, tot_ms)),
        "total_ms": tot_ms,
        "textmas_ms": tm_ms,
        "ok_cnt": ok_cnt,
        "n": len(dom_records),
    }


def simulate_val_policy(
    val_records: list[dict[str, Any]],
    domain_thresholds: dict[str, dict[str, float]],
    use_chk_bwd: bool = True,
    use_truncate_repair: bool = True,
) -> dict[str, Any]:
    """Evaluate per-domain calibrated thresholds strictly on Disjoint Val records."""
    domain_weights = {"gsm8k": 100.0 / 260.0, "math500": 100.0 / 260.0, "vr": 60.0 / 260.0}
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for rec in val_records:
        by_dom.setdefault(str(rec["domain"]), []).append(rec)

    dom_acc: dict[str, float] = {}
    dom_speedups: dict[str, float] = {}
    qwen_only_cnt = 0.0
    tot_ms = 0.0
    tm_ms = 0.0
    for dom, items in by_dom.items():
        th = domain_thresholds[dom]
        ev = _eval_domain_records(
            items,
            tau_low=float(th["tau_low"]),
            tau_high=float(th["tau_high"]),
            use_chk_bwd=use_chk_bwd,
            use_truncate_repair=use_truncate_repair,
        )
        dom_acc[dom] = ev["acc"]
        dom_speedups[dom] = ev["speedup"]
        qwen_only_cnt += ev["qwen_only_rate"] * ev["n"]
        tot_ms += ev["total_ms"]
        tm_ms += ev["textmas_ms"]

    macro_math = sum(domain_weights[d] * dom_acc.get(d, 0.0) for d in domain_weights)
    task1b_acc = dom_acc.get("task1b_solve", 1.0)
    mean_spd = float(sum(dom_speedups.values()) / max(1, len(dom_speedups)))
    return {
        "domain_thresholds": domain_thresholds,
        "macro_math_acc": float(macro_math),
        "task1b_acc": float(task1b_acc),
        "domain_acc": dom_acc,
        "domain_speedups": dom_speedups,
        "qwen_only_rate": float(qwen_only_cnt / max(1, len(val_records))),
        "speedup_vs_textmas": mean_spd,
    }


def calibrate_v2_2_policy(val_records: list[dict[str, Any]], target_speedup: float = 2.60) -> dict[str, Any]:
    """Grid search per-domain (tau_low, tau_high) strictly on Disjoint Val + run Val ablations."""
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for rec in val_records:
        by_dom.setdefault(str(rec["domain"]), []).append(rec)

    dom_target_spd = {
        "gsm8k": 2.0,
        "math500": 1.35,
        "vr": 2.3,
        "task1b_solve": 4.5,
    }
    tau_high_grid = (0.25, 0.35, 0.45, 0.55, 0.65, 0.72, 0.78, 0.84, 0.90, 0.92)
    tau_low_grid = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.78)

    locked_thresholds: dict[str, dict[str, float]] = {}
    for dom, items in by_dom.items():
        best_obj = -1e9
        best_pair = {"tau_low": 0.40, "tau_high": 0.78}
        t_spd = dom_target_spd.get(dom, target_speedup)
        for th in tau_high_grid:
            for tl in tau_low_grid:
                if tl > th:
                    continue
                ev = _eval_domain_records(items, tl, th, use_chk_bwd=True, use_truncate_repair=True)
                spd_pen = max(0.0, t_spd - ev["speedup"]) * 0.08
                t1b_pen = max(0.0, 0.99 - ev["acc"]) * 1.0 if dom == "task1b_solve" else 0.0
                obj = ev["acc"] + 0.015 * min(ev["speedup"], 5.0) - spd_pen - t1b_pen
                if obj > best_obj:
                    best_obj = obj
                    best_pair = {"tau_low": float(tl), "tau_high": float(th)}
        locked_thresholds[dom] = best_pair

    best = simulate_val_policy(val_records, locked_thresholds, use_chk_bwd=True, use_truncate_repair=True)
    abl_full_rep = simulate_val_policy(val_records, locked_thresholds, use_chk_bwd=True, use_truncate_repair=False)
    abl_no_ecc = simulate_val_policy(val_records, locked_thresholds, use_chk_bwd=False, use_truncate_repair=True)
    return {
        "locked_domain_thresholds": locked_thresholds,
        "best_policy": best,
        "val_ablation_evidentiality_vs_full": {
            "evidentiality_truncate_repair": best,
            "full_trace_repair": abl_full_rep,
            "no_chk_bwd": abl_no_ecc,
            "macro_gain_evid_vs_full_pp": (best["macro_math_acc"] - abl_full_rep["macro_math_acc"]) * 100.0,
            "macro_gain_ecc_pp": (best["macro_math_acc"] - abl_no_ecc["macro_math_acc"]) * 100.0,
        },
    }

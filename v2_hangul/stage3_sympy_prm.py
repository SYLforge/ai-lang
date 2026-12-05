"""Stage 3 Pillar D: Deterministic SymPy Neuro-Symbolic Step Verifier (NS-PRM).

Extracts `<REG>` algebraic/arithmetic equations from generated Dual-Track traces,
normalizes LaTeX syntax, and verifies each intermediate equation (`simplify(lhs - rhs) == 0`)
on CPU under a strict 100ms per-equation timeout guard.
"""

from __future__ import annotations

import re
import signal
import threading
from dataclasses import dataclass, field
from typing import Any, Sequence

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from v2_hangul.dual_track import ID_REG, ID_Z_END, ID_Z_START

_TRANSFORMS = standard_transformations + (implicit_multiplication_application, convert_xor)

# Cold-import warm-up ONCE at module load so first 100ms timer call never incurs import overhead
_WARM_X = sp.Symbol("_warm_x")
_ = sp.simplify(sp.expand(_WARM_X - _WARM_X))
_ = parse_expr("2*x + 1", transformations=_TRANSFORMS)


@dataclass
class SymPyPRMResult:
    """Process verification output for one generated sequence."""

    r_sym: float
    n_eq: int
    n_ok: int
    n_timeout: int
    verified_token_spans: list[tuple[int, int]] = field(default_factory=list)


def _latex_to_sympy_str(expr: str) -> str:
    s = expr.strip()
    s = s.strip("$").strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\implies", "=").replace("\\to", "=")
    s = s.replace("\\pi", "pi")
    s = s.replace("\\%", "/100").replace("%", "/100")
    s = s.replace("\\$", "")
    s = re.sub(r"\\text\{([^}]*)\}", "", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    for _ in range(4):
        s_new = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        s_new = re.sub(r"\\binom\{([^{}]+)\}\{([^{}]+)\}", r"binomial((\1),(\2))", s_new)
        s_new = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt((\1))", s_new)
        if s_new == s:
            break
        s = s_new
    # Also handle shorthand single-digit \fracXY
    s = re.sub(r"\\frac([0-9a-zA-Z])([0-9a-zA-Z])", r"((\1)/(\2))", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = s.replace("{", "(").replace("}", ")")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _has_math_op(s: str) -> bool:
    return any(op in s for op in ("+", "-", "*", "/", "**", "^", "sqrt", "binomial"))


def _is_bare_number(s: str) -> bool:
    return bool(re.fullmatch(r"[-+]?\(?\d+(?:\.\d+)?\)?", s.replace(" ", "")))


def _is_pure_ident(s: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", s.strip()))


def _too_large_exponent(s: str) -> bool:
    for m in re.finditer(r"(?:\*\*|\^)\s*\(?\s*(-?\d+)", s):
        try:
            if abs(int(m.group(1))) > 50:
                return True
        except ValueError:
            return True
    return False


def _extract_reg_spans(gen_ids: Sequence[int]) -> list[tuple[int, int, list[int]]]:
    """Return list of (start_pos_in_gen, end_pos_in_gen_excl, inner_token_ids) inside <Z>."""
    spans: list[tuple[int, int, list[int]]] = []
    cur_start: int | None = None
    cur_toks: list[int] = []
    for idx, raw_tid in enumerate(gen_ids):
        tid = int(raw_tid)
        if tid == ID_Z_END:
            if cur_start is not None and cur_toks:
                spans.append((cur_start, idx, list(cur_toks)))
            cur_start = None
            cur_toks = []
            break
        if tid == ID_REG:
            if cur_start is not None and cur_toks:
                spans.append((cur_start, idx, list(cur_toks)))
            cur_start = idx
            cur_toks = []
        elif tid >= ID_Z_START:
            if cur_start is not None and cur_toks:
                spans.append((cur_start, idx, list(cur_toks)))
            cur_start = None
            cur_toks = []
        elif cur_start is not None:
            cur_toks.append(tid)
    if cur_start is not None and cur_toks:
        spans.append((cur_start, len(gen_ids), list(cur_toks)))
    return spans


def check_equation_sympy(lhs_str: str, rhs_str: str, timeout_s: float = 0.10) -> tuple[bool, bool]:
    """Verify ``simplify(lhs - rhs) == 0`` with strict ``timeout_s`` timeout.

    Returns ``(is_valid, timed_out)``.
    """
    l_clean = _latex_to_sympy_str(lhs_str)
    r_clean = _latex_to_sympy_str(rhs_str)
    if not l_clean or not r_clean or _too_large_exponent(l_clean) or _too_large_exponent(r_clean):
        return False, False

    use_alarm = threading.current_thread() is threading.main_thread() and timeout_s > 0.0
    old_handler = None

    def _timeout_handler(_signum: int, _frame: Any) -> None:
        raise TimeoutError("SymPy equation check timed out")

    try:
        if use_alarm:
            old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
            signal.setitimer(signal.ITIMER_REAL, float(timeout_s))
        local_ns = {"pi": sp.pi, "sqrt": sp.sqrt, "binomial": sp.binomial, "abs": sp.Abs}
        l_expr = parse_expr(l_clean, local_dict=local_ns, transformations=_TRANSFORMS)
        r_expr = parse_expr(r_clean, local_dict=local_ns, transformations=_TRANSFORMS)
        diff = l_expr - r_expr
        if sp.expand(diff) == 0:
            return True, False
        if not diff.free_symbols:
            try:
                val = complex(diff.evalf())
                if abs(val) <= 1e-6:
                    return True, False
                return False, False
            except Exception:
                pass
        if sp.simplify(diff) == 0:
            return True, False
        return False, False
    except TimeoutError:
        return False, True
    except Exception:
        return False, False
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


def verify_reg_equations_sympy(
    gen_ids: Sequence[int],
    tokenizer: Any,
    timeout_s: float = 0.10,
) -> SymPyPRMResult:
    """Verify all intermediate equations inside ``<REG>`` spans via SymPy NS-PRM."""
    spans = _extract_reg_spans(gen_ids)
    n_eq = 0
    n_ok = 0
    n_timeout = 0
    verified_spans: list[tuple[int, int]] = []

    for s_idx, e_idx, toks in spans:
        txt = tokenizer.decode(toks, skip_special_tokens=True).strip()
        if not txt or txt.lower().startswith("chk:"):
            continue
        # Strip leading semantic label `label: expr` while preserving ratios/expressions after
        if ":" in txt and txt.find(":") <= 28:
            _, expr_part = txt.split(":", 1)
        else:
            expr_part = txt

        span_eq = 0
        span_ok = 0
        for clause in re.split(r"[;\n]+", expr_part):
            cl = clause.strip()
            if "=" not in cl or any(op in cl for op in ("<=", ">=", "!=", "\\equiv")):
                continue
            sides = [p.strip() for p in cl.split("=") if p.strip()]
            if len(sides) < 2:
                continue
            for lhs, rhs in zip(sides[:-1], sides[1:]):
                # Skip simple variable assignment like `apples = 5` unless right/left is compound math
                if (_is_pure_ident(lhs) and _is_bare_number(rhs)) or (
                    _is_pure_ident(rhs) and _is_bare_number(lhs)
                ):
                    continue
                if not (_has_math_op(lhs) or _has_math_op(rhs) or (_is_bare_number(lhs) and _is_bare_number(rhs))):
                    continue
                n_eq += 1
                span_eq += 1
                ok, to = check_equation_sympy(lhs, rhs, timeout_s=timeout_s)
                if ok:
                    n_ok += 1
                    span_ok += 1
                if to:
                    n_timeout += 1

        if span_eq > 0 and span_ok == span_eq:
            verified_spans.append((s_idx, e_idx))

    r_sym = (0.25 * (float(n_ok) / float(n_eq)) * min(1.0, float(n_eq) / 2.0)) if n_eq > 0 else 0.0
    return SymPyPRMResult(
        r_sym=float(r_sym),
        n_eq=n_eq,
        n_ok=n_ok,
        n_timeout=n_timeout,
        verified_token_spans=verified_spans,
    )

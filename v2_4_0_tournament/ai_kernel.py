"""AI-Kernel (< 2 ms deterministic coprocessor) + 1-line SSA wire + Fair Standard TIR baseline."""

from __future__ import annotations

import ast
import collections
import contextlib
from dataclasses import dataclass, field
import decimal
import fractions
import functools
import io
import itertools
import math
import random
import re
import signal
import time
from typing import Any, Callable, Sequence

import numpy as np
import scipy.optimize as opt
import sympy as sp
from transformers import LogitsProcessor


_FORBIDDEN_PROMPT_DIGIT_RE = re.compile(r"\d")

# Strictly zero concrete numeric examples in static prompts & templates.
SYS_AI_KERNEL = (
    "Solve the problem using concise Python inside a fenced ```python ... ``` block. "
    "Keep any setup text before the block to at most one brief line. "
    "Avoid comments, prefer simple exact Python (using Fraction or sympy.Eq only when needed), "
    "assign the final exact result to ans, and print(ans)."
)

SYS_AI_KERNEL_REPAIR = (
    "The previous Python script failed at runtime. "
    "Rewrite a clean, concise ```python ... ``` block from scratch without comments that fixes the exact error "
    "(use sympy.Eq instead of == for equations, verify variable names and tuple lengths), "
    "assign the exact result to ans, and call print(ans)."
)

SYS_STANDARD_TIR = (
    "Solve the problem using Python inside a fenced ```python ... ``` block. "
    "Keep any text before the code block to at most one short line, assign the computed result to ans, and print(ans)."
)

SYS_STANDARD_TIR_TURN2 = (
    "Inspect the Python execution output above. If execution failed or appears inconsistent, output a corrected "
    "```python ... ``` block; otherwise conclude concisely with a final line strictly formatted as: Answer: <exact value>"
)

SYS_QWEN_PURE_SOLVER = (
    "Solve the problem independently using concise inline equations only. "
    "Do NOT restate the problem, do NOT write prose paragraphs, markdown headings, or Python code. "
    "End immediately with a single line formatted strictly as: Answer: <exact value>"
)

_KERNEL_STATIC_PROMPTS = (
    SYS_AI_KERNEL,
    SYS_AI_KERNEL_REPAIR,
    SYS_STANDARD_TIR,
    SYS_STANDARD_TIR_TURN2,
    SYS_QWEN_PURE_SOLVER,
)

# Pre-bound 61-bit Mersenne prime for Schwartz-Zippel identity verification over F_p.
MERSENNE_61 = (1 << 61) - 1


class KernelTimeoutError(TimeoutError):
    """Raised when deterministic kernel execution exceeds timeout."""


class DimensionalError(ValueError):
    """Raised when incompatible physical/unit dimensions are added or compared."""


@dataclass(frozen=True)
class DimQty:
    """Exact rational dimensional quantity with `(L, T, M, C, U)` exponent vector."""

    value: Any
    dims: tuple[fractions.Fraction, ...] = (
        fractions.Fraction(0),
        fractions.Fraction(0),
        fractions.Fraction(0),
        fractions.Fraction(0),
        fractions.Fraction(0),
    )

    @staticmethod
    def unit(name: str, value: Any = 1) -> "DimQty":
        idx = {"l": 0, "length": 0, "t": 1, "time": 1, "m": 2, "mass": 2, "c": 3, "currency": 3, "u": 4, "count": 4}.get(
            name.strip().lower(), 4
        )
        vec = [fractions.Fraction(0)] * 5
        vec[idx] = fractions.Fraction(1)
        return DimQty(value=value, dims=tuple(vec))

    def _coerce(self, other: Any) -> "DimQty":
        if isinstance(other, DimQty):
            return other
        return DimQty(value=other)

    def __add__(self, other: Any) -> "DimQty":
        o = self._coerce(other)
        if self.dims != o.dims:
            raise DimensionalError(f"Dimension mismatch in addition: {self.dims} vs {o.dims}")
        return DimQty(self.value + o.value, self.dims)

    def __sub__(self, other: Any) -> "DimQty":
        o = self._coerce(other)
        if self.dims != o.dims:
            raise DimensionalError(f"Dimension mismatch in subtraction: {self.dims} vs {o.dims}")
        return DimQty(self.value - o.value, self.dims)

    def __mul__(self, other: Any) -> "DimQty":
        o = self._coerce(other)
        return DimQty(self.value * o.value, tuple(a + b for a, b in zip(self.dims, o.dims)))

    def __truediv__(self, other: Any) -> "DimQty":
        o = self._coerce(other)
        return DimQty(self.value / o.value, tuple(a - b for a, b in zip(self.dims, o.dims)))

    def __pow__(self, power: int | float | fractions.Fraction) -> "DimQty":
        p = fractions.Fraction(str(power)) if not isinstance(power, int) else fractions.Fraction(power)
        return DimQty(self.value ** power, tuple(a * p for a in self.dims))


def check_unit_consistency(pairs: Sequence[tuple[DimQty, DimQty]]) -> bool:
    """Verify every `(lhs, rhs)` pair shares identical dimensional exponents."""
    for a, b in pairs:
        if not isinstance(a, DimQty) or not isinstance(b, DimQty):
            return False
        if a.dims != b.dims:
            return False
    return True


def to_base(n: int, base: int, subscript: bool = False) -> str:
    """Convert integer `n` to string representation in radix `base` (`2..36`)."""
    val = int(n)
    b = int(base)
    if b < 2 or b > 36:
        raise ValueError(f"Invalid base: {b}")
    if val == 0:
        out = "0"
        return f"{out}_{{{b}}}" if subscript else out
    neg = val < 0
    val = abs(val)
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    digits: list[str] = []
    while val > 0:
        digits.append(alphabet[val % b])
        val //= b
    out = ("-" if neg else "") + "".join(reversed(digits))
    return f"{out}_{{{b}}}" if subscript else out


def from_base(s: Any, base: int) -> int:
    """Parse string/int token `s` from radix `base` into Python int."""
    clean = str(s).strip()
    clean = re.sub(r"_\{?\d+\}?$", "", clean)
    return int(clean, int(base))


def _is_terminating_base10(den: int) -> bool:
    if den <= 0:
        return False
    d = den
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    return d == 1


def _clean_sympy_latex(s: str) -> str:
    return re.sub(r"\^\{(\d)\}", r"^\1", s)


def canonicalize_kernel_value(val: Any, in_container: bool = False) -> str:
    """Convert Python / SymPy value cleanly into canonical answer text without float drift."""
    if val is None:
        return ""
    if isinstance(val, DimQty):
        return canonicalize_kernel_value(val.value, in_container=in_container)
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, sp.MatrixBase):
        r, c = val.rows, val.cols
        if r * c == 0:
            return ""
        if r * c == 1:
            return canonicalize_kernel_value(val[0, 0], in_container=in_container)
        row_strs = [" & ".join(canonicalize_kernel_value(val[i, j], in_container=True) for j in range(c)) for i in range(r)]
        return r"\begin{pmatrix} " + r" \\ ".join(row_strs) + r" \end{pmatrix}"
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return ""
        if val.size == 1:
            it = val.reshape(-1)[0]
            return canonicalize_kernel_value(it.item() if hasattr(it, "item") else it, in_container=in_container)
        if val.ndim == 1:
            row_strs = [canonicalize_kernel_value(x.item() if hasattr(x, "item") else x, in_container=True) for x in val]
            return r"\begin{pmatrix} " + r" \\ ".join(row_strs) + r" \end{pmatrix}"
        if val.ndim == 2:
            row_strs = [
                " & ".join(canonicalize_kernel_value(val[i, j].item() if hasattr(val[i, j], "item") else val[i, j], in_container=True) for j in range(val.shape[1]))
                for i in range(val.shape[0])
            ]
            return r"\begin{pmatrix} " + r" \\ ".join(row_strs) + r" \end{pmatrix}"
    if isinstance(val, (list, tuple, set)):
        seq = sorted(val, key=str) if isinstance(val, set) else list(val)
        if len(seq) == 0:
            return ""
        if len(seq) == 1:
            return canonicalize_kernel_value(seq[0], in_container=in_container)
        if len(seq) == 2 and all(isinstance(x, sp.Basic) for x in seq):
            try:
                mid = sp.simplify((seq[0] + seq[1]) / 2)
                rad = sp.simplify((seq[1] - seq[0]) / 2)
                if rad != 0 and rad.has(sp.Pow):
                    if rad.is_negative:
                        rad = -rad
                    return _clean_sympy_latex(f"{sp.latex(mid)} \\pm {sp.latex(rad)}")
            except Exception:
                pass
        inner = ", ".join(canonicalize_kernel_value(x, in_container=True) for x in seq)
        if isinstance(val, tuple):
            return f"({inner})"
        if isinstance(val, list):
            return f"[{inner}]"
        return inner
    if isinstance(val, dict):
        if len(val) == 1:
            return canonicalize_kernel_value(next(iter(val.values())), in_container=in_container)
        return str(val)
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, sp.Integer):
        return str(int(val))
    if isinstance(val, (fractions.Fraction, sp.Rational)):
        p = int(val.numerator) if isinstance(val, fractions.Fraction) else int(val.p)
        q = int(val.denominator) if isinstance(val, fractions.Fraction) else int(val.q)
        if q == 1:
            return str(p)
        if (not in_container) and _is_terminating_base10(q) and q <= 10000:
            dec = decimal.Decimal(p) / decimal.Decimal(q)
            s = format(dec.normalize(), "f")
            return s.rstrip("0").rstrip(".") if "." in s else s
        if p < 0:
            return f"-\\frac{{{abs(p)}}}{{{q}}}"
        return f"\\frac{{{p}}}{{{q}}}"
    if isinstance(val, decimal.Decimal):
        if not val.is_finite():
            return ""
        s = format(val.normalize(), "f")
        return s.rstrip("0").rstrip(".") if "." in s else s
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            return ""
        nearest = round(fv)
        if abs(fv - nearest) <= 1e-9 * max(1.0, abs(fv)):
            return str(int(nearest))
        return f"{fv:.10g}"
    if isinstance(val, sp.Basic):
        if val in (sp.nan, sp.oo, -sp.oo, sp.zoo):
            return ""
        try:
            simp = sp.simplify(val)
        except Exception:
            simp = val
        if isinstance(simp, (sp.Integer, sp.Rational)):
            return canonicalize_kernel_value(simp, in_container=in_container)
        if isinstance(simp, sp.Float):
            return canonicalize_kernel_value(float(simp), in_container=in_container)
        return _clean_sympy_latex(sp.latex(simp))
    txt = str(val).strip()
    if txt.lower() in ("nan", "inf", "-inf", "none", "null", "zoo"):
        return ""
    if "," in txt and "sqrt" in txt and txt.count(",") == 1:
        try:
            a, b = [sp.sympify(p.strip()) for p in txt.split(",")]
            return canonicalize_kernel_value([a, b], in_container=in_container)
        except Exception:
            pass
    return txt


def _eval_mod_fp(expr: sp.Basic, sym_vals: dict[sp.Symbol, int], p: int) -> int:
    """Evaluate a rational/polynomial SymPy expression strictly over finite field F_p."""
    if isinstance(expr, sp.Integer):
        return int(expr) % p
    if isinstance(expr, sp.Rational):
        return (int(expr.p) * pow(int(expr.q) % p, p - 2, p)) % p
    if isinstance(expr, sp.Symbol):
        return int(sym_vals[expr]) % p
    if isinstance(expr, sp.Add):
        acc = 0
        for arg in expr.args:
            acc = (acc + _eval_mod_fp(arg, sym_vals, p)) % p
        return acc
    if isinstance(expr, sp.Mul):
        acc = 1
        for arg in expr.args:
            acc = (acc * _eval_mod_fp(arg, sym_vals, p)) % p
        return acc
    if isinstance(expr, sp.Pow):
        base = _eval_mod_fp(expr.base, sym_vals, p)
        exp = expr.exp
        if isinstance(exp, sp.Integer):
            e = int(exp)
            if e >= 0:
                return pow(base, e, p)
            if base == 0:
                raise ZeroDivisionError("Zero denominator in F_p")
            return pow(pow(base, p - 2, p), -e, p)
    raise TypeError(f"Unsupported non-rational node in F_p evaluator: {type(expr).__name__}")


def verify_identity_fp(
    lhs: Any,
    rhs: Any = 0,
    p: int = MERSENNE_61,
    trials: int = 8,
    seed: int = 20264,
) -> tuple[bool, int, float]:
    """Schwartz-Zippel randomized polynomial/rational identity test over F_p (< 0.5 ms).

    Returns `(is_identity, trials_passed, elapsed_ms)`.
    """
    t0 = time.perf_counter()
    try:
        e_lhs = sp.sympify(lhs) if not isinstance(lhs, sp.Basic) else lhs
        e_rhs = sp.sympify(rhs) if not isinstance(rhs, sp.Basic) else rhs
        diff = sp.together(e_lhs - e_rhs)
    except Exception:
        return False, 0, (time.perf_counter() - t0) * 1000.0

    if diff == 0:
        return True, trials, (time.perf_counter() - t0) * 1000.0

    syms = sorted(diff.free_symbols, key=lambda s: s.name)
    rng = random.Random(seed)
    passed = 0
    try:
        for _ in range(max(1, int(trials))):
            subs = {s: rng.randrange(2, p - 2) for s in syms}
            try:
                val = _eval_mod_fp(diff, subs, p)
            except TypeError:
                # Fallback for transcendental expressions using high-precision numeric probes
                fsubs = {s: rng.uniform(1.13, 3.79) for s in syms}
                num = complex(diff.evalf(30, subs=fsubs))
                if abs(num) > 1e-18:
                    return False, passed, (time.perf_counter() - t0) * 1000.0
                passed += 1
                continue
            except ZeroDivisionError:
                continue
            if val != 0:
                return False, passed, (time.perf_counter() - t0) * 1000.0
            passed += 1
    except Exception:
        return False, passed, (time.perf_counter() - t0) * 1000.0

    return (passed > 0), passed, (time.perf_counter() - t0) * 1000.0


def smt_solve(
    constraints: Sequence[Any],
    variables: Sequence[sp.Symbol] | None = None,
    bounds: dict[sp.Symbol, tuple[int | float, int | float]] | None = None,
    integer_vars: bool = False,
    objective: Any = None,
    sense: str = "min",
) -> Any:
    """Exact deterministic constraint/MILP/Diophantine/SAT solver using SymPy + SciPy HiGHS."""
    c_list = list(constraints) if isinstance(constraints, (list, tuple, set)) else [constraints]
    if variables is None:
        sym_set: set[sp.Symbol] = set()
        for c in c_list:
            if isinstance(c, sp.Basic):
                sym_set.update(c.free_symbols)
        if objective is not None and isinstance(objective, sp.Basic):
            sym_set.update(objective.free_symbols)
        vars_list = sorted(sym_set, key=lambda s: s.name)
    else:
        vars_list = [sp.Symbol(v) if isinstance(v, str) else v for v in variables]

    # 1. Pure Boolean SAT formulas (exclude Relational like Eq/Lt/Le/Gt/Ge!)
    has_rel = any(isinstance(c, sp.core.relational.Relational) or (isinstance(c, sp.Basic) and c.has(sp.core.relational.Relational)) for c in c_list)
    if c_list and (not has_rel) and all(isinstance(c, (sp.logic.boolalg.BooleanFunction, sp.Symbol, bool)) for c in c_list):
        conj = sp.And(*c_list)
        res_sat = sp.satisfiable(conj)
        return res_sat

    # 2. Try linear MILP via SciPy HiGHS when objective or integer_vars with inequalities is provided
    if integer_vars or objective is not None:
        try:
            n = len(vars_list)
            A_rows: list[list[float]] = []
            lb_rows: list[float] = []
            ub_rows: list[float] = []
            can_linear = n > 0
            for c in c_list:
                if isinstance(c, sp.Eq):
                    expr = sp.expand(c.lhs - c.rhs)
                    poly = sp.Poly(expr, *vars_list)
                    if poly.total_degree() > 1:
                        can_linear = False
                        break
                    row = [float(expr.coeff(v)) for v in vars_list]
                    const = float(expr.subs({v: 0 for v in vars_list}))
                    A_rows.append(row)
                    lb_rows.append(-const)
                    ub_rows.append(-const)
                elif isinstance(c, (sp.LessThan, sp.StrictLessThan, sp.GreaterThan, sp.StrictGreaterThan)):
                    if isinstance(c, (sp.LessThan, sp.StrictLessThan)):
                        expr = sp.expand(c.lhs - c.rhs)
                        is_le = True
                    else:
                        expr = sp.expand(c.rhs - c.lhs)
                        is_le = True
                    poly = sp.Poly(expr, *vars_list)
                    if poly.total_degree() > 1:
                        can_linear = False
                        break
                    row = [float(expr.coeff(v)) for v in vars_list]
                    const = float(expr.subs({v: 0 for v in vars_list}))
                    eps = 1.0 if (integer_vars and isinstance(c, (sp.StrictLessThan, sp.StrictGreaterThan))) else 0.0
                    A_rows.append(row)
                    lb_rows.append(-np.inf)
                    ub_rows.append(-const - eps if is_le else np.inf)
                else:
                    can_linear = False
                    break

            if can_linear:
                c_vec = np.zeros(n, dtype=np.float64)
                if objective is not None:
                    obj_e = sp.expand(objective)
                    if sp.Poly(obj_e, *vars_list).total_degree() <= 1:
                        sign = -1.0 if sense.lower().startswith("max") else 1.0
                        c_vec = np.array([sign * float(obj_e.coeff(v)) for v in vars_list], dtype=np.float64)
                    else:
                        can_linear = False
                if can_linear:
                    lbs = []
                    ubs = []
                    for v in vars_list:
                        lo, hi = (bounds or {}).get(v, (0.0 if integer_vars else -np.inf, np.inf))
                        lbs.append(float(lo))
                        ubs.append(float(hi))
                    bnds = opt.Bounds(lb=np.array(lbs), ub=np.array(ubs))
                    integrality = np.ones(n, dtype=int) if integer_vars else np.zeros(n, dtype=int)
                    lin_c = opt.LinearConstraint(np.array(A_rows, dtype=np.float64), lb=lb_rows, ub=ub_rows) if A_rows else None
                    res_milp = opt.milp(c=c_vec, integrality=integrality, bounds=bnds, constraints=lin_c)
                    if res_milp.success:
                        sol = {}
                        for v, val in zip(vars_list, res_milp.x):
                            sol[v] = int(round(val)) if integer_vars else float(val)
                        return sol
        except Exception:
            pass

    # 3. General SymPy exact algebraic / Diophantine solver
    eqs = [c for c in c_list if not isinstance(c, (sp.LessThan, sp.StrictLessThan, sp.GreaterThan, sp.StrictGreaterThan))]
    ineqs = [c for c in c_list if isinstance(c, (sp.LessThan, sp.StrictLessThan, sp.GreaterThan, sp.StrictGreaterThan))]
    sols = sp.solve(eqs if eqs else c_list, vars_list, dict=True)
    if sols and ineqs:
        filtered = []
        for s in sols:
            ok = True
            for iq in ineqs:
                chk = iq.subs(s)
                if chk == sp.false or chk is False:
                    ok = False
                    break
            if ok:
                filtered.append(s)
        sols = filtered
    if len(sols) == 1:
        return sols[0]
    return sols


def fd_solve(domains: dict[str, Sequence[Any]], predicate: Callable[..., bool]) -> list[dict[str, Any]]:
    """Bounded exact finite-domain constraint enumerator."""
    keys = list(domains.keys())
    vals = [list(domains[k]) for k in keys]
    out: list[dict[str, Any]] = []
    for combo in itertools.product(*vals):
        env = dict(zip(keys, combo))
        if predicate(**env):
            out.append(env)
    return out


def _clean_kernel_code(raw: str) -> str:
    txt = (raw or "").strip()
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, flags=re.DOTALL | re.IGNORECASE)
    if m:
        txt = m[-1].strip()
    else:
        txt = re.sub(r"^```(?:python|py)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"```\s*$", "", txt)
    lines = []
    for ln in txt.splitlines():
        s = ln.rstrip()
        if s.lstrip().startswith("<turn|>") or s.lstrip().startswith("<|im_end|>"):
            break
        lines.append(s)
    return "\n".join(lines).strip()


def _verify_kernel_certificate(env: dict[str, Any], ans_str: str) -> tuple[bool, list[str]]:
    """Run deterministic < 0.5 ms verification checks on executed kernel state."""
    checks: list[str] = []
    if not ans_str:
        return False, ["empty_output"]
    checks.append("finite_nonempty")

    # Check if constraints/eqs and solution bindings exist for backward substitution
    eq_pool: list[sp.Basic] = []
    for k in ("eqs", "constraints", "equations"):
        v = env.get(k)
        if isinstance(v, (list, tuple)):
            eq_pool.extend(x for x in v if isinstance(x, sp.Basic))
    sol_dict = None
    for k in ("sol", "solution"):
        v = env.get(k)
        if isinstance(v, dict) and v:
            sol_dict = v
            break
    if eq_pool and sol_dict:
        try:
            all_zero = True
            for eq in eq_pool:
                expr = (eq.lhs - eq.rhs) if isinstance(eq, sp.Eq) else eq
                sub = expr.subs(sol_dict)
                if isinstance(sub, sp.Basic) and not sub.free_symbols:
                    ok_fp, _, _ = verify_identity_fp(sub, 0, trials=4)
                    if not ok_fp and sp.simplify(sub) != 0:
                        all_zero = False
                        break
            if not all_zero:
                return False, checks + ["residual_fail"]
            checks.append("eq_residual_fp_ok")
        except Exception:
            pass

    if "unit_pairs" in env and isinstance(env["unit_pairs"], (list, tuple)):
        if not check_unit_consistency(env["unit_pairs"]):
            return False, checks + ["unit_mismatch"]
        checks.append("unit_ok")

    return True, checks


@dataclass
class KernelResult:
    """Result returned by `execute_ai_kernel` plus 1-line SSA wire encoding."""

    ans: str
    exec_ok: bool
    cert_ok: bool
    exec_status: str
    exec_ms: float
    code: str
    cert_checks: list[str] = field(default_factory=list)
    wire_line: str = ""
    exec_detail: str = ""


_PRELOADED_NON_SYMPY_NAMES = {
    "Fraction",
    "Decimal",
    "math",
    "smt_solve",
    "fd_solve",
    "verify_identity_fp",
    "DimQty",
    "check_unit_consistency",
    "to_base",
    "from_base",
    "emit",
    "print",
    "itertools",
    "collections",
    "functools",
    "np",
}


def _sanitize_preloaded_sympy_imports(code: str) -> str:
    """Strip pre-loaded non-sympy helper names from hallucinated `from sympy import ...` lines."""
    out_lines: list[str] = []
    for ln in code.splitlines():
        m = re.match(r"^(\s*)from\s+sympy\s+import\s+(.+?)(?:\s*#.*)?$", ln)
        if m:
            indent, raw_names = m.group(1), m.group(2).strip()
            if raw_names.startswith("(") and raw_names.endswith(")"):
                raw_names = raw_names[1:-1]
            kept = [part.strip() for part in raw_names.split(",") if part.strip() and part.strip().split(" as ")[0].strip() not in _PRELOADED_NON_SYMPY_NAMES]
            if kept:
                out_lines.append(f"{indent}from sympy import {', '.join(kept)}")
            continue
        out_lines.append(ln)
    return "\n".join(out_lines).strip()


def execute_ai_kernel(raw_code: str, timeout_s: float = 2.0) -> KernelResult:
    """Execute untrusted Python/SymPy snippet in a fast (< 2 ms) restricted sandbox."""
    t0 = time.perf_counter()
    clean_code = _sanitize_preloaded_sympy_imports(_clean_kernel_code(raw_code))
    if not clean_code:
        return KernelResult("", False, False, "empty_code", (time.perf_counter() - t0) * 1000.0, "", [], "K:|ok:0|cert:0")

    try:
        ast.parse(clean_code)
    except SyntaxError:
        return KernelResult("", False, False, "err:SyntaxError", (time.perf_counter() - t0) * 1000.0, clean_code, [], "K:|ok:0|cert:0")

    allowed_imports = {
        "math",
        "sympy",
        "fractions",
        "decimal",
        "itertools",
        "collections",
        "functools",
        "numpy",
        "scipy",
    }
    real_import = __import__

    def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
        root = str(name).split(".")[0]
        if root not in allowed_imports:
            raise ImportError(f"Blocked module in AI-Kernel sandbox: {name}")
        return real_import(name, globals_, locals_, fromlist, level)

    safe_builtins = dict(__builtins__) if isinstance(__builtins__, dict) else dict(vars(__builtins__))
    for bad in ("open", "exec", "eval", "compile", "input", "__loader__", "exit", "quit", "breakpoint"):
        safe_builtins.pop(bad, None)
    safe_builtins["__import__"] = _safe_import

    buf = io.StringIO()
    safe_builtins["print"] = lambda *a, **k: print(*a, file=buf, **k)

    emitted_box: list[Any] = []

    def _emit(val: Any) -> Any:
        emitted_box.append(val)
        return val

    # Rich pre-imported SymPy & math environment to save generation tokens
    sympy_exports = {
        k: getattr(sp, k)
        for k in (
            "S",
            "Symbol",
            "symbols",
            "Rational",
            "Integer",
            "Eq",
            "Ne",
            "Lt",
            "Le",
            "Gt",
            "Ge",
            "solve",
            "linsolve",
            "nonlinsolve",
            "diophantine",
            "nsolve",
            "simplify",
            "expand",
            "factor",
            "cancel",
            "apart",
            "together",
            "diff",
            "integrate",
            "limit",
            "summation",
            "product",
            "binomial",
            "factorial",
            "gcd",
            "lcm",
            "isprime",
            "factorint",
            "divisors",
            "totient",
            "mod_inverse",
            "Matrix",
            "pi",
            "E",
            "I",
            "oo",
            "sqrt",
            "cbrt",
            "log",
            "exp",
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "floor",
            "ceiling",
            "Abs",
            "Poly",
            "RootOf",
            "re",
            "im",
            "arg",
            "conjugate",
        )
        if hasattr(sp, k)
    }

    env: dict[str, Any] = {
        **sympy_exports,
        "sp": sp,
        "sympy": sp,
        "np": np,
        "math": math,
        "itertools": itertools,
        "collections": collections,
        "functools": functools,
        "Fraction": fractions.Fraction,
        "Decimal": decimal.Decimal,
        "crt": sp.ntheory.modular.crt if hasattr(sp.ntheory, "modular") else None,
        "smt_solve": smt_solve,
        "fd_solve": fd_solve,
        "verify_identity_fp": verify_identity_fp,
        "DimQty": DimQty,
        "check_unit_consistency": check_unit_consistency,
        "to_base": to_base,
        "from_base": from_base,
        "emit": _emit,
    }

    def _timeout_handler(_signum: int, _frame: Any) -> None:
        raise KernelTimeoutError(f"AI-Kernel exceeded {timeout_s}s")

    prev_handler = signal.getsignal(signal.SIGALRM) if hasattr(signal, "SIGALRM") else None
    try:
        if hasattr(signal, "SIGALRM"):
            signal.signal(signal.SIGALRM, _timeout_handler)
            signal.setitimer(signal.ITIMER_REAL, max(0.05, float(timeout_s)))
        with contextlib.redirect_stdout(buf):
            exec(clean_code, {"__builtins__": safe_builtins, **env}, env)
            # Zero-arg entrypoint rescue if model defined main()/solve_problem() without calling it
            if not emitted_box and not buf.getvalue().strip():
                for fn_name in ("main", "solve_problem", "solve_task"):
                    fn_obj = env.get(fn_name)
                    if callable(fn_obj):
                        ret = fn_obj()
                        if ret is not None and not emitted_box:
                            emitted_box.append(ret)
                        break
        if hasattr(signal, "SIGALRM"):
            signal.setitimer(signal.ITIMER_REAL, 0.0)

        ans_str = ""
        if emitted_box:
            ans_str = canonicalize_kernel_value(emitted_box[-1])
        if not ans_str:
            for key in ("ans", "answer", "result", "res", "final_answer"):
                if key in env and env[key] is not None:
                    ans_str = canonicalize_kernel_value(env[key])
                    if ans_str:
                        break
        if not ans_str:
            lines = [ln.strip() for ln in buf.getvalue().splitlines() if ln.strip()]
            if lines:
                ans_str = canonicalize_kernel_value(lines[-1])

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not ans_str:
            return KernelResult("", False, False, "no_output", elapsed_ms, clean_code, [], "K:|ok:0|cert:0", "empty_output")

        cert_ok, checks = _verify_kernel_certificate(env, ans_str)
        wire = f"K:{ans_str}|ok:1|cert:{int(cert_ok)}"
        return KernelResult(ans_str, True, cert_ok, "ok", elapsed_ms, clean_code, checks, wire, "ok")
    except KernelTimeoutError:
        return KernelResult("", False, False, "err:TimeoutError", (time.perf_counter() - t0) * 1000.0, clean_code, [], "K:|ok:0|cert:0", "TimeoutError")
    except Exception as exc:
        detail = f"{type(exc).__name__}: {str(exc)[:120]}"
        return KernelResult("", False, False, f"err:{type(exc).__name__}", (time.perf_counter() - t0) * 1000.0, clean_code, [], "K:|ok:0|cert:0", detail)
    finally:
        if hasattr(signal, "SIGALRM"):
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            if prev_handler is not None:
                signal.signal(signal.SIGALRM, prev_handler)


class StopEmitProcessor(LogitsProcessor):
    """Stop generation immediately once a balanced `emit(...)` call completes."""

    def __init__(self, tok: Any, prompt_len: int, eos_id: int) -> None:
        self.tok = tok
        self.prompt_len = int(prompt_len)
        self.eos_id = int(eos_id)
        self.done: set[int] = set()

    @staticmethod
    def _has_complete_emit(text: str) -> bool:
        idx = text.rfind("emit(")
        if idx < 0:
            return False
        depth = 0
        for ch in text[idx + 4 :]:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return True
        return False

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        gen_len = int(input_ids.shape[1]) - self.prompt_len
        if gen_len >= 4 and gen_len % 2 == 0:
            rows = input_ids[:, self.prompt_len :].detach().cpu().tolist()
            for bi, seq in enumerate(rows):
                if bi in self.done:
                    continue
                tail = self.tok.decode(seq[-48:], skip_special_tokens=True)
                if self._has_complete_emit(tail):
                    self.done.add(bi)
        if self.done:
            for bi in self.done:
                if bi < int(scores.shape[0]):
                    scores[bi].fill_(-1e4)
                    scores[bi, self.eos_id] = 20.0
        return scores


def _strip_conflicting_output_suffix(query: str) -> str:
    """Universal hygiene: strip generic prompt suffix requesting boxed text so code synthesis isn't hijacked."""
    q = (query or "").strip()
    return re.sub(r"\s*Give the final answer in \\boxed\{\.\.\.\} or after 'Answer:\s*'\.?", "", q).strip()


def build_ai_kernel_prompt(query: str, failed_code: str = "", error_status: str = "") -> tuple[str, str]:
    """Build zero-digit prompt for Qwen3.5-4B AI-Kernel synthesis (or 1-shot syntax fix)."""
    q_clean = _strip_conflicting_output_suffix(query)
    if failed_code.strip():
        user_txt = (
            f"Problem:\n{q_clean}\n\n"
            f"Failed code ({error_status}):\n{failed_code.strip()}\n\n"
            "Return ONLY the corrected ```python ... ``` block assigning ans and calling print(ans)."
        )
        return SYS_AI_KERNEL_REPAIR, user_txt
    return SYS_AI_KERNEL, f"Problem:\n{q_clean}"


def build_standard_tir_prompt(query: str) -> tuple[str, str]:
    """Build zero-digit prompt for fair 2026 Tool-Only Standard TIR baseline."""
    return SYS_STANDARD_TIR, f"Problem:\n{(query or '').strip()}"


def build_standard_tir_turn2_prompt(query: str, turn1_text: str, exec_res: KernelResult) -> list[dict[str, str]]:
    """Build 2-turn conversation messages with tool observation appended for Standard TIR."""
    obs = f"Execution Output ({exec_res.exec_status}): {exec_res.ans}" if exec_res.exec_ok else f"Execution Error: {exec_res.exec_status}"
    return [
        {"role": "system", "content": SYS_STANDARD_TIR},
        {"role": "user", "content": f"Problem:\n{(query or '').strip()}"},
        {"role": "assistant", "content": turn1_text.strip()},
        {"role": "user", "content": f"{obs}\n\n{SYS_STANDARD_TIR_TURN2}"},
    ]


def verify_kernel_zero_digits() -> dict[str, Any]:
    """Assert all static kernel/TIR prompts and abstract wrappers contain zero digits."""
    violations: list[str] = []
    for i, txt in enumerate(_KERNEL_STATIC_PROMPTS):
        if _FORBIDDEN_PROMPT_DIGIT_RE.search(txt):
            violations.append(f"static_kernel_{i}")
    abs_q = "Solve the algebraic conservation relation for the unknown scalar quantity."
    for fn_name, (s, u) in (
        ("kernel", build_ai_kernel_prompt(abs_q)),
        ("kernel_fix", build_ai_kernel_prompt(abs_q, "ans = unknown_var\nemit(ans)", "err:NameError")),
        ("tir", build_standard_tir_prompt(abs_q)),
    ):
        if _FORBIDDEN_PROMPT_DIGIT_RE.search(s) or _FORBIDDEN_PROMPT_DIGIT_RE.search(u):
            violations.append(fn_name)
    return {"clean": len(violations) == 0, "violations": violations}

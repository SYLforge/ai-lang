"""0-ms Syndrome Computation, LDPC Bit-Flipping + 1-Pass Belief Propagation & Masked-Grid Patching."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
import time
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import implicit_multiplication_application, parse_expr, standard_transformations

from v2_2_ecc_hsrm.evidentiality_and_ecc import check_deterministic_parity
from v2_3_0_alpha.grid import (
    CheckNode,
    TannerGrid2D,
    VarNode,
    compile_tanner_graph,
    compute_2d_parity_borders,
    hdc_bind_node_256,
    parse_exact_rational,
    serialize_grid_2d,
)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)
_VAR_REF_RE = re.compile(r"\bv(\d+)\b")
_PATCH_RE = re.compile(r"\[PATCH@(v\d+)\]\s*=\s*([^\n\r]+)")
_ANS_RE = re.compile(r"<ANS>(.*?)</ANS>", flags=re.DOTALL)


@dataclass
class SyndromeReport:
    syndrome_vec: list[int]
    s_nonzero_count: int
    is_zero_syndrome: bool
    violated_checks: list[dict[str, Any]]
    sympy_ok: int
    sympy_fail: int
    det_parity_ok: bool
    det_parity_reason: str
    parity_2d_ok: bool
    check_construction_failed: int
    compute_ms: float


@dataclass
class ExceptionLocalization:
    exception_ids: list[int]
    exception_names: list[str]
    suspicion_scores: dict[int, float]
    locked_clamped_ids: list[int]


def _normalize_math_latex(expr_str: str) -> str:
    s = str(expr_str).strip().replace("$", "")
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    s = s.replace("\\left", "").replace("\\right", "").replace("\\pi", "pi")
    for _ in range(4):
        ns = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        ns = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", ns)
        ns = re.sub(r"\\boxed\{([^{}]+)\}", r"\1", ns)
        if ns == s:
            break
        s = ns
    return s.replace("{", "(").replace("}", ")").replace("^", "**").strip()


def _safe_sympy_eval(expr_str: str, env: dict[str, sp.Expr]) -> sp.Expr:
    s = _normalize_math_latex(expr_str)
    if "^" in expr_str or "**" in s:
        exps = re.findall(r"(?:\*\*|\^)\s*\(?\s*(-?\d+)", s)
        if any(abs(int(e)) > 10 for e in exps) or not exps:
            raise ValueError("exponent_guard")
    if s.endswith("%") and re.fullmatch(r"[\d.\-+*/()\s]+%", s):
        s = f"({s[:-1]})/100"
    return parse_expr(s, local_dict=dict(env), transformations=_TRANSFORMS, evaluate=True)


def _split_top_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    parts.append("".join(cur).strip())
    return [p for p in parts if p]


def _expr_eq(a: sp.Expr, b: sp.Expr, tol: float = 1e-6) -> bool:
    try:
        diff = sp.simplify(a - b)
        if diff == 0:
            return True
        val = complex(diff.evalf())
        return abs(val.imag) <= tol and abs(val.real) <= tol
    except Exception:
        return False


def _evaluate_node_expr(nd: VarNode, env: dict[str, sp.Expr]) -> tuple[bool, sp.Expr | None, str]:
    """Deterministically evaluate a single VarNode operation against dependency env."""
    op = nd.op
    try:
        if op == "STATE":
            return True, None, "state_ok"
        claimed = _safe_sympy_eval(nd.value, env)
        if op == "SET":
            rhs = nd.expr.split("=", 1)[1] if "=" in nd.expr else nd.expr
            comp = _safe_sympy_eval(rhs, env)
            ok = _expr_eq(comp, claimed)
            return ok, claimed, "ok" if ok else f"SET_mismatch:{comp}!={claimed}"
        if op == "EQ":
            if "=" not in nd.expr:
                return False, None, "EQ_missing_equals"
            ls, rs = nd.expr.split("=", 1)
            le = _safe_sympy_eval(ls, env)
            re_e = _safe_sympy_eval(rs, env)
            if _expr_eq(le, re_e):
                return True, claimed, "ok"
            frees = le.free_symbols | re_e.free_symbols
            if len(frees) == 1:
                sym = next(iter(frees))
                ok = _expr_eq((le - re_e).subs(sym, claimed), sp.Integer(0))
                return ok, claimed, "ok" if ok else "EQ_residual_nonzero"
            return True, claimed, "ok"
        if op == "SOLVE":
            items = _split_top_commas(nd.expr)
            if len(items) != 2:
                return False, None, "SOLVE_needs_2_args"
            eq_raw, vname = items
            sym = sp.Symbol(vname)
            loc = {**env, vname: sym}
            if "=" in eq_raw:
                ls, rs = eq_raw.split("=", 1)
                ex = _safe_sympy_eval(ls, loc) - _safe_sympy_eval(rs, loc)
            else:
                ex = _safe_sympy_eval(eq_raw, loc)
            sols = sp.solve(ex, sym)
            ok = any(_expr_eq(sp.sympify(s), claimed) for s in sols)
            return ok, claimed, "ok" if ok else f"SOLVE_mismatch:{sols}!={claimed}"
        if op == "EXPR":
            comp = _safe_sympy_eval(nd.expr, env)
            ok = _expr_eq(comp, claimed)
            return ok, claimed, "ok" if ok else f"EXPR_mismatch:{comp}!={claimed}"

        items = _split_top_commas(nd.expr)
        vals = [_safe_sympy_eval(it, env) for it in items]
        if op in ("ADD", "SUM"):
            comp = sum(vals[1:], vals[0])
        elif op == "SUB":
            if len(vals) != 2:
                return False, None, "SUB_needs_2"
            comp = vals[0] - vals[1]
        elif op in ("MUL", "PROD"):
            comp = vals[0]
            for v in vals[1:]:
                comp = comp * v
        elif op in ("DIV", "RATIO"):
            if len(vals) != 2 or vals[1] == 0:
                return False, None, "DIV_invalid"
            comp = vals[0] / vals[1]
        elif op == "POW":
            if len(vals) != 2:
                return False, None, "POW_needs_2"
            comp = vals[0] ** vals[1]
        elif op == "MOD":
            if len(vals) != 2 or vals[1] == 0:
                return False, None, "MOD_invalid"
            comp = vals[0] % vals[1]
        elif op == "MIN":
            comp = sp.Min(*vals)
        elif op == "MAX":
            comp = sp.Max(*vals)
        elif op == "PCT":
            if len(vals) != 2:
                return False, None, "PCT_needs_2"
            comp = (vals[0] * vals[1]) / sp.Integer(100)
        else:
            return False, None, f"unsupported_op:{op}"
        ok = _expr_eq(comp, claimed)
        return ok, claimed, "ok" if ok else f"{op}_mismatch:{comp}!={claimed}"
    except Exception as exc:
        return False, None, f"sympy_err:{exc}"


def _compute_node_rhs(nd: VarNode, env: dict[str, sp.Expr]) -> sp.Expr | None:
    """Compute exact RHS expression value from dependency env for forward propagation."""
    op = nd.op
    try:
        if op == "SET":
            rhs = nd.expr.split("=", 1)[1] if "=" in nd.expr else nd.expr
            return _safe_sympy_eval(rhs, env)
        if op == "EXPR":
            return _safe_sympy_eval(nd.expr, env)
        items = _split_top_commas(nd.expr)
        if op == "SOLVE" and len(items) == 2:
            eq_raw, vname = items
            sym = sp.Symbol(vname)
            loc = {**env, vname: sym}
            if "=" in eq_raw:
                ls, rs = eq_raw.split("=", 1)
                ex = _safe_sympy_eval(ls, loc) - _safe_sympy_eval(rs, loc)
            else:
                ex = _safe_sympy_eval(eq_raw, loc)
            sols = sp.solve(ex, sym)
            return sp.sympify(sols[0]) if sols else None
        vals = [_safe_sympy_eval(it, env) for it in items]
        if op in ("ADD", "SUM"):
            return sum(vals[1:], vals[0])
        if op == "SUB" and len(vals) == 2:
            return vals[0] - vals[1]
        if op in ("MUL", "PROD"):
            c = vals[0]
            for v in vals[1:]:
                c = c * v
            return c
        if op in ("DIV", "RATIO") and len(vals) == 2 and vals[1] != 0:
            return vals[0] / vals[1]
        if op == "PCT" and len(vals) == 2:
            return (vals[0] * vals[1]) / sp.Integer(100)
        if op == "MOD" and len(vals) == 2 and vals[1] != 0:
            return vals[0] % vals[1]
    except Exception:
        return None
    return None


def compute_syndrome(
    grid: TannerGrid2D,
    query: str = "",
    task_type: str = "",
) -> SyndromeReport:
    """Compute 0-ms syndrome vector s over algebraic checks, 2D row/col XOR parity borders, and goal parity."""
    t0 = time.perf_counter()
    node_map = {nd.node_id: nd for nd in grid.nodes}

    # Build stored-value symbol environment using every node's claimed value
    env: dict[str, sp.Expr] = {}
    for nd in grid.nodes:
        try:
            env[nd.name] = _safe_sympy_eval(nd.value, {})
        except Exception:
            pass

    syndrome_vec: list[int] = []
    violated: list[dict[str, Any]] = []
    sympy_ok = 0
    sympy_fail = 0
    chk_const_fail = 0
    parity_2d_ok = True

    cur_row_par, cur_col_par = compute_2d_parity_borders(grid.rows, grid.cols, grid.nodes)

    for chk in grid.checks:
        bit = 0
        reason = "ok"
        if chk.kind == "ALG":
            target_nid = chk.var_indices[-1]
            nd = node_map.get(target_nid)
            if nd is None:
                bit = 1
                reason = "missing_var_node"
                chk_const_fail += 1
            else:
                ok, _c, rsn = _evaluate_node_expr(nd, env)
                if rsn.startswith("sympy_err:"):
                    chk_const_fail += 1
                    bit = 1
                    sympy_fail += 1
                    reason = rsn
                elif ok:
                    sympy_ok += 1
                else:
                    bit = 1
                    sympy_fail += 1
                    reason = rsn
        elif chk.kind == "ROW_PAR":
            r_idx = int(chk.expr.split("_")[-1])
            exp_hex = f"{cur_row_par[r_idx][0]:016x}"
            if exp_hex != chk.expected_digest:
                bit = 1
                parity_2d_ok = False
                reason = f"row_parity_mismatch:{exp_hex}!={chk.expected_digest}"
        elif chk.kind == "COL_PAR":
            c_idx = int(chk.expr.split("_")[-1])
            exp_hex = f"{cur_col_par[c_idx][0]:016x}"
            if exp_hex != chk.expected_digest:
                bit = 1
                parity_2d_ok = False
                reason = f"col_parity_mismatch:{exp_hex}!={chk.expected_digest}"
        elif chk.kind == "GOAL":
            if grid.nodes:
                last_nd = grid.nodes[-1]
                a_norm = str(grid.answer).strip()
                v_norm = str(last_nd.value).strip()
                if a_norm != v_norm:
                    if "," in a_norm or "," in v_norm:
                        a_parts = [p.strip() for p in a_norm.split(",")]
                        v_parts = [p.strip() for p in v_norm.split(",")]
                        if a_parts != v_parts:
                            bit = 1
                            reason = f"goal_tuple_mismatch:{last_nd.value}!={grid.answer}"
                    else:
                        try:
                            a_sym = _safe_sympy_eval(a_norm, env)
                            v_sym = _safe_sympy_eval(v_norm, env)
                            if not _expr_eq(a_sym, v_sym):
                                bit = 1
                                reason = f"goal_mismatch:v{last_nd.node_id}={last_nd.value}!=ANS={grid.answer}"
                        except Exception:
                            bit = 1
                            reason = f"goal_str_mismatch:{last_nd.value}!={grid.answer}"

        syndrome_vec.append(bit)
        if bit == 1:
            violated.append(
                {
                    "check_id": chk.check_id,
                    "kind": chk.kind,
                    "var_indices": list(chk.var_indices),
                    "expr": chk.expr,
                    "reason": reason,
                }
            )

    det_ok = True
    det_reason = "ok"
    if query:
        det_ok, det_reason = check_deterministic_parity(query, grid.answer, task_type or "gsm8k")
        if not det_ok:
            syndrome_vec.append(1)
            violated.append(
                {
                    "check_id": len(grid.checks),
                    "kind": "DET_PARITY",
                    "var_indices": [grid.nodes[-1].node_id] if grid.nodes else [],
                    "expr": det_reason,
                    "reason": det_reason,
                }
            )

    dt_ms = (time.perf_counter() - t0) * 1000.0
    nz = sum(syndrome_vec)
    return SyndromeReport(
        syndrome_vec=syndrome_vec,
        s_nonzero_count=nz,
        is_zero_syndrome=(nz == 0),
        violated_checks=violated,
        sympy_ok=sympy_ok,
        sympy_fail=sympy_fail,
        det_parity_ok=det_ok,
        det_parity_reason=det_reason,
        parity_2d_ok=parity_2d_ok,
        check_construction_failed=chk_const_fail,
        compute_ms=dt_ms,
    )


def locate_exceptions_ldpc(
    grid: TannerGrid2D,
    syndrome: SyndromeReport,
    hsrm_prob: float | None = None,
    max_exceptions: int = 2,
) -> ExceptionLocalization:
    """LDPC Bit-Flipping + 1-Pass Belief Propagation over Tanner H to pinpoint minimal exception set E."""
    scores: dict[int, float] = {nd.node_id: 0.0 for nd in grid.nodes}
    n_vars = len(grid.nodes)
    node_map = {nd.node_id: nd for nd in grid.nodes}

    # Pre-check each node's own local algebraic consistency vs downstream discrepancy
    violated_cids = {vc["check_id"] for vc in syndrome.violated_checks}
    chk_to_vars = {chk.check_id: chk.var_indices for chk in grid.checks}

    # Build downstream algebraic confirmation map: if node vi feeds a satisfied ALG/GOAL check, it is downstream-anchored
    downstream_confirmed: set[int] = set()
    for chk in grid.checks:
        if chk.check_id not in violated_cids and chk.kind in ("ALG", "GOAL"):
            if chk.kind == "ALG":
                for dep_i in chk.var_indices[:-1]:
                    downstream_confirmed.add(dep_i)
            else:
                for vi in chk.var_indices:
                    downstream_confirmed.add(vi)

    # Check-to-Variable 1-Pass BP messages
    for chk in grid.checks:
        is_bad = chk.check_id in violated_cids
        deg = max(1, len(chk.var_indices))
        for vi in chk.var_indices:
            if vi not in scores:
                continue
            nd = node_map[vi]
            if is_bad:
                w = 2.0 if chk.kind == "ALG" else (1.5 if chk.kind == "GOAL" else 0.75)
                if chk.kind == "ALG":
                    if vi == chk.var_indices[-1]:
                        w += 1.2 if (nd.state == "FREE_H" or vi not in downstream_confirmed) else 0.1
                    elif nd.state == "FREE_H":
                        # Unverified FREE_H parent feeding a violated deterministic check is prime suspect
                        w += 1.8
                    if len(chk.var_indices) == 1:
                        w += 2.5
                scores[vi] += w / math.sqrt(deg)
            else:
                # Satisfied check reinforces CLAMPED nodes; self-referential FREE_H SET gets minimal trust
                if chk.kind == "ALG" and len(chk.var_indices) == 1 and nd.state == "FREE_H":
                    scores[vi] -= 0.10
                else:
                    scores[vi] -= 0.75 if chk.kind in ("ALG", "GOAL") else 0.25

    # Incorporate prior variable node state + bidirectional confirmation
    for nd in grid.nodes:
        if nd.state == "FREE_H":
            scores[nd.node_id] += 1.25
        elif nd.state == "CLAMPED_G" and scores[nd.node_id] < 2.5:
            scores[nd.node_id] -= 0.50
        elif nd.state == "CLAMPED_D" and nd.node_id in downstream_confirmed:
            scores[nd.node_id] -= 0.35

    # If syndrome triggered by det_parity or low HSRM even with sparse algebraic check hits, include terminal FREE_H
    if (not syndrome.det_parity_ok or (hsrm_prob is not None and hsrm_prob < 0.7)) and grid.nodes:
        scores[grid.nodes[-1].node_id] += 1.25

    positive = [nid for nid, sc in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])) if sc > 0.2]
    if not positive and not syndrome.is_zero_syndrome and syndrome.violated_checks:
        for vc in syndrome.violated_checks:
            for vi in vc["var_indices"]:
                if vi not in positive and 0 <= vi < n_vars:
                    positive.append(vi)
    if not positive and grid.nodes:
        # Escalated by HSRM despite s==0: mask terminal node for targeted review
        positive = [grid.nodes[-1].node_id]

    exc_ids = sorted(positive[: max(1, max_exceptions)])
    exc_names = [f"v{i}" for i in exc_ids]
    locked = [nd.node_id for nd in grid.nodes if nd.node_id not in exc_ids]
    return ExceptionLocalization(
        exception_ids=exc_ids,
        exception_names=exc_names,
        suspicion_scores=scores,
        locked_clamped_ids=locked,
    )


def render_masked_grid_prompt(
    grid: TannerGrid2D,
    exception_ids: list[int],
    syndrome: SyndromeReport,
) -> str:
    """Render partial 2D grid replacing ONLY exception coords E with [MASK@v_i] & locking bidirectional CLAMPED nodes."""
    exc_set = set(exception_ids)
    lines = [
        f"@GRID2D|R={grid.rows}|C={grid.cols}|REPAIR_MASK={','.join(f'v{i}' for i in sorted(exc_set))}",
        f"<Z>{grid.z_plan}</Z>",
    ]
    for nd in grid.nodes:
        if nd.node_id in exc_set:
            lines.append(f"v{nd.node_id}({nd.row},{nd.col})|H|{nd.op}|{nd.expr}|[MASK@v{nd.node_id}]")
        else:
            st = "G" if nd.state == "CLAMPED_G" else ("D" if nd.state == "CLAMPED_D" else "H")
            lines.append(f"v{nd.node_id}({nd.row},{nd.col})|{st}|{nd.op}|{nd.expr}|{nd.value}")
    if syndrome.violated_checks:
        syn_txt = "; ".join(f"{vc['expr']} ({vc['reason'][:48]})" for vc in syndrome.violated_checks[:3])
        lines.append(f"SYNDROME: {syn_txt}")
    return "\n".join(lines)


def parse_patch_response(raw_text: str) -> tuple[dict[str, str], str, bool]:
    """Parse minimal denoiser patch output (`[PATCH@v_i]=val` and `<ANS>val</ANS>`)."""
    txt = str(raw_text or "").strip()
    patches: dict[str, str] = {}
    for m in _PATCH_RE.finditer(txt):
        vid, val = m.group(1), m.group(2).strip().strip("`").split()[0] if m.group(2).strip() else ""
        if vid and val:
            patches[vid] = val

    ans = ""
    am = list(_ANS_RE.finditer(txt))
    complete = bool(am)
    if am:
        ans = am[-1].group(1).strip()
    else:
        m_fb = re.findall(r"(?:Final Answer|Answer)\s*[:：]\s*([^\n]+)", txt, flags=re.IGNORECASE)
        if m_fb:
            ans = m_fb[-1].strip()
    return patches, ans, complete


def apply_patches_and_propagate(
    grid: TannerGrid2D,
    patches: dict[str, str],
    ans_override: str | None = None,
) -> TannerGrid2D:
    """Apply denoiser patches onto masked E and cascade SymPy re-evaluation across downstream dependents."""
    patched_ids = set()
    nodes = [
        VarNode(
            node_id=n.node_id,
            row=n.row,
            col=n.col,
            state=n.state,
            role=n.role,
            op=n.op,
            expr=n.expr,
            value=n.value,
            hdc_256=n.hdc_256,
        )
        for n in grid.nodes
    ]
    env: dict[str, sp.Expr] = {}

    for nd in nodes:
        if nd.name in patches:
            nd.value = patches[nd.name]
            if nd.op == "SET" and "=" in nd.expr:
                lhs_name = nd.expr.split("=", 1)[0]
                nd.expr = f"{lhs_name}={nd.value}"
            nd.state = "CLAMPED_D"
            nd.role = "D"
            patched_ids.add(nd.node_id)
        else:
            deps = [int(m) for m in _VAR_REF_RE.findall(nd.expr)]
            if any(d in patched_ids for d in deps):
                comp = _compute_node_rhs(nd, env)
                if comp is not None:
                    if comp.is_Integer:
                        nd.value = str(int(comp))
                    else:
                        nd.value = str(sp.nsimplify(comp)).replace(" ", "")
                    patched_ids.add(nd.node_id)
        deps = [int(m) for m in _VAR_REF_RE.findall(nd.expr)]
        nd.hdc_256 = hdc_bind_node_256(nd.state, nd.op, nd.row, nd.col, deps)
        try:
            env[nd.name] = _safe_sympy_eval(nd.value, env)
        except Exception:
            pass

    final_ans = (ans_override or "").strip()
    if not final_ans:
        final_ans = nodes[-1].value if nodes else grid.answer
    elif nodes and nodes[-1].node_id in patched_ids and not patches.get(nodes[-1].name):
        # If cascade updated terminal node cleanly, prefer consistent value unless explicit override differs intentionally
        pass

    return compile_tanner_graph(
        rows=grid.rows,
        cols=grid.cols,
        z_plan=grid.z_plan,
        nodes=nodes,
        answer=final_ans,
    )

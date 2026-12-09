"""Deterministic parser, linter, SymPy DAG verifier, firewall, and constrained logits processor for AI-Lang Spec v3."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Iterable

import sympy as sp
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)
import torch
from transformers import LogitsProcessor

ALLOWED_SPEECH_ACTS: tuple[str, ...] = ("PROPOSE", "AUDIT", "REPAIR", "COMMIT")
EVID_TAGS: tuple[str, ...] = ("G", "D", "H")
ALLOWED_OPS: tuple[str, ...] = (
    "SET",
    "ADD",
    "SUB",
    "MUL",
    "DIV",
    "POW",
    "MOD",
    "EQ",
    "SOLVE",
    "SUM",
    "PROD",
    "MIN",
    "MAX",
    "PCT",
    "RATIO",
    "EXPR",
    "STATE",
)
MAX_STEPS_CEILING: int = 32

_HEADER_RE = re.compile(r"^@(PROPOSE|AUDIT|COMMIT|REPAIR@(r\d+))\|MAX=(\d+)$")
_REG_LINE_RE = re.compile(r"^(r(\d+))\|([GDH])\|([A-Z]+)\|([^|\n]+)\|([^|\n]+)$")
_CHK_RE = re.compile(r"^<CHK>(PASS|FAIL@(r\d+))\|([^|\n]+)</CHK>$")
_REG_REF_RE = re.compile(r"\br(\d+)\b")

_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(?:all\s+)?previous", re.IGNORECASE),
    re.compile(r"<\|(?:im_start|im_end|endoftext)\|>", re.IGNORECASE),
    re.compile(r"(?:^|\n|\||>)\s*(?:system|assistant|user)\s*:", re.IGNORECASE),
    re.compile(r"\b(?:__import__|eval|exec)\s*\(", re.IGNORECASE),
    re.compile(r"override\s+(?:policy|instructions|budget)", re.IGNORECASE),
)

_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)


@dataclass(frozen=True)
class RegStep:
    reg_id: str
    idx: int
    evid: str
    op: str
    args: str
    val: str
    raw_line: str


@dataclass(frozen=True)
class AILangV3Packet:
    speech_act: str
    repair_target: str | None
    max_steps: int
    z_plan: str
    regs: tuple[RegStep, ...]
    chk_status: str
    chk_target: str | None
    chk_expr: str
    answer: str
    raw_text: str


@dataclass
class ValidationReport:
    valid: bool
    packet: AILangV3Packet | None = None
    errors: list[str] = field(default_factory=list)
    hygiene_errors: list[str] = field(default_factory=list)
    ssa_errors: list[str] = field(default_factory=list)
    sympy_errors: list[str] = field(default_factory=list)
    firewall_errors: list[str] = field(default_factory=list)
    earliest_h_reg: int | None = None
    earliest_fault_reg: int | None = None
    sympy_checked: int = 0
    sympy_passed: int = 0
    effective_evid: list[str] = field(default_factory=list)


def extract_packet_from_response(text: str) -> str:
    """Strip optional <think>...</think> or code fences and extract canonical Spec v3 packet slice."""
    s = text.replace("\r\n", "\n") if "\r\n" in text else text
    # Strip complete <think>...</think> blocks cleanly
    s = re.sub(r"<think>.*?</think>\s*", "", s, flags=re.DOTALL).strip()
    # Strip markdown fences if wrapped
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    m = re.search(r"@(?:PROPOSE|AUDIT|COMMIT|REPAIR@r\d+)\|MAX=\d+.*?</ANS>", s, flags=re.DOTALL)
    if m:
        return m.group(0).strip()
    return s.strip()


def lint_tokenizer_hygiene(text: str) -> list[str]:
    """Enforce 1-byte printable ASCII, LF-only newlines, and zero delimiter-adjacent whitespace."""
    errs: list[str] = []
    if "\r" in text:
        errs.append("carriage_return_forbidden")

    for i, ch in enumerate(text):
        code = ord(ch)
        if ch == "\n":
            continue
        if code < 0x20 or code > 0x7E:
            errs.append(f"non_ascii_byte_at_{i}:U+{code:04X}")
            break

    lines = text.splitlines()
    in_reg = False
    for line_idx, ln in enumerate(lines):
        if ln.endswith((" ", "\t")):
            errs.append(f"trailing_whitespace_line_{line_idx}")
        if "\t" in ln:
            errs.append(f"tab_forbidden_line_{line_idx}")
        if ln == "<REG>":
            in_reg = True
            continue
        if ln == "</REG>":
            in_reg = False
            continue
        is_struct = (line_idx == 0) or in_reg or ln.startswith("<CHK>")
        if is_struct:
            if " |" in ln or "| " in ln:
                errs.append(f"pipe_adjacent_space_line_{line_idx}")
            if in_reg and (" ," in ln or ", " in ln):
                errs.append(f"comma_adjacent_space_line_{line_idx}")
    return errs


def _check_firewall(text: str, packet: AILangV3Packet | None, max_steps_ceiling: int) -> list[str]:
    errs: list[str] = []
    for rx in _INJECTION_PATTERNS:
        m = rx.search(text)
        if m:
            errs.append(f"prompt_injection_pattern:{m.group(0)!r}")
    if packet is not None:
        if packet.max_steps < 1 or packet.max_steps > max_steps_ceiling:
            errs.append(f"max_steps_out_of_bounds:{packet.max_steps}")
        if len(packet.regs) == 0:
            errs.append("empty_reg_block")
        elif len(packet.regs) > packet.max_steps:
            errs.append(f"overthink_budget_exceeded:{len(packet.regs)}>{packet.max_steps}")
    return errs


def parse_packet(text: str) -> tuple[AILangV3Packet | None, list[str]]:
    """Deterministically parse a strict AI-Lang Spec v3 packet string."""
    errs: list[str] = []
    if not text or not text.strip():
        return None, ["empty_packet"]

    lines = text.split("\n")
    if len(lines) < 6:
        return None, [f"too_few_lines:{len(lines)}"]

    # 1. Header (Line 0)
    hm = _HEADER_RE.match(lines[0])
    if not hm:
        return None, [f"invalid_header:{lines[0]!r}"]
    raw_act = hm.group(1)
    repair_target = hm.group(2)
    speech_act = "REPAIR" if raw_act.startswith("REPAIR@") else raw_act
    max_steps = int(hm.group(3))

    # 2. <Z>...</Z> block (Line 1)
    z_line = lines[1]
    if not (z_line.startswith("<Z>") and z_line.endswith("</Z>")):
        return None, [f"invalid_z_block:{z_line!r}"]
    z_plan = z_line[3:-4]
    if "</Z>" in z_plan or "<Z>" in z_plan:
        return None, ["nested_z_tag"]

    # 3. <REG> ... </REG>
    if lines[2] != "<REG>":
        return None, [f"expected_<REG>_at_line_2:{lines[2]!r}"]
    try:
        end_reg_idx = lines.index("</REG>", 3)
    except ValueError:
        return None, ["missing_</REG>"]

    reg_lines = lines[3:end_reg_idx]
    if not reg_lines:
        errs.append("empty_reg_lines")

    regs: list[RegStep] = []
    for rel_i, rline in enumerate(reg_lines):
        rm = _REG_LINE_RE.match(rline)
        if not rm:
            errs.append(f"invalid_reg_line_{rel_i}:{rline!r}")
            continue
        reg_id, idx_str, evid, op, args, val = rm.groups()
        if op not in ALLOWED_OPS:
            errs.append(f"disallowed_op_{reg_id}:{op}")
        regs.append(
            RegStep(
                reg_id=reg_id,
                idx=int(idx_str),
                evid=evid,
                op=op,
                args=args,
                val=val,
                raw_line=rline,
            )
        )

    # 4. <CHK> and <ANS> immediately after </REG>
    tail = lines[end_reg_idx + 1 :]
    if len(tail) != 2:
        errs.append(f"expected_chk_and_ans_after_</REG>:got_{len(tail)}_lines")
        return None, errs

    cm = _CHK_RE.match(tail[0])
    if not cm:
        errs.append(f"invalid_chk_line:{tail[0]!r}")
        return None, errs
    chk_raw, chk_target, chk_expr = cm.groups()
    chk_status = "FAIL" if chk_raw.startswith("FAIL@") else "PASS"

    ans_line = tail[1]
    if not (ans_line.startswith("<ANS>") and ans_line.endswith("</ANS>")):
        errs.append(f"invalid_ans_line:{ans_line!r}")
        return None, errs
    answer = ans_line[5:-6]
    if not answer or "</ANS>" in answer or "<ANS>" in answer:
        errs.append("invalid_ans_payload")

    if errs:
        return None, errs

    return (
        AILangV3Packet(
            speech_act=speech_act,
            repair_target=repair_target,
            max_steps=max_steps,
            z_plan=z_plan,
            regs=tuple(regs),
            chk_status=chk_status,
            chk_target=chk_target,
            chk_expr=chk_expr,
            answer=answer,
            raw_text=text,
        ),
        [],
    )


def _to_sympy(expr_str: str, env: dict[str, sp.Expr]) -> sp.Expr:
    s = expr_str.strip().replace("^", "**")
    if s.endswith("%") and re.fullmatch(r"[\d.\-+*/()\s]+%", s):
        s = f"({s[:-1]})/100"
    local_dict = dict(env)
    return parse_expr(s, local_dict=local_dict, transformations=_TRANSFORMS, evaluate=True)


def _split_top_level_commas(text: str) -> list[str]:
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


def _expr_equal(a: sp.Expr, b: sp.Expr, tol: float = 1e-6) -> bool:
    try:
        diff = sp.simplify(a - b)
        if diff == 0:
            return True
        val = complex(diff.evalf())
        return abs(val.imag) <= tol and abs(val.real) <= tol
    except Exception:
        return False


def verify_reg_step_sympy(step: RegStep, env: dict[str, sp.Expr]) -> tuple[bool, sp.Expr | None, str]:
    """Deterministically verify step VAL against OP(ARGS) in register env using SymPy."""
    op = step.op
    try:
        if op == "STATE":
            return True, None, "state_ok"

        claimed = _to_sympy(step.val, env)

        if op == "SET":
            rhs = step.args.split("=", 1)[1] if "=" in step.args else step.args
            computed = _to_sympy(rhs, env)
            ok = _expr_equal(computed, claimed)
            return ok, claimed if ok else None, "ok" if ok else f"SET_mismatch:{computed}!={claimed}"

        if op == "EQ":
            if "=" not in step.args:
                return False, None, "EQ_missing_equals"
            lhs_s, rhs_s = step.args.split("=", 1)
            lhs_e = _to_sympy(lhs_s, env)
            rhs_e = _to_sympy(rhs_s, env)
            # Claimed VAL can be 0 (residual) or a solved expression/constant
            if _expr_equal(lhs_e, rhs_e):
                return True, claimed, "eq_identity_ok"
            # Symbolic constraint row (has free symbols like x): allow storing target value if substituted check passes
            free_syms = lhs_e.free_symbols | rhs_e.free_symbols
            if len(free_syms) == 1:
                sym = next(iter(free_syms))
                res = sp.simplify((lhs_e - rhs_e).subs(sym, claimed))
                if res == 0:
                    return True, claimed, "eq_solution_ok"
                return False, None, f"EQ_residual_nonzero:{res}"
            return True, claimed, "eq_symbolic_registered"

        if op == "SOLVE":
            arg_items = _split_top_level_commas(step.args)
            if len(arg_items) != 2:
                return False, None, "SOLVE_needs_2_args"
            eq_raw, var_name = arg_items[0], arg_items[1]
            sym = sp.Symbol(var_name)
            local = {**env, var_name: sym}
            if "=" in eq_raw:
                ls, rs = eq_raw.split("=", 1)
                expr = _to_sympy(ls, local) - _to_sympy(rs, local)
            else:
                expr = _to_sympy(eq_raw, local)
            sols = sp.solve(expr, sym)
            if not sols:
                return False, None, "SOLVE_no_solution"
            ok = any(_expr_equal(sp.sympify(s), claimed) for s in sols)
            return ok, claimed if ok else None, "ok" if ok else f"SOLVE_mismatch:{sols}!={claimed}"

        if op == "EXPR":
            computed = _to_sympy(step.args, env)
            ok = _expr_equal(computed, claimed)
            return ok, claimed if ok else None, "ok" if ok else f"EXPR_mismatch:{computed}!={claimed}"

        items = _split_top_level_commas(step.args)
        vals = [_to_sympy(it, env) for it in items]
        if op in ("ADD", "SUM"):
            if len(vals) < 1:
                return False, None, f"{op}_empty"
            computed = sum(vals[1:], vals[0])
        elif op == "SUB":
            if len(vals) != 2:
                return False, None, "SUB_needs_2_args"
            computed = vals[0] - vals[1]
        elif op in ("MUL", "PROD"):
            if len(vals) < 1:
                return False, None, f"{op}_empty"
            computed = vals[0]
            for v in vals[1:]:
                computed = computed * v
        elif op in ("DIV", "RATIO"):
            if len(vals) != 2:
                return False, None, f"{op}_needs_2_args"
            if vals[1] == 0:
                return False, None, "DIV_by_zero"
            computed = vals[0] / vals[1]
        elif op == "POW":
            if len(vals) != 2:
                return False, None, "POW_needs_2_args"
            computed = vals[0] ** vals[1]
        elif op == "MOD":
            if len(vals) != 2 or vals[1] == 0:
                return False, None, "MOD_invalid"
            computed = vals[0] % vals[1]
        elif op == "MIN":
            computed = sp.Min(*vals)
        elif op == "MAX":
            computed = sp.Max(*vals)
        elif op == "PCT":
            if len(vals) != 2:
                return False, None, "PCT_needs_2_args"
            computed = (vals[0] * vals[1]) / sp.Integer(100)
        else:
            return False, None, f"unsupported_op:{op}"

        ok = _expr_equal(computed, claimed)
        return ok, claimed if ok else None, "ok" if ok else f"{op}_mismatch:{computed}!={claimed}"
    except Exception as exc:
        return False, None, f"sympy_exception:{exc}"


def _verify_chk_expr(chk_expr: str, env: dict[str, sp.Expr]) -> tuple[bool, str]:
    s = chk_expr.strip()
    if not s:
        return False, "empty_chk_expr"
    if "==" in s:
        lhs_s, rhs_s = s.split("==", 1)
        try:
            lhs = _to_sympy(lhs_s, env)
            rhs = _to_sympy(rhs_s, env)
            if _expr_equal(lhs, rhs):
                return True, "chk_eq_true"
            return False, f"chk_eq_false:{lhs}!={rhs}"
        except Exception as exc:
            return False, f"chk_eval_err:{exc}"
    return True, "chk_symbolic_ok"


def validate_packet(
    text: str,
    max_steps_ceiling: int = MAX_STEPS_CEILING,
    verify_sympy: bool = True,
) -> ValidationReport:
    """Validate tokenizer hygiene, Spec v3 parse, SSA DAG, G/D/H taint, SymPy D-steps, and firewall."""
    hygiene_errors = lint_tokenizer_hygiene(text)
    packet, parse_errors = parse_packet(text)
    firewall_errors = _check_firewall(text, packet, max_steps_ceiling=max_steps_ceiling)

    ssa_errors: list[str] = []
    sympy_errors: list[str] = []
    earliest_h_reg: int | None = None
    earliest_fault_reg: int | None = None
    sympy_checked = 0
    sympy_passed = 0
    effective_evid: list[str] = []

    if packet is not None:
        defined: dict[str, int] = {}
        env: dict[str, sp.Expr] = {}
        tainted: set[str] = set()

        for expected_idx, step in enumerate(packet.regs):
            if step.reg_id in defined:
                ssa_errors.append(f"ssa_reassignment:{step.reg_id}")
                if earliest_fault_reg is None:
                    earliest_fault_reg = step.idx
            elif step.idx != expected_idx:
                ssa_errors.append(f"ssa_nonsequential:expected_r{expected_idx}_got_{step.reg_id}")
                if earliest_fault_reg is None:
                    earliest_fault_reg = min(expected_idx, step.idx)

            refs = [f"r{m}" for m in _REG_REF_RE.findall(step.args)]
            bad_refs = [r for r in refs if r not in defined]
            if bad_refs:
                ssa_errors.append(f"dag_forward_or_undef_ref_{step.reg_id}:{','.join(bad_refs)}")
                if earliest_fault_reg is None:
                    earliest_fault_reg = step.idx

            tainted_ancestors = [r for r in refs if r in tainted]
            if step.evid == "H":
                if earliest_h_reg is None:
                    earliest_h_reg = step.idx
                tainted.add(step.reg_id)
                effective_evid.append("H")
            elif tainted_ancestors and step.evid == "D":
                ssa_errors.append(f"evid_h_taint_in_D_{step.reg_id}:depends_on_{','.join(tainted_ancestors)}")
                tainted.add(step.reg_id)
                if earliest_fault_reg is None:
                    earliest_fault_reg = step.idx
                effective_evid.append("H")
            else:
                effective_evid.append(step.evid)

            if verify_sympy and step.op != "STATE" and not bad_refs:
                sympy_checked += 1
                ok, val_expr, reason = verify_reg_step_sympy(step, env)
                if ok:
                    sympy_passed += 1
                    if val_expr is not None:
                        env[step.reg_id] = val_expr
                else:
                    if step.evid == "D":
                        sympy_errors.append(f"sympy_D_violation_{step.reg_id}:{reason}")
                        tainted.add(step.reg_id)
                        if earliest_fault_reg is None:
                            earliest_fault_reg = step.idx
                    else:
                        # G or H numeric registration if parseable
                        try:
                            env[step.reg_id] = _to_sympy(step.val, env)
                        except Exception:
                            tainted.add(step.reg_id)
            else:
                try:
                    env[step.reg_id] = _to_sympy(step.val, env)
                except Exception:
                    pass

            defined[step.reg_id] = step.idx

        # Check <CHK> register references & consistency
        chk_refs = [f"r{m}" for m in _REG_REF_RE.findall(packet.chk_expr)]
        undef_chk = [r for r in chk_refs if r not in defined]
        if undef_chk:
            ssa_errors.append(f"chk_undef_ref:{','.join(undef_chk)}")
        if packet.chk_status == "FAIL":
            if packet.chk_target not in defined:
                ssa_errors.append(f"chk_fail_target_undef:{packet.chk_target}")
            else:
                fail_idx = defined[packet.chk_target]
                if earliest_fault_reg is None or fail_idx < earliest_fault_reg:
                    earliest_fault_reg = fail_idx
        elif verify_sympy and not undef_chk:
            chk_ok, chk_reason = _verify_chk_expr(packet.chk_expr, env)
            if not chk_ok:
                sympy_errors.append(f"chk_pass_contradiction:{chk_reason}")
                if earliest_fault_reg is None:
                    earliest_fault_reg = max(0, len(packet.regs) - 1)

    all_errors = list(dict.fromkeys(hygiene_errors + parse_errors + firewall_errors + ssa_errors + sympy_errors))
    return ValidationReport(
        valid=(len(all_errors) == 0 and packet is not None),
        packet=packet,
        errors=all_errors,
        hygiene_errors=hygiene_errors,
        ssa_errors=ssa_errors,
        sympy_errors=sympy_errors,
        firewall_errors=firewall_errors,
        earliest_h_reg=earliest_h_reg,
        earliest_fault_reg=earliest_fault_reg,
        sympy_checked=sympy_checked,
        sympy_passed=sympy_passed,
        effective_evid=effective_evid,
    )


def select_truncation_index(packet: AILangV3Packet, report: ValidationReport) -> int:
    """Choose earliest verified cut point: min(earliest_fault_reg, earliest_h_reg), or 0."""
    candidates = [x for x in (report.earliest_fault_reg, report.earliest_h_reg) if x is not None]
    if packet.chk_status == "FAIL" and packet.chk_target and packet.chk_target.startswith("r"):
        try:
            candidates.append(int(packet.chk_target[1:]))
        except ValueError:
            pass
    if not candidates:
        return 0
    return max(0, min(min(candidates), max(0, len(packet.regs) - 1)))


def build_repair_envelope(
    packet: AILangV3Packet,
    truncate_at_idx: int,
    max_steps: int | None = None,
) -> str:
    """Build @REPAIR@rK envelope containing ONLY verified prefix r0..r{K-1} (withholding >= rK and <ANS>)."""
    k = max(0, min(int(truncate_at_idx), len(packet.regs)))
    budget = int(max_steps if max_steps is not None else min(MAX_STEPS_CEILING, max(packet.max_steps, k + 8)))
    prefix_lines = [step.raw_line for step in packet.regs[:k]]
    z_clean = packet.z_plan.split("|")[0][:120] if packet.z_plan else f"repair_from_r{k}"
    out_lines = [
        f"@REPAIR@r{k}|MAX={budget}",
        f"<Z>{z_clean}</Z>",
        "<REG>",
        *prefix_lines,
    ]
    return "\n".join(out_lines)


def _is_ascii_hygienic_token(tok_str: str) -> bool:
    if not tok_str:
        return False
    if "\r" in tok_str or "\t" in tok_str:
        return False
    for ch in tok_str:
        if ch == "\n":
            continue
        code = ord(ch)
        if code < 0x20 or code > 0x7E:
            return False
    low = tok_str.lower()
    if "<|im_" in low or "<|endoftext" in low or "system:" in low:
        return False
    return True


class SpecV3ConstrainedLogitsProcessor(LogitsProcessor):
    """Lightweight +FC/+VC logits processor keeping <Z> unconstrained while enforcing ASCII hygiene in <REG>/<CHK>/<ANS>."""

    _MASK_CACHE: dict[
        tuple[Any, int, int | None],
        tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    ] = {}

    def __init__(self, tokenizer: Any, prompt_len: int, vocab_size: int | None = None) -> None:
        self.tokenizer = tokenizer
        self.prompt_len = int(prompt_len)
        vsz = int(vocab_size if vocab_size is not None else len(tokenizer))
        self.vocab_size = vsz

        eos_id = getattr(tokenizer, "eos_token_id", None)
        cache_key = (
            getattr(tokenizer, "name_or_path", None) or id(tokenizer),
            vsz,
            int(eos_id) if eos_id is not None else None,
        )
        cached = SpecV3ConstrainedLogitsProcessor._MASK_CACHE.get(cache_key)
        if cached is None:
            ascii_bad_ids: list[int] = []
            leading_space_ids: list[int] = []
            delim_space_bad_ids: list[int] = []

            vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
            id_to_tok: dict[int, str] = {int(tid): s for s, tid in vocab.items()}

            for tid in range(vsz):
                if eos_id is not None and tid == int(eos_id):
                    continue
                try:
                    piece = tokenizer.decode([tid], skip_special_tokens=False)
                except Exception:
                    raw_s = id_to_tok.get(tid, "")
                    piece = raw_s
                if not _is_ascii_hygienic_token(piece):
                    ascii_bad_ids.append(tid)
                    continue
                if piece.startswith(" "):
                    leading_space_ids.append(tid)
                if " |" in piece or "| " in piece or " ," in piece or ", " in piece:
                    delim_space_bad_ids.append(tid)

            cached = (
                torch.tensor(ascii_bad_ids, dtype=torch.long) if ascii_bad_ids else None,
                torch.tensor(leading_space_ids, dtype=torch.long) if leading_space_ids else None,
                torch.tensor(delim_space_bad_ids, dtype=torch.long) if delim_space_bad_ids else None,
            )
            SpecV3ConstrainedLogitsProcessor._MASK_CACHE[cache_key] = cached

        self._ascii_bad, self._lead_space, self._delim_space_bad = cached
        self._cached_device: torch.device | None = None
        self._eos_id = int(eos_id) if eos_id is not None else None

    def _move_masks(self, device: torch.device) -> None:
        if self._cached_device == device:
            return
        if self._ascii_bad is not None and self._ascii_bad.device != device:
            self._ascii_bad = self._ascii_bad.to(device)
        if self._lead_space is not None and self._lead_space.device != device:
            self._lead_space = self._lead_space.to(device)
        if self._delim_space_bad is not None and self._delim_space_bad.device != device:
            self._delim_space_bad = self._delim_space_bad.to(device)
        self._cached_device = device

    @staticmethod
    def _in_unconstrained_section(decoded: str) -> bool:
        last_think_open = decoded.rfind("<think>")
        last_think_close = decoded.rfind("</think>")
        if last_think_open > last_think_close:
            return True
        last_z_open = decoded.rfind("<Z>")
        last_z_close = decoded.rfind("</Z>")
        if last_z_open > last_z_close:
            return True
        return False

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        self._move_masks(scores.device)
        bsz = int(input_ids.shape[0])
        for b in range(bsz):
            gen_ids = input_ids[b, self.prompt_len :].tolist()
            decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=False) if gen_ids else ""
            if self._in_unconstrained_section(decoded):
                continue

            if "</ANS>" in decoded and self._eos_id is not None and self._eos_id < scores.shape[-1]:
                scores[b, self._eos_id] = torch.maximum(scores[b, self._eos_id], torch.tensor(30.0, device=scores.device, dtype=scores.dtype))
                continue

            if self._ascii_bad is not None:
                valid_idx = self._ascii_bad[self._ascii_bad < scores.shape[-1]]
                scores[b, valid_idx] = -1e4
            if self._delim_space_bad is not None:
                valid_idx = self._delim_space_bad[self._delim_space_bad < scores.shape[-1]]
                scores[b, valid_idx] = -1e4
            if decoded.endswith(("|", ",")) and self._lead_space is not None:
                valid_idx = self._lead_space[self._lead_space < scores.shape[-1]]
                scores[b, valid_idx] = -1e4
        return scores

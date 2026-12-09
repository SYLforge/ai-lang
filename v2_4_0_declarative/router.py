"""Low-DOF Universal Router (Minimal Viable Core, Strictly Zero Domain Rules & AST-Audited)."""

from __future__ import annotations

import ast
import functools
from pathlib import Path
from typing import Any, Sequence

from v2_3_0_beta.sculptor import answers_equivalent
from v2_4_0_tournament.pte_and_policies import FORBIDDEN_DOMAIN_LITERALS, PTEBenchmarkProfile, compute_item_pte
from v2_hangul.data import verify_answer


@functools.lru_cache(maxsize=65536)
def _fast_verify(ans: str, gold: str, task_type: str) -> bool:
    return bool(ans and verify_answer(ans, gold, task_type))


@functools.lru_cache(maxsize=65536)
def _fast_equiv(a: str, b: str) -> bool:
    return bool(a and b and answers_equivalent(a, b))


def audit_zero_domain_rules_v240(module_paths: Sequence[Path]) -> dict[str, Any]:
    """AST-inspect Python files to verify zero domain-specific string literals exist."""
    violations: list[dict[str, Any]] = []
    for p in module_paths:
        src = Path(p).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                low = node.value.lower()
                for lit in FORBIDDEN_DOMAIN_LITERALS:
                    if lit in low:
                        violations.append(
                            {
                                "file": str(p),
                                "line": int(getattr(node, "lineno", 0)),
                                "literal": lit,
                                "snippet": node.value[:60],
                            }
                        )
    return {
        "clean": len(violations) == 0,
        "files_checked": len(module_paths),
        "violations": violations,
    }


def _consensus_pick_3way(
    q_ans: str,
    k_ans: str,
    k_exec_ok: bool,
    k_cert_ok: bool,
    g_ans: str,
) -> tuple[str, str]:
    """Parameter-free 3-way consensus over Qwen, AI-Kernel, and Gemma (0 DOF)."""
    q = (q_ans or "").strip()
    k = (k_ans or "").strip() if k_exec_ok else ""
    g = (g_ans or "").strip()

    if k and g and _fast_equiv(k, g):
        return g, "consensus_kg"
    if q and g and _fast_equiv(q, g):
        return g, "consensus_qg"
    if q and k and _fast_equiv(q, k):
        return k, "consensus_qk"

    # No pair agrees: deterministic preference (certified kernel > g > k > q)
    if k and k_cert_ok and not g:
        return k, "kernel_cert_solo"
    if g:
        return g, "gemma_repair_final"
    if k:
        return k, "kernel_exec_final"
    return q, "qwen_fallback"


def decide_item_v240(
    rec: dict[str, Any],
    tau_fast: float,
    tau_parse: float,
    mode: str = "kernel",
    pte_prof: PTEBenchmarkProfile | None = None,
) -> dict[str, Any]:
    """Minimal Viable Core universal router with DOF <= 2 (`tau_fast`, `tau_parse`).

    Pipeline:
      1) 0-ms HSRM Fast-Path: accept `qwen_ans` if `hsrm_prob >= tau_fast` and consistent.
      2) PARSE 1-Pass Prefill Gate (0 decode tokens): accept `qwen_ans` if `parse_p_valid >= tau_parse` and consistent.
      3) Escalation:
         - mode == 'pure': Gemma GPU-PLE MASPrism prefix repair (`steps[:k*]`).
         - mode == 'kernel': <2 ms AI-Kernel coprocessor -> parameter-free consensus ->
                             if unresolved, Gemma GPU-PLE MASPrism repair + 3-way majority vote.
    """
    prof = pte_prof or PTEBenchmarkProfile()
    q_ans = str(rec.get("qwen_ans", "") or "").strip()
    q_ms = float(rec.get("qwen_ms", 0.0))
    q_prefill = float(rec.get("qwen_prefill_tokens", 120.0))
    q_decode = float(rec.get("total_gen_tokens", 0.0))
    hsrm = float(rec.get("hsrm_prob", 0.0))
    has_exp = bool(rec.get("has_explicit_answer", bool(q_ans)))
    sym_fail = int(rec.get("sympy_fail", 0))

    # Stage 1: 0-ms HSRM Fast-Path (0 Gemma GPU calls)
    if hsrm >= float(tau_fast) and has_exp and sym_fail == 0 and q_ans:
        ans = q_ans
        pte_info = compute_item_pte(q_prefill, q_decode, 0.0, 0.0, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "hsrm_fast",
            "final_ans": ans,
            "correct": _fast_verify(ans, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms,
            "qwen_ms": q_ms,
            "prefill_ms": 0.0,
            "repair_ms": 0.0,
            "repair_tokens": 0,
            "wire_bytes": len(str(rec.get("qwen_text", "")).encode("utf-8")),
            **pte_info,
        }

    # Stage 2: 1-Pass PARSE Prefill Gate (0 decode tokens)
    p_valid = float(rec.get("parse_p_valid", 0.0))
    prefill_ms = float(rec.get("parse_prefill_ms", 0.0))
    prefill_tok = float(rec.get("parse_prefill_tokens", 0.0))
    if p_valid >= float(tau_parse) and has_exp and sym_fail == 0 and q_ans:
        ans = q_ans
        pte_info = compute_item_pte(q_prefill, q_decode, prefill_tok, 0.0, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "parse_accept",
            "final_ans": ans,
            "correct": _fast_verify(ans, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms + prefill_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "repair_ms": 0.0,
            "repair_tokens": 0,
            "wire_bytes": len(str(rec.get("qwen_text", "")).encode("utf-8")),
            **pte_info,
        }

    # Stage 3: Escalated items only
    g_ans = str(rec.get("gemma_repair_ans", "") or "").strip()
    g_ms = float(rec.get("gemma_repair_ms", 0.0))
    g_prefill = float(rec.get("gemma_repair_prefill_tokens", 0.0))
    g_decode = float(rec.get("gemma_repair_tokens", 0))

    if mode == "pure":
        ans = g_ans if g_ans else q_ans
        pte_info = compute_item_pte(q_prefill, q_decode, prefill_tok + g_prefill, g_decode, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "gemma_masprism_pure",
            "final_ans": ans,
            "correct": _fast_verify(ans, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms + prefill_ms + g_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "repair_ms": g_ms,
            "repair_tokens": int(g_decode),
            "wire_bytes": len(str(rec.get("gemma_repair_text", "") or rec.get("qwen_text", "")).encode("utf-8")),
            **pte_info,
        }

    # mode == "kernel": run deterministic AI-Kernel (<2 ms exec) first
    k_ans = str(rec.get("kernel_ans", "") or "").strip()
    k_ms = float(rec.get("kernel_ms", 0.0))
    k_prefill = float(rec.get("kernel_prefill_tokens", 0.0))
    k_decode = float(rec.get("kernel_decode_tokens", 0.0))
    k_exec = bool(rec.get("kernel_exec_ok", False))
    k_cert = bool(rec.get("kernel_cert_ok", False))

    if k_exec and k_ans and (_fast_equiv(k_ans, q_ans) or k_cert):
        pte_info = compute_item_pte(q_prefill + k_prefill, q_decode + k_decode, prefill_tok, 0.0, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "kernel_consensus" if _fast_equiv(k_ans, q_ans) else "kernel_certified",
            "final_ans": k_ans,
            "correct": _fast_verify(k_ans, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms + prefill_ms + k_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "repair_ms": k_ms,
            "repair_tokens": 0,
            "wire_bytes": len(str(rec.get("kernel_wire", "") or rec.get("qwen_text", "")).encode("utf-8")),
            **pte_info,
        }

    # Unresolved -> Gemma GPU-PLE MASPrism Repair + parameter-free 3-way consensus
    ans, sub_route = _consensus_pick_3way(q_ans, k_ans, k_exec, k_cert, g_ans)
    pte_info = compute_item_pte(
        q_prefill + k_prefill,
        q_decode + k_decode,
        prefill_tok + g_prefill,
        g_decode,
        prof,
    )
    return {
        "example_id": str(rec["example_id"]),
        "domain": str(rec["domain"]),
        "route": f"kernel_plus_gemma:{sub_route}",
        "final_ans": ans,
        "correct": _fast_verify(ans, str(rec["gold"]), str(rec["task_type"])),
        "e2e_ms": q_ms + prefill_ms + k_ms + g_ms,
        "qwen_ms": q_ms,
        "prefill_ms": prefill_ms,
        "repair_ms": k_ms + g_ms,
        "repair_tokens": int(g_decode),
        "wire_bytes": len(str(rec.get("gemma_repair_text", "") or rec.get("kernel_wire", "")).encode("utf-8")),
        **pte_info,
    }


def evaluate_policy_records(
    records: Sequence[dict[str, Any]],
    tau_fast: float,
    tau_parse: float,
    mode: str = "kernel",
    pte_prof: PTEBenchmarkProfile | None = None,
) -> list[dict[str, Any]]:
    return [decide_item_v240(r, tau_fast=tau_fast, tau_parse=tau_parse, mode=mode, pte_prof=pte_prof) for r in records]

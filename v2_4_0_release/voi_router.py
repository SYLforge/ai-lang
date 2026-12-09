"""Domain-Agnostic 1-DOF 2-Stage VoI-per-ms Bayesian Router & Fixed 3-Way Consensus (AST-Audited)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from v2_4_0_declarative.router import _fast_equiv, _fast_verify
from v2_4_0_tournament.pte_and_policies import PTEBenchmarkProfile, compute_item_pte


def consensus_pick_3way_release(
    q_ans: str,
    k_ans: str,
    k_exec_ok: bool,
    k_cert_ok: bool,
    g_ans: str,
    q_valid_struct: bool = True,
    parse_p_valid: float = 0.5,
) -> tuple[str, str]:
    """Parameter-free 3-way consensus preserving certified coprocessor answers over unverified guesses."""
    q = (q_ans or "").strip() if q_valid_struct else ""
    k = (k_ans or "").strip() if k_exec_ok else ""
    g = (g_ans or "").strip()

    if k and g and _fast_equiv(k, g):
        return g, "consensus_kg"
    if q and g and _fast_equiv(q, g):
        return g, "consensus_qg"
    if q and k and _fast_equiv(q, k):
        if float(parse_p_valid) >= 0.25 or not g:
            return k, "consensus_qk"
        return g, "parse_override_qk"

    if k and k_cert_ok:
        return k, "kernel_cert_priority"
    if g:
        return g, "gemma_repair_final"
    if k:
        return k, "kernel_exec_final"
    return (q_ans or "").strip(), "qwen_fallback"


@dataclass
class VoIReleaseParams:
    """Fold-estimated empirical priors + single 1-DOF scalar `lambda_cost` (acc per second)."""

    lambda_cost: float
    r_fix_pure: float = 0.35
    r_fix_kernel: float = 0.55
    p_k_cert_emp: float = 0.85
    r_fix_gemma_after_k: float = 0.40
    t_parse_s: float = 0.05
    t_kern_s: float = 1.40
    t_rep_s: float = 2.00


def fit_fold_voi_release_estimators(train_records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Fit fold-only empirical recovery probabilities and mean stage latencies (0 routing DOF)."""
    q_wrong = [r for r in train_records if not bool(r.get("qwen_ok", False))]
    if q_wrong:
        r_fix_pure = sum(
            1 for r in q_wrong if _fast_verify(str(r.get("gemma_repair_ans", "")), str(r["gold"]), str(r["task_type"]))
        ) / float(len(q_wrong))
        r_fix_kernel = sum(
            1
            for r in q_wrong
            if _fast_verify(str(r.get("kernel_ans", "")), str(r["gold"]), str(r["task_type"]))
            or _fast_verify(str(r.get("gemma_repair_ans", "")), str(r["gold"]), str(r["task_type"]))
        ) / float(len(q_wrong))
    else:
        r_fix_pure, r_fix_kernel = 0.35, 0.55

    k_certs = [r for r in train_records if bool(r.get("kernel_exec_ok", False)) and bool(r.get("kernel_cert_ok", False)) and str(r.get("kernel_ans", "")).strip()]
    if k_certs:
        p_k_cert_emp = sum(1 for r in k_certs if _fast_verify(str(r["kernel_ans"]), str(r["gold"]), str(r["task_type"]))) / float(len(k_certs))
    else:
        p_k_cert_emp = 0.82

    k_wrong_cert = [
        r
        for r in k_certs
        if not _fast_verify(str(r["kernel_ans"]), str(r["gold"]), str(r["task_type"]))
        and (not str(r.get("qwen_ans", "")).strip() or not _fast_equiv(str(r.get("qwen_ans", "")), str(r["kernel_ans"])))
    ]
    if k_wrong_cert:
        r_fix_gemma_after_k = sum(
            1 for r in k_wrong_cert if _fast_verify(str(r.get("gemma_repair_ans", "")), str(r["gold"]), str(r["task_type"]))
        ) / float(len(k_wrong_cert))
    else:
        r_fix_gemma_after_k = 0.40

    n = max(1, len(train_records))
    t_parse_s = sum(float(r.get("parse_prefill_ms", 45.0)) for r in train_records) / (1000.0 * n)
    t_kern_s = sum(float(r.get("kernel_ms", 1200.0)) for r in train_records) / (1000.0 * n)
    t_rep_s = sum(float(r.get("gemma_repair_ms", 1800.0)) for r in train_records) / (1000.0 * n)

    return {
        "r_fix_pure": round(float(min(0.85, max(0.15, r_fix_pure))), 5),
        "r_fix_kernel": round(float(min(0.85, max(0.15, r_fix_kernel))), 5),
        "p_k_cert_emp": round(float(min(0.95, max(0.55, p_k_cert_emp))), 5),
        "r_fix_gemma_after_k": round(float(min(0.85, max(0.15, r_fix_gemma_after_k))), 5),
        "t_parse_s": round(float(min(0.50, max(0.02, t_parse_s))), 5),
        "t_kern_s": round(float(min(4.00, max(0.25, t_kern_s))), 5),
        "t_rep_s": round(float(min(5.00, max(0.40, t_rep_s))), 5),
    }


def _bayesian_combine(p1: float, p2: float) -> float:
    a = min(0.98, max(0.02, float(p1)))
    b = min(0.98, max(0.02, float(p2)))
    return float((a * b) / (a * b + (1.0 - a) * (1.0 - b)))


def decide_item_voi_release(
    rec: dict[str, Any],
    params: VoIReleaseParams,
    mode: str = "kernel",
    pte_prof: PTEBenchmarkProfile | None = None,
) -> dict[str, Any]:
    """2-Stage 1-DOF VoI-per-ms Bayesian routing over Stage 1, PARSE prefill, deterministic kernel, and repair."""
    prof = pte_prof or PTEBenchmarkProfile()
    q_ans = str(rec.get("qwen_ans", "") or "").strip()
    q_ms = float(rec.get("qwen_ms", 0.0))
    q_prefill = float(rec.get("qwen_prefill_tokens", 120.0))
    q_decode = float(rec.get("total_gen_tokens", 0.0))
    has_exp = bool(rec.get("has_explicit_answer", bool(q_ans)))
    sym_fail = int(rec.get("sympy_fail", 0))
    q_valid_struct = bool(has_exp and sym_fail == 0 and q_ans)

    raw_hsrm = float(rec.get("hsrm_prob", 0.0))
    p1 = raw_hsrm if q_valid_struct else 0.0
    lam = float(params.lambda_cost)
    r_fix = float(params.r_fix_kernel if mode == "kernel" else params.r_fix_pure)

    # Stage 1 (0-ms HSRM Fast-Path): skip PARSE & downstream stages when Stage 1 uncertainty cost <= marginal overhead
    if q_valid_struct and (1.0 - p1) * r_fix <= lam * (params.t_parse_s + 0.15 * params.t_kern_s):
        pte_info = compute_item_pte(q_prefill, q_decode, 0.0, 0.0, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "voi_stage1_fast",
            "final_ans": q_ans,
            "correct": _fast_verify(q_ans, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms,
            "qwen_ms": q_ms,
            "prefill_ms": 0.0,
            "kernel_ms": 0.0,
            "repair_ms": 0.0,
            "repair_tokens": 0,
            "wire_bytes": len(str(rec.get("qwen_text", "")).encode("utf-8")),
            **pte_info,
        }

    # Stage 2A (~40 ms cross-model PARSE prefill)
    p_valid = float(rec.get("parse_p_valid", 0.0))
    prefill_ms = float(rec.get("parse_prefill_ms", 0.0))
    prefill_tok = float(rec.get("parse_prefill_tokens", 0.0))
    p_post = _bayesian_combine(p1, p_valid) if q_valid_struct else 0.0

    if mode == "pure":
        if q_valid_struct and (1.0 - p_post) * params.r_fix_pure <= lam * params.t_rep_s:
            pte_info = compute_item_pte(q_prefill, q_decode, prefill_tok, 0.0, prof)
            return {
                "example_id": str(rec["example_id"]),
                "domain": str(rec["domain"]),
                "route": "voi_parse_accept",
                "final_ans": q_ans,
                "correct": _fast_verify(q_ans, str(rec["gold"]), str(rec["task_type"])),
                "e2e_ms": q_ms + prefill_ms,
                "qwen_ms": q_ms,
                "prefill_ms": prefill_ms,
                "kernel_ms": 0.0,
                "repair_ms": 0.0,
                "repair_tokens": 0,
                "wire_bytes": len(str(rec.get("qwen_text", "")).encode("utf-8")),
                **pte_info,
            }
        g_ans = str(rec.get("gemma_repair_ans", "") or "").strip()
        g_ms = float(rec.get("gemma_repair_ms", 0.0))
        g_pref = float(rec.get("gemma_repair_prefill_tokens", 180.0))
        g_dec = float(rec.get("gemma_repair_tokens", 0.0))
        chosen = g_ans if g_ans else q_ans
        pte_info = compute_item_pte(q_prefill, q_decode, prefill_tok + g_pref, g_dec, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "voi_pure_repair",
            "final_ans": chosen,
            "correct": _fast_verify(chosen, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms + prefill_ms + g_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "kernel_ms": 0.0,
            "repair_ms": g_ms,
            "repair_tokens": int(g_dec),
            "wire_bytes": len(str(rec.get("qwen_text", "")).encode("utf-8")),
            **pte_info,
        }

    # Mode == "kernel": PARSE fast-accept before deterministic kernel execution
    if q_valid_struct and (1.0 - p_post) * params.r_fix_kernel <= lam * params.t_kern_s:
        pte_info = compute_item_pte(q_prefill, q_decode, prefill_tok, 0.0, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "voi_parse_accept",
            "final_ans": q_ans,
            "correct": _fast_verify(q_ans, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms + prefill_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "kernel_ms": 0.0,
            "repair_ms": 0.0,
            "repair_tokens": 0,
            "wire_bytes": len(str(rec.get("qwen_text", "")).encode("utf-8")),
            **pte_info,
        }

    # Stage 2B: Deterministic Coprocessor Execution
    k_ans = str(rec.get("kernel_ans", "") or "").strip()
    k_exec = bool(rec.get("kernel_exec_ok", False))
    k_cert = bool(rec.get("kernel_cert_ok", False))
    k_ms = float(rec.get("kernel_ms", 0.0))
    k_pref = float(rec.get("kernel_prefill_tokens", 120.0))
    k_dec = float(rec.get("kernel_decode_tokens", 0.0))

    if k_exec and k_ans and q_valid_struct and _fast_equiv(q_ans, k_ans) and p_valid >= 0.25:
        pte_info = compute_item_pte(q_prefill + k_pref, q_decode + k_dec, prefill_tok, 0.0, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "voi_qk_agree",
            "final_ans": k_ans,
            "correct": _fast_verify(k_ans, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms + prefill_ms + k_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "kernel_ms": k_ms,
            "repair_ms": 0.0,
            "repair_tokens": 0,
            "wire_bytes": len(str(rec.get("kernel_wire", "")).encode("utf-8")),
            **pte_info,
        }

    if k_exec and k_cert and k_ans and ((not has_exp) or sym_fail > 0):
        pte_info = compute_item_pte(q_prefill + k_pref, q_decode + k_dec, prefill_tok, 0.0, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "voi_k_cert_recover",
            "final_ans": k_ans,
            "correct": _fast_verify(k_ans, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms + prefill_ms + k_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "kernel_ms": k_ms,
            "repair_ms": 0.0,
            "repair_tokens": 0,
            "wire_bytes": len(str(rec.get("kernel_wire", "")).encode("utf-8")),
            **pte_info,
        }

    if k_exec and k_cert and k_ans and ((1.0 - params.p_k_cert_emp) * params.r_fix_gemma_after_k <= lam * params.t_rep_s):
        pte_info = compute_item_pte(q_prefill + k_pref, q_decode + k_dec, prefill_tok, 0.0, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "voi_k_cert_fast",
            "final_ans": k_ans,
            "correct": _fast_verify(k_ans, str(rec["gold"]), str(rec["task_type"])),
            "e2e_ms": q_ms + prefill_ms + k_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "kernel_ms": k_ms,
            "repair_ms": 0.0,
            "repair_tokens": 0,
            "wire_bytes": len(str(rec.get("kernel_wire", "")).encode("utf-8")),
            **pte_info,
        }

    # Stage 3: Gemma MASPrism Repair + Fixed 3-Way Consensus
    g_ans = str(rec.get("gemma_repair_ans", "") or "").strip()
    g_ms = float(rec.get("gemma_repair_ms", 0.0))
    g_pref = float(rec.get("gemma_repair_prefill_tokens", 180.0))
    g_dec = float(rec.get("gemma_repair_tokens", 0.0))
    chosen, vote_tag = consensus_pick_3way_release(
        q_ans=q_ans,
        k_ans=k_ans,
        k_exec_ok=k_exec,
        k_cert_ok=k_cert,
        g_ans=g_ans,
        q_valid_struct=q_valid_struct,
        parse_p_valid=p_valid,
    )
    pte_info = compute_item_pte(q_prefill + k_pref, q_decode + k_dec, prefill_tok + g_pref, g_dec, prof)
    return {
        "example_id": str(rec["example_id"]),
        "domain": str(rec["domain"]),
        "route": f"voi_repair_{vote_tag}",
        "final_ans": chosen,
        "correct": _fast_verify(chosen, str(rec["gold"]), str(rec["task_type"])),
        "e2e_ms": q_ms + prefill_ms + k_ms + g_ms,
        "qwen_ms": q_ms,
        "prefill_ms": prefill_ms,
        "kernel_ms": k_ms,
        "repair_ms": g_ms,
        "repair_tokens": int(g_dec),
        "wire_bytes": len(str(rec.get("kernel_wire", "") or rec.get("qwen_text", "")).encode("utf-8")),
        **pte_info,
    }


def evaluate_voi_release(
    records: Sequence[dict[str, Any]],
    params: VoIReleaseParams,
    mode: str = "kernel",
    pte_prof: PTEBenchmarkProfile | None = None,
) -> list[dict[str, Any]]:
    """Run closed-form 2-stage VoI-per-ms router deterministically across a dataset."""
    prof = pte_prof or PTEBenchmarkProfile()
    return [decide_item_voi_release(rec, params=params, mode=mode, pte_prof=prof) for rec in records]

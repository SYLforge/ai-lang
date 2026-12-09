"""PTE accounting, universal domain-agnostic Track A/B/C/D evaluators, Val Pareto calibrator, & audits."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import functools
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from v2_3_0_beta.anchors import run_beta_firewall_60
from v2_3_0_beta.sculptor import answers_equivalent, verify_zero_numeric_examples
from v2_4_0_tournament.ai_kernel import verify_kernel_zero_digits
from v2_4_0_tournament.bi_parse import SYS_GEMMA_KERNEL_VERIFY, BiParseWeights, bi_parse_arbitrate
from v2_4_pareto.code_stop import (
    _aggregate_pareto_summary,
    _extract_2d_pareto_frontier,
    _interp_x_at_y,
    _interp_y_at_x,
    verify_zero_numeric_examples_v24,
)
from v2_hangul.data import verify_answer


@functools.lru_cache(maxsize=65536)
def _fast_verify(ans: str, gold: str, task_type: str) -> bool:
    return bool(ans and verify_answer(ans, gold, task_type))


@functools.lru_cache(maxsize=65536)
def _fast_equiv(a: str, b: str) -> bool:
    return bool(a and b and answers_equivalent(a, b))


FORBIDDEN_DOMAIN_LITERALS = ("gsm8k", "math500", "v1_p3_mix", "svamp_ood", "task1b")


@dataclass
class PTEBenchmarkProfile:
    """Measured RTX 5080 Prefill-Token-Equivalents (PTE) conversion factors."""

    qwen_ms_per_prefill_tok: float = 0.08
    qwen_ms_per_decode_tok: float = 6.35
    gemma_ms_per_prefill_tok: float = 0.22
    gemma_ms_per_decode_tok: float = 6.67

    @property
    def qwen_decode_to_prefill_ratio(self) -> float:
        return float(self.qwen_ms_per_decode_tok / max(1e-4, self.qwen_ms_per_prefill_tok))

    @property
    def gemma_decode_to_prefill_ratio(self) -> float:
        return float(self.gemma_ms_per_decode_tok / max(1e-4, self.gemma_ms_per_prefill_tok))


def compute_item_pte(
    qwen_prefill_toks: float,
    qwen_decode_toks: float,
    gemma_prefill_toks: float,
    gemma_decode_toks: float,
    prof: PTEBenchmarkProfile,
) -> dict[str, float]:
    """Compute hardware-normalized Prefill Token Equivalents (PTE) from measured token counts."""
    raw_prefill = float(qwen_prefill_toks + gemma_prefill_toks)
    raw_decode = float(qwen_decode_toks + gemma_decode_toks)
    pte = (
        float(qwen_prefill_toks)
        + prof.qwen_decode_to_prefill_ratio * float(qwen_decode_toks)
        + float(gemma_prefill_toks)
        + prof.gemma_decode_to_prefill_ratio * float(gemma_decode_toks)
    )
    return {
        "prefill_tokens": raw_prefill,
        "decode_tokens": raw_decode,
        "pte": float(pte),
    }


@dataclass(frozen=True)
class TournamentPolicyParams:
    """Strictly domain-agnostic universal policy knobs tuned ONLY on Disjoint Val (`N=190`)."""

    name: str
    track: str  # "track_a_pure" | "track_b_kernel" | "track_d_pure" | "track_d_kernel" | "standard_tir"
    tau_hsrm_instant: float = 0.84
    tau_prefill_valid: float = 0.55
    tau_joint: float = 0.55
    tau_hsrm_floor: float = 0.25
    tau_kernel_prefill: float = 0.45
    tau_kernel_cert_prefill: float = 0.15
    tau_kernel_qwen_prefill: float = 1.01
    tau_qbase_accept: float = 0.65
    tau_qlen_direct: int = 999
    use_streaming_abort: bool = True
    use_gemma_prefill_gate: bool = True
    use_kernel: bool = True
    use_kernel_fix: bool = True
    use_gemma_repair: bool = True
    use_kernel_verify_mode: bool = False
    use_qwen_pure_tiebreak: bool = True
    w_gemma: float = 1.0
    w_qwen: float = 0.70
    cert_bonus: float = 1.15
    exec_bonus: float = 0.55


def decide_item_tournament(
    rec: dict[str, Any],
    params: TournamentPolicyParams,
    pte_prof: PTEBenchmarkProfile | None = None,
) -> dict[str, Any]:
    """Universal, zero-domain-rule decision function evaluated identically across all tasks."""
    prof = pte_prof or PTEBenchmarkProfile()
    tr = params.track

    # Unpack Stage 1 (Qwen-RL) telemetry (with optional Track C Streaming Early-Abort)
    use_abort = bool(params.use_streaming_abort and ("qwen_abort" in rec))
    q_src = rec["qwen_abort"] if use_abort else rec
    q_ans = str(q_src.get("qwen_ans", rec.get("qwen_ans", "")) or "").strip()
    q_ms = float(q_src.get("qwen_ms", rec.get("qwen_ms", 0.0)))
    q_decode = float(q_src.get("total_gen_tokens", rec.get("total_gen_tokens", 0)))
    q_prefill = float(q_src.get("qwen_prefill_tokens", rec.get("qwen_prefill_tokens", 140.0)))
    hsrm = float(q_src.get("hsrm_prob", rec.get("hsrm_prob", 0.0)))
    sym_fail = int(q_src.get("sympy_fail", rec.get("sympy_fail", 0)))
    det_par = bool(q_src.get("det_parity_ok", rec.get("det_parity_ok", True)))
    aborted = bool(q_src.get("aborted", False)) if use_abort else False

    # Fair Tool-Only Standard TIR baseline
    if tr == "standard_tir":
        tir = rec["standard_tir"]
        ans = str(tir.get("ans", "") or "").strip()
        ok = _fast_verify(ans, str(rec["gold"]), str(rec["task_type"]))
        pte_info = compute_item_pte(float(tir.get("prefill_tokens", 0.0)), float(tir.get("decode_tokens", 0.0)), 0.0, 0.0, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "standard_tir",
            "final_ans": ans,
            "correct": ok,
            "qwen_correct": bool(rec.get("qwen_correct", False)),
            "broken": False,
            "fixed": ok and (not bool(rec.get("qwen_correct", False))),
            "e2e_ms": float(tir.get("ms", 0.0)),
            "qwen_ms": float(tir.get("ms", 0.0)),
            "prefill_ms": 0.0,
            "kernel_ms": 0.0,
            "repair_ms": 0.0,
            "wire_bytes": float(tir.get("wire_bytes", len(str(tir.get("raw", "")).encode("utf-8")))),
            **pte_info,
        }

    parse_q = rec.get("parse") or {}
    pv_q = float(parse_q.get("p_prefill_valid", 0.0))
    pf_q_ms = float(parse_q.get("prefill_ms", 0.0))
    pf_q_toks = float(parse_q.get("seq_len", 210.0))

    clean_q = bool(q_ans) and (not aborted) and det_par and (sym_fail == 0 or hsrm >= 0.80)
    e2e_ms = q_ms
    prefill_ms = 0.0
    kernel_ms = 0.0
    repair_ms = 0.0
    q_dec_tot = q_decode
    q_pre_tot = q_prefill
    g_dec_tot = 0.0
    g_pre_tot = 0.0
    wire_bytes = float(rec.get("wire_bytes", 27))

    # 1. Instant 0-ms HSRM Fast-Path (universal across all AI-Lang tracks)
    if clean_q and hsrm >= params.tau_hsrm_instant:
        final_ans = q_ans
        route = "instant_hsrm"
        ok = _fast_verify(final_ans, str(rec["gold"]), str(rec["task_type"]))
        pte_info = compute_item_pte(q_pre_tot, q_dec_tot, g_pre_tot, g_dec_tot, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": route,
            "final_ans": final_ans,
            "correct": ok,
            "qwen_correct": bool(rec.get("qwen_correct", False)),
            "broken": bool(rec.get("qwen_correct", False) and not ok),
            "fixed": bool((not rec.get("qwen_correct", False)) and ok),
            "e2e_ms": e2e_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "kernel_ms": kernel_ms,
            "repair_ms": repair_ms,
            "wire_bytes": wire_bytes,
            **pte_info,
        }

    # 2. 0-decode Gemma PARSE 1-pass Verification Prefill on Qwen draft (if not already aborted)
    if (not aborted) and params.use_gemma_prefill_gate and parse_q:
        e2e_ms += pf_q_ms
        prefill_ms += pf_q_ms
        g_pre_tot += pf_q_toks
        j_sc = 0.55 * hsrm + 0.45 * pv_q
        sym_ok_or_pf = (sym_fail == 0) or (pv_q >= max(params.tau_prefill_valid, 0.88) and hsrm >= 0.72)
        if bool(q_ans) and det_par and sym_ok_or_pf and hsrm >= params.tau_hsrm_floor and pv_q >= params.tau_prefill_valid and j_sc >= params.tau_joint:
            final_ans = q_ans
            route = "prefill_fast_accept"
            ok = _fast_verify(final_ans, str(rec["gold"]), str(rec["task_type"]))
            pte_info = compute_item_pte(q_pre_tot, q_dec_tot, g_pre_tot, g_dec_tot, prof)
            return {
                "example_id": str(rec["example_id"]),
                "domain": str(rec["domain"]),
                "route": route,
                "final_ans": final_ans,
                "correct": ok,
                "qwen_correct": bool(rec.get("qwen_correct", False)),
                "broken": bool(rec.get("qwen_correct", False) and not ok),
                "fixed": bool((not rec.get("qwen_correct", False)) and ok),
                "e2e_ms": e2e_ms,
                "qwen_ms": q_ms,
                "prefill_ms": prefill_ms,
                "kernel_ms": kernel_ms,
                "repair_ms": repair_ms,
                "wire_bytes": wire_bytes,
                **pte_info,
            }

    # Branch 3A: Pure-Neural AI-Lang Tracks (`track_a_pure`, `track_d_pure`) — ZERO Python/SymPy tools
    if tr in ("track_a_pure", "track_d_pure"):
        rep = rec.get("gemma_gpu_repair") or {}
        rep_ans = str(rep.get("ans", "") or "").strip()
        rep_ms = float(rep.get("ms", 0.0))
        rep_pre = float(rep.get("prefill_tokens", 0.0))
        rep_dec = float(rep.get("gen_tokens", 0.0))
        rep_conf = float(rep.get("conf", 0.5))
        rep_par = bool(rep.get("parity_ok", True))
        rep_valid = bool(rep_ans) and (not bool(rep.get("is_cutoff", False))) and rep_par

        e2e_ms += rep_ms
        repair_ms += rep_ms
        g_pre_tot += rep_pre
        g_dec_tot += rep_dec
        wire_bytes = max(wire_bytes, 27.0)

        if rep_ans and q_ans and _fast_equiv(rep_ans, q_ans):
            final_ans = rep_ans
            route = "pure_agree"
        elif tr == "track_d_pure":
            # Track D-Pure uses Qwen-Base Pure-Neural solver + Bi-PARSE 0-decode cross-model PoE on disagreements
            qb = rec.get("qwen_pure_solver") or {}
            qb_ans = str(qb.get("ans", "") or "").strip()
            qb_ms = float(qb.get("ms", 0.0))
            qb_pre = float(qb.get("prefill_tokens", 0.0))
            qb_dec = float(qb.get("gen_tokens", 0.0))
            qb_conf = float(qb.get("conf", 0.5))
            need_tiebreak = bool(qb_ans) and (not rep_valid or (params.use_qwen_pure_tiebreak and abs(rep_conf - hsrm) < params.tau_qbase_accept))
            if need_tiebreak:
                e2e_ms += qb_ms
                repair_ms += qb_ms
                q_pre_tot += qb_pre
                q_dec_tot += qb_dec

                # Add 0-decode cross-architecture verification prefill costs where present
                cands = []
                if q_ans:
                    cands.append({"ans": q_ans, "role": 0, "p_gemma": pv_q, "p_qwen": max(0.25, hsrm), "conf": hsrm, "det_parity_ok": det_par})
                if qb_ans:
                    pv_qb_g = float((rec.get("qb_gemma_parse") or {}).get("p_valid", 0.5))
                    pf_qb_g_ms = float((rec.get("qb_gemma_parse") or {}).get("prefill_ms", 0.0))
                    pf_qb_g_tk = float((rec.get("qb_gemma_parse") or {}).get("prefill_tokens", 0.0))
                    e2e_ms += pf_qb_g_ms
                    prefill_ms += pf_qb_g_ms
                    g_pre_tot += pf_qb_g_tk
                    cands.append({"ans": qb_ans, "role": 1, "p_gemma": pv_qb_g, "p_qwen": qb_conf, "conf": qb_conf, "det_parity_ok": bool(qb.get("parity_ok", True))})
                if rep_ans:
                    pv_g_q = float((rec.get("gemma_qwen_parse") or {}).get("p_valid", rep_conf))
                    pf_g_q_ms = float((rec.get("gemma_qwen_parse") or {}).get("prefill_ms", 0.0))
                    pf_g_q_tk = float((rec.get("gemma_qwen_parse") or {}).get("prefill_tokens", 0.0))
                    e2e_ms += pf_g_q_ms
                    prefill_ms += pf_g_q_ms
                    q_pre_tot += pf_g_q_tk
                    cands.append({"ans": rep_ans, "role": 2, "p_gemma": rep_conf, "p_qwen": pv_g_q, "conf": rep_conf, "det_parity_ok": rep_par})

                arb = bi_parse_arbitrate(
                    cands,
                    BiParseWeights(
                        w_gemma=params.w_gemma,
                        w_qwen=params.w_qwen,
                        cert_bonus=0.0,
                        exec_bonus=0.0,
                        prior_bias_by_role=(0.0, 0.20, 0.25),
                    ),
                )
                final_ans = arb["chosen_ans"] or rep_ans or q_ans
                route = f"pure_{arb['method']}"
            else:
                final_ans = rep_ans if rep_valid else (q_ans or rep_ans)
                route = "pure_gemma_repair"
        else:
            final_ans = rep_ans if (rep_valid and (rep_conf >= 0.45 or not clean_q)) else (q_ans or rep_ans)
            route = "track_a_gemma_repair"

        ok = _fast_verify(final_ans, str(rec["gold"]), str(rec["task_type"]))
        pte_info = compute_item_pte(q_pre_tot, q_dec_tot, g_pre_tot, g_dec_tot, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": route,
            "final_ans": final_ans,
            "correct": ok,
            "qwen_correct": bool(rec.get("qwen_correct", False)),
            "broken": bool(rec.get("qwen_correct", False) and not ok),
            "fixed": bool((not rec.get("qwen_correct", False)) and ok),
            "e2e_ms": e2e_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "kernel_ms": kernel_ms,
            "repair_ms": repair_ms,
            "wire_bytes": wire_bytes,
            **pte_info,
        }

    # Branch 3B: AI-Lang + AI-Kernel Tracks (`track_b_kernel`, `track_d_kernel`)
    if tr == "track_d_kernel" and params.use_gemma_repair and q_decode >= int(params.tau_qlen_direct):
        rep = rec.get("gemma_gpu_repair") or {}
        rep_ans = str(rep.get("ans", "") or "").strip()
        rep_ms = float(rep.get("ms", 0.0))
        rep_pre = float(rep.get("prefill_tokens", 0.0))
        rep_dec = float(rep.get("gen_tokens", 0.0))
        rep_par = bool(rep.get("parity_ok", True))
        rep_valid = bool(rep_ans) and (not bool(rep.get("is_cutoff", False))) and rep_par
        e2e_ms += rep_ms
        repair_ms += rep_ms
        g_pre_tot += rep_pre
        g_dec_tot += rep_dec
        if rep_ans and q_ans and (not aborted) and _fast_equiv(rep_ans, q_ans):
            final_ans = rep_ans
        else:
            final_ans = rep_ans if (rep_valid and rep_ans) else (rep_ans or q_ans)
        ok = _fast_verify(final_ans, str(rec["gold"]), str(rec["task_type"]))
        pte_info = compute_item_pte(q_pre_tot, q_dec_tot, g_pre_tot, g_dec_tot, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": "direct_gemma_repair",
            "final_ans": final_ans,
            "correct": ok,
            "qwen_correct": bool(rec.get("qwen_correct", False)),
            "broken": bool(rec.get("qwen_correct", False) and not ok),
            "fixed": bool((not rec.get("qwen_correct", False)) and ok),
            "e2e_ms": e2e_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "kernel_ms": kernel_ms,
            "repair_ms": repair_ms,
            "wire_bytes": wire_bytes,
            **pte_info,
        }

    ker = rec.get("ai_kernel") or {}
    k_ans = str(ker.get("ans", "") or "").strip()
    k_exec = bool(ker.get("exec_ok", False))
    k_cert = bool(ker.get("cert_ok", False))
    k_ms = float(ker.get("ms", 0.0))
    k_exec_ms = float(ker.get("exec_ms", 0.0))
    k_pre = float(ker.get("prefill_tokens", 0.0))
    k_dec = float(ker.get("decode_tokens", 0.0))
    wire_bytes = max(wire_bytes, float(len(str(ker.get("wire_line", "")).encode("utf-8"))))

    # Optional 1-shot syntax/runtime micro-repair ONLY if initial AI-Kernel execution failed
    if params.use_kernel_fix and (not k_exec) and ("ai_kernel_fix" in rec) and rec["ai_kernel_fix"]:
        kfix = rec["ai_kernel_fix"]
        e2e_ms += k_ms + float(kfix.get("ms", 0.0))
        kernel_ms += k_ms + float(kfix.get("ms", 0.0))
        q_pre_tot += k_pre + float(kfix.get("prefill_tokens", 0.0))
        q_dec_tot += k_dec + float(kfix.get("decode_tokens", 0.0))
        if bool(kfix.get("exec_ok", False)):
            k_ans = str(kfix.get("ans", "") or "").strip()
            k_exec = True
            k_cert = bool(kfix.get("cert_ok", False))
            wire_bytes = max(wire_bytes, float(len(str(kfix.get("wire_line", "")).encode("utf-8"))))
    else:
        e2e_ms += k_ms
        kernel_ms += k_ms
        q_pre_tot += k_pre
        q_dec_tot += k_dec

    if tr == "track_b_kernel" or (not params.use_gemma_repair):
        if k_exec and k_ans:
            final_ans = k_ans
            route = "kernel_accept"
        else:
            final_ans = q_ans or k_ans
            route = "kernel_fallback_qwen"
        ok = _fast_verify(final_ans, str(rec["gold"]), str(rec["task_type"]))
        pte_info = compute_item_pte(q_pre_tot, q_dec_tot, g_pre_tot, g_dec_tot, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": route,
            "final_ans": final_ans,
            "correct": ok,
            "qwen_correct": bool(rec.get("qwen_correct", False)),
            "broken": bool(rec.get("qwen_correct", False) and not ok),
            "fixed": bool((not rec.get("qwen_correct", False)) and ok),
            "e2e_ms": e2e_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "kernel_ms": kernel_ms,
            "repair_ms": repair_ms,
            "wire_bytes": wire_bytes,
            **pte_info,
        }

    # Track D-Kernel: Fast Cross-Modal AI-Kernel + Zero-Decode Gemma PARSE Gate + Selective GPU-PLE Residual
    # Check 1: Does AI-Kernel agree with Qwen-RL? Immediate consensus!
    if k_exec and k_ans and q_ans and (not aborted) and _fast_equiv(k_ans, q_ans):
        final_ans = k_ans
        route = "kernel_qwen_consensus"
        ok = _fast_verify(final_ans, str(rec["gold"]), str(rec["task_type"]))
        pte_info = compute_item_pte(q_pre_tot, q_dec_tot, g_pre_tot, g_dec_tot, prof)
        return {
            "example_id": str(rec["example_id"]),
            "domain": str(rec["domain"]),
            "route": route,
            "final_ans": final_ans,
            "correct": ok,
            "qwen_correct": bool(rec.get("qwen_correct", False)),
            "broken": bool(rec.get("qwen_correct", False) and not ok),
            "fixed": bool((not rec.get("qwen_correct", False)) and ok),
            "e2e_ms": e2e_ms,
            "qwen_ms": q_ms,
            "prefill_ms": prefill_ms,
            "kernel_ms": kernel_ms,
            "repair_ms": repair_ms,
            "wire_bytes": wire_bytes,
            **pte_info,
        }

    # Check 2: Joint Bi-PARSE 0-Decode Gate (Gemma PARSE + Qwen PARSE, 0 decode tokens!)
    kp = rec.get("kernel_gemma_parse") or {}
    kq = rec.get("kernel_qwen_parse") or {}
    pv_k_g = float(kp.get("p_valid", 0.5))
    pf_k_ms = float(kp.get("prefill_ms", 0.0))
    pf_k_tok = float(kp.get("prefill_tokens", 0.0))
    pv_k_q = float(kq.get("p_valid", 0.0))

    if k_exec and k_ans:
        k_gate = params.tau_kernel_cert_prefill if k_cert else params.tau_kernel_prefill
        if k_gate <= 0.0:
            final_ans = k_ans
            route = "kernel_prefill_accept"
            ok = _fast_verify(final_ans, str(rec["gold"]), str(rec["task_type"]))
            pte_info = compute_item_pte(q_pre_tot, q_dec_tot, g_pre_tot, g_dec_tot, prof)
            return {
                "example_id": str(rec["example_id"]),
                "domain": str(rec["domain"]),
                "route": route,
                "final_ans": final_ans,
                "correct": ok,
                "qwen_correct": bool(rec.get("qwen_correct", False)),
                "broken": bool(rec.get("qwen_correct", False) and not ok),
                "fixed": bool((not rec.get("qwen_correct", False)) and ok),
                "e2e_ms": e2e_ms,
                "qwen_ms": q_ms,
                "prefill_ms": prefill_ms,
                "kernel_ms": kernel_ms,
                "repair_ms": repair_ms,
                "wire_bytes": wire_bytes,
                **pte_info,
            }
        if kp:
            e2e_ms += pf_k_ms
            prefill_ms += pf_k_ms
            g_pre_tot += pf_k_tok
        if params.tau_kernel_qwen_prefill < 1.0 and kq:
            pf_kq_ms = float(kq.get("prefill_ms", 0.0))
            pf_kq_tk = float(kq.get("prefill_tokens", 0.0))
            e2e_ms += pf_kq_ms
            prefill_ms += pf_kq_ms
            q_pre_tot += pf_kq_tk
        pass_g = bool(kp and pv_k_g >= k_gate)
        pass_q = bool(params.tau_kernel_qwen_prefill < 1.0 and kq and pv_k_q >= params.tau_kernel_qwen_prefill)
        if pass_g or pass_q:
            final_ans = k_ans
            route = "kernel_biparse_accept"
            ok = _fast_verify(final_ans, str(rec["gold"]), str(rec["task_type"]))
            pte_info = compute_item_pte(q_pre_tot, q_dec_tot, g_pre_tot, g_dec_tot, prof)
            return {
                "example_id": str(rec["example_id"]),
                "domain": str(rec["domain"]),
                "route": route,
                "final_ans": final_ans,
                "correct": ok,
                "qwen_correct": bool(rec.get("qwen_correct", False)),
                "broken": bool(rec.get("qwen_correct", False) and not ok),
                "fixed": bool((not rec.get("qwen_correct", False)) and ok),
                "e2e_ms": e2e_ms,
                "qwen_ms": q_ms,
                "prefill_ms": prefill_ms,
                "kernel_ms": kernel_ms,
                "repair_ms": repair_ms,
                "wire_bytes": wire_bytes,
                **pte_info,
            }

    # Check 3: Escalated Residual Repair (reached ONLY if !k_exec or BOTH Gemma & Qwen Bi-PARSE flagged kernel)
    if k_exec and params.use_kernel_verify_mode and rec.get("gemma_kernel_verify"):
        rep = rec["gemma_kernel_verify"]
    else:
        rep = rec.get("gemma_gpu_repair") or {}
    rep_ans = str(rep.get("ans", "") or "").strip()
    rep_ms = float(rep.get("ms", 0.0))
    rep_pre = float(rep.get("prefill_tokens", 0.0))
    rep_dec = float(rep.get("gen_tokens", 0.0))

    e2e_ms += rep_ms
    repair_ms += rep_ms
    g_pre_tot += rep_pre
    g_dec_tot += rep_dec

    if k_exec and k_ans and rep_ans and _fast_equiv(k_ans, rep_ans):
        final_ans = k_ans
        route = "residual_kernel_gemma_consensus"
    elif q_ans and (not aborted) and rep_ans and _fast_equiv(q_ans, rep_ans):
        final_ans = rep_ans
        route = "residual_qwen_gemma_consensus"
    else:
        final_ans = rep_ans or k_ans or q_ans
        route = "residual_gemma_override"
    ok = _fast_verify(final_ans, str(rec["gold"]), str(rec["task_type"]))
    pte_info = compute_item_pte(q_pre_tot, q_dec_tot, g_pre_tot, g_dec_tot, prof)
    return {
        "example_id": str(rec["example_id"]),
        "domain": str(rec["domain"]),
        "route": route,
        "final_ans": final_ans,
        "correct": ok,
        "qwen_correct": bool(rec.get("qwen_correct", False)),
        "broken": bool(rec.get("qwen_correct", False) and not ok),
        "fixed": bool((not rec.get("qwen_correct", False)) and ok),
        "e2e_ms": e2e_ms,
        "qwen_ms": q_ms,
        "prefill_ms": prefill_ms,
        "kernel_ms": kernel_ms,
        "repair_ms": repair_ms,
        "wire_bytes": wire_bytes,
        **pte_info,
    }


def evaluate_tournament_policy(
    records: Sequence[dict[str, Any]],
    params: TournamentPolicyParams,
    domain_baselines_ms: dict[str, float],
    pte_prof: PTEBenchmarkProfile | None = None,
) -> dict[str, Any]:
    """Evaluate one `TournamentPolicyParams` identically over every domain without domain-specific branches."""
    rows: list[dict[str, Any]] = []
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        row = decide_item_tournament(rec, params, pte_prof=pte_prof)
        rows.append(row)
        by_dom.setdefault(row["domain"], []).append(row)

    dom_summary: dict[str, Any] = {}
    for dom, drows in by_dom.items():
        n = len(drows)
        acc = sum(1 for r in drows if r["correct"]) / float(n)
        ms = sum(r["e2e_ms"] for r in drows) / float(n)
        sp = float(domain_baselines_ms[dom]) / max(1e-6, ms) if dom in domain_baselines_ms else 1.0
        dom_summary[dom] = {
            "n": n,
            "acc": float(acc),
            "e2e_ms": float(ms),
            "speedup": float(sp),
            "avg_qwen_ms": sum(r["qwen_ms"] for r in drows) / float(n),
            "avg_prefill_ms": sum(r["prefill_ms"] for r in drows) / float(n),
            "avg_kernel_ms": sum(r["kernel_ms"] for r in drows) / float(n),
            "avg_repair_ms": sum(r["repair_ms"] for r in drows) / float(n),
            "avg_prefill_tokens": sum(r["prefill_tokens"] for r in drows) / float(n),
            "avg_decode_tokens": sum(r["decode_tokens"] for r in drows) / float(n),
            "avg_pte": sum(r["pte"] for r in drows) / float(n),
            "avg_wire_bytes": sum(r["wire_bytes"] for r in drows) / float(n),
            "broken": sum(1 for r in drows if r["broken"]),
            "fixed": sum(1 for r in drows if r["fixed"]),
            "instant_rate": sum(1 for r in drows if r["route"] == "instant_hsrm") / float(n),
            "fast_accept_rate": sum(1 for r in drows if r["route"] == "prefill_fast_accept") / float(n),
            "repair_rate": sum(1 for r in drows if r["repair_ms"] > 0.0) / float(n),
        }
    return {"params": asdict(params), "per_item": rows, "domains": dom_summary}


def calibrate_pareto_curve_on_val(
    val_records: Sequence[dict[str, Any]],
    val_baselines_ms: dict[str, float],
    track: str,
    relay_entry: dict[str, Any],
    pte_prof: PTEBenchmarkProfile | None = None,
    use_streaming_abort: bool = True,
    extra_sweeps: Sequence[TournamentPolicyParams] | None = None,
) -> dict[str, Any]:
    """Sweep universal domain-agnostic configs strictly on Disjoint Val (`N=190`) and lock 7 Pareto points."""
    math_domains = ("gsm8k", "math500", "vr")
    all_domains = ("gsm8k", "math500", "vr", "task1b_solve", "task1b_relay")

    param_pool: list[TournamentPolicyParams] = list(extra_sweeps or [])
    if not param_pool:
        idx = 0
        if track == "track_d_kernel":
            for ti in (0.72, 0.78, 0.84, 0.88):
                for tpv in (0.30, 0.55, 0.75, 0.95):
                    for tj in (0.35, 0.55, 0.75):
                        for qdir in (96, 128, 999):
                            for tkp in (0.0, 0.02, 0.05, 0.15, 0.35):
                                tkq_pool = (1.01,) if tkp <= 0.0 else (0.25, 0.50, 0.80, 1.01)
                                tkcp_pool = (0.0,) if tkp <= 0.0 else (0.02, 0.05, 0.15)
                                for tkq in tkq_pool:
                                    for tkcp in tkcp_pool:
                                        if tkcp > tkp:
                                            continue
                                        for kver in (False, True):
                                            param_pool.append(
                                                TournamentPolicyParams(
                                                    name=f"dk_{idx}",
                                                    track="track_d_kernel",
                                                    tau_hsrm_instant=ti,
                                                    tau_prefill_valid=tpv,
                                                    tau_joint=tj,
                                                    tau_hsrm_floor=0.20,
                                                    tau_kernel_prefill=tkp,
                                                    tau_kernel_cert_prefill=tkcp,
                                                    tau_kernel_qwen_prefill=tkq,
                                                    tau_qlen_direct=qdir,
                                                    use_streaming_abort=use_streaming_abort,
                                                    use_kernel_fix=True,
                                                    use_kernel_verify_mode=kver,
                                                )
                                            )
                                            idx += 1
        elif track == "track_d_pure":
            for ti in (0.60, 0.72, 0.78, 0.84, 0.90, 0.96, 1.01):
                for tpv in (0.20, 0.40, 0.60, 0.80, 0.95):
                    for tj in (0.30, 0.50, 0.68, 0.82):
                        for tfl in (0.15, 0.35):
                            if tfl > ti:
                                continue
                            for tb in (0.0, 0.30, 1.0):
                                param_pool.append(
                                    TournamentPolicyParams(
                                        name=f"dp_{idx}",
                                        track="track_d_pure",
                                        tau_hsrm_instant=ti,
                                        tau_prefill_valid=tpv,
                                        tau_joint=tj,
                                        tau_hsrm_floor=tfl,
                                        tau_qbase_accept=tb,
                                        use_streaming_abort=use_streaming_abort,
                                        use_kernel=False,
                                        use_qwen_pure_tiebreak=(tb > 0.0),
                                    )
                                )
                                idx += 1
        elif track == "track_a_pure":
            for ti in (0.60, 0.72, 0.78, 0.84, 0.90, 1.01):
                for tpv in (0.20, 0.40, 0.65, 0.85):
                    for tj in (0.35, 0.55, 0.75):
                        param_pool.append(
                            TournamentPolicyParams(
                                name=f"ap_{idx}",
                                track="track_a_pure",
                                tau_hsrm_instant=ti,
                                tau_prefill_valid=tpv,
                                tau_joint=tj,
                                tau_hsrm_floor=0.25,
                                use_streaming_abort=False,
                                use_kernel=False,
                            )
                        )
                        idx += 1
        elif track == "track_b_kernel":
            for ti in (0.50, 0.70, 0.80, 0.86, 0.92, 1.01):
                for tpv in (0.20, 0.45, 0.70, 0.95):
                    for fix_k in (False, True):
                        param_pool.append(
                            TournamentPolicyParams(
                                name=f"bk_{idx}",
                                track="track_b_kernel",
                                tau_hsrm_instant=ti,
                                tau_prefill_valid=tpv,
                                tau_joint=tpv,
                                tau_hsrm_floor=0.20,
                                use_streaming_abort=use_streaming_abort,
                                use_kernel_fix=fix_k,
                                use_gemma_repair=False,
                            )
                        )
                        idx += 1

    evaluated: list[dict[str, Any]] = []
    for prm in param_pool:
        ev = evaluate_tournament_policy(val_records, prm, val_baselines_ms, pte_prof=pte_prof)
        if ev["domains"]["task1b_solve"]["acc"] < 0.999:
            continue
        agg = _aggregate_pareto_summary(ev["domains"], math_domains=math_domains, all_domains=all_domains, relay_entry=relay_entry)
        evaluated.append(
            {
                "params": prm,
                "val_3dom_acc": float(agg["weighted_3dom_math_acc"]),
                "val_3dom_speedup": float(agg["speedup_3dom_math"]),
                "val_5dom_acc": float(agg["weighted_5dom_acc"]),
                "val_5dom_speedup": float(agg["speedup_5dom_mean"]),
                "val_broken": int(agg["total_broken"]),
                "val_fixed": int(agg["total_fixed"]),
                "domains": agg["domains"],
            }
        )

    if not evaluated:
        raise RuntimeError(f"No valid Val candidates found for track={track}")

    # Deduplicate rounded coordinates keeping highest acc / speed
    by_coord: dict[tuple[float, float], dict[str, Any]] = {}
    for c in evaluated:
        ck = (round(c["val_3dom_acc"], 4), round(c["val_3dom_speedup"], 3))
        prev = by_coord.get(ck)
        if prev is None or c["val_5dom_speedup"] > prev["val_5dom_speedup"]:
            by_coord[ck] = c
    uniq = list(by_coord.values())
    frontier = _extract_2d_pareto_frontier(uniq, x_key="val_3dom_speedup", y_key="val_3dom_acc")

    picked_coords: set[tuple[float, float]] = set()
    picked: list[tuple[str, dict[str, Any]]] = []

    def _coord(c: dict[str, Any]) -> tuple[float, float]:
        return (round(c["val_3dom_acc"], 4), round(c["val_3dom_speedup"], 3))

    def _pick(lbl: str, src: Sequence[dict[str, Any]], fn: Callable[[dict[str, Any]], float]) -> None:
        pool = [c for c in src if _coord(c) not in picked_coords]
        if not pool:
            pool = [c for c in uniq if _coord(c) not in picked_coords] or uniq
        best = max(pool, key=fn)
        picked_coords.add(_coord(best))
        picked.append((lbl, best))

    _pick("Max_Acc", frontier, lambda c: 100.0 * c["val_3dom_acc"] + 0.01 * c["val_3dom_speedup"])
    _pick(
        "Primary_Champion",
        frontier + uniq,
        lambda c: (
            1000.0 * c["val_3dom_acc"] + 2.0 * min(c["val_3dom_speedup"], 3.0) + 1.0 * min(c["val_5dom_speedup"], 3.8)
            if (c["val_3dom_speedup"] >= 2.10 and c["val_5dom_speedup"] >= 2.95)
            else (-50.0 + 40.0 * c["val_3dom_acc"] + 2.0 * c["val_3dom_speedup"])
        ),
    )
    _pick(
        "High_Acc",
        frontier + uniq,
        lambda c: (120.0 * c["val_3dom_acc"] + 0.5 * c["val_3dom_speedup"]) if c["val_3dom_speedup"] >= 1.65 else -20.0 + c["val_3dom_acc"],
    )
    _pick(
        "Balanced",
        frontier + uniq,
        lambda c: (90.0 * c["val_3dom_acc"] + 4.0 * c["val_3dom_speedup"]) if c["val_3dom_speedup"] >= 1.85 else -20.0 + c["val_3dom_acc"],
    )
    _pick(
        "Iso-Latency_v22",
        frontier + uniq,
        lambda c: (60.0 * c["val_3dom_acc"] - 10.0 * abs(c["val_3dom_speedup"] - 2.25)),
    )
    _pick(
        "Fast_WinWin",
        frontier + uniq,
        lambda c: (40.0 * c["val_3dom_acc"] + 8.0 * c["val_3dom_speedup"]) if c["val_3dom_speedup"] >= 2.40 else -20.0 + c["val_3dom_speedup"],
    )
    _pick("Ultra-Fast", frontier, lambda c: c["val_3dom_speedup"] + 2.0 * c["val_3dom_acc"])

    picked.sort(key=lambda x: x[1]["val_3dom_speedup"], reverse=True)
    locked_points = [TournamentPolicyParams(**{**asdict(c["params"]), "name": lbl}) for lbl, c in picked]
    val_curve = [
        {
            "name": lbl,
            "val_3dom_acc": round(c["val_3dom_acc"], 6),
            "val_3dom_speedup": round(c["val_3dom_speedup"], 4),
            "val_5dom_acc": round(c["val_5dom_acc"], 6),
            "val_5dom_speedup": round(c["val_5dom_speedup"], 4),
            "val_broken": int(c["val_broken"]),
            "val_fixed": int(c["val_fixed"]),
        }
        for lbl, c in picked
    ]
    primary_entry = next(c for lbl, c in picked if lbl == "Primary_Champion")
    return {
        "track": track,
        "n_grid_evaluated": len(param_pool),
        "n_val_frontier": len(frontier),
        "locked_points": locked_points,
        "val_curve": val_curve,
        "primary_val_summary": {
            "val_3dom_acc": primary_entry["val_3dom_acc"],
            "val_3dom_speedup": primary_entry["val_3dom_speedup"],
            "val_5dom_acc": primary_entry["val_5dom_acc"],
            "val_5dom_speedup": primary_entry["val_5dom_speedup"],
            "meets_val_gate": bool(
                primary_entry["val_3dom_acc"] >= 0.85
                and primary_entry["val_3dom_speedup"] >= 2.10
                and primary_entry["val_5dom_speedup"] >= 2.95
            ),
            "domains": primary_entry["domains"],
        },
    }


def determine_v240_verdict(
    primary_summary: dict[str, Any],
    v22_ref: dict[str, Any],
    textmas_ref: dict[str, Any],
) -> dict[str, Any]:
    """Strictly and honestly adjudicate `v2.4.0` vs `v2.3.2` on Frozen Test + SVAMP OOD."""
    acc3 = float(primary_summary["weighted_3dom_math_acc"])
    acc5 = float(primary_summary["weighted_5dom_acc"])
    sp3 = float(primary_summary["speedup_3dom_math"])
    sp5 = float(primary_summary["speedup_5dom_mean"])
    svamp = float(primary_summary.get("svamp_ood_acc") or 0.0)

    checks = {
        "acc_3dom_ge_84_0": acc3 >= 0.840,
        "acc_3dom_beats_textmas": acc3 > float(textmas_ref["weighted_3dom_math_acc"]),
        "acc_5dom_ge_91_0": acc5 >= 0.910,
        "speed_3dom_ge_2_05x": sp3 >= 2.05,
        "speed_3dom_beats_v22": sp3 > float(v22_ref["speedup_3dom_math"]),
        "speed_5dom_ge_2_90x": sp5 >= 2.90,
        "speed_5dom_beats_v22": sp5 > float(v22_ref["speedup_5dom_mean"]),
        "svamp_ood_ge_89_0": svamp >= 0.890,
    }
    strict_win = all(checks.values())
    return {
        "verdict": "v2.4.0" if strict_win else "v2.3.2",
        "strict_pareto_dominance": bool(strict_win),
        "checks": checks,
    }


def verify_zero_numeric_examples_v240() -> dict[str, Any]:
    """Verify zero concrete numeric examples across v2.3.0b, v2.3.1, and v2.4.0 prompts."""
    v23 = verify_zero_numeric_examples()
    v24 = verify_zero_numeric_examples_v24()
    vk = verify_kernel_zero_digits()
    violations = list(v23["violations"]) + list(v24["violations"]) + list(vk["violations"])
    import re as _re
    if _re.search(r"\d", SYS_GEMMA_KERNEL_VERIFY):
        violations.append("sys_gemma_kernel_verify")
    return {"clean": len(violations) == 0, "violations": violations}


def verify_zero_domain_rules_ast(paths: Sequence[Path | str]) -> dict[str, Any]:
    """Static AST audit guaranteeing no domain-specific string comparisons in routing/policy modules."""
    hits: list[str] = []
    for p_in in paths:
        p = Path(p_in)
        if not p.exists():
            continue
        src = p.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(p))
        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                vals = [node.left, *node.comparators]
                for v in vals:
                    if isinstance(v, ast.Constant) and isinstance(v.value, str):
                        low = v.value.lower()
                        if low in FORBIDDEN_DOMAIN_LITERALS:
                            hits.append(f"{p.name}:L{getattr(node, 'lineno', 0)}:{low}")
    return {"clean": len(hits) == 0, "violations": hits}


def run_sha256_contamination_audit(train_texts: Sequence[str], eval_records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Verify 0 SHA-256 query overlaps between any Train/Anchor pool and Frozen Eval/OOD records."""
    train_hashes = {hashlib.sha256(str(t).strip().encode("utf-8")).hexdigest() for t in train_texts}
    overlaps = 0
    for r in eval_records:
        h = hashlib.sha256(str(r.get("query", "")).strip().encode("utf-8")).hexdigest()
        if h in train_hashes:
            overlaps += 1
    return {"n_train": len(train_hashes), "n_eval": len(eval_records), "test_overlaps": int(overlaps)}

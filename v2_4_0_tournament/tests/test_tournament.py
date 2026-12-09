"""Unit & invariant test suite for AI-Lang 2.4.0 Open Research Tournament."""

from __future__ import annotations

import fractions
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import sympy as sp
import torch

from v2_4_0_tournament.ai_kernel import (
    DimQty,
    DimensionalError,
    StopEmitProcessor,
    build_ai_kernel_prompt,
    canonicalize_kernel_value,
    check_unit_consistency,
    execute_ai_kernel,
    from_base,
    smt_solve,
    to_base,
    verify_identity_fp,
    verify_kernel_zero_digits,
)
from v2_4_0_tournament.bi_parse import BiParseWeights, bi_parse_arbitrate
from v2_4_0_tournament.pte_and_policies import (
    PTEBenchmarkProfile,
    TournamentPolicyParams,
    compute_item_pte,
    determine_v240_verdict,
    verify_zero_domain_rules_ast,
    verify_zero_numeric_examples_v240,
)
from v2_4_0_tournament.streaming_abort import (
    StreamingAbortConfig,
    StreamingAbortProcessor,
    simulate_abort_on_trajectories,
)


def test_ai_kernel_sympy_and_cert() -> None:
    code = """
x, y = symbols('x y')
eqs = [Eq(2*x + y, 11), Eq(x - y, 1)]
sol = smt_solve(eqs, [x, y])
ans = 3*sol[x] + sol[y]
emit(ans)
"""
    res = execute_ai_kernel(code)
    assert res.exec_ok
    assert res.cert_ok
    assert res.ans == "15"
    assert res.exec_ms < 200.0
    assert res.wire_line == "K:15|ok:1|cert:1"


def test_ai_kernel_vr_simultaneous_ssa_binding() -> None:
    code = """
A, B = 10, 4
for _ in range(2):
    A, B = B + 3, A - 1
ans = A + B
emit(ans)
"""
    res = execute_ai_kernel(code)
    assert res.exec_ok
    # Iter 1: A=7, B=9 (sum=16); Iter 2: A=12, B=6 (sum=18)
    assert res.ans == "18"


def test_ai_kernel_smt_milp_and_fp_identity() -> None:
    x, y = sp.symbols("x y", integer=True)
    sol = smt_solve([2 * x + 3 * y <= 14, x >= 1, y >= 1], [x, y], integer_vars=True, objective=x + y, sense="max")
    assert isinstance(sol, dict) and sol[x] >= 1 and sol[y] >= 1

    ok_id, passed, ms_id = verify_identity_fp("(x + y)**3", "x**3 + 3*x**2*y + 3*x*y**2 + y**3")
    assert ok_id and passed == 8 and ms_id < 50.0

    bad_id, _, _ = verify_identity_fp("(x + y)**2", "x**2 + y**2")
    assert not bad_id


def test_ai_kernel_units_radix_and_canonical_emit() -> None:
    d = DimQty.unit("L", 120)
    t = DimQty.unit("T", 3)
    v = d / t
    assert canonicalize_kernel_value(v) == "40"
    with pytest.raises(DimensionalError):
        _ = d + t
    assert check_unit_consistency([(d, DimQty.unit("L", 10))])
    assert not check_unit_consistency([(d, t)])

    assert to_base(555, 5) == "4210"
    assert from_base("4210", 5) == 555
    assert canonicalize_kernel_value(sp.Rational(5, 2)) == "2.5"
    assert canonicalize_kernel_value(sp.Rational(7, 3)) == r"\frac{7}{3}"
    assert canonicalize_kernel_value(sp.Rational(-7, 3)) == r"-\frac{7}{3}"
    assert execute_ai_kernel("ans = 64.0\nprint(ans)").ans == "64"
    assert execute_ai_kernel("ans = Fraction(3, 7)\nprint(ans)").ans == r"\frac{3}{7}"
    assert canonicalize_kernel_value(sp.Matrix([[-18], [-49], [96]])) == r"\begin{pmatrix} -18 \\ -49 \\ 96 \end{pmatrix}"
    assert canonicalize_kernel_value(np.array([-7.0, 16.0, 5.0])) == r"\begin{pmatrix} -7 \\ 16 \\ 5 \end{pmatrix}"
    assert canonicalize_kernel_value((fractions.Fraction(3, 2), -13)) == r"(\frac{3}{2}, -13)"
    x = sp.Symbol("x")
    assert canonicalize_kernel_value(x**5 - x**4 + 1) == "x^5 - x^4 + 1"
    assert execute_ai_kernel('print("1 - sqrt(19), 1 + sqrt(19)")').ans == r"1 \pm \sqrt{19}"


def test_ai_kernel_sandbox_security_and_timeout() -> None:
    bad = execute_ai_kernel("import os\nemit(os.getcwd())")
    assert not bad.exec_ok and "ImportError" in bad.exec_status

    bad_open = execute_ai_kernel("f = open('/etc/passwd')\nemit(1)")
    assert not bad_open.exec_ok

    slow = execute_ai_kernel("while True:\n    pass\nemit(1)", timeout_s=0.15)
    assert not slow.exec_ok and "TimeoutError" in slow.exec_status

    # Hallucinated pre-loaded helper imports from sympy must be safely sanitized without allowing unsafe imports
    san = execute_ai_kernel("from sympy import Rational, Fraction, smt_solve, emit\nx = Fraction('3/4')\nemit(x + Rational(1, 4))")
    assert san.exec_ok and san.ans == "1" and san.exec_ms < 200.0

    # Uncalled zero-arg solve_problem()/main() entrypoint rescue
    rescued = execute_ai_kernel("def solve_problem():\n    emit(49)")
    assert rescued.exec_ok and rescued.ans == "49"


def test_stop_emit_and_streaming_abort_processors() -> None:
    assert StopEmitProcessor._has_complete_emit("x = 3\nemit(x + 1)")
    assert not StopEmitProcessor._has_complete_emit("emit(x + 1")

    class _DummyTok:
        def decode(self, ids, skip_special_tokens=False):
            return " ".join(f"tok{i}" for i in ids)

    cfg = StreamingAbortConfig(enabled=True, abort_min_tokens=8, window=8, ent_hi=0.5, margin_lo=5.0, p1_lo=0.95, loop_repeat_thresh=0.2)
    proc = StreamingAbortProcessor(tok=_DummyTok(), prompt_len=2, eos_id=99, cfg=cfg, answer_marker_ids=(248097,))

    # Build 12 high-entropy steps with <Z_END> absent -> should abort at step 8 or 12
    seq = torch.tensor([[1, 2, 10, 11, 12, 13, 14, 15, 16, 17]], dtype=torch.long)
    for step in range(8):
        scores = torch.ones((1, 128), dtype=torch.float32)  # uniform -> high entropy, 0 margin
        _ = proc(seq[:, : 2 + step + 1], scores)
    assert proc.aborted.get(0, False)

    # Simulate trajectory calibration helper
    trajs = [
        {"correct": True, "ans_start_step": 10, "gen_tokens_ids": list(range(12)), "step_p1": [0.95] * 12, "step_margin": [5.0] * 12, "step_entropy": [0.1] * 12},
        {"correct": False, "ans_start_step": 10**9, "gen_tokens_ids": list(range(120)), "step_p1": [0.55] * 120, "step_margin": [0.8] * 120, "step_entropy": [1.2] * 120},
    ]
    sim = simulate_abort_on_trajectories(trajs, StreamingAbortConfig(abort_min_tokens=48, window=16, ent_hi=0.8, margin_lo=1.5, p1_lo=0.75))
    assert sim["false_abort_rate"] == 0.0
    assert sim["wasted_token_reduction_aborted_pct"] >= 50.0


def test_bi_parse_poe_and_pte_accounting() -> None:
    res = bi_parse_arbitrate(
        [
            {"ans": "41", "role": 0, "p_gemma": 0.25, "p_qwen": 0.40},
            {"ans": "42", "role": 1, "p_gemma": 0.85, "p_qwen": 0.80, "exec_ok": True, "cert_ok": True},
            {"ans": "42", "role": 2, "p_gemma": 0.90, "p_qwen": 0.85},
        ],
        BiParseWeights(),
    )
    assert res["chosen_ans"] == "42" and res["method"] == "consensus"

    prof = PTEBenchmarkProfile(qwen_ms_per_prefill_tok=0.1, qwen_ms_per_decode_tok=5.0, gemma_ms_per_prefill_tok=0.2, gemma_ms_per_decode_tok=10.0)
    pte = compute_item_pte(100, 10, 200, 5, prof)
    # 100 + 50*10 + 200 + 50*5 = 1050
    assert abs(pte["pte"] - 1050.0) < 1e-6


def test_zero_digits_zero_domain_ast_and_verdict() -> None:
    assert verify_kernel_zero_digits()["clean"]
    assert verify_zero_numeric_examples_v240()["clean"]
    ast_chk = verify_zero_domain_rules_ast(
        [
            Path("v2_4_0_tournament/ai_kernel.py"),
            Path("v2_4_0_tournament/streaming_abort.py"),
            Path("v2_4_0_tournament/bi_parse.py"),
            Path("v2_4_0_tournament/pte_and_policies.py"),
        ]
    )
    assert ast_chk["clean"], f"Unexpected domain literal compare: {ast_chk}"

    v22 = {"speedup_3dom_math": 2.02, "speedup_5dom_mean": 2.88}
    tm = {"weighted_3dom_math_acc": 0.8385}
    win = determine_v240_verdict(
        {"weighted_3dom_math_acc": 0.86, "weighted_5dom_acc": 0.92, "speedup_3dom_math": 2.25, "speedup_5dom_mean": 3.05, "svamp_ood_acc": 0.90},
        v22,
        tm,
    )
    assert win["verdict"] == "v2.4.0" and win["strict_pareto_dominance"]

    lose = determine_v240_verdict(
        {"weighted_3dom_math_acc": 0.835, "weighted_5dom_acc": 0.91, "speedup_3dom_math": 2.25, "speedup_5dom_mean": 3.05, "svamp_ood_acc": 0.90},
        v22,
        tm,
    )
    assert lose["verdict"] == "v2.3.2" and not lose["strict_pareto_dominance"]

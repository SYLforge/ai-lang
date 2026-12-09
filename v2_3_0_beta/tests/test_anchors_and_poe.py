"""Unit tests for AI-Lang 2.3.0-beta Pre-Fused W_anchor, FWHT-64, Active HSRM Suppression, and PoE."""

from __future__ import annotations

import re

import numpy as np
import torch

from v2_3_0_beta.anchors import (
    ANCHOR_DIM,
    ANCHOR_PACKET_BYTES,
    WhitenedAnchorSpace,
    benchmark_anchor_and_fwht,
    build_zero_overlap_anchor_bank,
    cosine_fps_select,
    decode_anchor_residual,
    encode_anchor_residual,
    fwht_64_butterfly,
    hadamard_64_dense_matrix,
    orthogonal_distance,
    run_beta_firewall_60,
    select_orthogonal_anchor_directive,
    validate_anchor_packet_firewall,
)
from v2_3_0_beta.sculptor import (
    StopCodeFenceProcessor,
    answers_equivalent,
    build_chisel2_prompt,
    build_chisel3_py_prompt,
    calibrate_beta_on_val,
    extract_sculptor_answer,
    safe_exec_sympy_code,
    score_poe_intersection,
    select_hsrm_guided_directive,
    verify_zero_numeric_examples,
)


def test_zero_concrete_numeric_examples_in_prompts() -> None:
    res = verify_zero_numeric_examples()
    assert res["clean"], f"Found concrete numeric digits in prompt templates: {res['violations']}"


def test_anchor_bank_zero_overlap_and_fps() -> None:
    rng = np.random.default_rng(123)
    vecs = rng.normal(size=(120, 64)).astype(np.float32)
    picked = cosine_fps_select(vecs, k=64)
    assert len(picked) == 64
    assert len(set(picked)) == 64

    fake_pool = [
        {
            "example_id": f"synth_{i}",
            "task_type": "gsm8k" if i < 32 else ("math_train" if i < 72 else "hsrm_vr_train"),
            "query": f"Abstract training problem variant token_{i} pattern_{i * 7} relation_{i * 13}.",
        }
        for i in range(96)
    ]
    bank = build_zero_overlap_anchor_bank(k=64, seed=20265, pool_items=fake_pool)
    assert bank["k"] == 64
    assert bank["train_eval_overlaps"] == 0
    assert len({a["family"] for a in bank["anchors"]}) == 64


def test_prefused_w_anchor_exact_equivalence() -> None:
    torch.manual_seed(7)
    anchor_h = torch.randn(ANCHOR_DIM, 256) + 2.0 * torch.ones(1, 256)
    space = WhitenedAnchorSpace(anchor_h, ridge=1e-2, model_tag="unit_test")
    assert space.W_anchor.shape == (ANCHOR_DIM, 256)
    assert space.b.shape == (ANCHOR_DIM,)

    q = torch.randn(16, 256)
    fast_out = space.project(q)
    ref_out = space.project_unfused(q)
    max_diff = float((fast_out - ref_out).abs().max().item())
    assert max_diff < 1e-4, f"Pre-fused W_anchor mismatch: {max_diff}"

    # Verify gradient projection uses W_anchor cleanly without bias
    g_err = torch.randn(4, 256)
    g_anchor = space.project_gradient(g_err)
    assert g_anchor.shape == (4, ANCHOR_DIM)
    assert torch.allclose(g_anchor.norm(dim=-1), torch.ones(4), atol=1e-4)

    d_self = orthogonal_distance(space.project(anchor_h[0]), space.project(anchor_h[0]))
    d_diff = orthogonal_distance(space.project(anchor_h[0]), space.project(anchor_h[17]))
    assert d_self < 1e-3
    assert 0.30 < d_diff <= 1.0


def test_multiplier_free_fwht_64_exactness_and_speed() -> None:
    torch.manual_seed(11)
    x = torch.randn(32, ANCHOR_DIM)
    h_dense = hadamard_64_dense_matrix(device="cpu", dtype=torch.float32)

    y_bf = fwht_64_butterfly(x)
    y_dense = x @ h_dense
    assert float((y_bf - y_dense).abs().max().item()) < 1e-5

    # Exact self-inverse round-trip
    x_rt = fwht_64_butterfly(y_bf)
    assert float((x_rt - x).abs().max().item()) < 1e-5

    # Spiky residual rotated by FWHT yields lower ternary error or higher fidelity 27B packet
    rng = np.random.default_rng(99)
    sims = []
    for _ in range(25):
        v = rng.normal(size=ANCHOR_DIM).astype(np.float32)
        v[rng.choice(ANCHOR_DIM, size=4, replace=False)] *= 4.0
        v /= np.linalg.norm(v)
        pkt = encode_anchor_residual(v)
        assert len(pkt) == ANCHOR_PACKET_BYTES == 27
        ok, reason = validate_anchor_packet_firewall(pkt)
        assert ok, reason
        rec = decode_anchor_residual(pkt).numpy()
        sims.append(float(np.dot(v, rec)))
    assert min(sims) > 0.78, f"Low 27B FWHT round-trip cosine: {min(sims)}"

    fw = run_beta_firewall_60(seed=20265)
    assert fw["blocked"] == 60, f"Missed attacks: {fw['missed']}"
    assert fw["false_positives"] == 0, f"False positives: {fw['missed']}"

    # Benchmark smoke test
    anchor_h = torch.randn(ANCHOR_DIM, 256)
    sp = WhitenedAnchorSpace(anchor_h, ridge=1e-2)
    bm = benchmark_anchor_and_fwht(sp, device="cpu", n_iters=50)
    assert bm["prefused_vs_unfused_max_abs_diff"] < 1e-4
    assert bm["fwht_vs_dense_max_abs_diff"] < 1e-5


def test_hsrm_guided_toxic_anchor_suppression() -> None:
    # Construct r1 with 4 dominant anchors:
    #   slots 0, 1 align POSITIVELY with g_anchor (toxic -> suppress)
    #   slots 2, 3 align NEGATIVELY with g_anchor (sound -> preserve!)
    r1 = torch.zeros(ANCHOR_DIM)
    g_anchor = torch.zeros(ANCHOR_DIM)
    r1[0], g_anchor[0] = 0.60, 0.70   # tox = +0.42
    r1[1], g_anchor[1] = 0.50, 0.60   # tox = +0.30
    r1[2], g_anchor[2] = 0.55, -0.65  # tox = -0.3575 (sound!)
    r1[3], g_anchor[3] = 0.45, -0.50  # tox = -0.225  (sound!)

    d = select_hsrm_guided_directive(r1, g_anchor, top_k_toxic=2, top_k_keep=2)
    assert d["suppress_ids"] == [0, 1]
    assert d["preserve_ids"] == [2, 3]
    assert d["ortho_id"] not in {0, 1}
    assert d["blind_top4_false_suppression_rate"] == 0.5  # blind top-4 wrongly hurts slots 2 & 3

    s2, u2 = build_chisel2_prompt("Find the unknown quantity.", ortho=True, anchor_directive=d)
    assert "HSRM Guard:" in u2
    assert "preserve sound" in u2
    assert not re.search(r"\d", s2 + "\n" + u2), "HSRM directive prompt leaked digits!"

    # Also check blind fallback directive
    r_dec = decode_anchor_residual(encode_anchor_residual(r1))
    d_blind = select_orthogonal_anchor_directive(r_dec, top_k=2)
    assert len(d_blind["suppress_ids"]) == 2


def test_extract_sculptor_answer_and_poe_orthogonal_tiebreak() -> None:
    r1 = extract_sculptor_answer("Step analysis.\nAnswer: \\boxed{42}")
    assert r1["ans"] == "42" and not r1["is_cutoff"]

    r_cut = extract_sculptor_answer("We simplify 6 * 7 = 42", hit_token_limit=True)
    assert r_cut["ans"] == "42" and r_cut["is_cutoff"]

    assert answers_equivalent("0.5", "1/2")
    assert answers_equivalent("42.0", "42")

    e0 = torch.zeros(ANCHOR_DIM)
    e0[0] = 1.0
    e1 = torch.zeros(ANCHOR_DIM)
    e1[1] = 1.0

    cands_ortho = [
        {"chisel": 1, "ans": "10", "conf": 0.65, "r": e0, "parity_ok": True, "is_cutoff": False},
        {"chisel": 2, "ans": "10", "conf": 0.65, "r": e0, "parity_ok": True, "is_cutoff": False},
        {"chisel": 2, "ans": "20", "conf": 0.65, "r": e0, "parity_ok": True, "is_cutoff": False},
        {"chisel": 3, "ans": "20", "conf": 0.65, "r": e1, "parity_ok": True, "is_cutoff": False},
    ]
    res_full = score_poe_intersection(cands_ortho, weights=(1.0, 1.0, 1.0), lambda_poe=1.5)
    assert res_full["chosen_ans"] == "20"
    assert res_full["mean_d_perp"] > 0.99

    synth_val = [
        {
            "example_id": "v1",
            "domain": "gsm8k",
            "task_type": "gsm8k",
            "gold": "15",
            "qwen_ans": "15",
            "qwen_correct": True,
            "hsrm_prob": 0.85,
            "sympy_fail": 0,
            "det_parity_ok": True,
            "qwen_ms": 500.0,
            "r1": e0,
            "chisel2_ortho": {"ans": "15", "conf": 0.9, "ms": 800.0, "r": e1, "parity_ok": True, "is_cutoff": False},
            "chisel3_ortho": {"ans": "15", "conf": 0.9, "ms": 800.0, "r": e1, "parity_ok": True, "is_cutoff": False, "exec_ok": True},
        },
        {
            "example_id": "v2",
            "domain": "math500",
            "task_type": "math",
            "gold": "24",
            "qwen_ans": "12",
            "qwen_correct": False,
            "hsrm_prob": 0.35,
            "sympy_fail": 1,
            "det_parity_ok": True,
            "qwen_ms": 800.0,
            "r1": e0,
            "chisel2_ortho": {"ans": "24", "conf": 0.85, "ms": 1200.0, "r": e1, "parity_ok": True, "is_cutoff": False},
            "chisel3_ortho": {"ans": "24", "conf": 0.82, "ms": 900.0, "r": e1, "parity_ok": True, "is_cutoff": False, "exec_ok": True},
        },
        {
            "example_id": "v3",
            "domain": "vr",
            "task_type": "vr",
            "gold": "9",
            "qwen_ans": "7",
            "qwen_correct": False,
            "hsrm_prob": 0.40,
            "sympy_fail": 1,
            "det_parity_ok": True,
            "qwen_ms": 600.0,
            "r1": e0,
            "chisel2_ortho": {"ans": "9", "conf": 0.85, "ms": 900.0, "r": e1, "parity_ok": True, "is_cutoff": False},
            "chisel3_ortho": {"ans": "9", "conf": 0.88, "ms": 700.0, "r": e1, "parity_ok": True, "is_cutoff": False, "exec_ok": True},
        },
    ]
    cal = calibrate_beta_on_val(synth_val, {"gsm8k": 2942.56, "math500": 4595.80, "vr": 2856.81, "task1b_solve": 2278.64}, min_3dom_speedup=1.0, min_5dom_speedup=1.0)
    assert "tau_fast_map" in cal and "lambda_poe" in cal and "platt_params" in cal


def test_sandbox_sympy_exec_and_fence_processor() -> None:
    # 1. Valid SymPy equation solve
    ans, ok, st = safe_exec_sympy_code("import sympy as sp\nx = sp.Symbol('x')\nans = sp.solve(3*x - 21, x)[0]\nprint(ans)")
    assert ok and st == "ok" and ans == "7"

    # 2. Variable fallback without explicit print
    ans2, ok2, _ = safe_exec_sympy_code("from fractions import Fraction\nans = Fraction(1, 3) + Fraction(1, 6)")
    assert ok2 and ans2 == "1/2"

    # 3. Blocked dangerous imports / builtins (`os`, `open`)
    _, ok_os, st_os = safe_exec_sympy_code("import os\nprint(os.getcwd())")
    assert not ok_os and "ImportError" in st_os
    _, ok_open, st_open = safe_exec_sympy_code("open('/etc/passwd').read()")
    assert not ok_open and "NameError" in st_open

    # 4. Timeout enforcement
    _, ok_to, st_to = safe_exec_sympy_code("while True:\n    pass", timeout_s=1)
    assert not ok_to and "TimeoutError" in st_to

    # 5. Zero digits in Chisel 3 Py prompt template
    s3p, u3p = build_chisel3_py_prompt("Solve the abstract linear system.", ortho=True)
    assert not re.search(r"\d", s3p + "\n" + u3p)

    # 6. Smoke-check StopCodeFenceProcessor forces EOS after ``` fence
    class _DummyTok:
        def decode(self, ids, skip_special_tokens=True):
            return "print(ans)\n```"
    proc = StopCodeFenceProcessor(_DummyTok(), prompt_len=2, eos_id=9)
    inp = torch.zeros((1, 10), dtype=torch.long)
    sc = torch.zeros((1, 20), dtype=torch.float32)
    out_sc = proc(inp, sc)
    assert float(out_sc[0, 9].item()) > 10.0 and float(out_sc[0, 0].item()) < -100.0

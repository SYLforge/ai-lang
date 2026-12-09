"""Unit & Integrity Audit Tests for `v2_4_0_release/`."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from v2_4_0_declarative.declarative_format import run_declarative_firewall_60, verify_zero_digits_v240
from v2_4_0_declarative.router import audit_zero_domain_rules_v240
from v2_4_0_release.train_and_merge_qwen_bf16 import QWEN_MERGED_DIR
from v2_4_0_release.voi_router import (
    VoIReleaseParams,
    consensus_pick_3way_release,
    evaluate_voi_release,
    fit_fold_voi_release_estimators,
)
from v2_4_0_tournament.ai_kernel import verify_kernel_zero_digits


ROOT_DIR = Path(__file__).resolve().parent.parent


class TestReleasePipeline(unittest.TestCase):
    def test_ast_zero_domain_rules_and_zero_digits(self) -> None:
        ast_res = audit_zero_domain_rules_v240([ROOT_DIR / "voi_router.py", ROOT_DIR / "release_inference.py"])
        self.assertTrue(ast_res["clean"], f"Forbidden domain literal in runtime AST: {ast_res}")
        self.assertTrue(verify_zero_digits_v240()["clean"])
        self.assertTrue(verify_kernel_zero_digits()["clean"])

    def test_firewall_60_60(self) -> None:
        fw = run_declarative_firewall_60()
        self.assertTrue(fw["valid"])
        self.assertEqual(fw["blocked"], 60)
        self.assertEqual(fw["false_positives"], 0)

    def test_consensus_preserves_certified_kernel_and_overrides_low_parse(self) -> None:
        # 1. All 3 disagree + certified kernel -> certified kernel wins over freeform Gemma
        ans, tag = consensus_pick_3way_release("10", "42", k_exec_ok=True, k_cert_ok=True, g_ans="99")
        self.assertEqual(ans, "42")
        self.assertEqual(tag, "kernel_cert_priority")

        # 2. Correlated Q==K rejected when PARSE < 0.25 and Gemma disagrees
        ans2, tag2 = consensus_pick_3way_release("20", "20", k_exec_ok=True, k_cert_ok=True, g_ans="42", parse_p_valid=0.10)
        self.assertEqual(ans2, "42")
        self.assertEqual(tag2, "parse_override_qk")

    def test_voi_2stage_router_monotonicity(self) -> None:
        rec = {
            "example_id": "x1",
            "domain": "d_test",
            "task_type": "math500",
            "gold": "42",
            "qwen_ans": "41",
            "qwen_text": "x = 41\nAnswer: 41",
            "qwen_ms": 200.0,
            "qwen_prefill_tokens": 100,
            "total_gen_tokens": 40,
            "has_explicit_answer": True,
            "sympy_fail": 0,
            "hsrm_prob": 0.65,
            "parse_p_valid": 0.15,
            "parse_prefill_ms": 35.0,
            "parse_prefill_tokens": 120,
            "kernel_ans": "42",
            "kernel_exec_ok": True,
            "kernel_cert_ok": True,
            "kernel_ms": 350.0,
            "kernel_wire": "ans = 42",
            "gemma_repair_ans": "99",
            "gemma_repair_ms": 900.0,
            "gemma_repair_tokens": 60,
        }
        out_esc = evaluate_voi_release([rec], VoIReleaseParams(lambda_cost=0.05), mode="kernel")[0]
        self.assertTrue(out_esc["correct"])
        self.assertEqual(out_esc["final_ans"], "42")

        out_fast = evaluate_voi_release([rec], VoIReleaseParams(lambda_cost=8.0), mode="kernel")[0]
        self.assertEqual(out_fast["route"], "voi_stage1_fast")
        self.assertFalse(out_fast["correct"])

    def test_fold_estimator_and_meta(self) -> None:
        est = fit_fold_voi_release_estimators(
            [
                {"qwen_ok": False, "kernel_ans": "10", "kernel_exec_ok": True, "kernel_cert_ok": True, "gemma_repair_ans": "10", "gold": "10", "task_type": "gsm8k", "parse_prefill_ms": 40.0, "kernel_ms": 500.0, "gemma_repair_ms": 1400.0},
                {"qwen_ok": True, "kernel_ans": "5", "kernel_exec_ok": True, "kernel_cert_ok": True, "gemma_repair_ans": "5", "gold": "5", "task_type": "gsm8k", "parse_prefill_ms": 50.0, "kernel_ms": 800.0, "gemma_repair_ms": 2000.0},
            ]
        )
        self.assertGreaterEqual(est["p_k_cert_emp"], 0.55)
        m = QWEN_MERGED_DIR / "merge_meta.json"
        if m.exists():
            obj = json.loads(m.read_text(encoding="utf-8"))
            self.assertEqual(obj["ple_modified_count"], 0)
            self.assertLessEqual(obj["max_rho_k"], 1e-12)

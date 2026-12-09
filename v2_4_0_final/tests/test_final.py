"""Unit & Integrity Audit Tests for `v2_4_0_final/`."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import torch

from v2_4_0_declarative.declarative_format import run_declarative_firewall_60, verify_zero_digits_v240
from v2_4_0_declarative.router import audit_zero_domain_rules_v240
from v2_4_0_final.bayes_router import BayesVoIParams, evaluate_bayes_policy, fit_fold_voi_estimators
from v2_4_0_final.merge_oplora import GEMMA_MERGED_DIR, QWEN_MERGED_DIR
from v2_4_0_final.tiered_inference import _pack_anchored_states
from v2_4_0_final.zebralogic_eval import verify_zebralogic_answer
from v2_4_0_tournament.ai_kernel import verify_kernel_zero_digits


ROOT_DIR = Path(__file__).resolve().parent.parent


class TestFinalPipeline(unittest.TestCase):
    def test_ast_zero_domain_rules_and_zero_digits(self) -> None:
        ast_res = audit_zero_domain_rules_v240([ROOT_DIR / "bayes_router.py", ROOT_DIR / "tiered_inference.py"])
        self.assertTrue(ast_res["clean"], f"Forbidden domain literal in runtime AST: {ast_res}")
        self.assertTrue(verify_zero_digits_v240()["clean"])
        self.assertTrue(verify_kernel_zero_digits()["clean"])

    def test_firewall_60_60(self) -> None:
        fw = run_declarative_firewall_60()
        self.assertTrue(fw["valid"])
        self.assertEqual(fw["blocked"], 60)
        self.assertEqual(fw["false_positives"], 0)

    def test_pack_anchored_states_equivalence(self) -> None:
        h_seq = torch.randn(10, 3, 2560, dtype=torch.float16)
        gen_ids = [11, 12, 13, 99, 14, 15, 2]
        st = _pack_anchored_states(h_seq, gen_ids=gen_ids, id_z_end=99, eos_ids={2})
        self.assertEqual(tuple(st.shape), (4, 3, 2560))
        self.assertEqual(st.dtype, torch.float16)
        self.assertTrue(torch.allclose(st[0], h_seq[0]))
        self.assertTrue(torch.allclose(st[1], h_seq[4]))  # index 3 + 1
        self.assertTrue(torch.allclose(st[3], h_seq[6]))  # effective_len - 1 = 6

    def test_bayes_voi_1dof_monotone_escalation(self) -> None:
        rec = {
            "example_id": "x1",
            "domain": "d_test",
            "task_type": "gsm8k",
            "gold": "42",
            "qwen_ans": "41",
            "qwen_text": "x = 41\nAnswer: 41",
            "qwen_ms": 200.0,
            "qwen_prefill_tokens": 100,
            "total_gen_tokens": 40,
            "has_explicit_answer": True,
            "sympy_fail": 0,
            "hsrm_prob": 0.60,
            "parse_p_valid": 0.45,
            "parse_prefill_ms": 30.0,
            "parse_prefill_tokens": 120,
            "kernel_ans": "42",
            "kernel_exec_ok": True,
            "kernel_cert_ok": True,
            "kernel_ms": 300.0,
            "kernel_wire": "ans = 42",
            "gemma_repair_ans": "42",
            "gemma_repair_ms": 800.0,
            "gemma_repair_tokens": 60,
        }
        # Tiny lambda -> escalates & gets 42 via Kernel/Gemma
        out_esc = evaluate_bayes_policy([rec], BayesVoIParams(lambda_cost=0.01), mode="kernel")[0]
        self.assertTrue(out_esc["correct"])
        self.assertNotEqual(out_esc["route"], "bayes_stage1_fast")
        # Huge lambda -> accepts fast path
        out_fast = evaluate_bayes_policy([rec], BayesVoIParams(lambda_cost=5.0), mode="kernel")[0]
        self.assertEqual(out_fast["route"], "bayes_stage1_fast")
        self.assertFalse(out_fast["correct"])

    def test_fold_estimator_and_zebralogic_verifier(self) -> None:
        est = fit_fold_voi_estimators(
            [
                {"qwen_ok": False, "kernel_ans": "10", "gemma_repair_ans": "10", "gold": "10", "task_type": "gsm8k", "qwen_prefill_tokens": 120, "parse_prefill_ms": 35.0, "kernel_ms": 400.0, "gemma_repair_ms": 1200.0},
                {"qwen_ok": True, "kernel_ans": "5", "gemma_repair_ans": "5", "gold": "5", "task_type": "gsm8k", "qwen_prefill_tokens": 200, "parse_prefill_ms": 50.0, "kernel_ms": 800.0, "gemma_repair_ms": 2000.0},
            ]
        )
        self.assertGreaterEqual(est["r_fix_kernel"], 0.15)
        item = {"choices": ["Alice", "Bob", "Carol"], "answer": "Bob", "gold_letter": "B"}
        self.assertTrue(verify_zebralogic_answer("Bob", item))
        self.assertTrue(verify_zebralogic_answer("(B) Bob", item))
        self.assertFalse(verify_zebralogic_answer("Alice", item))

    def test_merged_meta_and_contamination_if_present(self) -> None:
        for d in (QWEN_MERGED_DIR, GEMMA_MERGED_DIR):
            m = d / "merge_meta.json"
            if m.exists():
                obj = json.loads(m.read_text(encoding="utf-8"))
                self.assertEqual(obj["ple_modified_count"], 0)
                self.assertLessEqual(obj["max_rho_k"], 1e-12)
        c_p = ROOT_DIR / "contamination_audit.json"
        if c_p.exists():
            c = json.loads(c_p.read_text(encoding="utf-8"))
            self.assertEqual(c["test_overlaps"], 0)
            self.assertEqual(c["zebralogic_overlaps"], 0)

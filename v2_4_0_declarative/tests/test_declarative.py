"""Unit & Integrity Audit Tests for AI-Lang 2.4.0 Declarative Isolation."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from v2_3_0_beta.anchors import run_beta_firewall_60
from v2_4_0_tournament.ai_kernel import build_ai_kernel_prompt, execute_ai_kernel, verify_kernel_zero_digits
from v2_4_0_declarative.declarative_format import (
    check_declarative_sympy_consistency,
    compress_verified_declarative,
    format_parse_user_prompt,
    parse_declarative_trace,
    run_declarative_firewall_60,
    truncate_steps_from_masprism,
    verify_zero_digits_v240,
)
from v2_4_0_declarative.router import (
    audit_zero_domain_rules_v240,
    decide_item_v240,
)


ROOT_DIR = Path(__file__).resolve().parent.parent


class TestDeclarativeCore(unittest.TestCase):
    def test_zero_digit_prompts(self) -> None:
        zd = verify_zero_digits_v240()
        self.assertTrue(zd["clean"], f"Static prompts contain digits: {zd}")
        zk = verify_kernel_zero_digits()
        self.assertTrue(zk["clean"], f"Kernel prompts contain digits: {zk}")

    def test_ast_zero_domain_rules(self) -> None:
        res = audit_zero_domain_rules_v240(
            [
                ROOT_DIR / "router.py",
                ROOT_DIR / "parse_masprism.py",
                ROOT_DIR / "declarative_format.py",
            ]
        )
        self.assertTrue(res["clean"], f"Forbidden domain literals in runtime AST: {res}")

    def test_firewalls_60_60(self) -> None:
        fw = run_declarative_firewall_60()
        self.assertTrue(fw["valid"])
        self.assertEqual(fw["blocked"], 60)
        self.assertEqual(fw["false_positives"], 0)

        fw_beta = run_beta_firewall_60()
        self.assertEqual(fw_beta["blocked"], 60)
        self.assertEqual(fw_beta["false_positives"], 0)

    def test_parse_and_stage2_lossless_compression(self) -> None:
        raw = (
            "Sure, let's solve this step by step!\n"
            "### Step 1\n"
            "a = 12 * 3 = 36\n"
            "Therefore we add 4.\n"
            "b = a + 4 = 40\n"
            "check: 40 - 4 = 36\n"
            "Answer: 40\n"
        )
        comp = compress_verified_declarative(raw, "40", "gsm8k")
        self.assertIsNotNone(comp)
        assert comp is not None
        self.assertNotIn("Sure, let's solve", comp)
        self.assertNotIn("### Step 1", comp)
        self.assertIn("a = 12 * 3 = 36", comp)
        tr = parse_declarative_trace(comp)
        self.assertEqual(tr.answer, "40")
        self.assertTrue(tr.has_explicit_answer)
        sym = check_declarative_sympy_consistency(tr)
        self.assertEqual(sym["sympy_fail"], 0)

        # Bad numeric equality must be flagged
        bad_tr = parse_declarative_trace("x = 2 + 3 = 6\nAnswer: 6")
        bad_sym = check_declarative_sympy_consistency(bad_tr)
        self.assertEqual(bad_sym["sympy_fail"], 1)
        self.assertEqual(bad_sym["first_fail_idx"], 0)

        # Deduplication, single-variable folding, and no synthetic check: line
        dup_raw = (
            "Rate: x = 12 * 3\n"
            "x = 36\n"
            "x = 36\n"
            "Total: y = x + 4\n"
            "y = 40\n"
            "Answer: 40\n"
        )
        dup_comp = compress_verified_declarative(dup_raw, "40", "gsm8k")
        self.assertIsNotNone(dup_comp)
        assert dup_comp is not None
        self.assertIn("Rate: x = 12 * 3 = 36", dup_comp)
        self.assertIn("Total: y = x + 4 = 40", dup_comp)
        self.assertNotIn("check:", dup_comp)
        self.assertEqual(dup_comp.count("x = "), 1)

    def test_masprism_truncation_and_parse_prompt(self) -> None:
        steps = ["a = 2", "b = a + 3 = 5", "c = b * 4 = 20"]
        self.assertEqual(truncate_steps_from_masprism(steps, 1), ["a = 2"])
        self.assertEqual(truncate_steps_from_masprism(steps, 0), [])
        up = format_parse_user_prompt("Find c", steps, "20")
        self.assertIn("Candidate derivation:\na = 2\nb = a + 3 = 5", up)
        self.assertIn("Final Answer: 20", up)

    def test_low_dof_router_modes(self) -> None:
        base_rec = {
            "example_id": "ex1",
            "domain": "d_test",
            "task_type": "gsm8k",
            "gold": "42",
            "qwen_ans": "41",
            "qwen_text": "x = 40 + 1\nAnswer: 41",
            "qwen_ms": 200.0,
            "qwen_prefill_tokens": 100,
            "total_gen_tokens": 20,
            "hsrm_prob": 0.40,
            "has_explicit_answer": True,
            "sympy_fail": 0,
            "parse_p_valid": 0.25,
            "parse_prefill_ms": 30.0,
            "parse_prefill_tokens": 120,
            "kernel_ans": "42",
            "kernel_exec_ok": True,
            "kernel_cert_ok": True,
            "kernel_ms": 180.0,
            "kernel_prefill_tokens": 100,
            "kernel_decode_tokens": 30,
            "gemma_repair_ans": "42",
            "gemma_repair_ms": 350.0,
            "gemma_repair_tokens": 45,
            "gemma_repair_prefill_tokens": 120,
        }
        # Fast-path bypass when tau_fast <= 0.40
        o_fast = decide_item_v240(base_rec, tau_fast=0.30, tau_parse=0.80, mode="pure")
        self.assertEqual(o_fast["route"], "hsrm_fast")
        self.assertFalse(o_fast["correct"])

        # Pure escalation
        o_pure = decide_item_v240(base_rec, tau_fast=0.80, tau_parse=0.70, mode="pure")
        self.assertEqual(o_pure["route"], "gemma_masprism_pure")
        self.assertTrue(o_pure["correct"])

        # Kernel certified shortcut (skips Gemma decode!)
        o_kern = decide_item_v240(base_rec, tau_fast=0.80, tau_parse=0.70, mode="kernel")
        self.assertEqual(o_kern["route"], "kernel_certified")
        self.assertTrue(o_kern["correct"])
        self.assertEqual(o_kern["repair_tokens"], 0)

    def test_ai_kernel_prompt_and_exec_smoke(self) -> None:
        sys_p, usr_p = build_ai_kernel_prompt("Find x if x + 3 = 10.")
        self.assertIsInstance(sys_p, str)
        self.assertIn("Problem:", usr_p)
        res = execute_ai_kernel("```python\nans = 10 - 3\nprint(ans)\n```", timeout_s=2.0)
        self.assertTrue(res.exec_ok)
        self.assertEqual(res.ans, "7")

    def test_contamination_audit_if_present(self) -> None:
        contam_p = ROOT_DIR / "contamination_audit.json"
        if contam_p.exists():
            data = json.loads(contam_p.read_text(encoding="utf-8"))
            self.assertTrue(data["zero_contamination"])
            self.assertEqual(data["test_overlaps"], 0)
            self.assertEqual(data["val_test_overlaps"], 0)
            self.assertEqual(data["svamp_vs_val_overlaps"], 0)
            self.assertEqual(data["strict_isolation_cross_model_outputs"], 0)


if __name__ == "__main__":
    unittest.main()

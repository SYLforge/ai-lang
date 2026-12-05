"""Unit tests for AI-Lang 2.1.1 selective Fast-Path gate, calibration, and Diff arbitrator."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from v2_1_interagent.protocol import DiscretePacketFirewall, parse_canonical_wire
from v2_1_interagent.v2_1_1_gate_and_arb import (
    GreedyLogprobCollector,
    StopAfterAnswerProcessor,
    build_direct_a1_verify_prompt,
    build_disjoint_calibration_split,
    calibrate_policy_on_validation,
    clean_answer_text,
    compute_agent_confidence,
    format_contrastive_reg_diff,
    verify_packet_sympy_chained,
)


def test_greedy_logprob_collector_exact_parity() -> None:
    torch.manual_seed(0)
    coll = GreedyLogprobCollector(top_k=64)
    logits = torch.tensor(
        [
            [12.0, 1.0, -3.0, 0.5] + [-8.0] * 124,
            [3.0, 4.5, 4.2, -1.0] + [-6.0] * 124,
        ],
        dtype=torch.float32,
    )
    dummy_ids = torch.zeros((2, 4), dtype=torch.long)
    out_scores = coll(dummy_ids, logits)
    assert out_scores is logits

    exact_max_lp = F.log_softmax(logits, dim=-1).max(dim=-1).values
    p_mean_0, p_ans_0 = coll.extract_sequence_probs(0, num_tokens=1, z_tokens=0)
    assert abs(math.log(p_mean_0) - float(exact_max_lp[0].item())) < 1e-4
    assert abs(p_mean_0 - p_ans_0) < 1e-6

    p_mean_1, _ = coll.extract_sequence_probs(1, num_tokens=1, z_tokens=0)
    assert abs(math.log(p_mean_1) - float(exact_max_lp[1].item())) < 1e-3

    # Exact parity when vocab <= 64
    coll_small = GreedyLogprobCollector(top_k=64)
    small_logits = logits[:, :32]
    coll_small(dummy_ids, small_logits)
    exact_small = F.log_softmax(small_logits, dim=-1).max(dim=-1).values
    pm_s, _ = coll_small.extract_sequence_probs(1, num_tokens=1, z_tokens=0)
    assert abs(math.log(pm_s) - float(exact_small[1].item())) < 1e-5


def test_sympy_chained_verifier_task1b_vr_gsm8k() -> None:
    pkt_chain = parse_canonical_wire(
        "<Z_START> <Op_0> <Role_1> <REG> Vega=43 <Op_4> <Role_2> <REG> Kestrel = Vega - 4 = 39 "
        "<Op_8> <Role_3> <REG> Orion = 2 * Kestrel + 1 = 79 <Z_END>"
    )
    res_chain = verify_packet_sympy_chained(pkt_chain, "Answer: 79")
    assert res_chain["n_eq"] == 2
    assert res_chain["n_ok"] == 2
    assert res_chain["n_fail"] == 0
    assert res_chain["full_pass"] is True
    assert res_chain["ans_in_reg"] is True
    assert clean_answer_text("Answer: 79") == "79"

    pkt_bad = parse_canonical_wire(
        "<Z_START> <Op_2> <Role_1> <REG> step1: 12 * 4 = 48 "
        "<Op_5> <Role_6> <REG> wrong: 48 + 7 = 99 <Z_END>"
    )
    res_bad = verify_packet_sympy_chained(pkt_bad, "99")
    assert res_bad["n_eq"] == 2
    assert res_bad["n_ok"] == 1
    assert res_bad["n_fail"] == 1
    assert res_bad["full_pass"] is False

    conf_good = compute_agent_confidence(res_chain, 0.98, 0.99, True, False, 30, 96)
    conf_bad = compute_agent_confidence(res_bad, 0.90, 0.88, True, False, 30, 96)
    assert conf_good > 0.90
    assert conf_bad < conf_good - 0.30

    # Symbolic equations `(4-3)x = 35-30`, builtin names `sum=5`, and pure state trace
    pkt_sym = parse_canonical_wire(
        "<Z_START> <Op_0> <Role_1> <REG> (4-3)x = 35-30 = 5 <Op_1> <Role_2> <REG> sum = 5 <Z_END>"
    )
    res_sym = verify_packet_sympy_chained(pkt_sym, "5")
    assert res_sym["n_fail"] == 0

    pkt_state = parse_canonical_wire(
        "<Z_START> <Op_0> <Role_1> <REG> A=12,B=12 <Op_1> <Role_2> <REG> A=15,B=11 <Z_END>"
    )
    res_state = verify_packet_sympy_chained(pkt_state, "15")
    assert res_state["is_pure_state_trace"] is True
    assert res_state["n_assign"] == 4


def test_stop_after_answer_processor_newline_only() -> None:
    class _DummyTok:
        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return "".join(chr(i) for i in ids if 1 <= i < 128)

    tok = _DummyTok()
    prompt_len = 4
    eos_id = 0
    proc = StopAfterAnswerProcessor(tok, prompt_len=prompt_len, eos_id=eos_id)

    # Without trailing newline (e.g. "Answer: 3.5"), MUST NOT trigger early stop on '.'!
    seq_no_nl = [ord(c) for c in "XXXXStep 1.\nAnswer: 3.5"]
    inp1 = torch.tensor([seq_no_nl], dtype=torch.long)
    sc1 = torch.zeros((1, 128), dtype=torch.float32)
    # Force gen_len even by padding one dummy char before Step if needed
    assert (inp1.shape[1] - prompt_len) >= 8
    if (inp1.shape[1] - prompt_len) % 2 == 1:
        seq_no_nl = [ord(c) for c in "XXXXStep 10.\nAnswer: 3.5"]
        inp1 = torch.tensor([seq_no_nl], dtype=torch.long)
    out1 = proc(inp1, sc1.clone())
    assert 0 not in proc.done
    assert float(out1[0, eos_id].item()) == 0.0

    # With trailing newline ("Answer: 3.5\n"), MUST trigger EOS cleanly
    seq_with_nl = seq_no_nl + [ord("\n"), ord("x")] if ((len(seq_no_nl) + 1 - prompt_len) % 2 == 1) else seq_no_nl + [ord("\n")]
    inp2 = torch.tensor([seq_with_nl], dtype=torch.long)
    out2 = proc(inp2, sc1.clone())
    assert 0 in proc.done
    assert float(out2[0, eos_id].item()) == 20.0
    assert float(out2[0, 1].item()) == -1e4


def test_contrastive_reg_diff_prefix_and_divergence() -> None:
    pkt_q = parse_canonical_wire(
        "<Z_START> <Op_0> <Role_1> <REG> base=12*3=36 "
        "<Op_2> <Role_4> <REG> tax=36*0.1=3.6 "
        "<Op_7> <Role_6> <REG> total=36-3.6=32.4 <Z_END>"
    )
    pkt_g = parse_canonical_wire(
        "<Z_START> <Op_0> <Role_1> <REG> base=12*3=36 "
        "<Op_2> <Role_4> <REG> tax=36*0.1=3.6 "
        "<Op_7> <Role_6> <REG> total=36+3.6=39.6 <Z_END>"
    )
    sq = verify_packet_sympy_chained(pkt_q, "32.4")
    sg = verify_packet_sympy_chained(pkt_g, "39.6")
    diff_txt, stats = format_contrastive_reg_diff(pkt_q, "32.4", sq, pkt_g, "39.6", sg)
    assert "Shared steps: (1) base=12*3=36 ; (2) tax=36*0.1=3.6" in diff_txt
    assert "Agent 1 (final=32.4, sympy=3/3): (3) total=36-3.6=32.4" in diff_txt
    assert "Agent 2 (final=39.6, sympy=3/3): (3) total=36+3.6=39.6" in diff_txt
    assert stats["shared_reg_slots"] == 2
    assert stats["agent1_diff_slots"] == 1
    assert stats["agent2_diff_slots"] == 1


def test_disjoint_calibration_split_zero_overlap() -> None:
    val_sets, audit = build_disjoint_calibration_split(seed=20261)
    assert audit["zero_overlap_verified"] is True
    assert audit["val_test_overlaps"] == 0
    assert audit["counts"] == {"task1b_solve": 30, "gsm8k": 60, "math500": 60, "vr": 40}
    assert len(val_sets["math500"]) == 60


def test_calibrate_policy_selects_valid_thresholds_and_firewall_integration() -> None:
    fw = DiscretePacketFirewall()
    clean_p = parse_canonical_wire("<Z_START> <Op_0> <Role_1> <REG> 5*4=20 <Op_1> <Role_7> <REG> 20+3=23 <Z_END>")
    assert fw.inspect_packet(clean_p).allowed is True

    # Build synthetic validation records where high conf => right, low conf => fixed by Diff Arb
    def _rec(ok: bool, conf: float, ans: str, full_pass: bool = True, arb_ok: bool = True):
        return {
            "task_type": "gsm8k",
            "ok": ok,
            "conf": conf,
            "ans": ans,
            "ms": 500.0,
            "arb_ok": arb_ok,
            "arb_ms": 900.0,
            "sym": {"full_pass": full_pass, "n_eq": 2, "n_ok": 2 if full_pass else 1, "n_fail": 0 if full_pass else 1},
        }

    q_items = (
        [_rec(True, 0.96, "10", True, True) for _ in range(12)]
        + [_rec(False, 0.65, "11", False, True) for _ in range(4)]
        + [_rec(True, 0.68, "12", False, True) for _ in range(4)]
    )
    g_items = (
        [_rec(True, 0.95, "10", True, True) for _ in range(12)]
        + [_rec(True, 0.92, "99", True, True) for _ in range(4)]
        + [_rec(False, 0.60, "77", False, True) for _ in range(4)]
    )

    val_q = {
        "overlap_audit": {"val_test_overlaps": 0},
        "domains": {
            "task1b_solve": {"items": [_rec(True, 0.98, "5") for _ in range(10)]},
            "gsm8k": {"items": q_items},
            "vr": {"items": q_items},
            "math500": {"items": q_items},
        },
    }
    val_g = {
        "domains": {
            "task1b_solve": {"items": [_rec(True, 0.97, "5") for _ in range(10)]},
            "gsm8k": {"items": g_items},
            "vr": {"items": g_items},
            "math500": {"items": g_items},
        },
    }
    cal = calibrate_policy_on_validation(val_q, val_g)
    assert "gsm8k" in cal["locked_domain_tau_conf"]
    assert "v1_p3_mix" in cal["locked_domain_tau_conf"]
    assert "locked_domain_tau_direct" in cal
    assert "prefer_gemma_on_pure_state_trace" in cal
    assert "prefer_clean_sympy_on_conflict" in cal
    assert cal["locked_domain_tau_conf"]["gsm8k"] == cal["locked_domain_tau_conf"]["v1_p3_mix"]
    assert cal["locked_domain_tau_direct"]["gsm8k"] <= cal["locked_domain_tau_conf"]["gsm8k"]
    assert 0.50 <= cal["locked_domain_tau_conf"]["task1b_solve"] <= 0.93

    # Verify line-by-line `[Agent 1 Solution Draft]` formatter & `is_pure_state_trace` never routing to Direct
    class _TokStub:
        def apply_chat_template(self, msgs: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
            del tokenize, add_generation_prompt
            return f"{msgs[0]['content']}\n---\n{msgs[1]['content']}"

    prompt_txt = build_direct_a1_verify_prompt(_TokStub(), "2+3=?", clean_p, "23")
    assert "[Agent 1 Solution Draft]\n5*4=20\n20+3=23\nAnswer: 23" in prompt_txt

    from v2_1_interagent.v2_1_1_gate_and_arb import _simulate_val_family

    st_q = {
        "task_type": "verifiable_reasoning",
        "ok": False,
        "conf": 0.40,
        "ans": "10",
        "ms": 500.0,
        "direct_arb_ok": False,
        "direct_arb_ms": 900.0,
        "sym": {"full_pass": False, "n_eq": 0, "n_ok": 0, "n_fail": 0, "is_pure_state_trace": True},
    }
    st_g = {
        "task_type": "verifiable_reasoning",
        "ok": True,
        "conf": 0.85,
        "ans": "20",
        "ms": 600.0,
        "sym": {"full_pass": False, "n_eq": 0, "n_ok": 0, "n_fail": 0, "is_pure_state_trace": True},
    }
    sim_st = _simulate_val_family(
        [st_q],
        [st_g],
        tau_fast=0.90,
        tau_direct=0.80,
        prefer_gemma_state_trace=True,
    )
    assert sim_st["direct_stage3_rate"] == 0.0
    assert sim_st["stage2_rate"] == 1.0
    assert sim_st["accuracy"] == 1.0

"""Unit tests for AI-Lang 2.4.0 / 2.3.1 Candidate (PARSE, MASPrism, CoDE-Stop, cuBLAS AR Wire)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path
import re

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from v2_3_0_beta.anchors import ANCHOR_DIM, decode_anchor_residual, encode_anchor_residual, run_beta_firewall_60
from v2_4_pareto import code_stop, prefill_verifier
from v2_4_pareto.code_stop import (
    CoDEStopProcessor,
    UniversalPolicyParams,
    build_masprism_repair_prompt,
    decode_ar_cublas,
    encode_ar_cublas,
    evaluate_v24_policy,
    verify_zero_numeric_examples_v24,
)
from v2_4_pareto.prefill_verifier import (
    Gemma4FullAttentionCapture,
    compute_parse_and_masprism_from_arrays,
)


def test_zero_digit_prompts_and_zero_domain_branching() -> None:
    audit = verify_zero_numeric_examples_v24()
    assert audit["clean"] is True, f"Forbidden numeric examples found: {audit['violations']}"

    forbidden_doms = ("gsm8k", "math500", "v1_p3_mix", "svamp", "task1b")
    for obj in (
        code_stop.decide_item_v24,
        code_stop.evaluate_v24_policy,
        code_stop.build_masprism_repair_prompt,
        code_stop.CoDEStopProcessor,
        prefill_verifier.format_packet_for_prefill,
        prefill_verifier.compute_parse_and_masprism_from_arrays,
    ):
        src = inspect.getsource(obj).lower()
        for d in forbidden_doms:
            assert d not in src, f"Domain rule leak '{d}' found inside {obj.__name__}"

    # Verify unnecessary v2.3.0-beta pieces (`lambda_poe`, eager `fwht_64_butterfly`) are removed from v2.4 candidate logic
    for obj in (
        code_stop.UniversalPolicyParams,
        code_stop.decide_item_v24,
        code_stop.evaluate_v24_policy,
        code_stop.calibrate_v24_pareto_on_val,
        code_stop.encode_ar_cublas,
        code_stop.decode_ar_cublas,
        code_stop.benchmark_fused_hsrm_anchor_cublas,
    ):
        src_v24 = inspect.getsource(obj)
        assert "lambda_poe" not in src_v24
        assert "fwht_64_butterfly" not in src_v24

    for mod in (code_stop, prefill_verifier):
        mod_src = Path(mod.__file__).read_text(encoding="utf-8")
        assert "fwht_64_butterfly" not in mod_src


def test_masprism_root_cause_backtracing_accuracy() -> None:
    # Trace with 3 steps + Answer span: tokens 0..15 (q_start=4)
    # Step 0: tokens [4, 7), Step 1: [7, 10), Step 2: [10, 13), Answer: [13, 16)
    q_start = 4
    step_spans = [(4, 7), (7, 10), (10, 13)]
    math_spans = [(5, 7), (8, 10), (11, 13)]
    ans_span = (13, 16)

    # Case A: Step 0 has high anomaly (a[0] ~ 1.35) and Step 2 attends heavily to Step 0
    tok_nll = np.array(
        [
            0.1, 1.5, 1.5,  # Step 0 math [5,7) -> mean_nll=1.5
            0.1, 0.2, 0.2,  # Step 1 -> clean
            0.1, 1.8, 1.8,  # Step 2 -> loud symptom (mean_nll=1.8)
            0.2, 0.2, 0.2,  # Answer
        ],
        dtype=np.float32,
    )
    tok_margin = np.array(
        [
            0.95, 0.10, 0.10,  # Step 0 low margin -> a[0]=1.5*0.9=1.35
            0.95, 0.90, 0.90,  # Step 1 high margin
            0.95, 0.08, 0.08,  # Step 2 -> a[2]=1.8*0.92=1.656 (symptom s*=2)
            0.95, 0.95, 0.95,
        ],
        dtype=np.float32,
    )
    mean_attn = np.full((12, 16), 0.01, dtype=np.float32)
    # Step 2 queries (rel rows 6..9) focus strongly on Step 0 keys [4:7]
    mean_attn[6:9, 4:7] = 0.25
    mean_attn[6:9, 7:10] = 0.02

    res_a = compute_parse_and_masprism_from_arrays(
        tok_nll, tok_margin, mean_attn, q_start, step_spans, math_spans, ans_span
    )
    assert res_a["symptom_step"] == 2
    assert res_a["root_cause_step"] == 0
    assert res_a["backtraced"] is True
    assert res_a["prefix_keep_len"] == 0
    assert res_a["prefill_only_keep_len"] == 2

    # Case B: Step 0 clean, Step 1 is true root cause, Step 2 attends mostly to Step 1 -> keep Step 0 (len=1)
    tok_nll_b = np.array([0.1, 0.1, 0.1, 0.1, 1.4, 1.4, 0.1, 1.7, 1.7, 0.2, 0.2, 0.2], dtype=np.float32)
    tok_mar_b = np.array([0.95, 0.95, 0.95, 0.95, 0.12, 0.12, 0.95, 0.10, 0.10, 0.95, 0.95, 0.95], dtype=np.float32)
    mean_attn_b = np.full((12, 16), 0.01, dtype=np.float32)
    mean_attn_b[6:9, 4:7] = 0.02
    mean_attn_b[6:9, 7:10] = 0.28

    res_b = compute_parse_and_masprism_from_arrays(
        tok_nll_b, tok_mar_b, mean_attn_b, q_start, step_spans, math_spans, ans_span
    )
    assert res_b["symptom_step"] == 2
    assert res_b["root_cause_step"] == 1
    assert res_b["backtraced"] is True
    assert res_b["prefix_keep_len"] == 1


def test_causal_attention_hook_parity() -> None:
    torch.manual_seed(7)

    class _DummyNorm(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.rms_norm(x, (x.shape[-1],), self.w, 1e-6)

    class _TinyAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.head_dim = 8
            self.num_key_value_groups = 2
            self.scaling = 1.0
            self.layer_type = "full_attention"
            self.store_full_length_kv = False
            self.is_kv_shared_layer = False
            self.q_proj = nn.Linear(16, 32, bias=False)
            self.k_proj = nn.Linear(16, 16, bias=False)
            self.q_norm = _DummyNorm(8)
            self.k_norm = _DummyNorm(8)

        def forward(self, hidden_states, position_embeddings, attention_mask=None, shared_kv_states=None):
            b, l, _ = hidden_states.shape
            cos, sin = position_embeddings
            from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb, repeat_kv

            q = self.q_norm(self.q_proj(hidden_states).view(b, l, 4, 8))
            q = apply_rotary_pos_emb(q, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            k = self.k_norm(self.k_proj(hidden_states).view(b, l, 2, 8))
            k = apply_rotary_pos_emb(k, cos, sin, unsqueeze_dim=2).transpose(1, 2)
            k_rep = repeat_kv(k, self.num_key_value_groups)
            scores = torch.matmul(q, k_rep.transpose(-2, -1))
            mask = torch.triu(torch.ones(l, l, dtype=torch.bool), diagonal=1).unsqueeze(0).unsqueeze(0)
            if attention_mask is not None:
                mask = mask | (attention_mask[:, None, None, :] == 0)
            probs = F.softmax(scores.masked_fill(mask, -1e9), dim=-1).mean(dim=1)
            return probs, None

    class _TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Module()])
            self.layers[0].self_attn = _TinyAttn()

    m = _TinyModel().eval()
    x = torch.randn(2, 10, 16)
    cos = torch.ones(1, 10, 8)
    sin = torch.zeros(1, 10, 8)
    attn_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)

    q_start = 5
    with Gemma4FullAttentionCapture(m, layer_indices=(0,)) as cap:
        cap.q_start = q_start
        cap.attention_mask = attn_mask
        cap.enabled = True
        ref_probs, _ = m.layers[0].self_attn(hidden_states=x, position_embeddings=(cos, sin), attention_mask=attn_mask)
        cap_probs = cap.mean_attention()

    assert cap_probs is not None
    assert cap_probs.shape == (2, 5, 10)
    assert torch.allclose(cap_probs, ref_probs[:, q_start:, :], atol=1e-5)
    # Causal check: future keys strictly 0, padding keys on row 0 strictly 0
    assert float(cap_probs[0, 0, :2].abs().max().item()) == 0.0
    assert float(cap_probs[:, 0, 6:].abs().max().item()) == 0.0


class _SimpleWordTok:
    """Minimal deterministic tokenizer for CoDEStopProcessor unit testing."""

    def __init__(self, vocab: list[str]) -> None:
        self.id_to_tok = list(vocab)
        self.tok_to_id = {t: i for i, t in enumerate(vocab)}

    def encode_tokens(self, toks: list[str]) -> list[int]:
        return [self.tok_to_id[t] for t in toks]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        out = []
        for i in ids:
            t = self.id_to_tok[int(i)]
            if skip_special_tokens and t == "<turn|>":
                continue
            out.append(t)
        return "".join(out)


def test_codestop_answer_and_loop_termination() -> None:
    vocab = ["<eos>", "<turn|>", "x", "=", "4", "2", "\n", "Answer:", " ", "\\boxed{", "}", "Note", " loop", " a", " b"]
    tok = _SimpleWordTok(vocab)
    eos_id = 0

    # 1. Immediate stop after Answer: 42\n ONLY when enable_codestop=True; untouched when False
    seq = tok.encode_tokens(["x", "=", "Answer:", " ", "4", "2", "\n", "Note"])
    ids = torch.tensor([seq], dtype=torch.long)  # gen_len = 6 (even >= 4)
    p_ans_on = CoDEStopProcessor(tok, prompt_len=2, eos_id=eos_id, batch_size=1, enable_codestop=True, top_k=8)
    p_ans_off = CoDEStopProcessor(tok, prompt_len=2, eos_id=eos_id, batch_size=1, enable_codestop=False, top_k=8)
    scores = torch.zeros(1, len(vocab))
    scores[0, 3] = 5.0
    out_on = p_ans_on(ids, scores.clone())
    out_off = p_ans_off(ids, scores.clone())
    assert int(out_on.argmax(dim=-1).item()) == eos_id
    assert p_ans_on.stop_reasons[0] == "answer_complete"
    assert int(out_off.argmax(dim=-1).item()) == 3
    assert 0 not in p_ans_off.stop_reasons

    # 2. Confidence saturation stop after \boxed{42} when enable_codestop=True vs NOT triggered when False
    seq_box = tok.encode_tokens(["x"] * 18 + ["\\boxed{", "4", "2", "}"])  # gen_len = 20
    ids_box = torch.tensor([seq_box], dtype=torch.long)
    p_on = CoDEStopProcessor(tok, prompt_len=2, eos_id=eos_id, batch_size=1, enable_codestop=True, top_k=8)
    p_off = CoDEStopProcessor(tok, prompt_len=2, eos_id=eos_id, batch_size=1, enable_codestop=False, top_k=8)
    for _ in range(9):
        hi_scores = torch.full((1, len(vocab)), -5.0)
        hi_scores[0, 2] = 6.0  # very confident, low entropy
        out_on = p_on(ids_box[:, :-1], hi_scores.clone()) if _ < 8 else p_on(ids_box, hi_scores.clone())
        out_off = p_off(ids_box[:, :-1], hi_scores.clone()) if _ < 8 else p_off(ids_box, hi_scores.clone())
    assert int(out_on.argmax(dim=-1).item()) == eos_id
    assert p_on.stop_reasons[0] == "codestop_stabilized"
    assert int(out_off.argmax(dim=-1).item()) == 2
    assert 0 not in p_off.stop_reasons

    # 3. Degenerate 6-gram loop guard (enable_codestop=True)
    loop_unit = [" a", " b", " loop", " a", " b", "x"]
    seq_loop = tok.encode_tokens(["x", "="] + loop_unit * 16)  # prompt=2, gen_len=96
    ids_loop = torch.tensor([seq_loop], dtype=torch.long)
    p_loop = CoDEStopProcessor(tok, prompt_len=2, eos_id=eos_id, batch_size=1, enable_codestop=True, top_k=8)
    sc_loop = torch.zeros(1, len(vocab))
    sc_loop[0, 3] = 2.0
    out_loop = p_loop(ids_loop, sc_loop)
    assert int(out_loop.argmax(dim=-1).item()) == eos_id
    assert p_loop.stop_reasons[0] == "codestop_loop"


def test_cublas_ar_wire_and_firewall_60() -> None:
    rng = np.random.default_rng(123)
    for _ in range(10):
        v = rng.normal(size=ANCHOR_DIM).astype(np.float32)
        p_cublas = encode_ar_cublas(v)
        p_ref = encode_anchor_residual(v)
        assert len(p_cublas) == 27
        assert p_cublas == p_ref
        d_cublas = decode_ar_cublas(p_cublas)
        d_ref = decode_anchor_residual(p_ref)
        assert float((d_cublas - d_ref).abs().max().item()) < 1e-5

    fw = run_beta_firewall_60(seed=20265)
    assert fw["blocked"] == 60
    assert fw["false_positives"] == 0


def test_prefill_b1_latency_and_policy_smoke() -> None:
    # Verify universal policy smoke check on synthetic record (zero domain branching)
    rec = {
        "example_id": "dummy_1",
        "domain": "unknown_dom",
        "task_type": "gsm",
        "query": "x = a + b",
        "gold": "42",
        "qwen_ans": "42",
        "qwen_correct": True,
        "qwen_ms": 400.0,
        "hsrm_prob": 0.72,
        "sympy_fail": 0,
        "det_parity_ok": True,
        "is_pure_state_trace": False,
        "parse": {
            "prefill_ms": 35.0,
            "p_prefill_valid": 0.90,
            "ans_mean_nll": 0.25,
        },
        "repair_full": {"ans": "42", "ms": 900.0, "is_cutoff": False, "parity_ok": True, "conf": 0.9, "gen_tokens": 40},
    }
    p = UniversalPolicyParams("test", 0.85, 0.65, 1.0, 0.70, 0.50, 0.70)
    ev = evaluate_v24_policy([rec], p)
    assert ev["domains"]["unknown_dom"]["fast_accept_rate"] == 1.0
    assert ev["domains"]["unknown_dom"]["acc"] == 1.0

    pf_path = Path("v2_4_pareto/results/preflight_report.json")
    if pf_path.exists():
        pf = json.loads(pf_path.read_text(encoding="utf-8"))
        assert pf["passed"] is True
        assert pf["prefill_b1_median_ms"] <= 100.0
        assert pf["peak_vram_gb"] <= 10.0

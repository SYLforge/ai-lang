"""Unit tests for AI-Lang 2.2 (data zero-leakage, HSRM hooks/probe, Evidentiality, ECC parity)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from v2_1_interagent.protocol import AILangPacketV21
from v2_2_ecc_hsrm.data_and_audit import _is_forbidden, _normalize_svamp_answer, _svamp_query
from v2_2_ecc_hsrm.evidentiality_and_ecc import (
    build_full_repair_ablation_prompt,
    build_truncate_repair_prompt,
    calibrate_v2_2_policy,
    check_deterministic_parity,
    parse_chk_bwd_syndrome,
    resolve_v2_2_decision,
    tag_packet_evidentiality,
)
from v2_2_ecc_hsrm.hsrm import (
    SCALAR_FEATURE_DIM,
    BatchedHSRMEnsemble,
    HSRMProbe,
    RichLogprobCollector,
    ZeroOverheadHSRMCollector,
    compute_roc_auc,
    extract_scalar_features,
    find_qwen_decoder_layers,
    train_hsrm_5fold_cv,
)
from v2_hangul.data import _normalize_problem_for_dedup, _problem_sha256


class _TinyDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (self.proj(x),)


class _TinyQwenLikeModel(nn.Module):
    def __init__(self, n_layers: int = 20, hidden_size: int = 32) -> None:
        super().__init__()

        class _Cfg:
            pass

        cfg = _Cfg()
        cfg.hidden_size = hidden_size
        self.config = cfg
        self.embed = nn.Embedding(64, hidden_size)
        self.layers = nn.ModuleList([_TinyDecoderLayer(hidden_size) for _ in range(n_layers)])
        self.lm_head = nn.Linear(hidden_size, 64)


def test_svamp_helpers_and_leakage_guard() -> None:
    row = {
        "ID": "sv1",
        "Body": "Tom has 12 apples",
        "Question": "He buys 5 more. How many apples does he have?",
        "Answer": "17.0",
    }
    q = _svamp_query(row)
    assert q == "Tom has 12 apples. He buys 5 more. How many apples does he have?"
    assert _normalize_svamp_answer(row["Answer"]) == "17"

    f_shas = {_problem_sha256(q)}
    f_norms = {_normalize_problem_for_dedup(q)}
    f_pref = {_normalize_problem_for_dedup(q)[:80]}
    assert _is_forbidden(q.upper(), f_shas, f_norms, f_pref)
    assert not _is_forbidden("Completely unrelated math word problem with 99 cats.", f_shas, f_norms, f_pref)


def test_hsrm_collector_extracts_exact_step_states_zero_leaked_hooks() -> None:
    model = _TinyQwenLikeModel(n_layers=20, hidden_size=32)
    layers, hdim = find_qwen_decoder_layers(model)
    assert len(layers) == 20 and hdim == 32

    collector = ZeroOverheadHSRMCollector(
        model,
        batch_size=2,
        max_steps=8,
        layer_indices=(9, 14, 19),
        device="cpu",
    )
    lp = RichLogprobCollector(batch_size=2, max_steps=8, device="cpu")

    with collector:
        assert len(collector._handles) == 3
        for t in range(4):
            seq_len = 5 if t == 0 else 1
            x = torch.randn(2, seq_len, 32)
            for layer in model.layers:
                (x,) = layer(x)
            scores = model.lm_head(x[:, -1, :])
            lp(torch.zeros((2, 1), dtype=torch.long), scores)

    assert len(collector._handles) == 0
    st0 = collector.extract_sample_states(0, gen_ids=[10, 20, 99, 30], id_z_end=99, eos_ids={2})
    assert st0.shape == (4, 3, 32)
    feats = extract_scalar_features(
        lp.stats[0],
        gen_ids=[10, 20, 99, 30],
        id_z_end=99,
        eos_ids={2},
        z_tok_count=3,
        ans_tok_count=1,
        n_steps=2,
        sympy_ok=2,
        sympy_fail=0,
        answer_consistency=1.0,
        has_z_end=True,
        has_empty_ans=False,
        sample_states=st0,
    )
    assert len(feats) == SCALAR_FEATURE_DIM


def test_hsrm_probe_params_and_5fold_cv_smoke() -> None:
    probe = HSRMProbe(hidden_size=2560, num_layers=3, proj_dim=32, mode="full")
    assert probe.count_trainable_parameters() < 1_000_000

    rng = np.random.default_rng(7)
    n_tr, n_va = 60, 20
    tr_y = torch.tensor([i % 2 for i in range(n_tr)], dtype=torch.long)
    va_y = torch.tensor([i % 2 for i in range(n_va)], dtype=torch.long)
    tr_st = torch.randn((n_tr, 4, 3, 32), dtype=torch.float16) + tr_y.view(-1, 1, 1, 1) * 0.8
    va_st = torch.randn((n_va, 4, 3, 32), dtype=torch.float16) + va_y.view(-1, 1, 1, 1) * 0.8
    tr_sc = torch.tensor(rng.normal(size=(n_tr, SCALAR_FEATURE_DIM)), dtype=torch.float32) + tr_y.view(-1, 1) * 0.9
    va_sc = torch.tensor(rng.normal(size=(n_va, SCALAR_FEATURE_DIM)), dtype=torch.float32) + va_y.view(-1, 1) * 0.9

    cv = train_hsrm_5fold_cv(
        tr_st,
        tr_sc,
        tr_y,
        ["gsm8k"] * n_tr,
        va_st,
        va_sc,
        va_y,
        ["gsm8k"] * n_va,
        mode="full",
        n_folds=3,
        device="cpu",
    )
    assert cv.val_auroc_gsm8k > 0.75
    assert compute_roc_auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0

    # Verify BatchedHSRMEnsemble matches sequential HSRMProbe ensemble within 1e-4
    probes = []
    for sd in cv.ensemble_state_dicts:
        pr = HSRMProbe(hidden_size=32, num_layers=3, proj_dim=cv.proj_dim, mode="full")
        pr.load_state_dict(sd)
        pr.eval()
        probes.append(pr)
    ens = BatchedHSRMEnsemble.from_probes(probes)
    with torch.no_grad():
        seq_p = torch.stack([p.predict_proba(va_st, va_sc) for p in probes], dim=0).mean(dim=0)
        bat_p = ens(va_st, va_sc)
        fast_p = ens.forward_fast(va_st, va_sc)
    assert torch.max(torch.abs(seq_p - bat_p)).item() < 1e-4
    assert torch.max(torch.abs(seq_p - fast_p)).item() < 1e-4


def test_evidentiality_localization_and_ecc_parity() -> None:
    query = "Alice has 12 apples. She buys 5 more boxes with 4 apples each. How many apples does she have?"
    pkt = AILangPacketV21(
        events=[
            {"type": "Z_START"},
            {"type": "REG", "payload": "start=12"},
            {"type": "REG", "payload": "bought=5*4=20"},
            {"type": "REG", "payload": "total=12+20=35"},  # arithmetic error at step index 2!
            {"type": "Z_END"},
        ],
        sender_model="qwen3_5",
        has_valid_delimiters=True,
    )
    evid = tag_packet_evidentiality(pkt, query, ans_str="35")
    assert evid.n_giv == 1
    assert evid.n_der == 1
    assert evid.n_hyp == 1
    assert evid.earliest_hyp_idx == 2
    assert evid.truncate_keep_len == 2

    trunc_p = build_truncate_repair_prompt(query, evid, qwen_ans="35", syndrome_reason="arith_err")
    full_p = build_full_repair_ablation_prompt(query, pkt, qwen_ans="35")
    assert "Verified Prefix:" in trunc_p
    assert "#1[GIV]start=12" in trunc_p
    assert "#2[DER]bought=5*4=20" in trunc_p
    assert "Truncated At: Step #3" in trunc_p
    assert "35" not in trunc_p
    assert "Verified Prefix" not in full_p

    # Colon-labeled steps ("Katarina: 68", "Max: 68+5=73") must be verified cleanly
    colon_pkt = AILangPacketV21(
        events=[
            {"type": "Z_START"},
            {"type": "REG", "payload": "Katarina: 68"},
            {"type": "REG", "payload": "Max: 68+5=73"},
            {"type": "REG", "payload": "bad: 73+1=999"},
            {"type": "Z_END"},
        ],
        sender_model="qwen3_5",
        has_valid_delimiters=True,
    )
    evid_col = tag_packet_evidentiality(colon_pkt, "Katarina has 68 cookies. Max has 5 more.", ans_str="999")
    assert [s.tag for s in evid_col.tagged_steps] == ["GIV", "DER", "HYP"]
    assert evid_col.earliest_hyp_idx == 2
    col_trunc_p = build_truncate_repair_prompt("Katarina has 68 cookies. Max has 5 more.", evid_col, qwen_ans="999")
    assert "#1[GIV]Katarina: 68" in col_trunc_p
    assert "#2[DER]Max: 68+5=73" in col_trunc_p
    assert "999" not in col_trunc_p

    ok1, _ = check_deterministic_parity(query, "32", task_type="gsm8k")
    ok2, r2 = check_deterministic_parity(query, "-4", task_type="gsm8k")
    ok3, r3 = check_deterministic_parity(query, "32.5", task_type="gsm8k")
    assert ok1 is True
    assert ok2 is False and r2 == "negative_count_or_magnitude"
    assert ok3 is False and r3 == "fractional_discrete_count"

    assert parse_chk_bwd_syndrome("Checking 12+20=32 != 35. SYNDROME=1")[0] == 1
    assert parse_chk_bwd_syndrome("32 confirmed. SYNDROME=0")[0] == 0

    # Regression: LaTeX backslashes in env must not raise re.error and pure-state trace detected
    latex_pkt = AILangPacketV21(
        events=[
            {"type": "Z_START"},
            {"type": "REG", "payload": r"c=\cos(0)"},
            {"type": "REG", "payload": r"y=\frac{1}{2}\cdot c=\frac{1}{2}"},
            {"type": "Z_END"},
        ],
        sender_model="qwen3_5",
        has_valid_delimiters=True,
    )
    evid_latex = tag_packet_evidentiality(latex_pkt, "Compute 1/2.", ans_str="1/2")
    assert len(evid_latex.tagged_steps) == 2

    state_pkt = AILangPacketV21(
        events=[
            {"type": "Z_START"},
            {"type": "REG", "payload": "apples=12"},
            {"type": "REG", "payload": "owner=Alice"},
            {"type": "Z_END"},
        ],
        sender_model="qwen3_5",
        has_valid_delimiters=True,
    )
    evid_state = tag_packet_evidentiality(state_pkt, "Alice has 12 apples.", ans_str="12")
    assert evid_state.is_pure_state_trace is True
    assert SCALAR_FEATURE_DIM == 24


def test_policy_routing_and_disjoint_calibration() -> None:
    from v2_2_ecc_hsrm.eval_v2_2 import _extract_answer_from_repair

    assert _extract_answer_from_repair("12+20=32\nAnswer: 32") == ("32", True)
    assert _extract_answer_from_repair("So \\boxed{3/4}.") == ("3/4", True)
    assert _extract_answer_from_repair("The problem states: incomplete reasoning...") == ("", False)

    rec_fast = {
        "domain": "gsm8k",
        "task_type": "gsm8k",
        "gold": "32",
        "hsrm_prob": 0.92,
        "sympy_fail": 0,
        "det_parity_ok": True,
        "qwen_ans": "32",
        "chk_bwd_syndrome": 0,
        "gemma_s2_ans": "99",
        "gemma_trunc_ans": "99",
        "gemma_trunc_complete": True,
        "gemma_full_rep_ans": "99",
        "gemma_full_rep_complete": True,
        "qwen_ms": 100.0,
        "chk_bwd_ms": 30.0,
        "gemma_s2_ms": 120.0,
        "gemma_trunc_ms": 90.0,
        "gemma_full_rep_ms": 110.0,
        "textmas_ms": 400.0,
    }
    dec_fast = resolve_v2_2_decision(rec_fast, tau_low=0.45, tau_high=0.80)
    assert dec_fast["route"] == "fast_path_hsrm" and dec_fast["final_ans"] == "32"

    rec_ecc = dict(rec_fast, hsrm_prob=0.65, chk_bwd_syndrome=1, gemma_trunc_ans="32")
    dec_ecc = resolve_v2_2_decision(rec_ecc, tau_low=0.45, tau_high=0.80)
    assert dec_ecc["route"] == "direct_truncate_repair" and dec_ecc["ran_chk_bwd"] is True and dec_ecc["final_ans"] == "32"

    rec_inc = dict(rec_fast, hsrm_prob=0.20, gemma_trunc_ans="", gemma_trunc_complete=False)
    dec_inc = resolve_v2_2_decision(rec_inc, tau_low=0.45, tau_high=0.80)
    assert dec_inc["route"] == "repair_incomplete_fallback_qwen" and dec_inc["final_ans"] == "32"

    val_set = [
        rec_fast,
        rec_ecc,
        dict(rec_fast, domain="math500", task_type="math500"),
        dict(rec_fast, domain="vr", task_type="verifiable_reasoning", is_pure_state_trace=True, gemma_s2_ans="32"),
    ]
    cal = calibrate_v2_2_policy(val_set, target_speedup=1.5)
    assert "locked_domain_thresholds" in cal and cal["best_policy"]["macro_math_acc"] >= 0.0

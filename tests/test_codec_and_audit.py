"""Unit tests for AILangCodec modes, bit accounting, and causal audit interventions."""

import torch

from ai_lang.eval import (
    apply_prefix_intervention,
    build_structured_scenario_dataset,
    evaluate_protocol_metrics,
    match_answer,
    run_causal_audit,
)
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.protocol import AILangCodec


def test_codec_modes_and_bit_budgets():
    torch.manual_seed(0)
    hidden = torch.randn(4, 16, 128)
    slots = torch.randn(4, 4, 128)
    rx_cond = torch.randn(4, 128)

    codec_fsq = AILangCodec(
        src_dim=128, dst_dim=128, num_packets=4, mode="fsq_only", residual_dtype="none"
    )
    out_fsq = codec_fsq(hidden, receiver_query_cond=rx_cond)
    assert out_fsq.prefix_embeds.shape == (4, 4, 128)
    assert 50.0 < out_fsq.packet.num_bits() < 60.0  # 4 * 13.6439 bits = 54.57 bits

    codec_ai = AILangCodec(
        src_dim=128,
        dst_dim=128,
        num_packets=4,
        residual_dim=32,
        mode="ailang",
        residual_dtype="int8",
    )
    out_ai = codec_ai(hidden, receiver_query_cond=rx_cond)
    assert out_ai.sigreg_loss.item() >= 0.0
    assert out_ai.flow_loss.item() >= 0.0
    # 4 * 13.64 + 4 * 32 * 8 + 4 * 16 = 1142.58 bits
    assert 1100.0 < out_ai.packet.num_bits() < 1200.0

    # End-to-end speaker slots forward
    out_slots = codec_ai.forward_from_slots(slots, receiver_query_cond=rx_cond)
    assert out_slots.prefix_embeds.shape == (4, 4, 128)
    assert out_slots.slot_orth_loss.item() >= 0.0

    # FSQ-BatchNorm spreads random batch inputs across many unique codes
    big_slots = torch.randn(32, 4, 128) * 0.05 + torch.ones(1, 4, 128) * 3.0
    out_big = codec_ai.forward_from_slots(big_slots)
    assert out_big.packet.fsq_indices.unique().numel() >= 40

    # Slot orthogonality penalizes identical slots and vanishes on orthogonal slots
    same_slots = torch.ones(2, 4, 16)
    orth_slots = torch.eye(4, 16).unsqueeze(0).expand(2, -1, -1)
    assert AILangCodec.compute_slot_orth_loss(same_slots).item() > 0.9
    assert AILangCodec.compute_slot_orth_loss(orth_slots).item() < 1e-6

    # Student flow sampling shape
    prefix_s, res_s = codec_ai.sample_student_prefix(out_ai.packet.fsq_indices, rx_cond)
    assert prefix_s.shape == (4, 4, 128)
    assert res_s.shape == (4, 4, 32)


def test_structured_scenario_dataset_and_match():
    ds = build_structured_scenario_dataset(12, seed=42, bilingual=True, split_tag="t")
    assert len(ds) == 12
    assert any(x.lang == "ko" for x in ds) and any(x.lang == "en" for x in ds)
    assert match_answer("Answer: ISOLATE.", "ISOLATE")
    assert match_answer("정답: 긴급", "긴급")
    assert match_answer("The value is 42.", "42")


def test_causal_audit_and_info_metrics():
    prefix = torch.randn(4, 4, 64)
    z = apply_prefix_intervention(prefix, "zero")
    s = apply_prefix_intervention(prefix, "shuffle")
    n = apply_prefix_intervention(prefix, "noise")
    assert float(z.abs().sum()) == 0.0
    assert torch.allclose(s[0], prefix[-1])
    assert n.shape == prefix.shape

    res = run_causal_audit(lambda mode: 0.9 if mode == "clean" else 0.2)
    assert abs(res.delta_zero - 0.7) < 1e-6

    metrics = evaluate_protocol_metrics(
        fsq_indices=torch.randint(0, 12800, (16, 4)),
        codebook_size=12800,
        residual_vectors=torch.randn(16, 4, 32),
        meaning_vectors=torch.randn(16, 64),
        accuracy=0.85,
        bits_per_transmission=1142.0,
        baseline_nl_bits=4000.0,
    )
    assert metrics["effective_rank"] > 10.0
    assert metrics["compression_vs_nl"] > 3.0


def test_reset_stale_rope_deltas_clears_nested_modules():
    inner = torch.nn.Linear(4, 4)
    inner.rope_deltas = torch.zeros(8, 1)  # type: ignore[attr-defined]
    outer = torch.nn.Sequential(inner)
    outer.rope_deltas = torch.ones(4, 1)  # type: ignore[attr-defined]
    _reset_stale_rope_deltas(outer)
    assert outer.rope_deltas is None
    assert inner.rope_deltas is None

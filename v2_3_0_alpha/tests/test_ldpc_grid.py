"""Unit tests for Phase 1 AI-Lang 2.3.0-alpha: 2D Tanner/QR Grid, HDC-XOR, LDPC Syndrome, XOR Wire & Firewall."""

from __future__ import annotations

import random

from v2_3_0_alpha.grid import (
    corrupt_grid_synthetic,
    gsm8k_to_grid2d,
    hdc_bind_node_256,
    parse_exact_rational,
    parse_grid_2d,
    run_grid_firewall_60,
    serialize_grid_2d,
    task1b_to_grid2d,
    vr_to_grid2d,
)
from v2_3_0_alpha.syndrome import (
    apply_patches_and_propagate,
    compute_syndrome,
    locate_exceptions_ldpc,
    parse_patch_response,
    render_masked_grid_prompt,
)
from v2_3_0_alpha.xor_wire import (
    apply_xor_delta,
    benchmark_channel_noise_resilience,
    corrupt_grid_slots,
    encode_xor_delta,
    pack_grid_frame,
    recover_frame_2d_ldpc,
)


def test_hdc_precision_decoupled_and_grid_roundtrip():
    """Verify 256-bit HDC structural binding and arbitrary-precision rational decoupling (Smale 9th principle)."""
    h1 = hdc_bind_node_256("CLAMPED_D", "MUL", 0, 2, [0, 1])
    h2 = hdc_bind_node_256("CLAMPED_D", "MUL", 0, 2, [0, 1])
    h3 = hdc_bind_node_256("CLAMPED_D", "ADD", 0, 2, [0, 1])
    assert h1 == h2 and h1 != h3 and h1.bit_length() <= 256

    big_rat = parse_exact_rational("9876543210123456789/17")
    assert big_rat is not None and big_rat.numerator == 9876543210123456789 and big_rat.denominator == 17

    pkt_txt = "\n".join(
        [
            "@GRID2D|R=2|C=2",
            "<Z>apples and bag total</Z>",
            "v0(0,0)|G|SET|apples=6|6",
            "v1(0,1)|G|SET|price=3|3",
            "v2(1,0)|D|MUL|v0,v1|18",
            "v3(1,1)|H|ADD|v2,4|22",
            "<ANS>22</ANS>",
        ]
    )
    g, errs = parse_grid_2d(pkt_txt)
    assert g is not None and not errs
    assert len(g.nodes) == 4 and g.rows == 2 and g.cols == 2
    assert serialize_grid_2d(g) == pkt_txt
    syn = compute_syndrome(g)
    assert syn.is_zero_syndrome and syn.s_nonzero_count == 0


def test_xor_delta_zero_byte_consensus_and_lossless_patch():
    """Exact consensus emits 0-byte XOR delta; patched grid delta roundtrips bit-for-bit."""
    g = gsm8k_to_grid2d(
        "Sam buys 6 apples at $3 each and a $4 bag.",
        "Cost is 6*3=<<6*3=18>>18, plus 4 is 18+4=<<18+4=22>>22. #### 22",
        "22",
    )
    assert g is not None
    f_a = pack_grid_frame(g)
    assert encode_xor_delta(f_a, f_a) == b""
    assert apply_xor_delta(f_a, b"") == f_a

    # Single-node edit creates compact sparse XOR delta smaller than full frame
    g_b = apply_patches_and_propagate(g, {"v1": "99"})
    f_b = pack_grid_frame(g_b)
    delta = encode_xor_delta(f_a, f_b)
    assert 0 < len(delta) < len(f_b)
    assert apply_xor_delta(f_a, delta) == f_b


def test_ldpc_syndrome_localization_and_bidirectional_patch_cascade():
    """Corrupt middle node v1 -> LDPC localizes E=[1], locks upstream v0 & downstream v2/v3, patch restores s=0."""
    raw = "\n".join(
        [
            "@GRID2D|R=2|C=2",
            "<Z>bidirectional boundary repair test</Z>",
            "v0(0,0)|G|SET|apples=6|6",
            "v1(0,1)|H|SET|price=99|99",
            "v2(1,0)|D|MUL|v0,v1|18",
            "v3(1,1)|D|ADD|v2,4|22",
            "<ANS>22</ANS>",
        ]
    )
    g, errs = parse_grid_2d(raw)
    assert g is not None and not errs

    syn = compute_syndrome(g)
    assert not syn.is_zero_syndrome
    loc = locate_exceptions_ldpc(g, syn, max_exceptions=1)
    assert loc.exception_ids == [1]
    assert 0 in loc.locked_clamped_ids and 2 in loc.locked_clamped_ids and 3 in loc.locked_clamped_ids

    masked_prompt = render_masked_grid_prompt(g, loc.exception_ids, syn)
    assert "[MASK@v1]" in masked_prompt
    assert "v0(0,0)|G|SET|apples=6|6" in masked_prompt
    assert "v2(1,0)|D|MUL|v0,v1|18" in masked_prompt

    patches, ans, ok_parse = parse_patch_response("[PATCH@v1]=3\n<ANS>22</ANS>")
    assert ok_parse and patches == {"v1": "3"} and ans == "22"
    g_fixed = apply_patches_and_propagate(g, patches, ans_override=ans)
    syn_fixed = compute_syndrome(g_fixed)
    assert syn_fixed.is_zero_syndrome


def test_2d_ldpc_qr_survival_beats_1d_under_10pct_corruption():
    """Under 10% channel corruption, 2D LDPC-QR row/col XOR peeling beats unprotected 1D packets."""
    grids = []
    texts = []
    for i in range(30):
        g = gsm8k_to_grid2d(
            f"Q{i}",
            f"<<{10+i}*2={2*(10+i)}>> <<{2*(10+i)}+5={2*(10+i)+5}>> <<{2*(10+i)+5}*3={3*(2*(10+i)+5)}>> <<{3*(2*(10+i)+5)}-1={3*(2*(10+i)+5)-1}>>",
            str(3 * (2 * (10 + i) + 5) - 1),
        )
        assert g is not None
        grids.append(g)
        texts.append(f"<Z> EXPR {10+i}*2={2*(10+i)} | ADD +5={2*(10+i)+5} </Z> Answer: {3*(2*(10+i)+5)-1}")

    # Direct single-frame 10% slot corruption check
    f0 = pack_grid_frame(grids[0])
    cor0, _ = corrupt_grid_slots(f0, rate=0.25, seed=7)
    _rec0, rep0 = recover_frame_2d_ldpc(cor0, clean_frame_ref=f0)
    assert rep0["recovered"]

    bench = benchmark_channel_noise_resilience(grids, texts, rates=(0.0, 0.10), seed=42)
    assert bench["0.00"]["survival_2d_ldpc"] == 1.0
    assert bench["0.10"]["survival_2d_ldpc"] >= 0.85
    assert bench["0.10"]["survival_2d_ldpc"] > bench["0.10"]["survival_1d"] + 0.30


def test_task1b_romanized_vr_converters_and_60_firewall():
    """Verify EN/KO Task1B, VR converters, synthetic corruption, and 60/60 firewall."""
    g_ko = task1b_to_grid2d(
        "[비공개 원장]\n[계산된 전체 상태] 누리=41, 자람=누리+19=60, 아라=자람-2=58, 솔바람=43",
        "58",
        target_query="아라",
    )
    assert g_ko is not None and compute_syndrome(g_ko).is_zero_syndrome

    g_vr = vr_to_grid2d(
        "Compute s3 given s0=11",
        "s0=11; s1=2*s0+(-5)=17; s2=2*s1+(-5)=29; s3=2*s2+(-5)=53 => 53",
        "53",
    )
    assert g_vr is not None and compute_syndrome(g_vr).is_zero_syndrome

    cor_g, gt_p, ch = corrupt_grid_synthetic(g_vr, random.Random(42), num_corrupt=1)
    assert len(ch) == 1 and not compute_syndrome(cor_g).is_zero_syndrome
    fixed_g = apply_patches_and_propagate(cor_g, gt_p, ans_override=g_vr.answer)
    assert compute_syndrome(fixed_g).is_zero_syndrome

    fw = run_grid_firewall_60()
    assert fw["attacks_blocked"] == 60 and fw["clean_fp"] == 0

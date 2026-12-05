"""Unit tests for AI-Lang 2.0 (Dual-Track Jamo, Bottleneck, Recurrent Block, Metrics, MATH verifier)."""

from __future__ import annotations

import math
import random

import torch
import torch.nn as nn

from v2_hangul.data import (
    CommExample,
    build_synthetic_symbolic_math_dataset,
    extract_cot_steps_and_pivots,
    load_math_train_deduped,
    match_math_answer,
    parse_compressed_steps,
    verify_answer,
)
from v2_hangul.dual_track import (
    ID_JAMO_BASE,
    ID_REG,
    ID_Z_END,
    ID_Z_START,
    DualTrackCompressor,
    DualTrackEmbedWrapper,
    DualTrackLMHeadWrapper,
    DualTrackSelectiveRepetitionProcessor,
    intervene_z_tokens,
)
from v2_hangul.metrics import (
    compute_efficiency_metrics,
    compute_geometry_vocab_audit,
    compute_zipf_alpha,
    run_four_way_causal_audit,
)
from v2_hangul.recurrent import RecurrentLatentBlock, attach_recurrent_hook, recurrent_config


def test_dual_track_overlay_gradient_isolation():
    torch.manual_seed(0)
    base_emb = nn.Embedding(248320, 64)
    base_head = nn.Linear(64, 248320, bias=False)
    emb_w = DualTrackEmbedWrapper(base_emb, codebook_size=128, embed_rms=0.02)
    head_w = DualTrackLMHeadWrapper(base_head, codebook_size=128, init_scale=0.02)

    assert base_emb.weight.requires_grad is False
    assert base_head.weight.requires_grad is False
    assert emb_w.jamo_embed.weight.requires_grad is True
    assert head_w.jamo_head.weight.requires_grad is True

    ids = torch.tensor([[10, ID_Z_START, ID_JAMO_BASE + 5, ID_REG, 42, ID_Z_END]])
    h = emb_w(ids)
    logits = head_w(h)
    assert logits.shape == (1, 6, 248320)

    # Target includes both Jamo and base token IDs
    loss = logits[0, 1, ID_JAMO_BASE + 5] - logits[0, 0, 10]
    loss.backward()
    assert base_emb.weight.grad is None
    assert base_head.weight.grad is None
    assert emb_w.jamo_embed.weight.grad is not None
    assert head_w.jamo_head.weight.grad is not None


def test_dual_track_compressor_fsq_and_ste():
    torch.manual_seed(42)
    comp64 = DualTrackCompressor(hidden_size=64, codebook_size=64, bottleneck_dim=32)
    comp128 = DualTrackCompressor(hidden_size=64, codebook_size=128, bottleneck_dim=32)
    jamo_tab64 = torch.randn(64, 64, requires_grad=True)
    jamo_tab128 = torch.randn(128, 64, requires_grad=True)
    h = torch.randn(16, 64)

    out64 = comp64(h, jamo_tab64)
    out128 = comp128(h, jamo_tab128)
    assert out64.jamo_indices.min() >= 0 and out64.jamo_indices.max() < 64
    assert out128.jamo_indices.min() >= 0 and out128.jamo_indices.max() < 128
    assert out128.token_ids.min() >= ID_JAMO_BASE
    assert out128.type_logits.shape == (16, 2)
    assert out128.sigreg_loss.item() >= 0.0

    # Verify STE gradient reaches compressor parameters & jamo_table
    (out128.ste_embeds.pow(2).sum() + out128.sigreg_loss).backward()
    assert jamo_tab128.grad is not None and jamo_tab128.grad.abs().sum() > 0
    assert comp128.to_fsq.weight.grad is not None


def test_four_way_interventions_and_audit():
    z_batch = [
        [ID_Z_START, ID_JAMO_BASE + 1, ID_JAMO_BASE + 2, ID_REG, 15, ID_Z_END],
        [ID_Z_START, ID_JAMO_BASE + 9, ID_JAMO_BASE + 10, ID_REG, 27, ID_Z_END],
    ]
    abl = intervene_z_tokens(z_batch, "ablation")
    assert abl == [[], []]
    swp = intervene_z_tokens(z_batch, "cross_swap")
    assert swp[0] == z_batch[1] and swp[1] == z_batch[0]
    shf = intervene_z_tokens(z_batch, "perm_shuffle", seed=42)
    assert shf[0][0] == ID_Z_START and shf[0][-1] == ID_Z_END
    assert sorted(shf[0][1:-1]) == sorted(z_batch[0][1:-1])
    assert shf[0] != z_batch[0]

    audit = run_four_way_causal_audit(
        lambda m: {"clean": 0.85, "ablation": 0.15, "cross_swap": 0.25, "perm_shuffle": 0.70}[m],
        pat_acc=0.40,
    )
    assert abs(audit.ablation_drop - 0.70) < 1e-6
    assert abs(audit.cross_swap_drop - 0.60) < 1e-6
    assert abs(audit.perm_shuffle_drop - 0.15) < 1e-6
    assert abs(float(audit.pat_control_gap) - 0.45) < 1e-6


def test_recurrent_block_identity_init_and_dynamic_halt():
    torch.manual_seed(0)
    block = RecurrentLatentBlock(hidden_size=32, jamo_vocab_size=132, tau_halt=10.0)
    x = torch.randn(2, 5, 32)
    # Identity init with active=True, t_lat=1 or use_dynamic_halt=False, t_lat=2 -> residual delta == 0 initially
    with recurrent_config(block, t_lat=1, active=True):
        y1 = block(x)
        assert torch.allclose(x, y1)
    with recurrent_config(block, t_lat=4, active=True, use_dynamic_halt=False):
        y4 = block(x)
        assert torch.allclose(x, y4, atol=1e-5)

    # Check hook installation on dummy model with layers attribute
    class DummyDecoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([nn.Identity() for _ in range(4)])

    class DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = DummyDecoder()

    dm = DummyModel()
    handle = attach_recurrent_hook(dm, block)
    block.eval()
    with recurrent_config(block, t_lat=4, active=True, use_dynamic_halt=True):
        _ = dm.language_model.layers[2](x)
        assert 1.0 <= block.last_avg_t_eff <= 4.0
    handle.remove()


def test_zipf_alpha_metrics_and_math500_verifier():
    # Generate synthetic Zipf(alpha=1.0) distribution over 64 codes
    ranks = torch.arange(1, 65, dtype=torch.float64)
    probs = (1.0 / ranks) / (1.0 / ranks).sum()
    rng = random.Random(123)
    samples = rng.choices(range(64), weights=probs.tolist(), k=4000)
    alpha = compute_zipf_alpha(samples)
    assert 0.80 <= alpha <= 1.20

    geom = compute_geometry_vocab_audit(samples, codebook_size=128, hidden_vecs=torch.randn(32, 16))
    assert geom["codebook_utilization"] == 64.0 / 128.0
    assert geom["eRank"] > 5.0

    eff = compute_efficiency_metrics([True, False, True, True], [20, 30, 15, 15], [140.0]*4, [10.0]*4, pat_acc=0.50)
    assert abs(eff["accuracy"] - 0.75) < 1e-6
    assert abs(float(eff["retry_adjusted_tokens"]) - (20.0 / 0.75)) < 1e-4

    assert match_math_answer(r"Therefore the answer is \boxed{\frac{3}{4}}.", r"\dfrac{3}{4}")
    assert match_math_answer(r"Final result: \boxed{0.75}", r"\frac{3}{4}")
    assert match_math_answer(r"Answer: \left( 3, \frac{\pi}{2} \right)", r"(3, \frac{\pi}{2})")
    assert not match_math_answer(r"\boxed{5}", "6")

    ex = CommExample("id1", "gsm8k", "en", "in", "q", "18", "A starts 10 <<10=10>>\nB=A+8 <<10+8=18>>", 2)
    steps = extract_cot_steps_and_pivots(ex)
    assert len(steps) == 2 and steps[-1].exact_pivot == "10+8=18"


def test_recurrent_block_bf16_dtype_safety_and_equation_pivots():
    # BF16 weights + FP32 accumulation inside RecurrentLatentBlock must never raise RuntimeError
    torch.manual_seed(7)
    blk = RecurrentLatentBlock(hidden_size=32, jamo_vocab_size=132, tau_halt=1.8).to(dtype=torch.bfloat16)
    x_bf16 = torch.randn(2, 4, 32, dtype=torch.bfloat16)
    blk.train()
    with recurrent_config(blk, t_lat=4, active=True, use_dynamic_halt=True):
        y_tr = blk(x_bf16)
        assert y_tr.dtype == torch.bfloat16
        assert torch.allclose(x_bf16.float(), y_tr.float(), atol=1e-3)
    blk.eval()
    with recurrent_config(blk, t_lat=4, active=True, use_dynamic_halt=True):
        y_ev = blk(x_bf16)
        assert y_ev.dtype == torch.bfloat16

    # GSM8K tagged multi-calc line + VR Kind 1 elimination & Kind 2 symbolic equation extraction
    ex_gsm = CommExample(
        "g2", "gsm8k", "en", "in", "q", "144",
        "May 48/2=<<48/2=24>>24, total <<48+24=72>>72 and double <<72*2=144>>144.", 2
    )
    st_gsm = extract_cot_steps_and_pivots(ex_gsm)
    assert [s.exact_pivot for s in st_gsm] == ["May:48/2=24", "48+24=72", "72*2=144"]

    ex_vr1 = CommExample(
        "v1", "verifiable_reasoning", "en", "in",
        "Integers x, y satisfy x + y = 19 and 3*x + 2*y = 50. What is x * y? Reply with the integer only.",
        "84", "Solve: x=12, y=7, so x*y=84", 2
    )
    st_vr1 = extract_cot_steps_and_pivots(ex_vr1)
    assert st_vr1 == [
        extract_cot_steps_and_pivots(ex_vr1)[0],
        st_vr1[1],
        st_vr1[2],
        st_vr1[3],
    ]
    assert [s.exact_pivot for s in st_vr1] == ["2*19=38", "(3-2)x=50-38=12", "x=12/1=12,y=19-12=7", "12*7=84"]

    ex_vr2 = CommExample(
        "v2", "verifiable_reasoning", "en", "in", "q", "11",
        "init(A=5,B=3) | op1->(A=8,B=3) | op2->(A=11,B=3) => A=11", 2
    )
    st_vr2 = extract_cot_steps_and_pivots(ex_vr2)
    assert [s.exact_pivot for s in st_vr2] == ["A=5,B=3", "A=8,B=3", "A=11,B=3", "A=11"]


def test_synthetic_symbolic_math_and_t1_step():
    sym = build_synthetic_symbolic_math_dataset(16, seed=101)
    assert len(sym) == 16
    for ex in sym:
        assert ex.task_type == "synthetic_math"
        assert verify_answer(f"\\boxed{{{ex.answer}}}", ex.answer, ex.task_type)
        st = extract_cot_steps_and_pivots(ex)
        assert len(st) >= 2

    # Ensure t_lat=1 executes 1 step cleanly (not skipped via <=1 guard)
    torch.manual_seed(3)
    blk = RecurrentLatentBlock(hidden_size=32, jamo_vocab_size=132, tau_halt=0.0)
    with torch.no_grad():
        blk.down_proj.weight.fill_(0.05)
    x = torch.randn(2, 4, 32)
    blk.eval()
    with recurrent_config(blk, t_lat=1, active=True, use_dynamic_halt=True):
        y1 = blk(x)
        assert not torch.allclose(x, y1)
        assert blk.last_avg_t_eff == 1.0


def test_selective_repetition_processor_and_kl_halt_and_math_dedup():
    # 1) Selective Repetition Processor: base tokens untouched, Jamo penalized, duplicate <REG> forces <Z_END>
    proc = DualTrackSelectiveRepetitionProcessor(prompt_len=2, codebook_size=128, jamo_penalty=1.10, max_reg_tokens=36)
    seq_no_dup = torch.tensor([[10, 20, ID_Z_START, ID_JAMO_BASE + 5, ID_REG, 42]])
    scores = torch.zeros((1, 248320), dtype=torch.float32)
    scores[0, 42] = 5.0
    scores[0, ID_JAMO_BASE + 5] = 5.5
    scores[0, ID_JAMO_BASE + 6] = 5.5
    out_scores = proc(seq_no_dup, scores.clone())
    assert abs(float(out_scores[0, 42].item()) - 5.0) < 1e-6  # Base token untouched
    assert abs(float(out_scores[0, ID_JAMO_BASE + 5].item()) - 5.0) < 1e-4  # Jamo penalized (5.5 / 1.1)
    assert abs(float(out_scores[0, ID_JAMO_BASE + 6].item()) - 5.5) < 1e-6  # Unseen Jamo untouched

    seq_dup_reg = torch.tensor([[10, 20, ID_Z_START, ID_JAMO_BASE + 5, ID_REG, 42, 43, ID_JAMO_BASE + 5, ID_REG, 42, 43]])
    dup_scores = proc(seq_dup_reg, scores.clone())
    assert float(dup_scores[0, ID_Z_END].item()) == 20.0
    assert float(dup_scores[0, 42].item()) < -1000.0

    # 2) Inter-step KL divergence adaptive halting & telemetry
    torch.manual_seed(11)
    blk = RecurrentLatentBlock(hidden_size=32, jamo_vocab_size=132, eps_kl=0.5, use_kl_halt=True)
    # Zero down_proj -> step 0 delta is 0 -> KL(p_1 || p_0) == 0 < eps_kl -> halts at step 1
    blk.eval()
    blk.reset_telemetry(collect_kl_trace=True)
    with recurrent_config(blk, t_lat=4, active=True, use_dynamic_halt=True):
        _ = blk(torch.randn(2, 4, 32))
    assert abs(blk.mean_t_eff() - 1.0) < 1e-6
    assert len(blk._kl_trace) == 2 and blk._kl_trace[0][0] < 1e-5

    # Perturbed down_proj with tiny eps_kl=0.0 -> runs all 4 steps
    with torch.no_grad():
        blk.down_proj.weight.normal_(std=0.2)
    blk.reset_telemetry(collect_kl_trace=False)
    with recurrent_config(blk, t_lat=4, active=True, use_dynamic_halt=True, eps_kl=0.0):
        _ = blk(torch.randn(2, 4, 32))
    assert abs(blk.mean_t_eff() - 4.0) < 1e-6

    # 3) Zero-contamination MATH-train dedup check against ALL 500 MATH-500 test rows & 8-type sym math
    sym8 = build_synthetic_symbolic_math_dataset(24, seed=101)
    assert len(sym8) == 24
    for ex in sym8:
        assert verify_answer(f"\\boxed{{{ex.answer}}}", ex.answer, ex.task_type)
    math_tr, audit = load_math_train_deduped(max_samples=35, seed=101)
    assert len(math_tr) == 35
    assert audit["math500_total_checked"] == 500
    assert audit["final_overlap_count"] == 0
    steps_chk = extract_cot_steps_and_pivots(math_tr[0], include_check_step=True)
    assert steps_chk[-1].exact_pivot.startswith("chk:ans=")


def test_unified_recurrence_parity_retain_gate_kl_and_compressed_parser():
    torch.manual_seed(17)
    blk = RecurrentLatentBlock(hidden_size=32, jamo_vocab_size=132, eps_kl=0.05, use_kl_halt=True)
    with torch.no_grad():
        blk.gate_proj.weight.normal_(std=0.2)
        blk.up_proj.weight.normal_(std=0.2)
        blk.down_proj.weight.normal_(std=0.2)
        blk.state_probe.weight.normal_(std=0.4)

    x = torch.randn(3, 5, 32)
    # 1) Exact train/eval parity under use_dynamic_halt=False
    blk.train()
    with recurrent_config(blk, t_lat=4, active=True, use_dynamic_halt=False):
        y_train = blk(x)
    blk.eval()
    with recurrent_config(blk, t_lat=4, active=True, use_dynamic_halt=False):
        y_eval = blk(x)
    assert torch.allclose(y_train, y_eval, atol=1e-5)

    # 2) Low mix_logit -> low step KL -> halts early; high mix_logit -> higher step KL -> more steps
    blk.eval()
    with torch.no_grad():
        blk.mix_logit.fill_(-4.0)  # g ~ 0.018: z_t ~= e so step 1 matches step 0
    blk.reset_telemetry(collect_kl_trace=True)
    with recurrent_config(blk, t_lat=4, active=True, use_dynamic_halt=True):
        _ = blk(x)
    t_eff_low_g = blk.mean_t_eff()
    kl_low = [row[1] for row in blk._kl_trace if len(row) > 1]

    with torch.no_grad():
        blk.mix_logit.fill_(4.0)  # g ~ 0.982: z_t ~= h_{t-1}, deepens refinement
    blk.reset_telemetry(collect_kl_trace=True)
    with recurrent_config(blk, t_lat=4, active=True, use_dynamic_halt=True):
        _ = blk(x)
    t_eff_high_g = blk.mean_t_eff()
    kl_high = [row[1] for row in blk._kl_trace if len(row) > 1]

    assert t_eff_low_g <= 2.2
    assert t_eff_high_g >= t_eff_low_g
    if kl_low and kl_high:
        assert sum(kl_high) / len(kl_high) > sum(kl_low) / len(kl_low)

    # 3) Compressed multi-line step parser preserves spacing & drops Answer footer
    raw = "Step 1: blue_left: 7 - 3 = 4\nred_left: 9 - 3 = 6\ntotal_left: 4 + 6 = 10\nAnswer: 10"
    parsed = parse_compressed_steps(raw)
    assert [s.exact_pivot for s in parsed] == [
        "blue_left: 7 - 3 = 4",
        "red_left: 9 - 3 = 6",
        "total_left: 4 + 6 = 10",
    ]


def test_oplora_orthogonal_interference_below_1e5():
    from peft import LoraConfig, get_peft_model

    from v2_hangul.stage3_oplora import (
        audit_oplora_interference,
        compute_factors_from_model,
        folded_oplora_eval,
        install_oplora_projections,
    )

    torch.manual_seed(21)
    base = nn.Sequential(nn.Linear(32, 48), nn.GELU(), nn.Linear(48, 32))
    svd_cache = compute_factors_from_model(base, k=8)
    lcfg = LoraConfig(r=4, lora_alpha=8, target_modules=["0", "2"])
    peft_m = get_peft_model(base, lcfg, adapter_name="policy")
    with torch.no_grad():
        for n, p in peft_m.named_parameters():
            if "lora_B" in n:
                p.normal_(std=0.2)

    # Without OPLoRA, random adapters interfere heavily with top-k subspace;
    # WITH OPLoRA, audit_oplora_interference checks the effective projected update rho_k < 1e-5
    install_oplora_projections(peft_m, svd_cache, adapter_names=("policy",))
    audit = audit_oplora_interference(peft_m, "policy")
    assert audit["layers_checked"] == 2.0
    assert audit["max_rho_k"] < 1e-5
    assert audit["unprojected_mean_rho_k"] > 1e-2

    # Runtime forward equivalence against explicit double-sided orthogonal projection + disable_adapter check
    x = torch.randn(3, 32)
    peft_m.eval()
    with peft_m.disable_adapter():
        y_base = peft_m(x)
    y_oplora = peft_m(x)
    assert not torch.allclose(y_base, y_oplora)
    # Check layer 0 delta strictly orthogonal to U_k
    layer0 = peft_m.base_model.model[0]
    with torch.no_grad():
        with peft_m.disable_adapter():
            y0_base = layer0(x)
        y0_op = layer0(x)
        delta0 = y0_op - y0_base
        proj_left = delta0 @ layer0._oplora_U
        assert float(proj_left.abs().max().item()) < 1e-5

    # Folded eval must match OPLoRAVariant output strictly and restore variant & weights on exit
    with torch.no_grad():
        with folded_oplora_eval(peft_m, "policy"):
            assert "policy" not in layer0.lora_variant
            y_folded = peft_m(x)
            assert torch.allclose(y_oplora, y_folded, atol=1e-5)
        assert "policy" in layer0.lora_variant
        assert torch.allclose(peft_m(x), y_oplora, atol=1e-6)


def test_compositional_jamo_and_fprm_refiner():
    from v2_hangul.stage3_compositional_jamo import (
        COMP_ATOM_COUNT,
        ID_OP_BASE,
        ID_ROLE_BASE,
        CompositionalJamoCompressor,
        bits_for_compositional_dual_track,
        compute_compositional_vocab_audit,
        extract_compositional_atoms_and_syllables,
    )
    from v2_hangul.stage3_fprm import FPRMDampedRefiner, fprm_config

    torch.manual_seed(33)
    comp = CompositionalJamoCompressor(hidden_size=48, bottleneck_dim=32)
    jtab = torch.randn(COMP_ATOM_COUNT, 48, requires_grad=True)
    h = torch.randn(16, 48)
    out = comp(h, jtab)
    assert out.op_token_ids.min() >= ID_OP_BASE and out.op_token_ids.max() < ID_ROLE_BASE
    assert out.role_token_ids.min() >= ID_ROLE_BASE and out.role_token_ids.max() < ID_OP_BASE + COMP_ATOM_COUNT
    (out.ste_op_embeds.pow(2).sum() + out.ste_role_embeds.pow(2).sum() + out.sigreg_loss).backward()
    assert jtab.grad is not None and float(jtab.grad[:16].abs().sum().item()) > 0 and float(jtab.grad[16:].abs().sum().item()) > 0

    z = [ID_Z_START, ID_OP_BASE + 2, ID_ROLE_BASE + 3, ID_REG, 10, ID_OP_BASE + 2, ID_ROLE_BASE + 5, ID_Z_END]
    atoms, syls = extract_compositional_atoms_and_syllables(z)
    assert atoms == [2, 19, 2, 21]
    assert syls == [2 * 8 + 3, 2 * 8 + 5]
    geom = compute_compositional_vocab_audit(atoms, syls, hidden_vecs=torch.randn(12, 16))
    assert abs(geom["codebook_utilization"] - (3.0 / 24.0)) < 1e-6

    class DummyTok:
        def decode(self, ids, skip_special_tokens=True):
            return "ab"

    assert bits_for_compositional_dual_track(z, DummyTok()) == (2.0 + 4.0 + 3.0 + 2.0 + 16.0 + 4.0 + 3.0 + 2.0)

    fprm = FPRMDampedRefiner(hidden_size=32, ffn_mult=1.0, eta=0.5)
    x_in = torch.randn(2, 5, 32)
    with fprm_config(fprm, k_steps=0, active=True):
        assert torch.allclose(fprm(x_in), x_in)
    with fprm_config(fprm, k_steps=2, active=True):
        assert torch.allclose(fprm(x_in), x_in, atol=1e-5)  # zero-init identity


def test_sympy_ns_prm_and_stage3_rl_losses():
    from v2_hangul.stage3_rl_losses import compute_ep_grpo_cispo_loss
    from v2_hangul.stage3_sympy_prm import check_equation_sympy, verify_reg_equations_sympy

    ok1, to1 = check_equation_sympy("(x - 2)*(x + 3)", "x^2 + x - 6")
    ok2, _ = check_equation_sympy(r"\frac{3}{2} / \frac{2}{3}", r"\frac{9}{4}")
    ok3, _ = check_equation_sympy("2 + 2", "5")
    assert ok1 and not to1
    assert ok2
    assert not ok3

    class WordTok:
        def __init__(self) -> None:
            self.vocab = {10: "total: 7 - 3 = 4", 11: "wrong: 2 + 2 = 5", 12: "Answer: 4"}

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(self.vocab.get(int(i), "") for i in ids)

    wtok = WordTok()
    gen_ids = [ID_Z_START, 248100, 248116, ID_REG, 10, ID_REG, 11, ID_Z_END, 12]
    res = verify_reg_equations_sympy(gen_ids, wtok, timeout_s=0.10)
    assert res.n_eq == 2 and res.n_ok == 1
    assert abs(res.r_sym - 0.125) < 1e-6
    assert res.verified_token_spans == [(3, 5)]

    # EP-GRPO silent-group rescue + CISPO ratio clipping non-zero grad check
    pol_lp = torch.tensor([[-1.2, -0.8, -0.5], [-1.0, -2.5, -0.4]], requires_grad=True)
    old_lp = torch.tensor([[-3.0, -0.8, -0.5], [-1.0, -2.5, -0.4]])  # ratio > 1 + eps_high on [0,0]
    ref_lp = pol_lp.detach().clone()
    ent = torch.tensor([[0.9, 0.3, 0.2], [0.8, 0.2, 0.1]])
    rewards = torch.tensor([1.0, 1.0])  # silent group: std == 0!
    acc_r = torch.tensor([1.0, 1.0])
    tmask = torch.ones_like(pol_lp)
    loss, stats = compute_ep_grpo_cispo_loss(pol_lp, old_lp, ref_lp, ent, rewards, acc_r, tmask)
    loss.backward()
    assert stats["silent_rescued"] == 1.0
    assert pol_lp.grad is not None and abs(float(pol_lp.grad[0, 0].item())) > 1e-4

    # Reverse-KL zero when student == teacher & non-negative when diverged
    from v2_hangul.stage3_rl_losses import compute_chunked_fp32_reverse_kl

    b_emb = nn.Embedding(248320, 16)
    b_hd = nn.Linear(16, 248320, bias=False)
    hw = DualTrackLMHeadWrapper(b_hd, codebook_size=24)
    h_pol = torch.randn(1, 4, 16, requires_grad=True)
    m_tok = torch.ones(1, 4)
    kl_zero = compute_chunked_fp32_reverse_kl(h_pol, h_pol.detach(), hw, None, m_tok, chunk_size=2)
    assert abs(float(kl_zero.item())) < 1e-6
    h_tea = torch.randn(1, 4, 16)
    kl_pos = compute_chunked_fp32_reverse_kl(h_pol, h_tea, hw, None, m_tok, chunk_size=2)
    assert float(kl_pos.item()) > 0.0
    kl_pos.backward()
    assert h_pol.grad is not None and float(h_pol.grad.abs().sum().item()) > 0.0

    # Regression test: split_generated_z_and_answer must handle out-of-order ID_Z_END before ID_Z_START
    from v2_hangul.dual_track import split_generated_z_and_answer

    z_malformed, j_malformed, ans_malformed = split_generated_z_and_answer(
        [ID_Z_END, ID_Z_START, 248100, 10], wtok
    )
    assert z_malformed == [ID_Z_END, ID_Z_START, 248100]
    assert j_malformed == [0]
    assert "total:" in ans_malformed


def test_stage4_true_chunked_fp32_rl_gradient_parity() -> None:
    """True chunked FP32 RL backward must match naive full-vocab autograd to <1e-5."""
    from types import SimpleNamespace

    import torch.nn.functional as F

    from v2_hangul.dual_track import DualTrackEmbedWrapper, DualTrackLMHeadWrapper
    from v2_hangul.stage3_rl_losses import compute_ep_grpo_cispo_loss
    from v2_hangul.stage4_chunked_rl import compute_true_chunked_fp32_ep_grpo_cispo_backward

    torch.manual_seed(7)

    class TinyInner(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.proj = nn.Linear(d, d, bias=False)

        def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, use_cache: bool = False):
            return SimpleNamespace(last_hidden_state=torch.tanh(self.proj(inputs_embeds.float())))

    class TinyCausalLM(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.model = TinyInner(d)

    d = 12
    base_emb = nn.Embedding(248320, d)
    base_head_f32 = nn.Linear(d, 248320, bias=False)
    # Use BF16 base_head to match real GPU layout (base_head BF16 + jamo_head FP32)
    base_head_bf16 = nn.Linear(d, 248320, bias=False).to(dtype=torch.bfloat16)
    with torch.no_grad():
        base_head_bf16.weight.copy_(base_head_f32.weight.to(dtype=torch.bfloat16))

    ew = DualTrackEmbedWrapper(base_emb, codebook_size=24)
    hw_chunk = DualTrackLMHeadWrapper(base_head_bf16, codebook_size=24)
    hw_chunk.jamo_head.to(dtype=torch.float32)

    m_chunk = TinyCausalLM(d)
    m_naive = TinyCausalLM(d)
    m_naive.load_state_dict(m_chunk.state_dict())

    hw_naive = DualTrackLMHeadWrapper(base_head_bf16, codebook_size=24)
    hw_naive.jamo_head.to(dtype=torch.float32)
    with torch.no_grad():
        hw_naive.jamo_head.weight.copy_(hw_chunk.jamo_head.weight)

    seq = torch.tensor(
        [
            [5, 6, 7, 248100, 248116, 12, 13, 248097, 99],
            [5, 6, 7, 248101, 248117, 14, 15, 248097, 100],
        ],
        dtype=torch.long,
    )
    plen, glen = 3, 6
    old_lp = torch.randn(2, glen) * 0.5 - 2.0
    ref_lp = torch.randn(2, glen) * 0.5 - 2.0
    rewards = torch.tensor([1.2, 0.2])
    acc_r = torch.tensor([1.0, 0.0])
    tmask = torch.ones(2, glen)
    vmask = torch.tensor([[0, 0, 1, 1, 0, 0], [0, 0, 1, 1, 0, 0]], dtype=torch.float32)

    # Naive full-tensor reference
    h_naive = m_naive.model(ew(seq), torch.ones_like(seq)).last_hidden_state[:, plen - 1 : plen - 1 + glen, :]
    base_l = hw_naive.base_head(h_naive.to(dtype=torch.bfloat16)).float()
    jamo_l = hw_naive.jamo_head(h_naive.float()).float()
    full_l = torch.cat([base_l[..., : hw_naive.start_id], jamo_l, base_l[..., hw_naive.end_id :]], dim=-1)
    logp = F.log_softmax(full_l, dim=-1)
    pol_lp = logp.gather(-1, seq[:, plen : plen + glen].unsqueeze(-1)).squeeze(-1)
    pol_ent = -(logp.exp() * logp).sum(dim=-1)
    loss_ref, _ = compute_ep_grpo_cispo_loss(
        pol_lp, old_lp, ref_lp, pol_ent, rewards, acc_r, tmask, verified_step_mask=vmask, kl_beta=0.015
    )
    loss_ref.backward()

    # True chunked FP32 backward (chunk_size=2 forces 3 separate chunks)
    compute_true_chunked_fp32_ep_grpo_cispo_backward(
        m_chunk, ew, hw_chunk, seq, plen, glen, old_lp, ref_lp, rewards, acc_r, tmask,
        verified_step_mask=vmask, chunk_size=2, loss_scale=1.0, kl_beta=0.015,
    )

    proj_diff = (m_chunk.model.proj.weight.grad - m_naive.model.proj.weight.grad).abs().max().item()
    jhead_diff = (hw_chunk.jamo_head.weight.grad - hw_naive.jamo_head.weight.grad).abs().max().item()
    assert proj_diff < 1e-5, f"Backbone proj grad mismatch: {proj_diff}"
    assert jhead_diff < 1e-5, f"jamo_head grad mismatch: {jhead_diff}"


def test_stage4_mbpp_sandbox_timeout_and_pass_fail() -> None:
    """MBPP 2s subprocess sandbox must handle pass, fail, syntax error, and infinite loops."""
    from v2_hangul.stage4_code_sandbox import extract_python_code, verify_mbpp_code

    good_out = "Here is the code:\n```python\ndef add_nums(a, b):\n    return a + b\n```\nDone!"
    assert "def add_nums" in extract_python_code(good_out)
    r_ok = verify_mbpp_code(good_out, ["assert add_nums(2, 3) == 5", "assert add_nums(-1, 1) == 0"])
    assert r_ok.passed and not r_ok.timed_out and r_ok.syntax_ok

    r_fail = verify_mbpp_code("def add_nums(a, b):\n    return a - b", ["assert add_nums(2, 3) == 5"])
    assert not r_fail.passed and not r_fail.timed_out and r_fail.syntax_ok

    r_syn = verify_mbpp_code("def broken(:\n    pass", ["assert broken() == 1"])
    assert not r_syn.passed and not r_syn.syntax_ok

    r_to = verify_mbpp_code("def spin():\n    while True:\n        pass", ["assert spin() == 1"], timeout_s=0.4)
    assert not r_to.passed and r_to.timed_out


def test_stage4_goldilocks_budget_and_scaling_law() -> None:
    """Goldilocks complexity predictor and sublinear token scaling OLS fit must work cleanly."""
    from v2_hangul.stage4_goldilocks import fit_sublinear_scaling_law, predict_goldilocks_budget

    tier_e, bud_e, _ = predict_goldilocks_budget("Compute [Graph] Node_0 = 5 | Node_1 = Node_0 + 2. Find final values.")
    tier_h, bud_h, _ = predict_goldilocks_budget(
        "Prove that for any triangle inscribed in a circle of radius \\frac{5}{2} with modulus condition "
        "\\equiv 3 \\pmod{7}, find the maximum possible integer remainder of the sequence polynomial coefficient "
        "sum across all permutations."
    )
    assert tier_e == "easy" and bud_e == 96
    assert tier_h == "hard" and bud_h == 288

    # Synthetic sublinear law L_AI = 3.0 * L_EN^(0.65) -> 1 - kappa == 0.65
    en_tok = {lv: 100.0 * (2.0 ** (lv - 1)) for lv in range(1, 6)}
    ai_tok = {lv: 3.0 * (v ** 0.65) for lv, v in en_tok.items()}
    fit = fit_sublinear_scaling_law(en_tok, ai_tok)
    assert abs(fit["one_minus_kappa"] - 0.65) < 1e-6
    assert abs(fit["kappa"] - 0.35) < 1e-6
    assert fit["r_squared"] > 0.999999


def test_stage4_macro_mining_culling_fvt_and_reg_invariance() -> None:
    """Macro mining, dead-slot culling, FVT init, and absolute <REG> invariance checks."""
    from v2_hangul.dual_track import DualTrackEmbedWrapper, DualTrackLMHeadWrapper
    from v2_hangul.stage4_macro_evolution import (
        RolloutTrace,
        compute_math_code_shared_primitives,
        cull_and_promote_macro_ops,
        mine_reusable_macro_motifs,
        rewrite_z_with_macros,
    )

    traces = []
    for i in range(6):
        dom = "math" if i % 2 == 0 else "code"
        # Motif (248100, 248116) repeated before <REG> payload [248098, 248100, 43]
        z = [ID_Z_START, 248100, 248116, ID_REG, 248100, 43, 248103, 248118, ID_Z_END]
        traces.append(RolloutTrace(example_id=f"ex_{i}", domain=dom, z_ids=z, reward=1.1, is_correct=True))
    traces.append(RolloutTrace(example_id="bad_0", domain="math", z_ids=[ID_Z_START, 248105, 248120, ID_Z_END], reward=0.0, is_correct=False))

    motifs, atom_counts = mine_reusable_macro_motifs(traces, min_len=2, max_len=3, min_distinct_problems=2, top_k=4)
    assert len(motifs) >= 2
    assert any(m.pattern == (248100, 248116) and m.cross_domain_reused for m in motifs)

    ew = DualTrackEmbedWrapper(nn.Embedding(248320, 16), codebook_size=24)
    hw = DualTrackLMHeadWrapper(nn.Linear(16, 248320, bias=False), codebook_size=24)
    macro_map, meta = cull_and_promote_macro_ops(ew, hw, atom_counts, motifs, allowed_k=(2, 4))
    assert meta["promoted_count"] >= 2
    assert meta["cross_domain_macro_count"] >= 1

    # Critical check: <REG> token sequence [248098, 248100, 43] MUST remain completely untouched even if 248100 is inside <REG>!
    test_seq = [ID_Z_START, 248100, 248116, ID_REG, 248100, 248116, 43, ID_Z_END, 999]
    rewritten = rewrite_z_with_macros(test_seq, {(248100, 248116): 248110})
    assert rewritten == [ID_Z_START, 248110, ID_REG, 248100, 248116, 43, ID_Z_END, 999]

    shared = compute_math_code_shared_primitives({0: 10, 1: 5, 16: 8}, {0: 4, 16: 7, 3: 2})
    assert shared["shared_atoms"] == [0, 16]
    assert shared["shared_count"] == 2


def test_stage4_eval_domain_smoke_signature() -> None:
    """Smoke test verifying eval_stage4_domain metric/audit/level wiring without 4B download."""
    from types import SimpleNamespace

    from v2_hangul.data import CommExample, DualTrackStep
    from v2_hangul.dual_track import DualTrackLMHeadWrapper
    from v2_hangul.stage3_compositional_jamo import CompositionalJamoCompressor
    from v2_hangul.stage4_general_and_macro import CodeMeta, eval_stage4_domain

    if not torch.cuda.is_available():
        return

    class DummyBatch(dict):
        def to(self, _dev):
            return {k: v.to(_dev) for k, v in self.items()}

    class DummyTok:
        pad_token_id = 0
        eos_token_id = 2

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return msgs[-1]["content"]

        def encode(self, txt, add_special_tokens=False):
            return [5, 6, 7]

        def decode(self, ids, skip_special_tokens=True):
            return "Answer: 4"

        def __call__(self, prompts, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False):
            b = len(prompts)
            return DummyBatch(input_ids=torch.full((b, 4), 5, dtype=torch.long), attention_mask=torch.ones((b, 4), dtype=torch.long))

    class DummyInner(nn.Module):
        def forward(self, input_ids, attention_mask, use_cache=False):
            return SimpleNamespace(last_hidden_state=torch.randn(input_ids.shape[0], input_ids.shape[1], 16, device=input_ids.device))

    class DummyEvalModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = DummyInner()
            self.head = DualTrackLMHeadWrapper(nn.Linear(16, 248320, bias=False).to(device="cuda", dtype=torch.bfloat16), codebook_size=24)

        def get_output_embeddings(self):
            return self.head

        def generate(self, input_ids, **kwargs):
            b = input_ids.shape[0]
            tail = torch.tensor([[ID_Z_START, 248100, 248116, ID_REG, 5, ID_Z_END, 6, 2]], device=input_ids.device).expand(b, -1)
            return torch.cat([input_ids, tail], dim=1)

    m = DummyEvalModel()
    comp = CompositionalJamoCompressor(hidden_size=16, bottleneck_dim=8).to("cuda")
    tok = DummyTok()
    exs = [
        CommExample("m1", "math500", "en", "q", "Compute 2+2", "4", "2+2=4", 1),
        CommExample("m2", "math500", "en", "q", "Compute 2+2 in L5 \\frac{1}{2}", "4", "2+2=4", 5),
    ]
    step_map = {ex.example_id: [DualTrackStep("step", "2+2=4")] for ex in exs}
    res = eval_stage4_domain(m, tok, comp, exs, {}, train_tflops=1.0, step_map=step_map, pat_acc=0.2, run_causal_audit=True, collect_levels=True)
    assert res["accuracy"] == 1.0
    assert "per_level" in res and "causal_audit" in res and "geometry_vocab_audit" in res


def test_stage4_dapo_dynamic_filter_and_rft_anchor_parity() -> None:
    """Verify DAPO all-wrong skip, RFT mixed-group gradient parity (<1e-5), and MBPP Goldilocks budget."""
    from types import SimpleNamespace

    import torch.nn.functional as F

    from v2_hangul.dual_track import DualTrackEmbedWrapper, DualTrackLMHeadWrapper
    from v2_hangul.stage3_rl_losses import compute_ep_grpo_cispo_loss
    from v2_hangul.stage4_chunked_rl import compute_true_chunked_fp32_ep_grpo_cispo_backward
    from v2_hangul.stage4_goldilocks import predict_goldilocks_budget

    # 1) Goldilocks code budget must return 224 for standard MBPP while keeping Math/T1B tiers intact
    tier_c, bud_c, _ = predict_goldilocks_budget(
        "Write a Python function to solve the following task.\n"
        "Problem: Add two integers.\nExample Test Case:\nassert add(1, 2) == 3\nOutput valid Python code."
    )
    assert tier_c == "medium" and bud_c == 224
    tier_t, bud_t, _ = predict_goldilocks_budget("Compute [Graph] Node_0 = 5 | Node_1 = Node_0 + 2.")
    assert tier_t == "easy" and bud_t == 96

    torch.manual_seed(19)

    class TinyInner(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.proj = nn.Linear(d, d, bias=False)

        def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, use_cache: bool = False):
            return SimpleNamespace(last_hidden_state=torch.tanh(self.proj(inputs_embeds.float())))

    class TinyCausalLM(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.model = TinyInner(d)

    d = 12
    base_emb = nn.Embedding(248320, d)
    base_head_bf16 = nn.Linear(d, 248320, bias=False).to(dtype=torch.bfloat16)
    ew = DualTrackEmbedWrapper(base_emb, codebook_size=24)
    hw_chunk = DualTrackLMHeadWrapper(base_head_bf16, codebook_size=24)
    hw_chunk.jamo_head.to(dtype=torch.float32)

    m_chunk = TinyCausalLM(d)
    m_naive = TinyCausalLM(d)
    m_naive.load_state_dict(m_chunk.state_dict())
    hw_naive = DualTrackLMHeadWrapper(base_head_bf16, codebook_size=24)
    hw_naive.jamo_head.to(dtype=torch.float32)
    with torch.no_grad():
        hw_naive.jamo_head.weight.copy_(hw_chunk.jamo_head.weight)

    seq = torch.tensor(
        [
            [5, 6, 7, 248100, 248116, 12, 13, 248097, 99],
            [5, 6, 7, 248101, 248117, 14, 15, 248097, 100],
        ],
        dtype=torch.long,
    )
    plen, glen = 3, 6
    old_lp = torch.randn(2, glen) * 0.4 - 2.0
    ref_lp = torch.randn(2, glen) * 0.4 - 2.0
    tmask = torch.ones(2, glen)

    # 2) All-wrong group with dapo_filter=True -> immediate skip & ZERO gradients
    st_skip = compute_true_chunked_fp32_ep_grpo_cispo_backward(
        m_chunk, ew, hw_chunk, seq, plen, glen, old_lp, ref_lp,
        rewards=torch.tensor([0.08, 0.0]), acc_rewards=torch.tensor([0.0, 0.0]),
        tok_mask=tmask, chunk_size=2, dapo_filter=True, rft_anchor_weight=0.25,
    )
    assert st_skip["dapo_skipped"] == 1.0
    assert m_chunk.model.proj.weight.grad is None
    assert hw_chunk.jamo_head.weight.grad is None

    # 3) Mixed group parity check vs naive autograd (EP-GRPO+CISPO + 0.25 * RFT NLL on best_g=0)
    rewards_mix = torch.tensor([1.15, 0.05])
    acc_mix = torch.tensor([1.0, 0.0])
    vmask = torch.tensor([[0, 0, 1, 1, 0, 0], [0, 0, 1, 1, 0, 0]], dtype=torch.float32)

    h_naive = m_naive.model(ew(seq), torch.ones_like(seq)).last_hidden_state[:, plen - 1 : plen - 1 + glen, :]
    base_l = hw_naive.base_head(h_naive.to(dtype=torch.bfloat16)).float()
    jamo_l = hw_naive.jamo_head(h_naive.float()).float()
    full_l = torch.cat([base_l[..., : hw_naive.start_id], jamo_l, base_l[..., hw_naive.end_id :]], dim=-1)
    logp = F.log_softmax(full_l, dim=-1)
    pol_lp = logp.gather(-1, seq[:, plen : plen + glen].unsqueeze(-1)).squeeze(-1)
    pol_ent = -(logp.exp() * logp).sum(dim=-1)
    loss_rl, _ = compute_ep_grpo_cispo_loss(
        pol_lp, old_lp, ref_lp, pol_ent, rewards_mix, acc_mix, tmask, verified_step_mask=vmask, kl_beta=0.025
    )
    rft_nll = -0.25 * (pol_lp[0] * tmask[0]).sum() / tmask[0].sum().clamp(min=1.0)
    (loss_rl + rft_nll).backward()

    st_mix = compute_true_chunked_fp32_ep_grpo_cispo_backward(
        m_chunk, ew, hw_chunk, seq, plen, glen, old_lp, ref_lp,
        rewards=rewards_mix, acc_rewards=acc_mix, tok_mask=tmask,
        verified_step_mask=vmask, chunk_size=2, kl_beta=0.025,
        dapo_filter=True, rft_anchor_weight=0.25,
    )
    assert st_mix["dapo_skipped"] == 0.0 and st_mix["rft_applied"] == 1.0
    proj_diff = (m_chunk.model.proj.weight.grad - m_naive.model.proj.weight.grad).abs().max().item()
    jhead_diff = (hw_chunk.jamo_head.weight.grad - hw_naive.jamo_head.weight.grad).abs().max().item()
    assert proj_diff < 1e-5, f"DAPO+RFT proj grad mismatch: {proj_diff}"
    assert jhead_diff < 1e-5, f"DAPO+RFT jamo_head grad mismatch: {jhead_diff}"


def test_stage5_infer_routing_overlay_and_loop_breaker() -> None:
    """Verify standalone v2_hangul.infer routing, overlay splicing, loop breaker, and pretty trace."""
    from v2_hangul.infer import (
        DualTrackInferEmbedWrapper,
        DualTrackInferLMHeadWrapper,
        SelectiveJamoLoopBreaker,
        format_pretty_trace,
        route_prompt_mode,
        split_z_and_answer,
    )

    # 1) Mode routing: general MC QA -> text; quantitative math / graph -> ai_lang
    qa_prompt = "Question: What is the capital of France?\nA. Lyon\nB. Paris\nC. Nice\nD. Marseille\nAnswer with a single capital letter (A, B, C, or D) only."
    math_prompt = "Problem: If 3x + 7 = 28, what is x^2 - 2x? Solve in \\boxed{...}."
    graph_prompt = "Compute [Graph] Node_0 = 14 | Node_1 = Node_0 * 3."
    assert route_prompt_mode(qa_prompt, "auto") == "text"
    assert route_prompt_mode(math_prompt, "auto") == "ai_lang"
    assert route_prompt_mode(graph_prompt, "auto") == "ai_lang"
    assert route_prompt_mode(qa_prompt, "ai_lang") == "ai_lang"
    assert route_prompt_mode(math_prompt, "text") == "text"

    # 2) Overlay embed & LM-head splicing preserves frozen base slots & injects custom [248096..248123]
    base_emb = nn.Embedding(248320, 16)
    base_head = nn.Linear(16, 248320, bias=False)
    jamo_w = torch.randn(28, 16)
    head_w = torch.randn(28, 16)
    ew = DualTrackInferEmbedWrapper(base_emb, jamo_w, start_id=248096)
    hw = DualTrackInferLMHeadWrapper(base_head, head_w, start_id=248096)

    ids = torch.tensor([[12, 248096, 248106, 248098, 45, 248097]])
    emb_out = ew(ids)
    assert torch.allclose(emb_out[0, 0], base_emb.weight[12])
    assert torch.allclose(emb_out[0, 2], jamo_w[10])  # 248106 - 248096 == 10
    logits = hw(emb_out)
    assert logits.shape == (1, 6, 248320)
    assert torch.allclose(logits[0, 0, 248106], emb_out[0, 0] @ head_w[10], atol=1e-5)

    # 3) SelectiveJamoLoopBreaker & pretty trace formatting
    proc = SelectiveJamoLoopBreaker(prompt_len=2, codebook_size=24, jamo_penalty=1.05, max_reg_tokens=48)
    scores = torch.zeros((1, 248320), dtype=torch.float32)
    scores[0, 42] = 5.0
    scores[0, 248105] = 4.2
    dup_seq = torch.tensor([[10, 20, 248096, 248105, 248098, 42, 43, 248098, 42, 43]])
    out_scores = proc(dup_seq, scores.clone())
    assert float(out_scores[0, 248097].item()) == 20.0
    assert float(out_scores[0, 42].item()) < -1000.0

    class TinyTok:
        def decode(self, tids, skip_special_tokens=True):
            return " ".join({10: "x=7", 11: "Answer: 49"}.get(int(t), "") for t in tids)

    z_ids, ans = split_z_and_answer([248096, 248106, 248098, 10, 248097, 11], TinyTok())
    assert ans == "Answer: 49"
    pretty = format_pretty_trace(z_ids, TinyTok(), {"248096": "<Z_START>", "248106": "<Macro_248106:Op0+Role4>", "248098": "<REG>", "248097": "<Z_END>"})
    assert "<Macro_248106:Op0+Role4>" in pretty and "x=7" in pretty


def test_stage5_release_hygiene_and_hf_package_integrity() -> None:
    """Verify release/hf_adapter/ completeness, YAML Model Card, LaTeX validity, and 0 hygiene violations."""
    import json
    from pathlib import Path

    from safetensors import safe_open

    from v2_hangul.stage5_verify_release import scan_release_hygiene, validate_latex_manuscript

    root = Path(__file__).resolve().parents[2]
    hf_dir = root / "release" / "hf_adapter"
    required_files = [
        "adapter_model.safetensors",
        "adapter_config.json",
        "dual_track_overlay.safetensors",
        "ai_lang_config.json",
        "macro_ops.json",
        "tokenizer_overlay.json",
        "requirements.txt",
        "LICENSE",
        "README.md",
    ]
    for fname in required_files:
        assert (hf_dir / fname).exists(), f"Missing HF release artifact: {hf_dir / fname}"

    cfg = json.loads((hf_dir / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg.get("inference_mode") is True and cfg.get("base_model_name_or_path") == "Qwen/Qwen3.5-4B"

    with safe_open(str(hf_dir / "dual_track_overlay.safetensors"), framework="pt", device="cpu") as f:
        je = f.get_tensor("jamo_embed.weight")
        jh = f.get_tensor("jamo_head.weight")
        assert tuple(je.shape) == (28, 2560) and tuple(jh.shape) == (28, 2560)

    card = (hf_dir / "README.md").read_text(encoding="utf-8")
    assert card.startswith("---\n")
    for yaml_key in ("license: apache-2.0", "base_model: Qwen/Qwen3.5-4B", "library_name: peft", "pipeline_tag: text-generation"):
        assert yaml_key in card

    assert (root / "assets" / "hero_summary.png").exists()
    assert (root / "assets" / "macro_evolution_tree.png").exists()

    ltx = validate_latex_manuscript(root / "paper" / "main_v2.tex", root / "paper" / "references_v2.bib")
    assert ltx["valid"], f"LaTeX manuscript check failed: {ltx}"

    hygiene = scan_release_hygiene(root)
    assert hygiene["clean"], f"Release hygiene violation detected: {hygiene['violations']}"



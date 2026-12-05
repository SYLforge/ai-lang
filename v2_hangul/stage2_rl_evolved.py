"""Stage 2: Recurrent Latent Depth (T_lat <= 4) + 2-Stage Dual-Ascent GRPO on Qwen/Qwen3.5-4B.

- Stage 2A: Abstract-CoT Bottleneck SFT Warmup on Qwen/Qwen3.5-4B (4-bit NF4 QLoRA + AdamW8bit)
  with Dual-Track Overlay (M=128) + RecurrentLatentBlock (after middle layer L_mid).
- Stage 2B: 2-Stage Dual-Ascent GRPO (zero linear length penalty):
    - Phase 1 (Gates Frozen): Correctness-conditioned per-token GRPO + KL vs SFT ref
    - Phase 2 (Gates Unfrozen + Dual-Ascent): Latent ratio constraint (rho* = 0.72) applied
      strictly on correct rollouts with projected dual multiplier updates.
- Evaluates across T_lat in {1, 2, 4} on Task 1B Solve (120), GSM8K (100), MATH-500 (100),
  and v1 Phase 3 Mix (60) with full 4-way causal audit & emergent Zipf grammar inspection.

Usage:
    python -u -m v2_hangul.stage2_rl_evolved --output results/v2_hangul/stage2_rl_evolved.json
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from peft import prepare_model_for_kbit_training

from ai_lang.models import (
    apply_text_lora,
    get_text_hidden_size,
    load_causal_lm,
    make_text_lora_config,
)
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_hangul.data import (
    CommExample,
    extract_cot_steps_and_pivots,
    get_disjoint_train_pools,
    get_frozen_eval_suites,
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
    _get_inner_backbone,
    compute_sparse_causal_loss,
    install_dual_track_overlay,
    intervene_z_tokens,
    split_generated_z_and_answer,
)
from v2_hangul.metrics import (
    bits_for_text_or_dual_track,
    compute_efficiency_metrics,
    compute_geometry_vocab_audit,
    estimate_train_tflops,
    run_four_way_causal_audit,
)
from v2_hangul.recurrent import (
    RecurrentLatentBlock,
    attach_recurrent_hook,
    get_decoder_layers,
    recurrent_config,
)

_SYS_S2 = (
    "Think using Dual-Track AI-Lang (<Z_START> Jamo concepts + <REG> exact pivots <Z_END>), "
    "then output 'Answer: <final>'."
)


def _format_chat(tok: Any, sys_msg: str, user_msg: str) -> str:
    messages = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    try:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _build_pass1_step_hiddens(
    model: Any,
    tok: Any,
    examples: list[CommExample],
    device: torch.device,
) -> tuple[list[Any], list[torch.Tensor], int]:
    steps_per_ex = [extract_cot_steps_and_pivots(ex) for ex in examples]
    ids_batch: list[list[int]] = []
    pos_per_ex: list[list[int]] = []
    tot_tokens = 0

    for ex, steps in zip(examples, steps_per_ex):
        cur_ids = tok.encode(_format_chat(tok, _SYS_S2, ex.receiver_query), add_special_tokens=False)[:320]
        step_positions: list[int] = []
        for st in steps:
            seg_ids = tok.encode(f" {st.concept_text}", add_special_tokens=False)[:24]
            if not seg_ids:
                seg_ids = [tok.eos_token_id]
            cur_ids.extend(seg_ids)
            step_positions.append(len(cur_ids) - 1)
        ids_batch.append(cur_ids)
        pos_per_ex.append(step_positions)
        tot_tokens += len(cur_ids)

    max_l = max(len(x) for x in ids_batch)
    inp = torch.full((len(examples), max_l), tok.pad_token_id, dtype=torch.long, device=device)
    msk = torch.zeros((len(examples), max_l), dtype=torch.long, device=device)
    for bi, seq in enumerate(ids_batch):
        inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        msk[bi, : len(seq)] = 1

    with torch.no_grad():
        _reset_stale_rope_deltas(model)
        inner = _get_inner_backbone(model)
        out = inner(input_ids=inp, attention_mask=msk, use_cache=False)
        last_h = out.last_hidden_state

    h_list = [last_h[bi, torch.tensor(pos_l, dtype=torch.long, device=device), :].detach() for bi, pos_l in enumerate(pos_per_ex)]
    return steps_per_ex, h_list, tot_tokens


def _save_ref_lora_state(model: Any) -> dict[str, torch.Tensor]:
    return {
        n: p.detach().cpu().clone()
        for n, p in model.named_parameters()
        if "lora_" in n and p.requires_grad
    }


def _compute_seq_token_logprobs(
    model: Any,
    emb_wrap: DualTrackEmbedWrapper,
    head_wrap: DualTrackLMHeadWrapper,
    full_ids: torch.Tensor,
    prompt_len: int,
    gen_len: int,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Compute per-generated-token log probabilities ``[B, gen_len]`` strictly over generated slice."""
    _reset_stale_rope_deltas(model)
    attn_mask = torch.ones_like(full_ids, dtype=torch.long)
    inner = _get_inner_backbone(model)
    embs = emb_wrap(full_ids)
    out = inner(inputs_embeds=embs, attention_mask=attn_mask, use_cache=False)
    gen_hidden = out.last_hidden_state[:, prompt_len - 1 : prompt_len - 1 + gen_len, :]
    targets = full_ids[:, prompt_len : prompt_len + gen_len]

    lp_chunks: list[torch.Tensor] = []
    for t0 in range(0, gen_len, chunk_size):
        t1 = min(gen_len, t0 + chunk_size)
        sub_l = head_wrap(gen_hidden[:, t0:t1, :]).float()
        sub_t = targets[:, t0:t1]
        t_log = sub_l.gather(dim=-1, index=sub_t.unsqueeze(-1)).squeeze(-1)
        lse = torch.logsumexp(sub_l, dim=-1)
        lp_chunks.append(t_log - lse)
    return torch.cat(lp_chunks, dim=1)


def train_stage2_4b(
    train_examples: list[CommExample],
    grpo_prompts: list[CommExample],
    sft_epochs: int = 2,
    grpo_prompts_per_phase: int = 64,
    group_size: int = 4,
    target_rho: float = 0.75,
    vram_limit_gb: float = 14.5,
    seed: int = 42,
    ckpt_dir: Path | None = None,
    pre_eval_suites: dict[str, list[CommExample]] | None = None,
) -> tuple[Any, Any, DualTrackEmbedWrapper, DualTrackLMHeadWrapper, DualTrackCompressor, RecurrentLatentBlock, Any, dict[str, Any]]:
    """Run Stage 2A (4B Bottleneck SFT) + Stage 2B (2-Stage Dual-Ascent GRPO)."""
    seed_everything(seed)
    clear_cuda_cache()

    model_id = "Qwen/Qwen3.5-4B"
    codebook_size = 128
    model, tok = load_causal_lm(
        model_id, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=True
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = make_text_lora_config(model, r=16, alpha=32)
    from peft import get_peft_model

    model = get_peft_model(model, lora_cfg, adapter_name="policy")
    dim = get_text_hidden_size(model)
    emb_wrap, head_wrap = install_dual_track_overlay(model, codebook_size=codebook_size)
    compressor = DualTrackCompressor(
        hidden_size=dim, codebook_size=codebook_size, bottleneck_dim=128
    ).to(device="cuda", dtype=torch.float32)

    n_layers = len(get_decoder_layers(model))
    rec_block = RecurrentLatentBlock(
        hidden_size=dim, jamo_vocab_size=4 + codebook_size, ffn_mult=1.0, tau_halt=1.8
    ).to(device="cuda", dtype=torch.float32)
    rec_handle = attach_recurrent_hook(model, rec_block, layer_idx=n_layers // 2)

    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    overlay_params = list(emb_wrap.jamo_embed.parameters()) + list(head_wrap.jamo_head.parameters())
    comp_params = list(compressor.parameters())
    rec_params = list(rec_block.parameters())

    all_sft_params = comp_params + overlay_params + lora_params + rec_params
    n_active = sum(p.numel() for p in all_sft_params)
    opt_sft = bnb.optim.AdamW8bit(
        [
            {"params": comp_params, "lr": 1.0e-3},
            {"params": overlay_params, "lr": 6.0e-4},
            {"params": lora_params, "lr": 1.2e-4},
            {"params": rec_params, "lr": 1.2e-4},
        ],
        weight_decay=0.01,
    )

    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    total_tokens = 0
    verifier_calls = 0

    # --- Stage 2A: Abstract-CoT Bottleneck SFT Warmup (Multi-Depth T_lat in {1, 2, 4}) ---
    print("=== [Stage 2A] 4B Abstract-CoT Bottleneck SFT Warmup (Multi-Depth T in {1,2,4}) ===")
    batch_size = 2
    grad_accum = 8
    for ep in range(sft_epochs):
        model.train()
        compressor.train()
        rec_block.train()
        perm = torch.randperm(len(train_examples)).tolist()
        n_batches = (len(train_examples) + batch_size - 1) // batch_size
        opt_sft.zero_grad(set_to_none=True)

        for b_idx, start in enumerate(range(0, len(train_examples), batch_size)):
            t_cur = (1, 2, 4)[b_idx % 3]
            with recurrent_config(rec_block, t_lat=t_cur, active=True, use_dynamic_halt=True):
                sub = [train_examples[i] for i in perm[start : start + batch_size]]
                steps_per_ex, h_list, p1_toks = _build_pass1_step_hiddens(model, tok, sub, device)
                total_tokens += p1_toks
                flat_h = torch.cat(h_list, dim=0)
                comp_out = compressor(flat_h, emb_wrap.jamo_code_table())

                type_tgts = torch.tensor(
                    [1 if st.exact_pivot.strip() else 0 for steps in steps_per_ex for st in steps],
                    dtype=torch.long,
                    device=device,
                )
                gate_loss = F.cross_entropy(comp_out.type_logits, type_tgts)

                e_z_start = emb_wrap.structural_embed(ID_Z_START).unsqueeze(0)
                e_z_end = emb_wrap.structural_embed(ID_Z_END).unsqueeze(0)
                e_reg = emb_wrap.structural_embed(ID_REG).unsqueeze(0)

                p2_embs, p2_lbls, p3_ids, p3_lbls = [], [], [], []
                offset = 0
                for ex, steps in zip(sub, steps_per_ex):
                    n_s = len(steps)
                    ste_s = comp_out.ste_embeds[offset : offset + n_s]
                    tok_s = comp_out.token_ids[offset : offset + n_s].detach().tolist()
                    offset += n_s

                    x_ids = tok.encode(_format_chat(tok, _SYS_S2, ex.receiver_query), add_special_tokens=False)[:320]
                    y_ids = tok.encode(f"Answer: {ex.answer}{tok.eos_token}", add_special_tokens=False)

                    z_parts: list[torch.Tensor] = [e_z_start]
                    z_seq: list[int] = [ID_Z_START]
                    for si, st in enumerate(steps):
                        z_parts.append(ste_s[si : si + 1])
                        z_seq.append(int(tok_s[si]))
                        if st.exact_pivot.strip():
                            piv_ids = tok.encode(f" {st.exact_pivot.strip()}", add_special_tokens=False)[:20]
                            if piv_ids:
                                z_parts.append(e_reg)
                                z_parts.append(emb_wrap(torch.tensor(piv_ids, dtype=torch.long, device=device)))
                                z_seq.append(ID_REG)
                                z_seq.extend(piv_ids)
                    z_parts.append(e_z_end)
                    z_seq.append(ID_Z_END)

                    e_x = emb_wrap(torch.tensor(x_ids, dtype=torch.long, device=device))
                    e_y = emb_wrap(torch.tensor(y_ids, dtype=torch.long, device=device))
                    p2_embs.append(torch.cat([e_x] + z_parts + [e_y], dim=0))
                    p2_lbls.append(torch.tensor([-100] * (len(x_ids) + len(z_seq)) + y_ids, dtype=torch.long, device=device))

                    p3_full = x_ids + z_seq + y_ids
                    p3_lbl = [-100] * len(x_ids) + z_seq + y_ids
                    p3_ids.append(p3_full)
                    p3_lbls.append(p3_lbl)
                    total_tokens += p2_embs[-1].shape[0] + len(p3_full)

                # Pass 2 backward
                max_l2 = max(e.shape[0] for e in p2_embs)
                d_emb, dt_emb = p2_embs[0].shape[1], p2_embs[0].dtype
                pad_e = emb_wrap(torch.tensor([[pad_id]], dtype=torch.long, device=device))[0, 0]
                b_p2_emb = pad_e.view(1, 1, d_emb).expand(len(sub), max_l2, d_emb).clone()
                b_p2_msk = torch.zeros((len(sub), max_l2), dtype=torch.long, device=device)
                b_p2_lbl = torch.full((len(sub), max_l2), -100, dtype=torch.long, device=device)
                for bi, (e_s, l_s) in enumerate(zip(p2_embs, p2_lbls)):
                    b_p2_emb[bi, : e_s.shape[0]] = e_s.to(dtype=dt_emb)
                    b_p2_msk[bi, : e_s.shape[0]] = 1
                    b_p2_lbl[bi, : l_s.shape[0]] = l_s
                _reset_stale_rope_deltas(model)
                ce2 = compute_sparse_causal_loss(
                    model, emb_wrap, head_wrap, attention_mask=b_p2_msk, labels=b_p2_lbl, inputs_embeds=b_p2_emb
                )
                ((ce2 + 0.5 * comp_out.sigreg_loss + 0.3 * gate_loss) / float(grad_accum)).backward()

                # Pass 3 backward
                max_l3 = max(len(x) for x in p3_ids)
                b_ids = torch.full((len(sub), max_l3), pad_id, dtype=torch.long, device=device)
                b_msk3 = torch.zeros((len(sub), max_l3), dtype=torch.long, device=device)
                b_lbl3 = torch.full((len(sub), max_l3), -100, dtype=torch.long, device=device)
                for bi, (s, l) in enumerate(zip(p3_ids, p3_lbls)):
                    b_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                    b_msk3[bi, : len(s)] = 1
                    b_lbl3[bi, : len(s)] = torch.tensor(l, dtype=torch.long, device=device)
                _reset_stale_rope_deltas(model)
                ce3 = compute_sparse_causal_loss(
                    model, emb_wrap, head_wrap, attention_mask=b_msk3, labels=b_lbl3, input_ids=b_ids
                )
                (ce3 / float(grad_accum)).backward()

                if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == n_batches:
                    torch.nn.utils.clip_grad_norm_(all_sft_params, 1.0)
                    opt_sft.step()
                    opt_sft.zero_grad(set_to_none=True)

        clear_cuda_cache()
        print(f"  [Stage 2A Epoch {ep+1}/{sft_epochs}] VRAM={check_vram_guard(vram_limit_gb, f's2a_ep{ep}'):.2f}GB")

    sft_before_grpo: dict[str, Any] = {}
    if pre_eval_suites is not None:
        tflops_sft = estimate_train_tflops(n_active, total_tokens)
        for pdom in ("gsm8k", "v1_p3_mix"):
            if pdom in pre_eval_suites:
                pe_res = eval_stage2_domain(
                    model=model,
                    tok=tok,
                    compressor=compressor,
                    rec_block=rec_block,
                    examples=pre_eval_suites[pdom],
                    t_lat=4,
                    train_tflops=tflops_sft,
                    run_causal_audit=False,
                    batch_size=8,
                )
                sft_before_grpo[pdom] = {
                    "accuracy": pe_res["accuracy"],
                    "tokens_per_sample": pe_res["tokens_per_sample"],
                    "wall_clock_ms": pe_res["wall_clock_ms"],
                }
                print(
                    f"  [Stage 2A Pre-GRPO | {pdom:10s}] acc={pe_res['accuracy']:.3f} | "
                    f"tok={pe_res['tokens_per_sample']:.1f} | lat={pe_res['wall_clock_ms']:.1f}ms"
                )
        clear_cuda_cache()

    # Add frozen SFT reference adapter for GRPO KL anchor (zero base-model overhead)
    model.add_adapter("ref", lora_cfg)
    policy_sd = _save_ref_lora_state(model)
    for n, p in model.named_parameters():
        if ".ref." in n:
            pol_n = n.replace(".ref.", ".policy.")
            if pol_n in policy_sd:
                p.data.copy_(policy_sd[pol_n].to(device=p.device, dtype=p.dtype))
            p.requires_grad_(False)

    # --- Stage 2B: 2-Stage Dual-Ascent GRPO (T_lat = 4, Zero Linear Length Penalty) ---
    model.set_adapter("policy")
    for n, p in model.named_parameters():
        if ".policy." in n:
            p.requires_grad_(True)
    grpo_params = lora_params + overlay_params + rec_params
    opt_grpo = bnb.optim.AdamW8bit(grpo_params, lr=1.5e-5, weight_decay=0.01)

    lambda_dual = 0.25
    dual_lr = 0.03
    kl_beta = 0.04
    grpo_history: list[dict[str, float]] = []

    half_p = min(grpo_prompts_per_phase, len(grpo_prompts) // 2)
    phase_pools = [
        (1, True, grpo_prompts[:half_p]),
        (2, False, grpo_prompts[half_p : half_p * 2]),
    ]

    for phase_id, freeze_gates, p_pool in phase_pools:
        compressor.freeze_type_gate(freeze_gates)
        rec_block.freeze_halt_gate(freeze_gates)
        gate_state = "FROZEN" if freeze_gates else f"UNFROZEN (Dual-Ascent rho*={target_rho:.2f})"
        print(f"\n=== [Stage 2B GRPO Phase {phase_id}] Gates={gate_state} | Prompts={len(p_pool)} G={group_size} ===")

        phase_acc: list[float] = []
        phase_rho: list[float] = []
        phase_jamo_rho: list[float] = []
        opt_grpo.zero_grad(set_to_none=True)

        for p_idx, ex in enumerate(p_pool):
            prompt_str = _format_chat(tok, _SYS_S2, ex.receiver_query)
            enc = tok(
                [prompt_str], return_tensors="pt", truncation=True, max_length=384, add_special_tokens=False
            ).to(device)
            p_len = enc["input_ids"].shape[1]
            rep_ids = enc["input_ids"].expand(group_size, -1)
            rep_msk = enc["attention_mask"].expand(group_size, -1)

            # 1) Rollout G candidates with Recurrent Depth T_lat=4 + Dynamic Entropy Halting
            model.set_adapter("policy")
            model.eval()
            rec_block.eval()
            with torch.no_grad(), recurrent_config(rec_block, t_lat=4, active=True, use_dynamic_halt=True):
                _reset_stale_rope_deltas(model)
                gen = model.generate(
                    input_ids=rep_ids,
                    attention_mask=rep_msk,
                    max_new_tokens=160,
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.95,
                    pad_token_id=pad_id,
                    eos_token_id=tok.eos_token_id,
                )

            # Score deterministic verifier + Dual-Track AI-Lang block ratio rho_g
            acc_rewards: list[float] = []
            ratios: list[float] = []
            gen_lens: list[int] = []
            for g in range(group_size):
                g_ids = []
                for tid in gen[g, p_len:].tolist():
                    g_ids.append(int(tid))
                    if tid == tok.eos_token_id:
                        break
                z_ids, j_ids, ans_txt = split_generated_z_and_answer(g_ids, tok)
                is_ok = float(verify_answer(ans_txt, ex.answer, ex.task_type))
                verifier_calls += 1
                acc_rewards.append(is_ok)
                rho_g = float(len(z_ids)) / float(max(1, len(g_ids)))
                jamo_ratio_g = float(len(j_ids)) / float(max(1, len(g_ids)))
                ratios.append(rho_g)
                gen_lens.append(len(g_ids))
                phase_acc.append(is_ok)
                phase_rho.append(rho_g)
                phase_jamo_rho.append(jamo_ratio_g)

            # 2) Compute Phase 1 or Phase 2 GRPO rewards (no linear length penalty; correct always > 0)
            rewards = []
            correct_gaps = []
            for r_ok, rho_g in zip(acc_rewards, ratios):
                if freeze_gates:
                    rewards.append(r_ok)
                else:
                    # Applied strictly to correct rollouts (R_acc == 1), bounded so correct > wrong
                    gap = max(0.0, target_rho - rho_g)
                    penalty = min(0.45, lambda_dual * gap)
                    rewards.append(r_ok * (1.0 - penalty))
                    if r_ok > 0.5:
                        correct_gaps.append(target_rho - rho_g)

            if not freeze_gates and correct_gaps:
                mean_gap = sum(correct_gaps) / float(len(correct_gaps))
                lambda_dual = min(2.0, max(0.0, lambda_dual + dual_lr * mean_gap))

            r_t = torch.tensor(rewards, dtype=torch.float32, device=device)
            if float(r_t.std().item()) < 1e-6:
                continue
            adv = (r_t - r_t.mean()) / (r_t.std() + 1e-4)

            max_g = max(gen_lens)
            seq_full = gen[:, : p_len + max_g]
            tok_mask = torch.zeros((group_size, max_g), dtype=torch.float32, device=device)
            for g, gl in enumerate(gen_lens):
                tok_mask[g, :gl] = 1.0
            total_tokens += int(seq_full.numel())

            # Reference logprobs (under frozen SFT 'ref' adapter at matched depth T_lat=4)
            model.set_adapter("ref")
            with torch.no_grad(), recurrent_config(rec_block, t_lat=4, active=True, use_dynamic_halt=True):
                ref_lp = _compute_seq_token_logprobs(
                    model, emb_wrap, head_wrap, seq_full, p_len, max_g
                ).detach()

            # Policy forward + Correctness-Conditioned Per-Token Averaging + KL
            model.set_adapter("policy")
            for n, p in model.named_parameters():
                if ".policy." in n:
                    p.requires_grad_(True)
                elif ".ref." in n:
                    p.requires_grad_(False)
            for p in overlay_params:
                p.requires_grad_(True)
            model.train()
            rec_block.train()
            with recurrent_config(rec_block, t_lat=4, active=True, use_dynamic_halt=True):
                pol_lp = _compute_seq_token_logprobs(
                    model, emb_wrap, head_wrap, seq_full, p_len, max_g
                )
                # Correctness-conditioned per-token normalization (equal weight to correct vs incorrect token pools)
                kl_per_tok = (pol_lp - ref_lp).pow(2) * 0.5
                pg_obj = pol_lp * adv.unsqueeze(1) - kl_beta * kl_per_tok
                is_corr = torch.tensor([r > 0.5 for r in acc_rewards], dtype=torch.bool, device=device)
                corr_m = tok_mask * is_corr.float().unsqueeze(1)
                incorr_m = tok_mask * (~is_corr).float().unsqueeze(1)
                c_sum = float(corr_m.sum().item())
                i_sum = float(incorr_m.sum().item())
                if c_sum > 0.0 and i_sum > 0.0:
                    loss_c = -(pg_obj * corr_m).sum() / corr_m.sum()
                    loss_i = -(pg_obj * incorr_m).sum() / incorr_m.sum()
                    per_tok_loss = 0.5 * (loss_c + loss_i)
                else:
                    per_tok_loss = -(pg_obj * tok_mask).sum() / tok_mask.sum().clamp(min=1.0)
                (per_tok_loss / 4.0).backward()

            if (p_idx + 1) % 4 == 0 or (p_idx + 1) == len(p_pool):
                torch.nn.utils.clip_grad_norm_(grpo_params, 1.0)
                opt_grpo.step()
                opt_grpo.zero_grad(set_to_none=True)

        clear_cuda_cache()
        vram_now = check_vram_guard(vram_limit_gb, f"stage2b_p{phase_id}")
        p_mean_acc = sum(phase_acc) / max(1, len(phase_acc))
        p_mean_rho = sum(phase_rho) / max(1, len(phase_rho))
        p_mean_jamo_rho = sum(phase_jamo_rho) / max(1, len(phase_jamo_rho))
        grpo_history.append(
            {
                "phase": float(phase_id),
                "rollout_accuracy": p_mean_acc,
                "mean_latent_ratio": p_mean_rho,
                "mean_jamo_ratio": p_mean_jamo_rho,
                "lambda_dual": float(lambda_dual),
                "peak_vram_gb": vram_now,
            }
        )
        print(
            f"  [Phase {phase_id} Done] rollout_acc={p_mean_acc:.3f} | "
            f"mean_rho={p_mean_rho:.3f} (jamo={p_mean_jamo_rho:.3f}) | lambda={lambda_dual:.3f} | VRAM={vram_now:.2f}GB"
        )

    compressor.freeze_type_gate(False)
    rec_block.freeze_halt_gate(False)
    model.set_adapter("policy")

    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ckpt_dir / "lora"))
        torch.save(
            {
                "jamo_embed": emb_wrap.jamo_embed.state_dict(),
                "jamo_head": head_wrap.jamo_head.state_dict(),
                "compressor": compressor.state_dict(),
                "recurrent": rec_block.state_dict(),
            },
            ckpt_dir / "stage2_4b_state.pt",
        )

    meta = {
        "active_params": n_active,
        "total_tokens": total_tokens,
        "train_tflops": estimate_train_tflops(n_active, total_tokens),
        "verifier_calls": verifier_calls,
        "sft_before_grpo": sft_before_grpo,
        "grpo_history": grpo_history,
        "learned_mix_weight": float(torch.sigmoid(rec_block.mix_logit).item()),
    }
    return model, tok, emb_wrap, head_wrap, compressor, rec_block, rec_handle, meta


@torch.no_grad()
def eval_stage2_domain(
    model: Any,
    tok: Any,
    compressor: DualTrackCompressor,
    rec_block: RecurrentLatentBlock,
    examples: list[CommExample],
    t_lat: int,
    train_tflops: float,
    pat_acc: float | None = None,
    run_causal_audit: bool = True,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Evaluate 4B AI-Lang 2.0 at given recurrent depth T_lat with 4-way audit & Zipf inspection."""
    model.eval()
    compressor.eval()
    rec_block.eval()
    device = torch.device("cuda")

    correct_flags: list[bool] = []
    tok_counts: list[int] = []
    bits_list: list[float] = []
    lats: list[float] = []
    z_blocks: list[list[int]] = []
    all_jamo_ids: list[int] = []
    t_eff_samples: list[float] = []

    with recurrent_config(rec_block, t_lat=t_lat, active=True, use_dynamic_halt=True):
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            prompts = [_format_chat(tok, _SYS_S2, ex.receiver_query) for ex in batch]
            enc = tok(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=448,
                add_special_tokens=False,
            ).to(device)
            plen = enc["input_ids"].shape[1]
            _reset_stale_rope_deltas(model)
            t0 = time.perf_counter()
            gen = model.generate(
                **enc,
                max_new_tokens=160,
                do_sample=False,
                repetition_penalty=1.08,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))
            t_eff_samples.append(rec_block.last_avg_t_eff)

            for ex, seq in zip(batch, gen):
                out_ids = []
                for tid in seq[plen:].tolist():
                    if tid in (tok.pad_token_id, tok.eos_token_id):
                        break
                    out_ids.append(int(tid))
                z_ids, j_ids, ans_txt = split_generated_z_and_answer(out_ids, tok)
                z_blocks.append(z_ids if z_ids else [ID_Z_START, ID_Z_END])
                all_jamo_ids.extend(j_ids)
                correct_flags.append(verify_answer(ans_txt, ex.answer, ex.task_type))
                tok_counts.append(len(out_ids))
                bits_list.append(bits_for_text_or_dual_track(out_ids, tok, bits_per_jamo=7.0))
                lats.append(dt_ms)

    # eRank over compressor latent vectors
    lat_chunks: list[torch.Tensor] = []
    for start in range(0, min(len(examples), 48), 8):
        sub = examples[start : start + 8]
        _, h_list, _ = _build_pass1_step_hiddens(model, tok, sub, device)
        flat_h = torch.cat(h_list, dim=0)
        lat_chunks.append(compressor.proj(flat_h.float()).detach().cpu())
    hidden_vecs = torch.cat(lat_chunks, dim=0) if lat_chunks else None

    audit_dict: dict[str, Any] | None = None
    if run_causal_audit:
        @torch.no_grad()
        def _audit_fn(mode: str) -> float:
            if mode == "clean":
                return float(sum(correct_flags)) / float(max(1, len(examples)))
            mod_z = intervene_z_tokens(z_blocks, mode, seed=42)  # type: ignore[arg-type]
            ok = 0
            with recurrent_config(rec_block, t_lat=t_lat, active=True, use_dynamic_halt=True):
                for start in range(0, len(examples), 8):
                    batch = examples[start : start + 8]
                    b_z = mod_z[start : start + 8]
                    seq_ids = [
                        tok.encode(_format_chat(tok, _SYS_S2, ex.receiver_query), add_special_tokens=False) + z
                        for ex, z in zip(batch, b_z)
                    ]
                    max_l = max(len(x) for x in seq_ids)
                    inp = torch.full((len(batch), max_l), tok.pad_token_id, dtype=torch.long, device=device)
                    msk = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
                    for bi, s in enumerate(seq_ids):
                        inp[bi, -len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
                        msk[bi, -len(s) :] = 1
                    _reset_stale_rope_deltas(model)
                    gen_kw: dict[str, Any] = {
                        "input_ids": inp,
                        "attention_mask": msk,
                        "max_new_tokens": 32,
                        "do_sample": False,
                        "pad_token_id": tok.pad_token_id,
                        "eos_token_id": tok.eos_token_id,
                    }
                    if mode == "ablation":
                        gen_kw["suppress_tokens"] = list(range(ID_Z_START, ID_Z_START + 132))
                    rgen = model.generate(**gen_kw)
                    for ex, rseq in zip(batch, rgen):
                        pred = tok.decode(rseq[max_l:], skip_special_tokens=True).strip()
                        ok += int(verify_answer(pred, ex.answer, ex.task_type))
            return float(ok) / float(max(1, len(examples)))

        audit_dict = run_four_way_causal_audit(_audit_fn, pat_acc=pat_acc).to_dict()

    eff = compute_efficiency_metrics(correct_flags, tok_counts, bits_list, lats, pat_acc=pat_acc)
    eff["train_tflops"] = train_tflops
    eff["verifier_calls"] = len(examples)
    eff["t_lat"] = t_lat
    eff["avg_t_eff"] = sum(t_eff_samples) / max(1, len(t_eff_samples))
    eff["causal_audit"] = audit_dict
    eff["geometry_vocab_audit"] = compute_geometry_vocab_audit(
        all_jamo_ids, codebook_size=128, hidden_vecs=hidden_vecs
    )
    eff["top_jamo_counts"] = Counter(all_jamo_ids).most_common(25)
    return eff


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: 4B Recurrent AI-Lang 2.0 + 2-Stage GRPO")
    parser.add_argument("--output", type=str, default="results/v2_hangul/stage2_rl_evolved.json")
    parser.add_argument("--stage0", type=str, default="results/v2_hangul/stage0_language_map.json")
    parser.add_argument("--sft-epochs", type=int, default=2)
    parser.add_argument("--grpo-prompts", type=int, default=64)
    parser.add_argument("--vram-limit-gb", type=float, default=14.5)
    args = parser.parse_args()

    eval_suites = get_frozen_eval_suites()
    pools = get_disjoint_train_pools(n_t1b=240, n_gsm=600, n_vr=240, n_sym=160, seed=101)
    sft_train = (
        pools["task1b_solve"][:200]
        + pools["gsm8k"][:500]
        + pools["vr"][:200]
        + pools["synthetic_math"][:120]
    )
    grpo_prompts = (
        pools["task1b_solve"][200:]
        + pools["gsm8k"][500:]
        + pools["vr"][200:]
        + pools["synthetic_math"][120:]
    )
    random.Random(42).shuffle(grpo_prompts)

    stage0_all: dict[str, Any] = {}
    if Path(args.stage0).exists():
        with open(args.stage0, "r", encoding="utf-8") as f:
            stage0_all = json.load(f).get("models", {})
    stage0_4b = stage0_all.get("Qwen/Qwen3.5-4B", {})
    stage0_gemma = stage0_all.get("google/gemma-4-E4B-it", {}).get("EN-CoT", {})

    ckpt_dir = Path("v2_hangul/checkpoints/Qwen3.5-4B_Stage2")
    model, tok, _, _, compressor, rec_block, rec_handle, meta = train_stage2_4b(
        train_examples=sft_train,
        grpo_prompts=grpo_prompts,
        sft_epochs=args.sft_epochs,
        grpo_prompts_per_phase=args.grpo_prompts,
        vram_limit_gb=args.vram_limit_gb,
        ckpt_dir=ckpt_dir,
        pre_eval_suites=eval_suites,
    )
    peak_vram = check_vram_guard(args.vram_limit_gb, "stage2_final")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": "Qwen/Qwen3.5-4B + AI-Lang 2.0 (Recurrent + 2-Stage GRPO)",
        "peak_vram_gb": peak_vram,
        **meta,
        "domains_t4": {},
        "t_lat_sweep": {},
    }

    def _flush() -> None:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    pat_map = stage0_4b.get("PaT", {})
    en_map = stage0_4b.get("EN-CoT", {})
    tc_map = stage0_4b.get("Text-CoT LoRA", {})
    for dom in ("task1b_solve", "gsm8k", "math500", "v1_p3_mix"):
        pat_acc = pat_map.get(dom, {}).get("accuracy")
        res = eval_stage2_domain(
            model=model,
            tok=tok,
            compressor=compressor,
            rec_block=rec_block,
            examples=eval_suites[dom],
            t_lat=4,
            train_tflops=meta["train_tflops"],
            pat_acc=pat_acc,
            run_causal_audit=True,
            batch_size=8,
        )
        tok_s = max(1e-6, float(res["tokens_per_sample"]))
        lat_s = max(1e-6, float(res["wall_clock_ms"]))
        if dom in en_map:
            res["token_reduction_vs_en_cot"] = float(en_map[dom]["tokens_per_sample"]) / tok_s
            res["latency_speedup_vs_en_cot"] = float(en_map[dom]["wall_clock_ms"]) / lat_s
        if dom in tc_map:
            res["latency_speedup_vs_text_cot"] = float(tc_map[dom]["wall_clock_ms"]) / lat_s
        if dom in stage0_gemma:
            res["latency_speedup_vs_gemma4"] = float(stage0_gemma[dom]["wall_clock_ms"]) / lat_s
        payload["domains_t4"][dom] = res
        _flush()
        ca = res["causal_audit"]
        ga = res["geometry_vocab_audit"]
        print(
            f"  [Stage 2 T=4 | {dom:12s}] acc={res['accuracy']:.3f} | tok={res['tokens_per_sample']:.1f} "
            f"(retry={res['retry_adjusted_tokens']:.1f}) | lat={res['wall_clock_ms']:.1f}ms | t_eff={res['avg_t_eff']:.2f} | "
            f"abl={ca['ablation_drop']:+.3f} swap={ca['cross_swap_drop']:+.3f} shuf={ca['perm_shuffle_drop']:+.3f} | "
            f"zipf={ga['zipf_alpha']:.2f} eRank={ga['eRank']:.1f}"
        )

    # Recurrent Depth Sweep T_lat in {1, 2, 4} on Task 1B Solve + GSM8K
    for t_val in (1, 2, 4):
        payload["t_lat_sweep"][f"T{t_val}"] = {}
        for dom in ("task1b_solve", "gsm8k"):
            if t_val == 4 and dom in payload["domains_t4"]:
                payload["t_lat_sweep"][f"T{t_val}"][dom] = payload["domains_t4"][dom]
            else:
                payload["t_lat_sweep"][f"T{t_val}"][dom] = eval_stage2_domain(
                    model=model,
                    tok=tok,
                    compressor=compressor,
                    rec_block=rec_block,
                    examples=eval_suites[dom],
                    t_lat=t_val,
                    train_tflops=meta["train_tflops"],
                    pat_acc=pat_map.get(dom, {}).get("accuracy"),
                    run_causal_audit=False,
                    batch_size=8,
                )
        _flush()

    rec_handle.remove()
    del model, compressor, rec_block
    clear_cuda_cache()
    print(f"\nSaved Stage 2 RL-evolved results to {out_path}")


if __name__ == "__main__":
    main()

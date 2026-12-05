"""Stage 2.5 Attempt 2: Teacher-Compressed SFT + Unified Recurrence + 512 GRPO + KL Halting.

Upgrades from Attempt 1:
  - Item A: Zero-sync vectorized DualTrackSelectiveRepetitionProcessor (base penalty=1.0, <Jamo>=1.10).
  - Item B: Teacher-compressed clean symbolic SFT targets (GSM8K 1,200 + verified zero-contamination
    MATH-lighteval train ~500 + 8-type procedural sym 150 + VR 220 + T1B 240 = ~2,310 SFT),
    LoRA r=32/alpha=64 with warmup+cosine LR schedule, 512 GRPO prompts with unified T=4 ref/pol parity.
  - Item C: Unified RecurrentLatentBlock (zero ACT/eval mismatch) + context-conditioned retain_gate
    + 256-class state_probe + difficulty-shaped KL convergence loss so task1b_solve <= 2.2 steps
    and gsm8k/math500 use 2.8~3.8 steps on a disjoint 72-example validation calibration split.

Usage:
    python -u -m v2_hangul.stage2_5_rl_evolved --output results/v2_hangul/stage2_5_rl_evolved.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import numpy as np
import torch
import torch.nn.functional as F
from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import LogitsProcessorList

from ai_lang.models import (
    get_text_hidden_size,
    load_causal_lm,
    make_text_lora_config,
)
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_hangul.data import (
    CommExample,
    DualTrackStep,
    build_synthetic_symbolic_math_dataset,
    build_task1b_solve_dataset,
    build_verifiable_reasoning_dataset,
    extract_cot_steps_and_pivots,
    get_frozen_eval_suites,
    load_gsm8k_subset,
    load_math_train_deduped,
    verify_answer,
)
from v2_hangul.dual_track import (
    ID_REG,
    ID_Z_END,
    ID_Z_START,
    DualTrackCompressor,
    DualTrackEmbedWrapper,
    DualTrackLMHeadWrapper,
    DualTrackSelectiveRepetitionProcessor,
    _get_inner_backbone,
    compute_sparse_causal_loss,
    install_dual_track_overlay,
    intervene_z_tokens,
    split_generated_z_and_answer,
)
from v2_hangul.recurrent import (
    RecurrentLatentBlock,
    attach_recurrent_hook,
    get_decoder_layers,
    recurrent_config,
)
from v2_hangul.metrics import (
    bits_for_text_or_dual_track,
    compute_efficiency_metrics,
    compute_geometry_vocab_audit,
    estimate_train_tflops,
    run_four_way_causal_audit,
)
from v2_hangul.stage2_5_compress_train import build_or_load_compressed_cache

_SYS_S25 = (
    "Think using Dual-Track AI-Lang (<Z_START> Jamo concepts + <REG> exact algebraic steps <Z_END>), "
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
    step_map: dict[str, list[DualTrackStep]] | None = None,
    include_check_step: bool = False,
) -> tuple[list[list[DualTrackStep]], list[torch.Tensor], int]:
    steps_per_ex = [
        (
            step_map[ex.example_id]
            if (step_map is not None and step_map.get(ex.example_id))
            else extract_cot_steps_and_pivots(ex, include_check_step=include_check_step)
        )
        for ex in examples
    ]
    ids_batch: list[list[int]] = []
    pos_per_ex: list[list[int]] = []
    tot_tokens = 0

    for ex, steps in zip(examples, steps_per_ex):
        cur_ids = tok.encode(_format_chat(tok, _SYS_S25, ex.receiver_query), add_special_tokens=False)[:384]
        step_positions: list[int] = []
        for st in steps:
            seg_ids = tok.encode(f" {st.concept_text}", add_special_tokens=False)[:28]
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

    h_list = [
        last_h[bi, torch.tensor(pos_l, dtype=torch.long, device=device), :].detach()
        for bi, pos_l in enumerate(pos_per_ex)
    ]
    return steps_per_ex, h_list, tot_tokens


def _compute_pass3_loss_with_kl_shaping(
    model: Any,
    emb_wrap: DualTrackEmbedWrapper,
    head_wrap: DualTrackLMHeadWrapper,
    rec_block: RecurrentLatentBlock,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    input_ids: torch.Tensor,
    t_out: int,
    is_easy: bool,
    probe_ce_weight: float = 0.15,
    kl_shape_weight: float = 0.35,
) -> torch.Tensor:
    """Exact sparse CE + detached-input rec_block state_probe CE & difficulty KL convergence shaping."""
    inputs_embeds = emb_wrap(input_ids)
    inner = _get_inner_backbone(model)
    rec_block.collect_train_steps = True
    rec_block.return_step_idx = t_out
    try:
        out = inner(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False)
    finally:
        rec_block.collect_train_steps = False
        rec_block.return_step_idx = None

    hidden = out.last_hidden_state
    shift_h = hidden[:, :-1, :]
    shift_l = labels[:, 1:]
    valid = shift_l != -100
    if not bool(valid.any().item()):
        return hidden.sum() * 0.0

    valid_logits = head_wrap(shift_h[valid])
    ce_loss = F.cross_entropy(valid_logits.float(), shift_l[valid])

    e_det = rec_block.last_input_hidden
    if e_det is None:
        return ce_loss

    # Slice valid generated tokens FIRST so rec_block aux pass consumes < 20 MB VRAM
    e_v = e_det[:, :-1, :][valid]
    if e_v.shape[0] == 0:
        return ce_loss

    y_tok = shift_l[valid]
    tgt_bucket = torch.where(
        (y_tok >= ID_Z_START) & (y_tok < ID_Z_START + 132),
        y_tok - ID_Z_START,
        132 + (y_tok % 124),
    )

    g_v = rec_block._compute_retain_gate(e_v)
    probe_w_dtype = rec_block.state_probe.weight.dtype
    log_p_prev = F.log_softmax(
        rec_block.state_probe(e_v.to(dtype=probe_w_dtype)).float() / rec_block.probe_temp,
        dim=-1,
    )
    h_cur = e_v
    probe_ces: list[torch.Tensor] = []
    kl_steps: list[torch.Tensor] = []
    for step in range(4):
        z_t = e_v if step == 0 else ((1.0 - g_v) * e_v + g_v * h_cur)
        h_cur = rec_block._refine_step(z_t)
        logits_s = rec_block.state_probe(h_cur.to(dtype=probe_w_dtype)).float()
        probe_ces.append(F.cross_entropy(logits_s, tgt_bucket))
        log_p_s = F.log_softmax(logits_s / rec_block.probe_temp, dim=-1)
        p_s = log_p_s.exp()
        kl_s = (p_s * (log_p_s - log_p_prev)).sum(dim=-1).clamp(min=0.0)
        kl_steps.append(kl_s.mean())
        log_p_prev = log_p_s

    probe_ce = sum(probe_ces) / 4.0
    kl_1, kl_2, kl_3 = kl_steps[1], kl_steps[2], kl_steps[3]
    g_mean = g_v.mean()
    if is_easy:
        kl_shape = (
            F.relu(kl_1 - 0.012)
            + F.relu(kl_2 - 0.005)
            + 0.5 * (g_mean - 0.22).pow(2)
        )
    else:
        kl_shape = (
            F.relu(0.11 - kl_1)
            + F.relu(0.065 - kl_2)
            + 0.3 * F.relu(kl_3 - 0.045)
            + 0.5 * (g_mean - 0.80).pow(2)
        )

    rec_block.last_input_hidden = None
    rec_block.last_train_steps = []
    rec_block.last_retain_gate = None
    return ce_loss + float(probe_ce_weight) * probe_ce + float(kl_shape_weight) * kl_shape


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

    eff_chunk = 8 if gen_len > 140 else chunk_size
    lp_chunks: list[torch.Tensor] = []
    for t0 in range(0, gen_len, eff_chunk):
        t1 = min(gen_len, t0 + eff_chunk)
        sub_l = head_wrap(gen_hidden[:, t0:t1, :]).float()
        sub_t = targets[:, t0:t1]
        t_log = sub_l.gather(dim=-1, index=sub_t.unsqueeze(-1)).squeeze(-1)
        lse = torch.logsumexp(sub_l, dim=-1)
        lp_chunks.append(t_log - lse)
    return torch.cat(lp_chunks, dim=1)


def _make_difficulty_microbatches(
    easy_examples: list[CommExample],
    hard_examples: list[CommExample],
    batch_size: int,
    seed: int,
) -> list[tuple[list[CommExample], bool]]:
    rng = random.Random(seed)
    e_copy = list(easy_examples)
    h_copy = list(hard_examples)
    rng.shuffle(e_copy)
    rng.shuffle(h_copy)
    mbs: list[tuple[list[CommExample], bool]] = []
    for s in range(0, len(e_copy), batch_size):
        mbs.append((e_copy[s : s + batch_size], True))
    for s in range(0, len(h_copy), batch_size):
        mbs.append((h_copy[s : s + batch_size], False))
    rng.shuffle(mbs)
    return mbs


@torch.no_grad()
def calibrate_eps_kl(
    model: Any,
    tok: Any,
    rec_block: RecurrentLatentBlock,
    val_easy: list[CommExample],
    val_hard: list[CommExample],
    codebook_size: int = 128,
) -> tuple[float, dict[str, Any]]:
    """Collect KL step traces on disjoint validation examples and select optimal eps_kl."""
    model.eval()
    rec_block.eval()
    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def _collect(exs: list[CommExample]) -> list[list[float]]:
        rec_block.reset_telemetry(collect_kl_trace=True)
        with recurrent_config(rec_block, t_lat=4, active=True, use_dynamic_halt=True, eps_kl=0.0):
            for start in range(0, len(exs), 8):
                batch = exs[start : start + 8]
                prompts = [_format_chat(tok, _SYS_S25, ex.receiver_query) for ex in batch]
                enc = tok(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=448,
                    add_special_tokens=False,
                ).to(device)
                plen = enc["input_ids"].shape[1]
                lp = LogitsProcessorList(
                    [
                        DualTrackSelectiveRepetitionProcessor(
                            prompt_len=plen, codebook_size=codebook_size, jamo_penalty=1.10, max_reg_tokens=36
                        )
                    ]
                )
                _reset_stale_rope_deltas(model)
                _ = model.generate(
                    **enc,
                    max_new_tokens=256,
                    do_sample=False,
                    logits_processor=lp,
                    pad_token_id=pad_id,
                    eos_token_id=tok.eos_token_id,
                )
        traces = list(rec_block._kl_trace)
        rec_block.reset_telemetry(collect_kl_trace=False)
        return traces

    easy_tr = _collect(val_easy)
    hard_tr = _collect(val_hard)
    all_vals = [v for row in (easy_tr + hard_tr) for v in row]

    def _sim_t_eff(traces: list[list[float]], eps: float) -> float:
        if not traces:
            return 4.0
        tot = 0.0
        for row in traces:
            used = len(row)
            for s_idx, kv in enumerate(row):
                if kv < eps:
                    used = s_idx + 1
                    break
            tot += float(used)
        return tot / float(len(traces))

    cand_set = sorted(
        set(
            [0.001, 0.003, 0.005, 0.008, 0.012, 0.018, 0.025, 0.035, 0.05, 0.075, 0.10, 0.14, 0.20, 0.30]
            + ([float(np.quantile(all_vals, q)) for q in np.linspace(0.05, 0.95, 45)] if all_vals else [])
        )
    )

    sweep_rows: list[dict[str, float]] = []
    best_eps = 0.03
    best_score = -1e9
    for eps in cand_set:
        e_t = _sim_t_eff(easy_tr, eps)
        h_t = _sim_t_eff(hard_tr, eps)
        gap = h_t - e_t
        in_target = (e_t <= 2.2) and (2.8 <= h_t <= 3.8)
        penalty = max(0.0, e_t - 2.2) * 2.5 + max(0.0, 2.8 - h_t) * 2.0 + max(0.0, h_t - 3.8) * 1.5
        score = gap + (10.0 if in_target else -penalty)
        sweep_rows.append({"eps_kl": float(eps), "easy_t_eff": e_t, "hard_t_eff": h_t, "gap": gap, "in_band": float(in_target)})
        if score > best_score:
            best_score = score
            best_eps = float(eps)

    sweep_rows.sort(key=lambda r: (r["in_band"], r["gap"] - abs(r["easy_t_eff"] - 1.8)), reverse=True)
    easy_means = (
        [float(sum(r[k] for r in easy_tr) / len(easy_tr)) for k in range(len(easy_tr[0]))]
        if easy_tr
        else []
    )
    hard_means = (
        [float(sum(r[k] for r in hard_tr) / len(hard_tr)) for k in range(len(hard_tr[0]))]
        if hard_tr
        else []
    )
    info = {
        "best_eps_kl": best_eps,
        "easy_val_count": len(val_easy),
        "hard_val_count": len(val_hard),
        "easy_traces_collected": len(easy_tr),
        "hard_traces_collected": len(hard_tr),
        "easy_kl_step_means": easy_means,
        "hard_kl_step_means": hard_means,
        "easy_sim_t_eff": _sim_t_eff(easy_tr, best_eps),
        "hard_sim_t_eff": _sim_t_eff(hard_tr, best_eps),
        "top_candidates": sweep_rows[:10],
    }
    rec_block.eps_kl = best_eps
    return best_eps, info


def train_stage2_5_4b(
    easy_sft: list[CommExample],
    hard_sft: list[CommExample],
    grpo_prompts: list[CommExample],
    val_easy: list[CommExample],
    val_hard: list[CommExample],
    step_map: dict[str, list[DualTrackStep]],
    pre_eval_suites: dict[str, list[CommExample]],
    sft_epochs: int = 3,
    grpo_prompts_per_phase: int = 256,
    group_size: int = 4,
    target_rho: float = 0.68,
    vram_limit_gb: float = 14.5,
    seed: int = 42,
    ckpt_dir: Path | None = None,
) -> tuple[Any, Any, DualTrackEmbedWrapper, DualTrackLMHeadWrapper, DualTrackCompressor, RecurrentLatentBlock, Any, dict[str, Any]]:
    """Run Stage 2.5 Attempt 2 SFT (Teacher-Compressed + LoRA r=32 + KL Shaping) + 512 GRPO + KL calibration."""
    seed_everything(seed)
    clear_cuda_cache()

    model_id = "Qwen/Qwen3.5-4B"
    codebook_size = 128
    model, tok = load_causal_lm(
        model_id, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=True
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = make_text_lora_config(model, r=32, alpha=64)
    model = get_peft_model(model, lora_cfg, adapter_name="policy")
    dim = get_text_hidden_size(model)
    emb_wrap, head_wrap = install_dual_track_overlay(model, codebook_size=codebook_size)
    compressor = DualTrackCompressor(
        hidden_size=dim, codebook_size=codebook_size, bottleneck_dim=128
    ).to(device="cuda", dtype=torch.float32)

    n_layers = len(get_decoder_layers(model))
    rec_block = RecurrentLatentBlock(
        hidden_size=dim,
        jamo_vocab_size=4 + codebook_size,
        ffn_mult=1.0,
        tau_halt=1.8,
        eps_kl=0.03,
        use_kl_halt=True,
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
            {"params": overlay_params, "lr": 7.0e-4},
            {"params": lora_params, "lr": 1.4e-4},
            {"params": rec_params, "lr": 2.5e-4},
        ],
        weight_decay=0.01,
    )

    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    total_tokens = 0
    verifier_calls = 0

    batch_size = 4
    grad_accum = 4
    est_batches_per_ep = (len(easy_sft) + batch_size - 1) // batch_size + (len(hard_sft) + batch_size - 1) // batch_size
    est_opt_steps = max(1, sft_epochs * ((est_batches_per_ep + grad_accum - 1) // grad_accum))
    warmup_steps = max(1, int(0.05 * est_opt_steps))

    def _cosine_lr(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, est_opt_steps - warmup_steps))
        prog = min(1.0, max(0.0, prog))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched_sft = torch.optim.lr_scheduler.LambdaLR(opt_sft, lr_lambda=_cosine_lr)

    print(
        f"=== [Stage 2.5A v2] 4B SFT (N={len(easy_sft)+len(hard_sft)} [easy={len(easy_sft)}, hard={len(hard_sft)}], "
        f"r=32, epochs={sft_epochs}, bs={batch_size}, ga={grad_accum}) ==="
    )

    def _run_sft_step(sub: list[CommExample], t_out: int, is_easy: bool) -> None:
        nonlocal total_tokens
        with recurrent_config(rec_block, t_lat=4, active=True, use_dynamic_halt=False):
            rec_block.return_step_idx = t_out
            try:
                steps_per_ex, h_list, p1_toks = _build_pass1_step_hiddens(
                    model, tok, sub, device, step_map=step_map, include_check_step=False
                )
            finally:
                rec_block.return_step_idx = None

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

                x_ids = tok.encode(_format_chat(tok, _SYS_S25, ex.receiver_query), add_special_tokens=False)[:384]
                y_ids = tok.encode(f"Answer: {ex.answer}{tok.eos_token}", add_special_tokens=False)

                z_parts: list[torch.Tensor] = [e_z_start]
                z_seq: list[int] = [ID_Z_START]
                for si, st in enumerate(steps):
                    z_parts.append(ste_s[si : si + 1])
                    z_seq.append(int(tok_s[si]))
                    if st.exact_pivot.strip():
                        piv_ids = tok.encode(f" {st.exact_pivot.strip()}", add_special_tokens=False)[:36]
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

            # Pass 2 backward (Physical Bottleneck)
            max_l2 = max(e.shape[0] for e in p2_embs)
            d_emb, dt_emb = p2_embs[0].shape[1], p2_embs[0].dtype
            pad_e = emb_wrap(torch.tensor([[pad_id]], dtype=torch.long, device=device))[0, 0]
            b_emb = pad_e.view(1, 1, d_emb).expand(len(sub), max_l2, d_emb).clone()
            b_msk = torch.zeros((len(sub), max_l2), dtype=torch.long, device=device)
            b_lbl = torch.full((len(sub), max_l2), -100, dtype=torch.long, device=device)
            for bi, (e_s, l_s) in enumerate(zip(p2_embs, p2_lbls)):
                b_emb[bi, : e_s.shape[0]] = e_s.to(dtype=dt_emb)
                b_msk[bi, : e_s.shape[0]] = 1
                b_lbl[bi, : l_s.shape[0]] = l_s
            _reset_stale_rope_deltas(model)
            rec_block.return_step_idx = t_out
            try:
                ce2 = compute_sparse_causal_loss(
                    model, emb_wrap, head_wrap, attention_mask=b_msk, labels=b_lbl, inputs_embeds=b_emb
                )
            finally:
                rec_block.return_step_idx = None
            ((ce2 + 0.5 * comp_out.sigreg_loss + 0.3 * gate_loss) / float(grad_accum)).backward()

            # Pass 3 backward (Autoregressive + 256-class Probe CE + Difficulty KL Convergence Shaping)
            max_l3 = max(len(x) for x in p3_ids)
            b_ids = torch.full((len(sub), max_l3), pad_id, dtype=torch.long, device=device)
            b_msk3 = torch.zeros((len(sub), max_l3), dtype=torch.long, device=device)
            b_lbl3 = torch.full((len(sub), max_l3), -100, dtype=torch.long, device=device)
            for bi, (s, l) in enumerate(zip(p3_ids, p3_lbls)):
                b_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                b_msk3[bi, : len(s)] = 1
                b_lbl3[bi, : len(s)] = torch.tensor(l, dtype=torch.long, device=device)
            _reset_stale_rope_deltas(model)
            ce3_total = _compute_pass3_loss_with_kl_shaping(
                model,
                emb_wrap,
                head_wrap,
                rec_block,
                attention_mask=b_msk3,
                labels=b_lbl3,
                input_ids=b_ids,
                t_out=t_out,
                is_easy=is_easy,
                probe_ce_weight=0.15,
                kl_shape_weight=0.35,
            )
            (ce3_total / float(grad_accum)).backward()

    for ep in range(sft_epochs):
        model.train()
        compressor.train()
        rec_block.train()
        mbs = _make_difficulty_microbatches(easy_sft, hard_sft, batch_size=batch_size, seed=seed + ep)
        opt_sft.zero_grad(set_to_none=True)
        ez_c = 0
        hd_c = 0
        step_cnt = 0

        for b_idx, (sub, is_easy) in enumerate(mbs):
            if is_easy:
                t_out = (1, 2)[ez_c % 2]
                ez_c += 1
            else:
                t_out = (3, 4)[hd_c % 2]
                hd_c += 1

            try:
                _run_sft_step(sub, t_out, is_easy)
                step_cnt += 1
            except torch.cuda.OutOfMemoryError:
                opt_sft.zero_grad(set_to_none=True)
                clear_cuda_cache()
                if len(sub) > 2:
                    batch_size = 2
                    grad_accum = 8
                    print("  [SFT OOM Guard] Switched microbatching to bs=2, ga=8 cleanly.")
                    for s0 in range(0, len(sub), 2):
                        _run_sft_step(sub[s0 : s0 + 2], t_out, is_easy)
                        step_cnt += 1
                else:
                    raise

            if step_cnt % grad_accum == 0 or (b_idx + 1) == len(mbs):
                torch.nn.utils.clip_grad_norm_(all_sft_params, 1.0)
                opt_sft.step()
                sched_sft.step()
                opt_sft.zero_grad(set_to_none=True)

        clear_cuda_cache()
        print(f"  [Stage 2.5A Epoch {ep+1}/{sft_epochs}] VRAM={check_vram_guard(vram_limit_gb, f's25a_ep{ep}'):.2f}GB")

    # Pre-GRPO Checkpoint Eval (fixed T=4, no halt gating yet)
    sft_before_grpo: dict[str, Any] = {}
    tflops_sft = estimate_train_tflops(n_active, total_tokens)
    for pdom in ("gsm8k", "math500", "v1_p3_mix"):
        if pdom in pre_eval_suites:
            pe_res = eval_stage2_5_domain(
                model=model,
                tok=tok,
                compressor=compressor,
                rec_block=rec_block,
                examples=pre_eval_suites[pdom],
                t_lat=4,
                train_tflops=tflops_sft,
                step_map=step_map,
                run_causal_audit=False,
                use_dynamic_halt=False,
                batch_size=8,
            )
            sft_before_grpo[pdom] = {
                "accuracy": pe_res["accuracy"],
                "tokens_per_sample": pe_res["tokens_per_sample"],
                "wall_clock_ms": pe_res["wall_clock_ms"],
            }
            print(
                f"  [Stage 2.5A Pre-GRPO | {pdom:10s}] acc={pe_res['accuracy']:.3f} | "
                f"tok={pe_res['tokens_per_sample']:.1f} | lat={pe_res['wall_clock_ms']:.1f}ms"
            )
    clear_cuda_cache()

    # Add frozen SFT reference adapter
    model.add_adapter("ref", lora_cfg)
    policy_sd = _save_ref_lora_state(model)
    for n, p in model.named_parameters():
        if ".ref." in n:
            pol_n = n.replace(".ref.", ".policy.")
            if pol_n in policy_sd:
                p.data.copy_(policy_sd[pol_n].to(device=p.device, dtype=p.dtype))
            p.requires_grad_(False)

    # --- Stage 2.5B: 2-Stage Dual-Ascent GRPO (512 prompts = 256 Phase 1 + 256 Phase 2) ---
    # Keep retain_gate, state_probe & mix_logit frozen throughout RL so KL halting stays crisp
    rec_block.freeze_kl_calib(True)
    model.set_adapter("policy")
    for n, p in model.named_parameters():
        if ".policy." in n:
            p.requires_grad_(True)
    grpo_params = (
        lora_params
        + overlay_params
        + list(rec_block.norm.parameters())
        + list(rec_block.gate_proj.parameters())
        + list(rec_block.up_proj.parameters())
        + list(rec_block.down_proj.parameters())
        + list(rec_block.halt_gate.parameters())
        + list(rec_block.jamo_probe.parameters())
    )
    opt_grpo = bnb.optim.AdamW8bit(grpo_params, lr=1.5e-5, weight_decay=0.01)

    lambda_dual = 0.25
    dual_lr = 0.03
    kl_beta = 0.02
    grpo_history: list[dict[str, float]] = []

    half_p = min(grpo_prompts_per_phase, len(grpo_prompts) // 2)
    phase_pools = [
        (1, True, grpo_prompts[:half_p]),
        (2, False, grpo_prompts[half_p : half_p * 2]),
    ]

    for phase_id, freeze_gates, p_pool in phase_pools:
        compressor.freeze_type_gate(freeze_gates)
        rec_block.freeze_halt_gate(freeze_gates, freeze_retain=True)
        gate_state = "FROZEN" if freeze_gates else f"UNFROZEN (Dual-Ascent rho*={target_rho:.2f}, KL-calib frozen)"
        print(f"\n=== [Stage 2.5B GRPO Phase {phase_id}] Gates={gate_state} | Prompts={len(p_pool)} G={group_size} ===")

        phase_acc: list[float] = []
        phase_rho: list[float] = []
        phase_jamo_rho: list[float] = []
        opt_grpo.zero_grad(set_to_none=True)
        grad_step_acc = 0

        for b_start in range(0, len(p_pool), 2):
            p_batch = p_pool[b_start : b_start + 2]
            prompts = [_format_chat(tok, _SYS_S25, ex.receiver_query) for ex in p_batch]
            enc = tok(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=448,
                add_special_tokens=False,
            ).to(device)
            p_len = enc["input_ids"].shape[1]

            rep_ids = enc["input_ids"].repeat_interleave(group_size, dim=0)
            rep_msk = enc["attention_mask"].repeat_interleave(group_size, dim=0)
            lp = LogitsProcessorList(
                [
                    DualTrackSelectiveRepetitionProcessor(
                        prompt_len=p_len, codebook_size=codebook_size, jamo_penalty=1.10, max_reg_tokens=36
                    )
                ]
            )

            # 1) Batched Rollout (2 prompts * G=4 = 8 seqs) under unified T=4 recurrence
            model.set_adapter("policy")
            model.eval()
            rec_block.eval()
            with torch.no_grad(), recurrent_config(rec_block, t_lat=4, active=True, use_dynamic_halt=False):
                _reset_stale_rope_deltas(model)
                gen = model.generate(
                    input_ids=rep_ids,
                    attention_mask=rep_msk,
                    max_new_tokens=256,
                    do_sample=True,
                    temperature=0.70,
                    top_p=0.95,
                    logits_processor=lp,
                    pad_token_id=pad_id,
                    eos_token_id=tok.eos_token_id,
                )

            # 2) Score & update per prompt under EXACT ref/pol T=4 parity
            for pk, ex in enumerate(p_batch):
                row_slice = slice(pk * group_size, (pk + 1) * group_size)
                gen_k = gen[row_slice]
                valid_prompt_ids = enc["input_ids"][pk][enc["attention_mask"][pk] == 1]
                trim_p_len = int(valid_prompt_ids.shape[0])

                acc_rewards: list[float] = []
                ratios: list[float] = []
                gen_seqs: list[list[int]] = []
                for g in range(group_size):
                    g_ids = []
                    for tid in gen_k[g, p_len:].tolist():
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
                    gen_seqs.append(g_ids)
                    phase_acc.append(is_ok)
                    phase_rho.append(rho_g)
                    phase_jamo_rho.append(jamo_ratio_g)

                rewards = []
                correct_gaps = []
                for r_ok, rho_g in zip(acc_rewards, ratios):
                    if freeze_gates:
                        rewards.append(r_ok)
                    else:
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

                gen_lens = [len(gs) for gs in gen_seqs]
                max_g = max(gen_lens)
                seq_full = torch.full((group_size, trim_p_len + max_g), pad_id, dtype=torch.long, device=device)
                tok_mask = torch.zeros((group_size, max_g), dtype=torch.float32, device=device)
                for g, (gs, gl) in enumerate(zip(gen_seqs, gen_lens)):
                    seq_full[g, :trim_p_len] = valid_prompt_ids
                    seq_full[g, trim_p_len : trim_p_len + gl] = torch.tensor(gs, dtype=torch.long, device=device)
                    tok_mask[g, :gl] = 1.0
                total_tokens += int(seq_full.numel())

                model.set_adapter("ref")
                with torch.no_grad(), recurrent_config(rec_block, t_lat=4, active=True, use_dynamic_halt=False):
                    ref_lp = _compute_seq_token_logprobs(
                        model, emb_wrap, head_wrap, seq_full, trim_p_len, max_g
                    ).detach()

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
                with recurrent_config(rec_block, t_lat=4, active=True, use_dynamic_halt=False):
                    pol_lp = _compute_seq_token_logprobs(
                        model, emb_wrap, head_wrap, seq_full, trim_p_len, max_g
                    )
                    kl_per_tok = (pol_lp - ref_lp).pow(2) * 0.5
                    pg_obj = pol_lp * adv.unsqueeze(1) - kl_beta * kl_per_tok
                    is_corr = torch.tensor([r > 0.5 for r in acc_rewards], dtype=torch.bool, device=device)
                    corr_m = tok_mask * is_corr.float().unsqueeze(1)
                    incorr_m = tok_mask * (~is_corr).float().unsqueeze(1)
                    if float(corr_m.sum().item()) > 0.0 and float(incorr_m.sum().item()) > 0.0:
                        per_tok_loss = 0.5 * (
                            -(pg_obj * corr_m).sum() / corr_m.sum()
                            + -(pg_obj * incorr_m).sum() / incorr_m.sum()
                        )
                    else:
                        per_tok_loss = -(pg_obj * tok_mask).sum() / tok_mask.sum().clamp(min=1.0)
                    (per_tok_loss / 4.0).backward()
                    grad_step_acc += 1

                if grad_step_acc % 4 == 0:
                    torch.nn.utils.clip_grad_norm_(grpo_params, 1.0)
                    opt_grpo.step()
                    opt_grpo.zero_grad(set_to_none=True)

        if grad_step_acc % 4 != 0:
            torch.nn.utils.clip_grad_norm_(grpo_params, 1.0)
            opt_grpo.step()
            opt_grpo.zero_grad(set_to_none=True)

        clear_cuda_cache()
        vram_now = check_vram_guard(vram_limit_gb, f"stage2_5b_p{phase_id}")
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
    rec_block.freeze_halt_gate(False, freeze_retain=True)
    model.set_adapter("policy")

    # Calibrate Inter-Step KL Halting on disjoint validation set
    print("\n=== [Stage 2.5 KL Calib] Sweeping eps_kl on disjoint validation split ===")
    best_eps, kl_cal_info = calibrate_eps_kl(
        model, tok, rec_block, val_easy=val_easy, val_hard=val_hard, codebook_size=codebook_size
    )
    print(
        f"  [KL Calib Done] eps_kl={best_eps:.5f} | easy_val_t_eff={kl_cal_info['easy_sim_t_eff']:.2f} | "
        f"hard_val_t_eff={kl_cal_info['hard_sim_t_eff']:.2f}"
    )

    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(ckpt_dir / "lora"))
        torch.save(
            {
                "jamo_embed": emb_wrap.jamo_embed.state_dict(),
                "jamo_head": head_wrap.jamo_head.state_dict(),
                "compressor": compressor.state_dict(),
                "recurrent": rec_block.state_dict(),
                "eps_kl": best_eps,
            },
            ckpt_dir / "stage2_5_4b_state.pt",
        )

    meta = {
        "active_params": n_active,
        "total_tokens": total_tokens,
        "train_tflops": estimate_train_tflops(n_active, total_tokens),
        "verifier_calls": verifier_calls,
        "sft_before_grpo": sft_before_grpo,
        "grpo_history": grpo_history,
        "learned_mix_weight": float(torch.sigmoid(rec_block.mix_logit).item()),
        "kl_calibration": kl_cal_info,
    }
    return model, tok, emb_wrap, head_wrap, compressor, rec_block, rec_handle, meta


@torch.no_grad()
def eval_stage2_5_domain(
    model: Any,
    tok: Any,
    compressor: DualTrackCompressor,
    rec_block: RecurrentLatentBlock,
    examples: list[CommExample],
    t_lat: int,
    train_tflops: float,
    step_map: dict[str, list[DualTrackStep]] | None = None,
    pat_acc: float | None = None,
    run_causal_audit: bool = True,
    use_dynamic_halt: bool = True,
    batch_size: int = 8,
    eps_kl: float | None = None,
) -> dict[str, Any]:
    """Evaluate Stage 2.5 AI-Lang with selective repetition processor & KL adaptive halting."""
    model.eval()
    compressor.eval()
    rec_block.eval()
    device = torch.device("cuda")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    correct_flags: list[bool] = []
    tok_counts: list[int] = []
    bits_list: list[float] = []
    lats: list[float] = []
    z_blocks: list[list[int]] = []
    all_jamo_ids: list[int] = []

    rec_block.reset_telemetry(collect_kl_trace=False)
    with recurrent_config(rec_block, t_lat=t_lat, active=True, use_dynamic_halt=use_dynamic_halt, eps_kl=eps_kl):
        for start in range(0, len(examples), batch_size):
            batch = examples[start : start + batch_size]
            prompts = [_format_chat(tok, _SYS_S25, ex.receiver_query) for ex in batch]
            enc = tok(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=448,
                add_special_tokens=False,
            ).to(device)
            plen = enc["input_ids"].shape[1]
            lp = LogitsProcessorList(
                [
                    DualTrackSelectiveRepetitionProcessor(
                        prompt_len=plen, codebook_size=128, jamo_penalty=1.10, max_reg_tokens=36
                    )
                ]
            )
            _reset_stale_rope_deltas(model)
            t0 = time.perf_counter()
            gen = model.generate(
                **enc,
                max_new_tokens=256,
                do_sample=False,
                repetition_penalty=1.0,
                logits_processor=lp,
                pad_token_id=pad_id,
                eos_token_id=tok.eos_token_id,
            )
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))

            for ex, seq in zip(batch, gen):
                out_ids = []
                for tid in seq[plen:].tolist():
                    if tid in (pad_id, tok.eos_token_id):
                        break
                    out_ids.append(int(tid))
                z_ids, j_ids, ans_txt = split_generated_z_and_answer(out_ids, tok)
                z_blocks.append(z_ids if z_ids else [ID_Z_START, ID_Z_END])
                all_jamo_ids.extend(j_ids)
                correct_flags.append(verify_answer(ans_txt, ex.answer, ex.task_type))
                tok_counts.append(len(out_ids))
                bits_list.append(bits_for_text_or_dual_track(out_ids, tok, bits_per_jamo=7.0))
                lats.append(dt_ms)

    avg_t_eff = rec_block.mean_t_eff()

    # eRank over compressor latent vectors
    lat_chunks: list[torch.Tensor] = []
    for start in range(0, min(len(examples), 48), 8):
        sub = examples[start : start + 8]
        _, h_list, _ = _build_pass1_step_hiddens(
            model, tok, sub, device, step_map=step_map, include_check_step=False
        )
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
            with recurrent_config(rec_block, t_lat=t_lat, active=True, use_dynamic_halt=use_dynamic_halt, eps_kl=eps_kl):
                for start in range(0, len(examples), 8):
                    batch = examples[start : start + 8]
                    b_z = mod_z[start : start + 8]
                    seq_ids = [
                        tok.encode(_format_chat(tok, _SYS_S25, ex.receiver_query), add_special_tokens=False) + z
                        for ex, z in zip(batch, b_z)
                    ]
                    max_l = max(len(x) for x in seq_ids)
                    inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long, device=device)
                    msk = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
                    for bi, s in enumerate(seq_ids):
                        inp[bi, -len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
                        msk[bi, -len(s) :] = 1
                    _reset_stale_rope_deltas(model)
                    gen_kw: dict[str, Any] = {
                        "input_ids": inp,
                        "attention_mask": msk,
                        "max_new_tokens": 36,
                        "do_sample": False,
                        "repetition_penalty": 1.0,
                        "pad_token_id": pad_id,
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
    eff["avg_t_eff"] = avg_t_eff
    eff["eps_kl"] = float(rec_block.eps_kl if eps_kl is None else eps_kl)
    eff["causal_audit"] = audit_dict
    eff["geometry_vocab_audit"] = compute_geometry_vocab_audit(
        all_jamo_ids, codebook_size=128, hidden_vecs=hidden_vecs
    )
    eff["top_jamo_counts"] = Counter(all_jamo_ids).most_common(25)
    return eff


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2.5 Attempt 2: 4B Scaled AI-Lang 2.0 + KL Adaptive Halting")
    parser.add_argument("--output", type=str, default="results/v2_hangul/stage2_5_rl_evolved.json")
    parser.add_argument("--cache", type=str, default="v2_hangul/cache/s25_teacher_compressed_v2.json")
    parser.add_argument("--stage0", type=str, default="results/v2_hangul/stage0_language_map.json")
    parser.add_argument("--sft-epochs", type=int, default=3)
    parser.add_argument("--grpo-prompts", type=int, default=256)
    parser.add_argument("--vram-limit-gb", type=float, default=14.5)
    args = parser.parse_args()

    eval_suites = get_frozen_eval_suites()

    # Load or build Teacher-Guided Compressed SFT Cache (verified 0% MATH-500 contamination)
    comp_cache = build_or_load_compressed_cache(
        cache_path=Path(args.cache),
        gsm_sft_count=1200,
        math_pool_count=920,
        math_max_sol_chars=1400,
        seed=101,
    )

    gsm_all = load_gsm8k_subset("train", max_samples=1520, seed=101)
    math_all, contam_audit = load_math_train_deduped(max_samples=920, seed=101, max_sol_chars=1400)
    assert contam_audit["final_overlap_count"] == 0, "MATH-500 contamination detected!"
    sym_sft = build_synthetic_symbolic_math_dataset(150, seed=101, split_tag="v25_sym")
    t1b_all = build_task1b_solve_dataset(312, seed=101, bilingual=True, split_tag="v25_mhs")
    vr_all = build_verifiable_reasoning_dataset(268, seed=101, split_tag="v25_vr")

    # Assemble step_map & strictly disjoint verified MATH SFT / GRPO / Val pools
    step_map: dict[str, list[DualTrackStep]] = {}
    gsm_cache = comp_cache.get("gsm8k", {})
    for ex in gsm_all[:1200]:
        rec = gsm_cache.get(ex.example_id)
        if rec and rec.get("verified") and rec.get("steps"):
            raw_steps = rec["steps"]
        elif rec and rec.get("fallback_steps"):
            raw_steps = rec["fallback_steps"]
        else:
            raw_steps = [
                {"concept_text": s.concept_text, "exact_pivot": s.exact_pivot}
                for s in extract_cot_steps_and_pivots(ex, include_check_step=False)
            ]
        step_map[ex.example_id] = [
            DualTrackStep(concept_text=s["concept_text"], exact_pivot=s["exact_pivot"])
            for s in raw_steps
        ]

    math_cache = comp_cache.get("math_train", {})
    verified_math_sft: list[CommExample] = []
    sft_math_ids: set[str] = set()
    for ex in math_all:
        rec = math_cache.get(ex.example_id)
        if rec and rec.get("verified") and 2 <= len(rec.get("steps", [])) <= 7:
            verified_math_sft.append(ex)
            sft_math_ids.add(ex.example_id)
            step_map[ex.example_id] = [
                DualTrackStep(concept_text=s["concept_text"], exact_pivot=s["exact_pivot"])
                for s in rec["steps"]
            ]
            if len(verified_math_sft) >= 500:
                break

    rem_math = [ex for ex in math_all if ex.example_id not in sft_math_ids]
    math_grpo = rem_math[:192]
    val_hard_math = rem_math[192:216]

    easy_sft = t1b_all[:240]
    hard_sft = gsm_all[:1200] + verified_math_sft + sym_sft + vr_all[:220]
    grpo_prompts = gsm_all[1200:1424] + math_grpo + t1b_all[240:288] + vr_all[220:268]
    random.Random(42).shuffle(grpo_prompts)
    val_easy = t1b_all[288:312]
    val_hard = gsm_all[1424:1448] + val_hard_math

    print(
        f"Stage 2.5 v2 Datasets | SFT={len(easy_sft)+len(hard_sft)} "
        f"(easy={len(easy_sft)}, hard={len(hard_sft)} [gsm=1200, math_verified={len(verified_math_sft)}, sym=150, vr=220]) "
        f"| GRPO={len(grpo_prompts)} | Val={len(val_easy)+len(val_hard)} | MATH-500 Overlaps={contam_audit['final_overlap_count']}"
    )

    stage0_all: dict[str, Any] = {}
    if Path(args.stage0).exists():
        with open(args.stage0, "r", encoding="utf-8") as f:
            stage0_all = json.load(f).get("models", {})
    stage0_4b = stage0_all.get("Qwen/Qwen3.5-4B", {})
    stage0_gemma = stage0_all.get("google/gemma-4-E4B-it", {}).get("EN-CoT", {})

    ckpt_dir = Path("v2_hangul/checkpoints/Qwen3.5-4B_Stage2_5_v2")
    model, tok, _, _, compressor, rec_block, rec_handle, meta = train_stage2_5_4b(
        easy_sft=easy_sft,
        hard_sft=hard_sft,
        grpo_prompts=grpo_prompts,
        val_easy=val_easy,
        val_hard=val_hard,
        step_map=step_map,
        pre_eval_suites=eval_suites,
        sft_epochs=args.sft_epochs,
        grpo_prompts_per_phase=args.grpo_prompts,
        vram_limit_gb=args.vram_limit_gb,
        ckpt_dir=ckpt_dir,
    )
    peak_vram = check_vram_guard(args.vram_limit_gb, "stage2_5_final")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": "Qwen/Qwen3.5-4B + AI-Lang 2.0 Stage 2.5 Attempt 2 (Teacher-Compressed + Unified-Rec + KL-Halt)",
        "peak_vram_gb": peak_vram,
        "contamination_audit": contam_audit,
        "teacher_compression_stats": {
            "gsm_stats": comp_cache.get("gsm_stats", {}),
            "math_stats": comp_cache.get("math_stats", {}),
            "verified_math_sft_used": len(verified_math_sft),
        },
        "dataset_sizes": {
            "sft_easy": len(easy_sft),
            "sft_hard": len(hard_sft),
            "grpo_prompts": len(grpo_prompts),
            "val_easy": len(val_easy),
            "val_hard": len(val_hard),
        },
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
        res = eval_stage2_5_domain(
            model=model,
            tok=tok,
            compressor=compressor,
            rec_block=rec_block,
            examples=eval_suites[dom],
            t_lat=4,
            train_tflops=meta["train_tflops"],
            step_map=step_map,
            pat_acc=pat_acc,
            run_causal_audit=True,
            use_dynamic_halt=True,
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
            f"  [Stage 2.5 v2 T=4 | {dom:12s}] acc={res['accuracy']:.3f} | tok={res['tokens_per_sample']:.1f} "
            f"(retry={res['retry_adjusted_tokens']:.1f}) | lat={res['wall_clock_ms']:.1f}ms | t_eff={res['avg_t_eff']:.2f} | "
            f"abl={ca['ablation_drop']:+.3f} swap={ca['cross_swap_drop']:+.3f} shuf={ca['perm_shuffle_drop']:+.3f} | "
            f"zipf={ga['zipf_alpha']:.2f} eRank={ga['eRank']:.1f}"
        )

    for t_val in (1, 2, 4):
        payload["t_lat_sweep"][f"T{t_val}"] = {}
        for dom in ("task1b_solve", "gsm8k", "math500"):
            if t_val == 4 and dom in payload["domains_t4"]:
                payload["t_lat_sweep"][f"T{t_val}"][dom] = payload["domains_t4"][dom]
            else:
                payload["t_lat_sweep"][f"T{t_val}"][dom] = eval_stage2_5_domain(
                    model=model,
                    tok=tok,
                    compressor=compressor,
                    rec_block=rec_block,
                    examples=eval_suites[dom],
                    t_lat=t_val,
                    train_tflops=meta["train_tflops"],
                    step_map=step_map,
                    pat_acc=pat_map.get(dom, {}).get("accuracy"),
                    run_causal_audit=False,
                    use_dynamic_halt=(t_val == 4),
                    batch_size=8,
                )
        _flush()

    rec_handle.remove()
    del model, compressor, rec_block
    clear_cuda_cache()
    print(f"\nSaved Stage 2.5 Attempt 2 results to {out_path}")


if __name__ == "__main__":
    main()

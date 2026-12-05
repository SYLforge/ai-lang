"""Stage 3 Pillars C & D: Chunked FP32 Reverse-KL OPSD + EP-GRPO + CISPO Losses."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from ai_lang.models.backbone import _reset_stale_rope_deltas
from v2_hangul.dual_track import DualTrackEmbedWrapper, DualTrackLMHeadWrapper, _get_inner_backbone


def extract_generated_hidden(
    model: Any,
    emb_wrap: DualTrackEmbedWrapper,
    full_ids: torch.Tensor,
    prompt_len: int,
    gen_len: int,
    jamo_embed_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run backbone forward and slice final hidden states strictly over generated tokens ``[B, gen_len, D]``."""
    _reset_stale_rope_deltas(model)
    attn_mask = torch.ones_like(full_ids, dtype=torch.long)
    inner = _get_inner_backbone(model)

    saved_w: torch.Tensor | None = None
    if jamo_embed_override is not None:
        saved_w = emb_wrap.jamo_embed.weight.detach().clone()
        with torch.no_grad():
            emb_wrap.jamo_embed.weight.copy_(
                jamo_embed_override.to(device=saved_w.device, dtype=saved_w.dtype)
            )
    try:
        embs = emb_wrap(full_ids)
        out = inner(inputs_embeds=embs, attention_mask=attn_mask, use_cache=False)
    finally:
        if saved_w is not None:
            with torch.no_grad():
                emb_wrap.jamo_embed.weight.copy_(saved_w)

    return out.last_hidden_state[:, prompt_len - 1 : prompt_len - 1 + gen_len, :]


def compute_chunked_fp32_logprobs_and_entropy(
    model: Any,
    emb_wrap: DualTrackEmbedWrapper,
    head_wrap: DualTrackLMHeadWrapper,
    full_ids: torch.Tensor,
    prompt_len: int,
    gen_len: int,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact FP32 per-token logprobs & Shannon entropy ``[B, gen_len]`` in small chunks."""
    gen_hidden = extract_generated_hidden(model, emb_wrap, full_ids, prompt_len, gen_len)
    targets = full_ids[:, prompt_len : prompt_len + gen_len]

    eff_chunk = 8 if gen_len > 140 else int(chunk_size)
    lp_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []
    for t0 in range(0, gen_len, eff_chunk):
        t1 = min(gen_len, t0 + eff_chunk)
        sub_l = head_wrap(gen_hidden[:, t0:t1, :]).float()
        log_probs = F.log_softmax(sub_l, dim=-1)
        sub_t = targets[:, t0:t1]
        tok_lp = log_probs.gather(dim=-1, index=sub_t.unsqueeze(-1)).squeeze(-1)
        # Entropy with detached probs or full FP32 softmax
        probs = log_probs.exp()
        tok_ent = -(probs * log_probs).sum(dim=-1)
        lp_chunks.append(tok_lp)
        ent_chunks.append(tok_ent)

    return torch.cat(lp_chunks, dim=1), torch.cat(ent_chunks, dim=1)


def compute_chunked_fp32_reverse_kl(
    pol_hidden: torch.Tensor,
    tea_hidden: torch.Tensor,
    head_wrap: DualTrackLMHeadWrapper,
    tea_jamo_head_w: torch.Tensor | None,
    tok_mask: torch.Tensor,
    chunk_size: int = 16,
) -> torch.Tensor:
    """Compute exact chunked FP32 On-Policy Reverse KL ``D_KL(pi_pol || pi_tea)``.

    Uses shared frozen ``base_head`` for teacher logits and optionally a synced teacher
    ``jamo_head`` weight matrix so no redundant 4B head weights sit in VRAM.
    """
    gen_len = pol_hidden.shape[1]
    eff_chunk = 8 if gen_len > 140 else int(chunk_size)
    kl_chunks: list[torch.Tensor] = []

    tea_h_det = tea_hidden.detach()
    start_id = head_wrap.start_id
    end_id = head_wrap.end_id
    jamo_w_t = (
        tea_jamo_head_w.to(device=pol_hidden.device, dtype=head_wrap.jamo_head.weight.dtype)
        if tea_jamo_head_w is not None
        else head_wrap.jamo_head.weight
    )

    for t0 in range(0, gen_len, eff_chunk):
        t1 = min(gen_len, t0 + eff_chunk)
        pol_logits = head_wrap(pol_hidden[:, t0:t1, :]).float()
        log_p_pol = F.log_softmax(pol_logits, dim=-1)
        p_pol = log_p_pol.exp()

        with torch.no_grad():
            t_sub = tea_h_det[:, t0:t1, :]
            base_l = head_wrap.base_head(t_sub.to(dtype=head_wrap.base_head.weight.dtype)).float()
            jamo_l = F.linear(t_sub.to(dtype=jamo_w_t.dtype), jamo_w_t).float()
            tea_logits = torch.cat(
                [base_l[..., :start_id], jamo_l, base_l[..., end_id:]],
                dim=-1,
            )
            log_p_tea = F.log_softmax(tea_logits, dim=-1)

        rev_kl = (p_pol * (log_p_pol - log_p_tea)).sum(dim=-1).clamp(min=0.0, max=15.0)
        kl_chunks.append(rev_kl)

    full_kl = torch.cat(kl_chunks, dim=1)
    return (full_kl * tok_mask).sum() / tok_mask.sum().clamp(min=1.0)


def compute_chunked_fp32_reverse_kl_and_ce(
    pol_hidden: torch.Tensor,
    tea_hidden: torch.Tensor,
    head_wrap: DualTrackLMHeadWrapper,
    tea_jamo_head_w: torch.Tensor | None,
    targets: torch.Tensor,
    tok_mask: torch.Tensor,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact chunked FP32 Reverse KL AND per-token NLL CE in a single pass."""
    gen_len = pol_hidden.shape[1]
    eff_chunk = 8 if gen_len > 140 else int(chunk_size)
    kl_chunks: list[torch.Tensor] = []
    ce_chunks: list[torch.Tensor] = []

    tea_h_det = tea_hidden.detach()
    start_id = head_wrap.start_id
    end_id = head_wrap.end_id
    jamo_w_t = (
        tea_jamo_head_w.to(device=pol_hidden.device, dtype=head_wrap.jamo_head.weight.dtype)
        if tea_jamo_head_w is not None
        else head_wrap.jamo_head.weight
    )

    for t0 in range(0, gen_len, eff_chunk):
        t1 = min(gen_len, t0 + eff_chunk)
        pol_logits = head_wrap(pol_hidden[:, t0:t1, :]).float()
        log_p_pol = F.log_softmax(pol_logits, dim=-1)
        p_pol = log_p_pol.exp()
        ce_sub = -log_p_pol.gather(dim=-1, index=targets[:, t0:t1].unsqueeze(-1)).squeeze(-1)

        with torch.no_grad():
            t_sub = tea_h_det[:, t0:t1, :]
            base_l = head_wrap.base_head(t_sub.to(dtype=head_wrap.base_head.weight.dtype)).float()
            jamo_l = F.linear(t_sub.to(dtype=jamo_w_t.dtype), jamo_w_t).float()
            tea_logits = torch.cat(
                [base_l[..., :start_id], jamo_l, base_l[..., end_id:]],
                dim=-1,
            )
            log_p_tea = F.log_softmax(tea_logits, dim=-1)

        rev_kl = (p_pol * (log_p_pol - log_p_tea)).sum(dim=-1).clamp(min=0.0, max=15.0)
        kl_chunks.append(rev_kl)
        ce_chunks.append(ce_sub)

    denom = tok_mask.sum().clamp(min=1.0)
    full_kl = (torch.cat(kl_chunks, dim=1) * tok_mask).sum() / denom
    full_ce = (torch.cat(ce_chunks, dim=1) * tok_mask).sum() / denom
    return full_kl, full_ce


def compute_ep_grpo_cispo_loss(
    pol_lp: torch.Tensor,
    old_lp: torch.Tensor,
    ref_lp: torch.Tensor,
    entropy: torch.Tensor,
    rewards: torch.Tensor,
    acc_rewards: torch.Tensor,
    tok_mask: torch.Tensor,
    verified_step_mask: torch.Tensor | None = None,
    gamma: float = 1.0,
    reward_thresh: float = 0.5,
    silent_scale: float = 0.25,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_beta: float = 0.015,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute combined EP-GRPO (entropy gate + anchor polarity + silent-group fallback)
    + CISPO (detached importance ratio clipping) + SymPy verified-step credit refinement.
    """
    r_std = float(rewards.std().item()) if rewards.numel() > 1 else 0.0
    silent_rescued = 0.0
    if r_std < 1e-4:
        # Silent-group rescue: avoid zero-gradient waste when all group rewards match
        adv_seq = float(silent_scale) * torch.sign(rewards - float(reward_thresh))
        silent_rescued = 1.0
    else:
        adv_seq = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

    adv_tok = adv_seq.unsqueeze(1).expand_as(pol_lp)

    # NS-PRM step protection: soften penalty on algebraically verified <REG> steps inside wrong answers
    if verified_step_mask is not None:
        is_wrong_neg = (acc_rewards < 0.5).unsqueeze(1) & (adv_tok < 0.0) & (verified_step_mask > 0.5)
        adv_tok = torch.where(is_wrong_neg, 0.25 * adv_tok, adv_tok)

    # EP-GRPO detached entropy gate normalized to mean 1.0 over active tokens
    with torch.no_grad():
        ent_det = entropy.detach()
        m_cnt = tok_mask.sum().clamp(min=1.0)
        mu_h = (ent_det * tok_mask).sum() / m_cnt
        var_h = (((ent_det - mu_h).pow(2)) * tok_mask).sum() / m_cnt
        sig_h = (var_h + 1e-6).sqrt()
        w_ent = torch.sigmoid(float(gamma) * (ent_det - mu_h) / sig_h)
        w_ent = w_ent * tok_mask
        w_ent = w_ent / ((w_ent.sum() / m_cnt).clamp(min=1e-4))

        # Anchor log-ratio polarity modulation
        delta = (pol_lp.detach() - ref_lp.detach()).clamp(-5.0, 5.0)
        polarity = torch.clamp(1.0 - 0.15 * torch.tanh(torch.sign(adv_tok) * delta), 0.80, 1.25)

        # CISPO detached clipped importance weight (preserves rare Jamo/symbol gradients!)
        ratio = torch.exp((pol_lp.detach() - old_lp.detach()).clamp(-10.0, 10.0))
        w_cispo = ratio.clamp(1.0 - float(eps_low), 1.0 + float(eps_high))

    pg_loss = -(w_cispo * w_ent * polarity * adv_tok * pol_lp * tok_mask).sum() / tok_mask.sum().clamp(min=1.0)
    kl_anchor = (0.5 * (pol_lp - ref_lp.detach()).pow(2) * tok_mask).sum() / tok_mask.sum().clamp(min=1.0)
    total_loss = pg_loss + float(kl_beta) * kl_anchor

    stats = {
        "silent_rescued": silent_rescued,
        "mean_ratio": float((ratio * tok_mask).sum().item() / tok_mask.sum().clamp(min=1.0).item()),
        "mean_kl_anchor": float(kl_anchor.detach().item()),
    }
    return total_loss, stats

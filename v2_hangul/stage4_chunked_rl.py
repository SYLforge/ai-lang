"""Stage 4 Track 4B: True Chunked FP32 EP-GRPO + CISPO Loss (<= 9.0 GB Peak VRAM).

Avoids materializing `[G, L, 248320]` FP32 logits in autograd:
  - Keeps `head_wrap.base_head` frozen in BF16 (saves ~1.27 GB permanent weights)
  - Keeps `head_wrap.jamo_head` in FP32
  - Computes detached FP32 logprobs & entropy in small token chunks (`chunk_size=16`)
  - Evaluates exact analytic `dL / d(pol_lp)` in `no_grad`
  - Executes per-chunk backward on `h_leaf = gen_hidden.detach().requires_grad_(True)` freeing
    every `[G, 16, 248320]` tensor immediately before advancing to the next chunk, then calls
    `gen_hidden.backward(h_leaf.grad)` once through the QLoRA backbone.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from v2_hangul.dual_track import DualTrackEmbedWrapper, DualTrackLMHeadWrapper
from v2_hangul.stage3_rl_losses import extract_generated_hidden


def _chunk_fp32_logits(
    head_wrap: DualTrackLMHeadWrapper,
    hidden_chunk: torch.Tensor,
) -> torch.Tensor:
    """Splice BF16->FP32 frozen `base_head` logits and FP32 `jamo_head` logits in FP32."""
    base_l = head_wrap.base_head(hidden_chunk.to(dtype=head_wrap.base_head.weight.dtype)).float()
    jamo_l = head_wrap.jamo_head(hidden_chunk.to(dtype=head_wrap.jamo_head.weight.dtype)).float()
    return torch.cat(
        [
            base_l[..., : head_wrap.start_id],
            jamo_l,
            base_l[..., head_wrap.end_id :],
        ],
        dim=-1,
    )


@torch.no_grad()
def compute_chunked_fp32_logprobs_no_grad(
    model: Any,
    emb_wrap: DualTrackEmbedWrapper,
    head_wrap: DualTrackLMHeadWrapper,
    full_ids: torch.Tensor,
    prompt_len: int,
    gen_len: int,
    chunk_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-safe chunked FP32 logprobs & entropy ``[B, gen_len]`` with BF16 base_head."""
    gen_hidden = extract_generated_hidden(model, emb_wrap, full_ids, prompt_len, gen_len)
    targets = full_ids[:, prompt_len : prompt_len + gen_len]

    eff_chunk = max(4, min(int(chunk_size), 12 if gen_len > 140 else int(chunk_size)))
    lp_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []
    for t0 in range(0, gen_len, eff_chunk):
        t1 = min(gen_len, t0 + eff_chunk)
        sub_l = _chunk_fp32_logits(head_wrap, gen_hidden[:, t0:t1, :])
        log_probs = F.log_softmax(sub_l, dim=-1)
        tok_lp = log_probs.gather(dim=-1, index=targets[:, t0:t1].unsqueeze(-1)).squeeze(-1)
        tok_ent = -(log_probs.exp() * log_probs).sum(dim=-1)
        lp_chunks.append(tok_lp)
        ent_chunks.append(tok_ent)
    return torch.cat(lp_chunks, dim=1), torch.cat(ent_chunks, dim=1)


def compute_true_chunked_fp32_ep_grpo_cispo_backward(
    model: Any,
    emb_wrap: DualTrackEmbedWrapper,
    head_wrap: DualTrackLMHeadWrapper,
    full_ids: torch.Tensor,
    prompt_len: int,
    gen_len: int,
    old_lp: torch.Tensor,
    ref_lp: torch.Tensor,
    rewards: torch.Tensor,
    acc_rewards: torch.Tensor,
    tok_mask: torch.Tensor,
    verified_step_mask: torch.Tensor | None = None,
    chunk_size: int = 16,
    loss_scale: float = 1.0,
    gamma: float = 1.0,
    reward_thresh: float = 0.5,
    silent_scale: float = 0.25,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_beta: float = 0.015,
    dapo_filter: bool = False,
    rft_anchor_weight: float = 0.0,
) -> dict[str, float]:
    """Exact gradient-equivalent chunked FP32 EP-GRPO + CISPO + optional DAPO/RFT backward pass."""
    eff_rft = 0.0
    best_g = 0
    if dapo_filter:
        max_acc = float(acc_rewards.max().item()) if acc_rewards.numel() > 0 else 0.0
        min_acc = float(acc_rewards.min().item()) if acc_rewards.numel() > 0 else 0.0
        if max_acc < 0.5:
            return {
                "silent_rescued": 0.0,
                "dapo_skipped": 1.0,
                "rft_applied": 0.0,
                "mean_ratio": 1.0,
                "mean_kl_anchor": 0.0,
            }
        r_std_chk = float(rewards.std().item()) if rewards.numel() > 1 else 0.0
        if min_acc > 0.5 and r_std_chk < 1e-4 and float(rft_anchor_weight) <= 0.0:
            return {
                "silent_rescued": 0.0,
                "dapo_skipped": 1.0,
                "rft_applied": 0.0,
                "mean_ratio": 1.0,
                "mean_kl_anchor": 0.0,
            }

    gen_hidden = extract_generated_hidden(model, emb_wrap, full_ids, prompt_len, gen_len)
    targets = full_ids[:, prompt_len : prompt_len + gen_len]
    eff_chunk = max(4, min(int(chunk_size), 12 if gen_len > 140 else int(chunk_size)))

    # Pass A (no_grad): compute exact detached logprobs, entropy, & analytic dL / d(pol_lp)
    with torch.no_grad():
        lp_chunks: list[torch.Tensor] = []
        ent_chunks: list[torch.Tensor] = []
        for t0 in range(0, gen_len, eff_chunk):
            t1 = min(gen_len, t0 + eff_chunk)
            sub_l = _chunk_fp32_logits(head_wrap, gen_hidden[:, t0:t1, :])
            log_probs = F.log_softmax(sub_l, dim=-1)
            lp_chunks.append(log_probs.gather(dim=-1, index=targets[:, t0:t1].unsqueeze(-1)).squeeze(-1))
            ent_chunks.append(-(log_probs.exp() * log_probs).sum(dim=-1))

        pol_lp_det = torch.cat(lp_chunks, dim=1)
        entropy = torch.cat(ent_chunks, dim=1)

        r_std = float(rewards.std().item()) if rewards.numel() > 1 else 0.0
        silent_rescued = 0.0
        if dapo_filter:
            min_acc = float(acc_rewards.min().item()) if acc_rewards.numel() > 0 else 0.0
            seq_lens = tok_mask.sum(dim=1)
            if min_acc > 0.5:
                adv_seq = torch.zeros_like(rewards)
                if float(rft_anchor_weight) > 0.0:
                    eff_rft = 0.35 * float(rft_anchor_weight)
                    best_g = int(torch.argmax(rewards - 5e-4 * seq_lens).item())
            else:
                adv_seq = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
                if float(rft_anchor_weight) > 0.0:
                    eff_rft = float(rft_anchor_weight)
                    valid_scores = torch.where(
                        acc_rewards > 0.5,
                        rewards - 5e-4 * seq_lens,
                        torch.full_like(rewards, -1e9),
                    )
                    best_g = int(torch.argmax(valid_scores).item())
        else:
            if r_std < 1e-4:
                adv_seq = float(silent_scale) * torch.sign(rewards - float(reward_thresh))
                silent_rescued = 1.0
            else:
                adv_seq = (rewards - rewards.mean()) / (rewards.std() + 1e-4)

        adv_tok = adv_seq.unsqueeze(1).expand_as(pol_lp_det)
        if verified_step_mask is not None:
            is_wrong_neg = (acc_rewards < 0.5).unsqueeze(1) & (adv_tok < 0.0) & (verified_step_mask > 0.5)
            adv_tok = torch.where(is_wrong_neg, 0.25 * adv_tok, adv_tok)

        denom = tok_mask.sum().clamp(min=1.0)
        mu_h = (entropy * tok_mask).sum() / denom
        var_h = (((entropy - mu_h).pow(2)) * tok_mask).sum() / denom
        sig_h = (var_h + 1e-6).sqrt()
        w_ent = torch.sigmoid(float(gamma) * (entropy - mu_h) / sig_h) * tok_mask
        w_ent = w_ent / ((w_ent.sum() / denom).clamp(min=1e-4))

        delta = (pol_lp_det - ref_lp.detach()).clamp(-5.0, 5.0)
        polarity = torch.clamp(1.0 - 0.15 * torch.tanh(torch.sign(adv_tok) * delta), 0.80, 1.25)

        ratio = torch.exp((pol_lp_det - old_lp.detach()).clamp(-10.0, 10.0))
        w_cispo = ratio.clamp(1.0 - float(eps_low), 1.0 + float(eps_high))

        kl_anchor = (0.5 * (pol_lp_det - ref_lp.detach()).pow(2) * tok_mask).sum() / denom
        mean_ratio = float((ratio * tok_mask).sum().item() / denom.item())

        # Exact derivative d(pg_loss + kl_beta * kl_anchor [+ rft_anchor]) / d(pol_lp) scaled by 1 / loss_scale
        dL_dlp = (
            -(w_cispo * w_ent * polarity * adv_tok) + float(kl_beta) * (pol_lp_det - ref_lp.detach())
        ) * tok_mask / denom
        if eff_rft > 0.0:
            best_denom = tok_mask[best_g].sum().clamp(min=1.0)
            dL_dlp[best_g] = dL_dlp[best_g] - (eff_rft / best_denom) * tok_mask[best_g]
        dL_dlp = dL_dlp / float(loss_scale)

    # Pass B: chunk-by-chunk FP32 softmax & immediate backward on detached hidden leaf
    h_leaf = gen_hidden.detach().requires_grad_(True)
    for t0 in range(0, gen_len, eff_chunk):
        t1 = min(gen_len, t0 + eff_chunk)
        sub_l = _chunk_fp32_logits(head_wrap, h_leaf[:, t0:t1, :])
        sub_logp = F.log_softmax(sub_l, dim=-1).gather(
            dim=-1, index=targets[:, t0:t1].unsqueeze(-1)
        ).squeeze(-1)
        surrogate = (sub_logp * dL_dlp[:, t0:t1]).sum()
        surrogate.backward()

    # Single backbone backward using exact accumulated h_leaf.grad
    assert h_leaf.grad is not None
    gen_hidden.backward(h_leaf.grad)

    return {
        "silent_rescued": silent_rescued,
        "dapo_skipped": 0.0,
        "rft_applied": 1.0 if eff_rft > 0.0 else 0.0,
        "mean_ratio": mean_ratio,
        "mean_kl_anchor": float(kl_anchor.item()),
    }

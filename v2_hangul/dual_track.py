"""AI-Lang 2.0 ("AI의 한글") Dual-Track Protocol & Reserved-Slot Overlay.

Provides:
- Discrete Jamo Concept Track (FSQ-64 / FSQ-128) mapped onto unused Qwen3.5 vocab slots [248096..248227]
- Exact Symbolic Register Track (<REG> + explicit numeric/entity tokens bypassing compression)
- DualTrackEmbedWrapper & DualTrackLMHeadWrapper (zero full-vocab soft-token backprop)
- DualTrackCompressor with Per-Slot BatchNorm, FSQ-BatchNorm, SIGReg, and TypeEntropyGate
- 4-Way Causal Intervention utilities (clean, ablation K->0, cross_swap, perm_shuffle)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LogitsProcessor

from ai_lang.models.backbone import get_embed_rms, get_text_hidden_size
from ai_lang.protocol.fsq import FSQ
from ai_lang.protocol.sigreg import SIGRegLoss

# Qwen3.5 tokenizer has 248,077 tokens while embedding/lm_head matrix has 248,320 rows.
# We safely map structural + Jamo IDs into unused tail slots [248096 .. 248227].
ID_Z_START = 248096
ID_Z_END = 248097
ID_REG = 248098
ID_PAUSE = 248099
ID_JAMO_BASE = 248100

FSQ_LEVELS_64 = (4, 4, 4)        # 64 codes (6.0 bits/code)
FSQ_LEVELS_128 = (4, 4, 4, 2)    # 128 codes (7.0 bits/code)

InterventionMode = Literal["clean", "ablation", "cross_swap", "perm_shuffle"]


def get_fsq_levels(codebook_size: int) -> tuple[int, ...]:
    if codebook_size == 64:
        return FSQ_LEVELS_64
    if codebook_size == 128:
        return FSQ_LEVELS_128
    raise ValueError(f"Unsupported Jamo codebook_size={codebook_size}; choose 64 or 128.")


class DualTrackEmbedWrapper(nn.Module):
    """Routes token IDs >= ID_Z_START through a compact trainable Jamo embedding table,
    keeping all base vocabulary rows completely frozen.
    """

    def __init__(
        self,
        base_embed: nn.Embedding,
        codebook_size: int = 128,
        embed_rms: float = 0.02,
    ) -> None:
        super().__init__()
        self.base_embed = base_embed
        for p in self.base_embed.parameters():
            p.requires_grad_(False)

        self.start_id = ID_Z_START
        self.codebook_size = int(codebook_size)
        self.num_extra = 4 + self.codebook_size
        self.end_id = self.start_id + self.num_extra

        dim = base_embed.embedding_dim
        dtype = base_embed.weight.dtype
        self.jamo_embed = nn.Embedding(self.num_extra, dim).to(
            device=base_embed.weight.device, dtype=dtype
        )
        with torch.no_grad():
            self.jamo_embed.weight.normal_(mean=0.0, std=embed_rms)

    @property
    def weight(self) -> torch.Tensor:
        """Compatibility property returning base weight (shape check helpers)."""
        return self.base_embed.weight

    def jamo_code_table(self) -> torch.Tensor:
        """Return trainable embeddings ``[M, D]`` for Jamo IDs ``0 .. M-1``."""
        return self.jamo_embed.weight[4 : 4 + self.codebook_size]

    def structural_embed(self, token_id: int) -> torch.Tensor:
        """Return trainable embedding ``[D]`` for one structural ID (e.g. ID_Z_START, ID_REG)."""
        idx = int(token_id) - self.start_id
        return self.jamo_embed.weight[idx]

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids >= self.start_id) & (input_ids < self.end_id)
        safe_base_ids = torch.where(mask, torch.zeros_like(input_ids), input_ids)
        with torch.no_grad():
            base_out = self.base_embed(safe_base_ids)

        if not bool(mask.any().item()):
            return base_out

        rel_ids = (input_ids - self.start_id).clamp(0, self.num_extra - 1)
        jamo_out = self.jamo_embed(rel_ids).to(dtype=base_out.dtype)
        return torch.where(mask.unsqueeze(-1), jamo_out, base_out)


class DualTrackLMHeadWrapper(nn.Module):
    """Splices trainable logits for ``[ID_Z_START .. end_id)`` into frozen base LM head logits."""

    def __init__(
        self,
        base_head: nn.Linear,
        codebook_size: int = 128,
        init_scale: float = 0.02,
    ) -> None:
        super().__init__()
        self.base_head = base_head
        for p in self.base_head.parameters():
            p.requires_grad_(False)

        self.start_id = ID_Z_START
        self.codebook_size = int(codebook_size)
        self.num_extra = 4 + self.codebook_size
        self.end_id = self.start_id + self.num_extra

        in_features = base_head.in_features
        dtype = base_head.weight.dtype
        self.jamo_head = nn.Linear(in_features, self.num_extra, bias=False).to(
            device=base_head.weight.device, dtype=dtype
        )
        with torch.no_grad():
            self.jamo_head.weight.normal_(mean=0.0, std=init_scale)

    @property
    def weight(self) -> torch.Tensor:
        return self.base_head.weight

    def forward_jamo_only(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute compact logits ``[B, T, 4 + M]`` without touching base vocabulary."""
        return self.jamo_head(hidden_states.to(self.jamo_head.weight.dtype))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        base_logits = self.base_head(hidden_states.to(dtype=self.base_head.weight.dtype))
        jamo_logits = self.jamo_head(hidden_states.to(dtype=self.jamo_head.weight.dtype)).to(
            dtype=base_logits.dtype
        )
        return torch.cat(
            [
                base_logits[..., : self.start_id],
                jamo_logits,
                base_logits[..., self.end_id :],
            ],
            dim=-1,
        )


def install_dual_track_overlay(
    model: nn.Module,
    codebook_size: int = 128,
) -> tuple[DualTrackEmbedWrapper, DualTrackLMHeadWrapper]:
    """Attach DualTrackEmbedWrapper + DualTrackLMHeadWrapper onto a CausalLM or PEFT model."""
    rms = get_embed_rms(model)
    base_in = model.get_input_embeddings()  # type: ignore[operator]
    base_out = model.get_output_embeddings()  # type: ignore[operator]

    if isinstance(base_in, DualTrackEmbedWrapper) and isinstance(base_out, DualTrackLMHeadWrapper):
        return base_in, base_out

    embed_wrap = DualTrackEmbedWrapper(base_in, codebook_size=codebook_size, embed_rms=rms)
    head_wrap = DualTrackLMHeadWrapper(base_out, codebook_size=codebook_size, init_scale=rms)

    model.set_input_embeddings(embed_wrap)  # type: ignore[operator]
    model.set_output_embeddings(head_wrap)  # type: ignore[operator]
    return embed_wrap, head_wrap


def _get_inner_backbone(model: nn.Module) -> nn.Module:
    base_m = model.get_base_model() if hasattr(model, "get_base_model") else model  # type: ignore[operator]
    return getattr(base_m, "model", base_m)


def compute_sparse_causal_loss(
    model: nn.Module,
    emb_wrap: DualTrackEmbedWrapper,
    head_wrap: DualTrackLMHeadWrapper,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    input_ids: torch.Tensor | None = None,
    inputs_embeds: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact causal CE loss ONLY at ``labels != -100`` positions, cutting logit VRAM ~20-50x."""
    if inputs_embeds is None:
        assert input_ids is not None
        inputs_embeds = emb_wrap(input_ids)
    inner = _get_inner_backbone(model)
    out = inner(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False)
    hidden = out.last_hidden_state
    shift_h = hidden[:, :-1, :]
    shift_l = labels[:, 1:]
    valid = shift_l != -100
    if not bool(valid.any().item()):
        return hidden.sum() * 0.0
    valid_logits = head_wrap(shift_h[valid])
    return F.cross_entropy(valid_logits.float(), shift_l[valid])


@dataclass
class CompressorOutput:
    """Outputs of DualTrackCompressor over ``N`` step hidden states."""

    jamo_indices: torch.Tensor     # [N] in [0, M)
    token_ids: torch.Tensor        # [N] in [ID_JAMO_BASE, ID_JAMO_BASE + M)
    ste_embeds: torch.Tensor       # [N, D] discrete-exact forward + STE backward
    fsq_codes: torch.Tensor        # [N, d_q]
    pre_fsq_latents: torch.Tensor  # [N, bot_dim]
    sigreg_loss: torch.Tensor      # scalar
    type_logits: torch.Tensor      # [N, 2] (0=Concept, 1=Exact Register)


class DualTrackCompressor(nn.Module):
    """Abstract-CoT step encoder mapping hidden states -> FSQ Jamo codes + TypeEntropyGate."""

    def __init__(
        self,
        hidden_size: int,
        codebook_size: int = 128,
        bottleneck_dim: int = 128,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.codebook_size = int(codebook_size)
        self.bottleneck_dim = int(bottleneck_dim)

        levels = get_fsq_levels(self.codebook_size)
        self.fsq = FSQ(levels)
        self.proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, bottleneck_dim),
        )
        self.bn_lat = nn.BatchNorm1d(bottleneck_dim, affine=True)
        self.to_fsq = nn.Linear(bottleneck_dim, self.fsq.dim)
        self.bn_fsq = nn.BatchNorm1d(self.fsq.dim, affine=False)
        self.sigreg = SIGRegLoss(num_slices=64, num_knots=15)
        self.type_gate = nn.Linear(hidden_size, 2)  # 0: Concept Jamo, 1: Exact Symbolic Register

        # Cache full FSQ code lookup table [M, d_q] for STE nearest-code probability bridge
        all_idx = torch.arange(self.codebook_size, dtype=torch.long)
        self.register_buffer("_all_fsq_codes", self.fsq.indices_to_codes(all_idx, dtype=torch.float32))

    def freeze_type_gate(self, frozen: bool = True) -> None:
        for p in self.type_gate.parameters():
            p.requires_grad_(not frozen)

    def forward(
        self,
        step_hiddens: torch.Tensor,
        jamo_table: torch.Tensor,
        temp: float = 0.25,
    ) -> CompressorOutput:
        """Encode ``[N, D]`` step representations into discrete Jamo token IDs and STE embeddings."""
        h_f32 = step_hiddens.float()
        lat = self.proj(h_f32)
        if lat.shape[0] > 1 or not self.training:
            lat = self.bn_lat(lat)

        fsq_raw = self.to_fsq(lat)
        if fsq_raw.shape[0] > 1 or not self.training:
            fsq_raw = self.bn_fsq(fsq_raw)
        fsq_logits = 1.8 * fsq_raw
        fsq_codes, jamo_idx = self.fsq(fsq_logits)

        sig_loss = self.sigreg(lat) if lat.shape[0] >= 4 else lat.new_zeros(())
        type_logits = self.type_gate(h_f32)

        # STE probability bridge over the compact M-code Jamo embedding table
        all_codes = self._all_fsq_codes.to(device=fsq_codes.device)
        dists = (fsq_codes.unsqueeze(1) - all_codes.unsqueeze(0)).pow(2).sum(dim=-1)
        soft_probs = F.softmax(-dists / float(temp), dim=-1)
        if lat.shape[0] >= 4:
            marginal_probs = soft_probs.mean(dim=0)
            marginal_ent = -(marginal_probs * torch.log(marginal_probs.clamp(min=1e-8))).sum()
            sig_loss = sig_loss + 0.15 * (1.0 - marginal_ent / math.log(float(self.codebook_size)))
        hard_oh = F.one_hot(jamo_idx, num_classes=self.codebook_size).float()
        ste_probs = hard_oh + (soft_probs - soft_probs.detach())
        ste_embeds = ste_probs.to(dtype=jamo_table.dtype) @ jamo_table

        return CompressorOutput(
            jamo_indices=jamo_idx,
            token_ids=ID_JAMO_BASE + jamo_idx,
            ste_embeds=ste_embeds,
            fsq_codes=fsq_codes,
            pre_fsq_latents=lat,
            sigreg_loss=sig_loss,
            type_logits=type_logits,
        )


def split_generated_z_and_answer(
    gen_ids: Sequence[int],
    tokenizer: object,
) -> tuple[list[int], list[int], str]:
    """Split generated sequence ``[..., ID_Z_START, ...z..., ID_Z_END, ...y...]``
    returning ``(z_ids, jamo_only_ids, answer_text)``.
    """
    seq = [int(x) for x in gen_ids]
    if ID_Z_START in seq:
        s_i = seq.index(ID_Z_START)
        if ID_Z_END in seq[s_i + 1 :]:
            e_i = seq.index(ID_Z_END, s_i + 1)
            z_ids = seq[s_i : e_i + 1]
            y_ids = seq[e_i + 1 :]
        else:
            z_ids = [t for t in seq if t >= ID_Z_START]
            y_ids = [t for t in seq if t < ID_Z_START]
    elif ID_Z_END in seq:
        e_i = seq.index(ID_Z_END)
        z_ids = seq[: e_i + 1]
        y_ids = seq[e_i + 1 :]
    else:
        z_ids = [t for t in seq if t >= ID_Z_START]
        y_ids = [t for t in seq if t < ID_Z_START]

    jamo_ids = [t - ID_JAMO_BASE for t in z_ids if ID_JAMO_BASE <= t < ID_JAMO_BASE + 128]
    ans_txt = tokenizer.decode(y_ids, skip_special_tokens=True).strip()  # type: ignore[attr-defined]
    return z_ids, jamo_ids, ans_txt


def intervene_z_tokens(
    z_lists: list[list[int]],
    mode: InterventionMode,
    seed: int = 42,
) -> list[list[int]]:
    """Apply mandatory 4-way causal interventions on Dual-Track z blocks.

    - ``clean``: unchanged
    - ``ablation``: remove z completely (K -> 0)
    - ``cross_swap``: assign z from sample (i + 1) % N
    - ``perm_shuffle``: permute internal tokens inside z (preserving ID_Z_START / ID_Z_END bookends)
    """
    if mode == "clean":
        return [list(z) for z in z_lists]
    if mode == "ablation":
        return [[] for _ in z_lists]
    n = len(z_lists)
    if mode == "cross_swap":
        if n <= 1:
            return [list(z) for z in z_lists]
        return [list(z_lists[(i + 1) % n]) for i in range(n)]
    if mode == "perm_shuffle":
        rng = random.Random(seed)
        out: list[list[int]] = []
        for z in z_lists:
            if len(z) <= 3:
                out.append(list(z))
                continue
            has_start = z[0] == ID_Z_START
            has_end = z[-1] == ID_Z_END
            inner = list(z[1 if has_start else 0 : -1 if has_end else len(z)])
            if len(inner) > 1:
                orig = list(inner)
                rng.shuffle(inner)
                if inner == orig:
                    inner = inner[1:] + inner[:1]
            rebuilt = ([ID_Z_START] if has_start else []) + inner + ([ID_Z_END] if has_end else [])
            out.append(rebuilt)
        return out
    raise ValueError(f"Unknown intervention mode: {mode}")


class DualTrackSelectiveRepetitionProcessor(LogitsProcessor):
    """Surgical loop-breaker: penalizes only <Jamo> codes & halts consecutive duplicate <REG> blocks.

    Keeps base text vocabulary (digits, operators, variables, LaTeX commands) at penalty=1.0
    so repeated numbers in equations are never distorted, while terminating degenerate loops.
    """

    def __init__(
        self,
        prompt_len: int,
        codebook_size: int = 128,
        jamo_penalty: float = 1.10,
        max_reg_tokens: int = 36,
    ) -> None:
        super().__init__()
        self.prompt_len = int(prompt_len)
        self.codebook_size = int(codebook_size)
        self.jamo_end = ID_JAMO_BASE + self.codebook_size
        self.jamo_penalty = float(jamo_penalty)
        self.max_reg_tokens = int(max_reg_tokens)

    @staticmethod
    def _parse_reg_segments(gen: list[int]) -> tuple[bool, list[tuple[int, ...]], list[int] | None]:
        seen_z_end = False
        completed: list[tuple[int, ...]] = []
        cur_reg: list[int] | None = None
        for tid in gen:
            if tid == ID_Z_END:
                if cur_reg is not None:
                    completed.append(tuple(cur_reg))
                    cur_reg = None
                seen_z_end = True
                break
            if tid == ID_REG:
                if cur_reg is not None:
                    completed.append(tuple(cur_reg))
                cur_reg = []
            elif tid >= ID_Z_START:
                if cur_reg is not None:
                    completed.append(tuple(cur_reg))
                    cur_reg = None
            elif cur_reg is not None:
                cur_reg.append(int(tid))
        return seen_z_end, completed, cur_reg

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[1] <= self.prompt_len:
            return scores
        bsz = input_ids.shape[0]
        gen_gpu = input_ids[:, self.prompt_len :]

        # 1) Apply repetition penalty strictly to already-emitted <Jamo> codes on GPU (zero host sync)
        if self.jamo_penalty != 1.0:
            is_jamo = (gen_gpu >= ID_JAMO_BASE) & (gen_gpu < self.jamo_end)
            rel = (gen_gpu - ID_JAMO_BASE).clamp(0, self.codebook_size - 1)
            seen = torch.zeros((bsz, self.codebook_size), dtype=torch.bool, device=scores.device)
            seen.scatter_(1, rel, is_jamo)
            j_scores = scores[:, ID_JAMO_BASE : self.jamo_end]
            penalized = torch.where(
                j_scores > 0, j_scores / self.jamo_penalty, j_scores * self.jamo_penalty
            )
            scores[:, ID_JAMO_BASE : self.jamo_end] = torch.where(seen, penalized, j_scores)

        # 2) Break consecutive duplicate or overlong <REG> segments cleanly (only inspect open-<REG> rows)
        open_reg_mask = (gen_gpu == ID_REG).any(dim=1) & ~(gen_gpu == ID_Z_END).any(dim=1)
        if bool(open_reg_mask.any().item()):
            open_idx = torch.nonzero(open_reg_mask, as_tuple=False).squeeze(-1).tolist()
            gen_rows = gen_gpu[open_reg_mask].detach().cpu().tolist()
            for b, gen in zip(open_idx, gen_rows):
                seen_z_end, completed, cur_reg = self._parse_reg_segments(gen)
                if seen_z_end:
                    continue
                dup_completed = (
                    len(completed) >= 2
                    and len(completed[-1]) >= 1
                    and completed[-1] == completed[-2]
                )
                dup_active = (
                    cur_reg is not None
                    and len(completed) >= 1
                    and len(cur_reg) >= 2
                    and tuple(cur_reg) == completed[-1]
                )
                if dup_completed or dup_active:
                    scores[b].fill_(-1e4)
                    scores[b, ID_Z_END] = 20.0
                elif cur_reg is not None and len(cur_reg) >= self.max_reg_tokens:
                    # End current <REG> slot cleanly: only allow <Z_END> or transitioning to a Jamo code
                    jamo_scores = scores[b, ID_JAMO_BASE : self.jamo_end].clone()
                    z_end_score = scores[b, ID_Z_END].clone()
                    scores[b].fill_(-1e4)
                    scores[b, ID_JAMO_BASE : self.jamo_end] = jamo_scores
                    scores[b, ID_Z_END] = z_end_score + 2.0
        return scores

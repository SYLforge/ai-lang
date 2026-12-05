"""Stage 3 Pillar B: Factorized Compositional Hangul Jamo (Op x Role = 16 x 8) & Metrics.

Replaces Stage 2.5's sparse 128-slot flat codebook with 24 dense compositional atoms:
  - Choseong (Op / Strategy): IDs [248100..248115] (16 codes = 4.0 bits, FSQ(4,4))
  - Jungseong (Role / State): IDs [248116..248123] (8 codes = 3.0 bits, FSQ(4,2))
Combining <Op_i><Role_j> forms 128 Hangul-like syllables (7.0 bits/step) while giving
dense gradients to all 24 atomic embeddings so atomic utilization >= 50%.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_lang.protocol.fsq import FSQ
from ai_lang.protocol.sigreg import SIGRegLoss
from v2_hangul.dual_track import (
    ID_JAMO_BASE,
    ID_REG,
    ID_Z_END,
    ID_Z_START,
    DualTrackSelectiveRepetitionProcessor,
)
from v2_hangul.metrics import compute_zipf_alpha

NUM_OP_ATOMS = 16
NUM_ROLE_ATOMS = 8
COMP_ATOM_COUNT = NUM_OP_ATOMS + NUM_ROLE_ATOMS  # 24 atoms
ID_OP_BASE = ID_JAMO_BASE                        # 248100..248115
ID_ROLE_BASE = ID_OP_BASE + NUM_OP_ATOMS         # 248116..248123


@dataclass
class CompositionalCompressorOutput:
    """Outputs of CompositionalJamoCompressor over N reasoning steps."""

    op_indices: torch.Tensor       # [N] in [0, 16)
    role_indices: torch.Tensor     # [N] in [0, 8)
    op_token_ids: torch.Tensor     # [N] in [248100, 248116)
    role_token_ids: torch.Tensor   # [N] in [248116, 248124)
    ste_op_embeds: torch.Tensor    # [N, D]
    ste_role_embeds: torch.Tensor  # [N, D]
    pre_fsq_latents: torch.Tensor  # [N, bot_dim]
    sigreg_loss: torch.Tensor      # scalar (includes dense Op & Role diversity)
    type_logits: torch.Tensor      # [N, 2]


class CompositionalJamoCompressor(nn.Module):
    """Factorized 2-slot Hangul Jamo step encoder: Choseong Op(16) x Jungseong Role(8)."""

    def __init__(
        self,
        hidden_size: int,
        bottleneck_dim: int = 128,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.bottleneck_dim = int(bottleneck_dim)

        self.fsq_op = FSQ((4, 4))     # 16 Op codes (4.0 bits)
        self.fsq_role = FSQ((4, 2))   # 8 Role codes (3.0 bits)

        self.proj = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck_dim),
            nn.GELU(),
            nn.Linear(bottleneck_dim, bottleneck_dim),
        )
        self.bn_lat = nn.BatchNorm1d(bottleneck_dim, affine=True)

        self.to_op = nn.Linear(bottleneck_dim, self.fsq_op.dim)
        self.bn_op = nn.BatchNorm1d(self.fsq_op.dim, affine=False)

        self.to_role = nn.Linear(bottleneck_dim, self.fsq_role.dim)
        self.bn_role = nn.BatchNorm1d(self.fsq_role.dim, affine=False)

        self.sigreg = SIGRegLoss(num_slices=64, num_knots=15)
        self.type_gate = nn.Linear(hidden_size, 2)

        self.register_buffer(
            "_all_op_codes",
            self.fsq_op.indices_to_codes(torch.arange(NUM_OP_ATOMS, dtype=torch.long), dtype=torch.float32),
        )
        self.register_buffer(
            "_all_role_codes",
            self.fsq_role.indices_to_codes(torch.arange(NUM_ROLE_ATOMS, dtype=torch.long), dtype=torch.float32),
        )

    def freeze_type_gate(self, frozen: bool = True) -> None:
        for p in self.type_gate.parameters():
            p.requires_grad_(not frozen)

    @staticmethod
    def _ste_branch(
        codes: torch.Tensor,
        idx: torch.Tensor,
        all_codes: torch.Tensor,
        table: torch.Tensor,
        num_classes: int,
        temp: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dists = (codes.unsqueeze(1) - all_codes.to(codes.device).unsqueeze(0)).pow(2).sum(dim=-1)
        soft_probs = F.softmax(-dists / float(temp), dim=-1)
        hard_oh = F.one_hot(idx, num_classes=num_classes).float()
        ste_probs = hard_oh + (soft_probs - soft_probs.detach())
        ste_emb = ste_probs.to(dtype=table.dtype) @ table
        return ste_emb, soft_probs

    def forward(
        self,
        step_hiddens: torch.Tensor,
        jamo_table: torch.Tensor,
        temp: float = 0.25,
    ) -> CompositionalCompressorOutput:
        """Encode ``[N, D]`` step hidden states into ``<Op><Role>`` compositional pairs."""
        assert jamo_table.shape[0] >= COMP_ATOM_COUNT, (
            f"Expected at least {COMP_ATOM_COUNT} codebook rows, got {jamo_table.shape[0]}"
        )
        h_f32 = step_hiddens.float()
        lat = self.proj(h_f32)
        if lat.shape[0] > 1 or not self.training:
            lat = self.bn_lat(lat)

        op_raw = self.to_op(lat)
        role_raw = self.to_role(lat)
        if lat.shape[0] > 1 or not self.training:
            op_raw = self.bn_op(op_raw)
            role_raw = self.bn_role(role_raw)

        op_codes, op_idx = self.fsq_op(1.8 * op_raw)
        role_codes, role_idx = self.fsq_role(1.8 * role_raw)

        ste_op, soft_op = self._ste_branch(
            op_codes, op_idx, self._all_op_codes, jamo_table[:NUM_OP_ATOMS], NUM_OP_ATOMS, temp
        )
        ste_role, soft_role = self._ste_branch(
            role_codes, role_idx, self._all_role_codes, jamo_table[NUM_OP_ATOMS:COMP_ATOM_COUNT], NUM_ROLE_ATOMS, temp
        )

        sig_loss = self.sigreg(lat) if lat.shape[0] >= 4 else lat.new_zeros(())
        if lat.shape[0] >= 4:
            # Dense atom balance loss on BOTH Op(16) and Role(8) branches
            marg_op = soft_op.mean(dim=0)
            marg_role = soft_role.mean(dim=0)
            ent_op = -(marg_op * torch.log(marg_op.clamp(min=1e-8))).sum()
            ent_role = -(marg_role * torch.log(marg_role.clamp(min=1e-8))).sum()
            sig_loss = (
                sig_loss
                + 0.25 * (1.0 - ent_op / math.log(float(NUM_OP_ATOMS)))
                + 0.25 * (1.0 - ent_role / math.log(float(NUM_ROLE_ATOMS)))
            )

        return CompositionalCompressorOutput(
            op_indices=op_idx,
            role_indices=role_idx,
            op_token_ids=ID_OP_BASE + op_idx,
            role_token_ids=ID_ROLE_BASE + role_idx,
            ste_op_embeds=ste_op,
            ste_role_embeds=ste_role,
            pre_fsq_latents=lat,
            sigreg_loss=sig_loss,
            type_logits=self.type_gate(h_f32),
        )


def extract_compositional_atoms_and_syllables(z_ids: Sequence[int]) -> tuple[list[int], list[int]]:
    """Return relative atom indices [0..23] and composed syllable IDs [0..127] from a z block."""
    atoms: list[int] = []
    syllables: list[int] = []
    pending_op: int | None = None
    for tid in z_ids:
        t = int(tid)
        if ID_OP_BASE <= t < ID_ROLE_BASE:
            op = t - ID_OP_BASE
            atoms.append(op)
            pending_op = op
        elif ID_ROLE_BASE <= t < ID_OP_BASE + COMP_ATOM_COUNT:
            role = t - ID_ROLE_BASE
            atoms.append(NUM_OP_ATOMS + role)
            if pending_op is not None:
                syllables.append(pending_op * NUM_ROLE_ATOMS + role)
                pending_op = None
        else:
            pending_op = None
    return atoms, syllables


def bits_for_compositional_dual_track(token_ids: Sequence[int], tokenizer: object) -> float:
    """Exact bit budget: 2b structural, 4b Op atom, 3b Role atom, UTF-8*8b base text."""
    total_bits = 0.0
    text_ids: list[int] = []
    for tid in token_ids:
        t = int(tid)
        if ID_Z_START <= t < ID_OP_BASE:
            total_bits += 2.0
        elif ID_OP_BASE <= t < ID_ROLE_BASE:
            total_bits += 4.0
        elif ID_ROLE_BASE <= t < ID_OP_BASE + COMP_ATOM_COUNT:
            total_bits += 3.0
        else:
            text_ids.append(t)
    if text_ids:
        decoded = tokenizer.decode(text_ids, skip_special_tokens=True)  # type: ignore[attr-defined]
        total_bits += float(len(decoded.encode("utf-8")) * 8)
    return total_bits


def compute_compositional_vocab_audit(
    atom_ids: Sequence[int],
    syllable_ids: Sequence[int],
    hidden_vecs: torch.Tensor | None = None,
) -> dict[str, float]:
    """Audit atomic utilization (/24), Op (/16), Role (/8), syllable utilization (/128), Zipf & eRank."""
    from ai_lang.protocol.sigreg import effective_rank

    uniq_atoms = sorted(set(int(a) for a in atom_ids))
    uniq_op = [a for a in uniq_atoms if 0 <= a < NUM_OP_ATOMS]
    uniq_role = [a - NUM_OP_ATOMS for a in uniq_atoms if NUM_OP_ATOMS <= a < COMP_ATOM_COUNT]
    uniq_syl = sorted(set(int(s) for s in syllable_ids))

    if atom_ids:
        counts = Counter(int(a) for a in atom_ids)
        probs = [c / float(len(atom_ids)) for c in counts.values()]
        ent_bits = float(-sum(p * math.log2(max(p, 1e-12)) for p in probs))
    else:
        ent_bits = 0.0

    zipf_target = syllable_ids if len(uniq_syl) >= 2 else atom_ids
    out = {
        "codebook_utilization": float(len(uniq_atoms)) / float(COMP_ATOM_COUNT),
        "op_utilization": float(len(uniq_op)) / float(NUM_OP_ATOMS),
        "role_utilization": float(len(uniq_role)) / float(NUM_ROLE_ATOMS),
        "syllable_utilization": float(len(uniq_syl)) / 128.0,
        "unique_codes": float(len(uniq_atoms)),
        "unique_syllables": float(len(uniq_syl)),
        "shannon_entropy_bits": ent_bits,
        "zipf_alpha": compute_zipf_alpha(zipf_target),
        "eRank": 0.0,
    }
    if hidden_vecs is not None and hidden_vecs.numel() > 0:
        flat = hidden_vecs.reshape(-1, hidden_vecs.shape[-1])
        if flat.shape[0] >= 2:
            out["eRank"] = float(effective_rank(flat))
    return out


class CompositionalSelectiveRepetitionProcessor(DualTrackSelectiveRepetitionProcessor):
    """Selective loop breaker tailored for 24-atom Compositional Jamo + <REG> tracks."""

    def __init__(
        self,
        prompt_len: int,
        jamo_penalty: float = 1.05,
        max_reg_tokens: int = 36,
    ) -> None:
        super().__init__(
            prompt_len=prompt_len,
            codebook_size=COMP_ATOM_COUNT,
            jamo_penalty=jamo_penalty,
            max_reg_tokens=max_reg_tokens,
        )

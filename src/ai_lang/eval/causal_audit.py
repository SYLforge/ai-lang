"""Causal Faithfulness Audit for AI-Lang latent communication.

Verifies that the Receiver genuinely depends on transmitted AI-Lang packets
(rather than shortcutting from the question alone) by measuring accuracy drops
under Zero, Batch-Shuffle, and Matched-Gaussian-Noise ablations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass
class CausalAuditResult:
    """Results of intervening on transmitted AI-Lang soft prefixes."""

    clean_acc: float
    zero_acc: float
    shuffle_acc: float
    noise_acc: float
    delta_zero: float
    delta_shuffle: float
    delta_noise: float

    def to_dict(self) -> dict[str, float]:
        return {
            "clean_acc": self.clean_acc,
            "zero_acc": self.zero_acc,
            "shuffle_acc": self.shuffle_acc,
            "noise_acc": self.noise_acc,
            "delta_zero": self.delta_zero,
            "delta_shuffle": self.delta_shuffle,
            "delta_noise": self.delta_noise,
        }


@torch.no_grad()
def run_causal_audit(
    eval_fn: Callable[[str], float],
) -> CausalAuditResult:
    """Execute standard 4-way causal intervention via ``eval_fn(intervention_mode)``.

    ``intervention_mode`` is one of ``"clean"``, ``"zero"``, ``"shuffle"``, ``"noise"``.
    """
    clean_acc = float(eval_fn("clean"))
    zero_acc = float(eval_fn("zero"))
    shuffle_acc = float(eval_fn("shuffle"))
    noise_acc = float(eval_fn("noise"))
    return CausalAuditResult(
        clean_acc=clean_acc,
        zero_acc=zero_acc,
        shuffle_acc=shuffle_acc,
        noise_acc=noise_acc,
        delta_zero=clean_acc - zero_acc,
        delta_shuffle=clean_acc - shuffle_acc,
        delta_noise=clean_acc - noise_acc,
    )


def apply_prefix_intervention(
    prefix_embeds: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Apply causal ablation to a batch of soft-prefix embeddings ``[B, M, D]``."""
    if mode == "clean":
        return prefix_embeds
    if mode == "zero":
        return torch.zeros_like(prefix_embeds)
    if mode == "shuffle":
        bsz = prefix_embeds.shape[0]
        if bsz <= 1:
            return torch.zeros_like(prefix_embeds)
        perm = torch.roll(torch.arange(bsz, device=prefix_embeds.device), shifts=1)
        return prefix_embeds[perm]
    if mode == "noise":
        std = prefix_embeds.float().std(dim=(0, 1), keepdim=True).clamp(min=1e-4)
        mean = prefix_embeds.float().mean(dim=(0, 1), keepdim=True)
        noise = torch.randn_like(prefix_embeds.float()) * std + mean
        return noise.to(prefix_embeds.dtype)
    raise ValueError(f"Unknown intervention mode: {mode}")

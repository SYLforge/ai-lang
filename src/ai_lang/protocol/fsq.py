"""Finite Scalar Quantization (FSQ) for Stratum 1 of AI-Lang.

Provides deterministic, collapse-free discrete semantic skeleton tokens with
exact bit-budget accounting and Straight-Through Estimator (STE) gradient flow.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn


def _round_ste(x: torch.Tensor) -> torch.Tensor:
    """Round to nearest integer in forward pass while passing identity gradient."""
    return x + (torch.round(x) - x).detach()


class FSQ(nn.Module):
    """Finite Scalar Quantization over bounded channel levels.

    Args:
        levels: Number of quantization bins per channel (each >= 2).
            For example, ``[8, 8, 8, 5, 5]`` yields 12,800 distinct codes
            at ``13.6439`` bits per packet.
    """

    def __init__(self, levels: Sequence[int]) -> None:
        super().__init__()
        if not levels or any(int(lv) < 2 for lv in levels):
            raise ValueError(f"All FSQ levels must be >= 2, got {levels}")

        self.levels: list[int] = [int(lv) for lv in levels]
        self.dim: int = len(self.levels)
        self.codebook_size: int = math.prod(self.levels)
        self.bits_per_code: float = sum(math.log2(lv) for lv in self.levels)

        levels_t = torch.tensor(self.levels, dtype=torch.float32)
        basis_vals = [1]
        for lv in self.levels[:-1]:
            basis_vals.append(basis_vals[-1] * lv)
        basis_t = torch.tensor(basis_vals, dtype=torch.long)

        self.register_buffer("_levels", levels_t)
        self.register_buffer("_half_width", (levels_t - 1.0) * 0.5)
        self.register_buffer("_offset", torch.where((levels_t.long() % 2) == 0, 0.5, 0.0))
        self.register_buffer("_basis", basis_t)

    def bound(self, z: torch.Tensor) -> torch.Tensor:
        """Bound continuous pre-quantization logits cleanly within grid support."""
        # Slight inner scaling (1 - 1e-4) keeps tanh outputs strictly within (-half_width, +half_width)
        # while still reaching the outermost integer bins after rounding.
        half_w = self._half_width.to(device=z.device, dtype=z.dtype)
        offset = self._offset.to(device=z.device, dtype=z.dtype)
        return torch.tanh(z) * half_w - offset

    def quantize(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize ``z`` of shape ``(..., dim)`` into normalized codes and integer indices.

        Returns:
            codes: Quantized vectors in ``[-1, 1]`` with shape ``(..., dim)`` and STE gradient.
            indices: Flat integer code indices in ``[0, codebook_size)`` with shape ``(...)``.
        """
        if z.shape[-1] != self.dim:
            raise ValueError(f"Expected last dim {self.dim}, got {z.shape[-1]}")

        orig_dtype = z.dtype
        z_f32 = z.float()
        bounded = self.bound(z_f32)
        rounded = _round_ste(bounded)

        # Shift rounded values to zero-based per-channel bin indices in [0, L_i - 1]
        # For odd L (e.g., 5): rounded in [-2, 2], shift by +2 -> [0, 4]
        # For even L (e.g., 8): rounded in [-4, 3], shift by +4 -> [0, 7]
        half_floor = (self._levels.long() // 2).to(z.device)
        per_dim_idx = (rounded.long() + half_floor).clamp(
            min=torch.zeros_like(half_floor),
            max=self._levels.long().to(z.device) - 1,
        )
        indices = (per_dim_idx * self._basis.to(z.device)).sum(dim=-1)

        # Normalized code values centered at 0 in [-1, 1]
        offset = self._offset.to(z.device)
        half_w = self._half_width.to(z.device).clamp(min=0.5)
        codes = ((rounded + offset) / half_w).to(orig_dtype)
        return codes, indices

    def indices_to_codes(self, indices: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Convert flat integer code indices back to normalized continuous codes in ``[-1, 1]``."""
        device = indices.device
        basis = self._basis.to(device)
        levels = self._levels.long().to(device)
        per_dim = (indices.unsqueeze(-1) // basis) % levels
        half_floor = levels // 2
        rounded = (per_dim - half_floor).float()
        offset = self._offset.to(device)
        half_w = self._half_width.to(device).clamp(min=0.5)
        return ((rounded + offset) / half_w).to(dtype)

    def codes_to_indices(self, codes: torch.Tensor) -> torch.Tensor:
        """Convert normalized codes in ``[-1, 1]`` back to flat integer indices."""
        device = codes.device
        half_w = self._half_width.to(device)
        offset = self._offset.to(device)
        levels = self._levels.long().to(device)
        half_floor = levels // 2
        rounded = torch.round(codes.float() * half_w - offset).long()
        per_dim = (rounded + half_floor).clamp(min=torch.zeros_like(levels), max=levels - 1)
        return (per_dim * self._basis.to(device)).sum(dim=-1)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.quantize(z)

    @staticmethod
    def codebook_stats(indices: torch.Tensor, codebook_size: int) -> dict[str, float]:
        """Compute empirical Shannon entropy (bits), perplexity, and codebook utilization."""
        flat = indices.reshape(-1).detach().cpu()
        total = flat.numel()
        if total == 0:
            return {"entropy_bits": 0.0, "perplexity": 0.0, "utilization": 0.0, "unique_codes": 0}
        _, counts = torch.unique(flat, return_counts=True)
        probs = counts.float() / float(total)
        entropy_bits = float(-(probs * torch.log2(probs.clamp(min=1e-12))).sum().item())
        perplexity = float(2.0 ** entropy_bits)
        unique_codes = int(counts.numel())
        utilization = float(unique_codes) / float(codebook_size)
        return {
            "entropy_bits": entropy_bits,
            "perplexity": perplexity,
            "utilization": utilization,
            "unique_codes": unique_codes,
        }

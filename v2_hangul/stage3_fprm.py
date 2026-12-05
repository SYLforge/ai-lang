"""Stage 3 Pillar B: Fixed-Point Recurrent Damped Refinement (FPRM).

Replaces token-level mixed-depth KL halting (which caused KV/manifold drift in Stage 2.5)
with uniform sequence-level damped contraction:
    z_{i+1} = eta * f_theta(z_i) + (1 - eta) * z_i,   eta = 0.5
with zero-initialized residual down-projection so k_steps=0/1 begins cleanly at identity.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from v2_hangul.recurrent import _RMSNorm, get_decoder_layers


class FPRMDampedRefiner(nn.Module):
    """Uniform sequence-level fixed-point contraction block (zero per-token mixed depth)."""

    def __init__(
        self,
        hidden_size: int,
        ffn_mult: float = 1.0,
        eta: float = 0.5,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eta = float(eta)
        ffn_dim = max(128, int(hidden_size * ffn_mult))
        self.norm = _RMSNorm(hidden_size)
        self.gate_proj = nn.Linear(hidden_size, ffn_dim, bias=False)
        self.up_proj = nn.Linear(hidden_size, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, hidden_size, bias=False)
        nn.init.zeros_(self.down_proj.weight)

        self.active: bool = True
        self.k_steps: int = 1

    def _f_step(self, z: torch.Tensor) -> torch.Tensor:
        h = self.norm(z).to(dtype=self.gate_proj.weight.dtype)
        ffn = self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return z.float() + ffn.float()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.active or self.k_steps <= 0:
            return hidden_states
        orig_dtype = hidden_states.dtype
        z = hidden_states.float()
        eta = self.eta
        for _ in range(int(self.k_steps)):
            f_z = self._f_step(z)
            z = eta * f_z + (1.0 - eta) * z
        return z.to(dtype=orig_dtype)


def attach_fprm_hook(
    model: nn.Module,
    fprm_block: FPRMDampedRefiner,
    layer_idx: int | None = None,
) -> torch.utils.hooks.RemovableHandle:
    """Attach FPRMDampedRefiner after the middle decoder layer."""
    layers = get_decoder_layers(model)
    target_idx = (len(layers) // 2) if layer_idx is None else int(layer_idx)
    target_layer = layers[target_idx]

    def _hook(_mod: nn.Module, _inp: tuple, out: torch.Tensor | tuple) -> torch.Tensor | tuple:
        if isinstance(out, tuple):
            return (fprm_block(out[0]),) + out[1:]
        return fprm_block(out)

    return target_layer.register_forward_hook(_hook)


@contextmanager
def fprm_config(
    fprm_block: FPRMDampedRefiner | None,
    k_steps: int = 1,
    active: bool = True,
) -> Iterator[None]:
    """Temporarily set sequence-uniform FPRM depth without allocating per-token halt gates."""
    if fprm_block is None:
        yield
        return
    prev = (fprm_block.k_steps, fprm_block.active)
    fprm_block.k_steps = int(k_steps)
    fprm_block.active = bool(active)
    try:
        yield
    finally:
        fprm_block.k_steps, fprm_block.active = prev

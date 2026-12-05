"""SIGReg: Sketched Isotropic Gaussian Regularization (LeJEPA, Balestriero & LeCun 2025).

Prevents representation collapse and dead latent dimensions in O(N*D + N*M) time
without EMA teachers, contrastive pairs, or fragile stop-gradient heuristics.
Also provides spectral Effective Rank and Isotropy diagnostics.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SIGRegLoss(nn.Module):
    """Epps-Pulley characteristic-function isotropic Gaussian regularizer.

    All computations run in ``float32`` to guarantee trigonometric and quadrature
    numerical stability even when the surrounding model runs in ``bfloat16``.
    """

    def __init__(
        self,
        num_slices: int = 128,
        num_knots: int = 17,
        t_max: float = 5.0,
    ) -> None:
        super().__init__()
        if num_slices < 1 or num_knots < 3:
            raise ValueError("num_slices must be >= 1 and num_knots >= 3")

        self.num_slices = int(num_slices)
        self.num_knots = int(num_knots)
        self.t_max = float(t_max)

        # Symmetric integration knots on [0, t_max] (exploiting even symmetry of |phi_hat - phi|^2)
        t_grid = torch.linspace(0.0, self.t_max, self.num_knots, dtype=torch.float32)
        dt = self.t_max / float(self.num_knots - 1)
        trap_weights = torch.full((self.num_knots,), 2.0 * dt, dtype=torch.float32)
        trap_weights[0] = dt  # t = 0 counted once, t > 0 counted twice (+/-t)
        trap_weights[-1] = dt

        phi_target = torch.exp(-0.5 * (t_grid ** 2))
        epps_weights = trap_weights * phi_target

        self.register_buffer("_t_grid", t_grid)
        self.register_buffer("_phi_target", phi_target)
        self.register_buffer("_epps_weights", epps_weights)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Compute SIGReg loss encouraging ``z`` (shape ``(..., D)``) toward ``N(0, I)``."""
        z_flat = z.reshape(-1, z.shape[-1]).float()
        n_samples, dim = z_flat.shape
        if n_samples < 2:
            return z_flat.new_zeros(())

        # Sample random unit projection directions on S^{D-1}
        proj = torch.randn((dim, self.num_slices), device=z_flat.device, dtype=torch.float32)
        proj = F.normalize(proj, dim=0)

        # u: [N, M]
        u = z_flat @ proj
        # phases: [N, M, K]
        t_grid = self._t_grid.to(z_flat.device)
        phases = u.unsqueeze(-1) * t_grid.view(1, 1, -1)

        cos_mean = torch.cos(phases).mean(dim=0)  # [M, K]
        sin_mean = torch.sin(phases).mean(dim=0)  # [M, K]

        phi_target = self._phi_target.to(z_flat.device).view(1, -1)
        epps_w = self._epps_weights.to(z_flat.device).view(1, -1)

        err_sq = (cos_mean - phi_target).pow(2) + sin_mean.pow(2)
        # Scale by N so per-sample gradient magnitude stays O(1) across batch sizes
        stat_per_slice = float(n_samples) * (err_sq * epps_w).sum(dim=-1)
        return stat_per_slice.mean()


@torch.no_grad()
def effective_rank(z: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute Roy & Vetterli (2007) spectral Effective Rank of embeddings ``(..., D)``.

    A rank-1 collapsed embedding has effective rank ``1.0``; an isotropic
    embedding in ``R^D`` approaches ``D``.
    """
    z_flat = z.reshape(-1, z.shape[-1]).float()
    if z_flat.shape[0] < 2:
        return 1.0
    z_centered = z_flat - z_flat.mean(dim=0, keepdim=True)
    # SVD of centered batch
    svals = torch.linalg.svdvals(z_centered)
    energy = svals.pow(2)
    total = energy.sum()
    if total <= eps:
        return 1.0
    p = (energy / total).clamp(min=eps)
    spectral_entropy = -(p * torch.log(p)).sum()
    return float(torch.exp(spectral_entropy).item())


@torch.no_grad()
def isotropy_score(z: torch.Tensor, eps: float = 1e-12) -> float:
    """Measure directional isotropy in ``[0, 1]`` via eigenvalue uniformity (min/max or entropy ratio)."""
    z_flat = z.reshape(-1, z.shape[-1]).float()
    dim = z_flat.shape[-1]
    erank = effective_rank(z_flat, eps=eps)
    return float(min(1.0, max(0.0, erank / float(dim))))

"""Conditional Rectified Flow Matching Head for Stratum 2 of AI-Lang.

Replaces naive MSE regression (which collapses bimodal/multimodal reasoning paths
to an off-manifold average) with straight-line Optimal Transport velocity prediction
and few-step ODE sampling.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _SinusoidalTimeEmbed(nn.Module):
    """Standard sinusoidal time embedding projected to hidden dimension."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.proj(emb)


class _AdaLNResBlock(nn.Module):
    """Residual block modulated by conditioning + time via Adaptive LayerNorm (scale, shift, gate)."""

    def __init__(self, hidden_dim: int, cond_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
        self.ada = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, hidden_dim * 3),
        )
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.ada(cond).chunk(3, dim=-1)
        h = self.norm(x) * (1.0 + scale) + shift
        return x + gate * self.mlp(h)


class RectifiedFlowHead(nn.Module):
    """Conditional Rectified Flow Matching velocity field ``v_theta(z_t, t, cond)``."""

    def __init__(
        self,
        latent_dim: int,
        cond_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.cond_dim = cond_dim
        self.hidden_dim = hidden_dim

        self.in_proj = nn.Linear(latent_dim, hidden_dim)
        self.cond_proj = nn.Linear(cond_dim, hidden_dim)
        self.time_embed = _SinusoidalTimeEmbed(hidden_dim)
        self.blocks = nn.ModuleList(
            [_AdaLNResBlock(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, latent_dim)

    def velocity(self, z_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Predict velocity vector ``dz/dt`` given noisy state ``z_t``, time ``t`` in [0,1], and ``cond``."""
        orig_dtype = z_t.dtype
        z_f = z_t.float()
        c_f = cond.float()
        t_f = t.float()

        # Flatten leading dims if multi-packet [B, M, D]
        lead_shape = z_f.shape[:-1]
        z_flat = z_f.reshape(-1, self.latent_dim)
        c_flat = c_f.reshape(-1, self.cond_dim)
        t_flat = t_f.reshape(-1)
        if t_flat.shape[0] == 1 and z_flat.shape[0] > 1:
            t_flat = t_flat.expand(z_flat.shape[0])

        h = self.in_proj(z_flat)
        c_emb = self.cond_proj(c_flat) + self.time_embed(t_flat)
        for blk in self.blocks:
            h = blk(h, c_emb)
        v = self.out_proj(self.out_norm(h))
        return v.reshape(*lead_shape, self.latent_dim).to(orig_dtype)

    def compute_loss(
        self,
        z_target: torch.Tensor,
        cond: torch.Tensor,
        z_noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute Conditional Rectified Flow Matching MSE loss along straight OT path."""
        z1 = z_target.float()
        z0 = torch.randn_like(z1) if z_noise is None else z_noise.float()

        # Sample logit-normal or uniform t in (0, 1); uniform [0, 1] is clean & standard
        t_shape = (*z1.shape[:-1], 1)
        t = torch.rand(t_shape, device=z1.device, dtype=torch.float32)

        z_t = (1.0 - t) * z0 + t * z1
        target_v = z1 - z0
        pred_v = self.velocity(z_t, t.squeeze(-1), cond)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        steps: int = 4,
        solver: str = "heun",
        z_init: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Integrate ODE from ``t=0`` (noise) to ``t=1`` (data) in ``steps`` steps."""
        lead_shape = cond.shape[:-1]
        z = (
            torch.randn((*lead_shape, self.latent_dim), device=cond.device, dtype=torch.float32)
            if z_init is None
            else z_init.float().clone()
        )
        dt = 1.0 / float(steps)

        for i in range(steps):
            t0 = torch.full(lead_shape, float(i) * dt, device=cond.device, dtype=torch.float32)
            v0 = self.velocity(z, t0, cond).float()
            if solver == "heun" and i < steps - 1:
                t1 = torch.full(lead_shape, float(i + 1) * dt, device=cond.device, dtype=torch.float32)
                z_euler = z + dt * v0
                v1 = self.velocity(z_euler, t1, cond).float()
                z = z + 0.5 * dt * (v0 + v1)
            else:
                z = z + dt * v0

        return z.to(cond.dtype)

    @torch.no_grad()
    def epistemic_uncertainty(
        self,
        cond: torch.Tensor,
        num_samples: int = 4,
        steps: int = 4,
    ) -> torch.Tensor:
        """Estimate per-item uncertainty via variance across multiple flow samples."""
        samples = torch.stack(
            [self.sample(cond, steps=steps, solver="heun").float() for _ in range(num_samples)],
            dim=0,
        )
        # Mean variance across packet & latent dims -> shape [B]
        var_per_dim = samples.var(dim=0, unbiased=False)
        return var_per_dim.reshape(cond.shape[0], -1).mean(dim=-1)

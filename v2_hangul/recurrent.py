"""Stage 2 Middle-Layer Recurrent Depth (T_lat <= 4) + Entropy-Based Dynamic Halting."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Resolve transformer decoder ModuleList across base and PEFT-wrapped Qwen3.5 models."""
    candidates = [model]
    if hasattr(model, "base_model"):
        candidates.append(model.base_model)
    for root in list(candidates):
        if hasattr(root, "model"):
            candidates.append(root.model)
        if hasattr(root, "language_model"):
            candidates.append(root.language_model)
    for obj in candidates:
        if hasattr(obj, "layers") and isinstance(obj.layers, nn.ModuleList):
            return obj.layers
        if hasattr(obj, "model") and hasattr(obj.model, "language_model") and hasattr(obj.model.language_model, "layers"):
            return obj.model.language_model.layers
        if hasattr(obj, "language_model") and hasattr(obj.language_model, "layers"):
            return obj.language_model.layers
    raise AttributeError(f"Could not locate decoder layers on {type(model)}")


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(dtype=x.dtype)


class RecurrentLatentBlock(nn.Module):
    """Weight-tied middle-layer recurrent latent computation block with entropy halting.

    Implements the single learnable scalar mixture specified for Stage 2:
        ``z_t = w * e + (1 - w) * h_{t-1}``, ``w = sigmoid(alpha_w)``
    with zero-initialized residual down-projection so ``t=1`` begins at exact identity
    when attached to a Stage 1 SFT checkpoint.
    """

    def __init__(
        self,
        hidden_size: int,
        jamo_vocab_size: int = 132,
        ffn_mult: float = 1.5,
        tau_halt: float = 1.8,
        eps_kl: float = 0.015,
        use_kl_halt: bool = True,
        probe_temp: float = 1.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.jamo_vocab_size = int(jamo_vocab_size)
        self.tau_halt = float(tau_halt)
        self.eps_kl = float(eps_kl)
        self.use_kl_halt = bool(use_kl_halt)
        self.probe_temp = float(probe_temp)

        ffn_dim = max(128, int(hidden_size * ffn_mult))
        self.mix_logit = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.norm = _RMSNorm(hidden_size)
        self.gate_proj = nn.Linear(hidden_size, ffn_dim, bias=False)
        self.up_proj = nn.Linear(hidden_size, ffn_dim, bias=False)
        self.down_proj = nn.Linear(ffn_dim, hidden_size, bias=False)
        # Identity initialization: down_proj starts at zero so initial residual delta is 0
        nn.init.zeros_(self.down_proj.weight)

        # Context-conditioned retention gate: zero-init so initial gate equals sigmoid(mix_logit)
        self.retain_gate = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.retain_gate[-1].weight)
        nn.init.zeros_(self.retain_gate[-1].bias)

        # Compact 132-dim Jamo probe (legacy) + 256-class unified reasoning-state probe + halt gate
        self.jamo_probe = nn.Linear(hidden_size, jamo_vocab_size, bias=False)
        self.state_probe_size = int(jamo_vocab_size) + 124
        self.state_probe = nn.Linear(hidden_size, self.state_probe_size, bias=False)
        self.halt_gate = nn.Sequential(
            nn.Linear(hidden_size + 1, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.constant_(self.halt_gate[-1].bias, -0.8)  # Initial p_halt ~ 0.31 to avoid premature step-1 exit

        # Runtime configuration & telemetry
        self.active: bool = True
        self.t_lat: int = 1
        self.use_dynamic_halt: bool = True
        self._last_avg_t_eff_val: float = 1.0
        self.last_mean_entropy: float = 0.0
        self.last_halt_probs: list[float] = []
        self._t_eff_log: list[float] = []
        self._t_eff_tensors: list[torch.Tensor] = []
        self._kl_trace: list[list[float]] = []
        self._collect_kl_trace: bool = False
        self.collect_train_steps: bool = False
        self.return_step_idx: int | None = None
        self.last_probe_logits: torch.Tensor | None = None
        self.last_train_steps: list[torch.Tensor] = []
        self.last_retain_gate: torch.Tensor | None = None
        self.last_input_hidden: torch.Tensor | None = None

    @property
    def last_avg_t_eff(self) -> float:
        if self._t_eff_tensors:
            return float(self._t_eff_tensors[-1].item())
        return float(self._last_avg_t_eff_val)

    @last_avg_t_eff.setter
    def last_avg_t_eff(self, val: float) -> None:
        self._last_avg_t_eff_val = float(val)

    def reset_telemetry(self, collect_kl_trace: bool = False) -> None:
        """Clear accumulated effective-depth & KL divergence traces before a benchmark run."""
        self._t_eff_log.clear()
        self._t_eff_tensors.clear()
        self._kl_trace.clear()
        self._collect_kl_trace = bool(collect_kl_trace)

    def mean_t_eff(self) -> float:
        """Return average effective recurrent steps across all forward calls since last reset."""
        if self._t_eff_tensors:
            return float(torch.stack(self._t_eff_tensors).mean().item())
        if self._t_eff_log:
            return float(sum(self._t_eff_log)) / float(len(self._t_eff_log))
        return float(self._last_avg_t_eff_val)

    def freeze_halt_gate(self, frozen: bool = True, freeze_retain: bool = True) -> None:
        for p in self.halt_gate.parameters():
            p.requires_grad_(not frozen)
        for p in self.jamo_probe.parameters():
            p.requires_grad_(not frozen)
        if freeze_retain:
            self.freeze_kl_calib(frozen)

    def freeze_kl_calib(self, frozen: bool = True) -> None:
        """Freeze or unfreeze retention gate, state probe, and base mix_logit."""
        for p in self.retain_gate.parameters():
            p.requires_grad_(not frozen)
        for p in self.state_probe.parameters():
            p.requires_grad_(not frozen)
        self.mix_logit.requires_grad_(not frozen)

    def _refine_step(self, z_t: torch.Tensor) -> torch.Tensor:
        h = self.norm(z_t).to(dtype=self.gate_proj.weight.dtype)
        ffn = self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))
        return z_t.float() + ffn.float()

    def _compute_retain_gate(self, e: torch.Tensor) -> torch.Tensor:
        """Compute per-token retention weight ``g in (0, 1)`` [B, S, 1]."""
        h_n = self.norm(e).to(dtype=self.retain_gate[0].weight.dtype)
        return torch.sigmoid(self.retain_gate(h_n).float() + self.mix_logit.float())

    def _step_entropy_and_halt(self, h_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-token predictive entropy H_t [B, S, 1] and halt prob [B, S, 1]."""
        logits = self.jamo_probe(h_t.to(dtype=self.jamo_probe.weight.dtype)).float()
        probs = F.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs.clamp(min=1e-9))).sum(dim=-1, keepdim=True)
        gate_in = torch.cat([h_t.float(), entropy], dim=-1).to(dtype=self.halt_gate[0].weight.dtype)
        p_halt = torch.sigmoid(self.halt_gate(gate_in).float())
        return entropy, p_halt

    def _probe_log_probs(self, h_tok: torch.Tensor) -> torch.Tensor:
        """Return calibrated log probabilities [B, 256] at last-token slice from state_probe."""
        logits = self.state_probe(h_tok.to(dtype=self.state_probe.weight.dtype)).float() / self.probe_temp
        return F.log_softmax(logits.squeeze(1), dim=-1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.active or self.t_lat <= 0:
            self._t_eff_tensors.clear()
            self._last_avg_t_eff_val = 0.0
            self.last_probe_logits = None
            self.last_train_steps = []
            self.last_retain_gate = None
            self.last_input_hidden = None
            self.last_halt_probs = []
            return hidden_states

        orig_dtype = hidden_states.dtype
        e = hidden_states.float()
        g = self._compute_retain_gate(e)
        t_max = int(self.t_lat)

        if self.training or not self.use_dynamic_halt:
            # Unified exact-step recurrence (identical forward dynamics in train() and eval())
            h_cur = e
            step_states: list[torch.Tensor] = []
            for step in range(t_max):
                z_t = e if step == 0 else ((1.0 - g) * e + g * h_cur)
                h_cur = self._refine_step(z_t)
                if self.training and self.collect_train_steps:
                    step_states.append(h_cur)

            if self.training and self.collect_train_steps and step_states:
                pick = (
                    min(len(step_states) - 1, max(0, int(self.return_step_idx) - 1))
                    if self.return_step_idx is not None
                    else (len(step_states) - 1)
                )
                out_h = step_states[pick]
                self.last_input_hidden = e.detach()
                self.last_retain_gate = g
                self.last_train_steps = step_states
                self.last_probe_logits = self.state_probe(
                    out_h.to(dtype=self.state_probe.weight.dtype)
                ).float()
                self._t_eff_tensors.clear()
                self._last_avg_t_eff_val = float(pick + 1)
            else:
                out_h = h_cur
                self.last_input_hidden = None
                self.last_retain_gate = None
                self.last_train_steps = []
                self.last_probe_logits = (
                    self.state_probe(out_h.to(dtype=self.state_probe.weight.dtype)).float()
                    if self.training
                    else None
                )
                self._t_eff_tensors.clear()
                self._last_avg_t_eff_val = float(t_max)

            return out_h.to(dtype=orig_dtype)

        # Inference dynamic early-exit: Inter-Step KL Divergence D_KL(p_t || p_{t-1}) < eps_kl (zero-sync hot path)
        self.last_probe_logits = None
        self.last_train_steps = []
        self.last_retain_gate = None
        self.last_input_hidden = None
        with torch.no_grad():
            bsz = e.shape[0]
            h_cur = e
            if self.use_kl_halt:
                log_p_prev = self._probe_log_probs(e[:, -1:, :])
                active_mask = torch.ones((bsz,), dtype=torch.bool, device=e.device)
                steps_per_item = torch.zeros((bsz,), dtype=torch.float32, device=e.device)
                step_kl_tensors: list[torch.Tensor] | None = [] if self._collect_kl_trace else None

                for step in range(t_max):
                    z_t = e if step == 0 else ((1.0 - g) * e + g * h_cur)
                    h_new = self._refine_step(z_t)
                    h_cur = torch.where(active_mask.view(bsz, 1, 1), h_new, h_cur)
                    steps_per_item = steps_per_item + active_mask.float()

                    log_p_cur = self._probe_log_probs(h_cur[:, -1:, :])
                    p_cur = log_p_cur.exp()
                    kl_vals = (p_cur * (log_p_cur - log_p_prev)).sum(dim=-1).clamp(min=0.0)
                    if step_kl_tensors is not None:
                        step_kl_tensors.append(kl_vals)

                    log_p_prev = log_p_cur
                    active_mask = active_mask & (kl_vals >= self.eps_kl)
                    if step < t_max - 1 and not bool(active_mask.any().item()):
                        break

                if step_kl_tensors:
                    stacked = torch.stack(step_kl_tensors, dim=1).detach().cpu().tolist()
                    self._kl_trace.extend(stacked)

                self._t_eff_tensors.append(steps_per_item.mean().detach())
                return h_cur.to(dtype=orig_dtype)

            # Legacy entropy/halt-gate path
            steps_used = 0
            halt_log = []
            ent_val = 0.0
            for step in range(t_max):
                z_t = e if step == 0 else ((1.0 - g) * e + g * h_cur)
                h_cur = self._refine_step(z_t)
                steps_used += 1
                ent, p_halt = self._step_entropy_and_halt(h_cur[:, -1:, :])
                ent_val = float(ent.mean().item())
                p_val = float(p_halt.mean().item())
                halt_log.append(p_val)
                if ent_val < self.tau_halt or p_val > 0.65:
                    break
            self._t_eff_tensors.clear()
            self._last_avg_t_eff_val = float(steps_used)
            self.last_mean_entropy = ent_val
            self.last_halt_probs = halt_log
            self._t_eff_log.append(float(steps_used))
            return h_cur.to(dtype=orig_dtype)


def attach_recurrent_hook(
    model: nn.Module,
    rec_block: RecurrentLatentBlock,
    layer_idx: int | None = None,
) -> torch.utils.hooks.RemovableHandle:
    """Attach RecurrentLatentBlock after the middle decoder layer cleanly."""
    layers = get_decoder_layers(model)
    target_idx = (len(layers) // 2) if layer_idx is None else int(layer_idx)
    target_layer = layers[target_idx]

    def _hook(_mod: nn.Module, _inp: tuple, out: torch.Tensor | tuple) -> torch.Tensor | tuple:
        if isinstance(out, tuple):
            h_new = rec_block(out[0])
            return (h_new,) + out[1:]
        return rec_block(out)

    return target_layer.register_forward_hook(_hook)


@contextmanager
def recurrent_config(
    rec_block: RecurrentLatentBlock | None,
    t_lat: int = 1,
    active: bool = True,
    use_dynamic_halt: bool = True,
    eps_kl: float | None = None,
) -> Iterator[None]:
    """Temporarily configure recurrent steps during evaluation/rollouts."""
    if rec_block is None:
        yield
        return
    prev = (rec_block.t_lat, rec_block.active, rec_block.use_dynamic_halt, rec_block.eps_kl)
    rec_block.t_lat = int(t_lat)
    rec_block.active = bool(active)
    rec_block.use_dynamic_halt = bool(use_dynamic_halt)
    if eps_kl is not None:
        rec_block.eps_kl = float(eps_kl)
    try:
        yield
    finally:
        rec_block.t_lat, rec_block.active, rec_block.use_dynamic_halt, rec_block.eps_kl = prev

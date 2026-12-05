"""Zero-overhead Hidden-State Reward Model (0-ms HSRM) collector and probe."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LogitsProcessor


DEFAULT_HSRM_LAYERS: tuple[int, int, int] = (15, 23, 31)


def find_qwen_decoder_layers(
    model: nn.Module,
    expected_hidden_size: int | None = None,
) -> tuple[nn.ModuleList, int]:
    """Locate text decoder ModuleList dynamically across Peft/VLM wrappers."""
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    hidden_size = int(getattr(text_cfg, "hidden_size", expected_hidden_size or 2560))

    candidates: list[tuple[int, str, nn.ModuleList]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 16:
            low = name.lower()
            if "vision" in low or "visual" in low:
                continue
            candidates.append((len(mod), name, mod))

    if not candidates:
        raise RuntimeError("Could not locate decoder ModuleList with >= 16 layers")

    # Prefer ModuleList ending in '.layers' with expected depth (32 for Qwen3.5-4B)
    candidates.sort(key=lambda x: (1 if x[1].endswith("layers") else 0, x[0]), reverse=True)
    return candidates[0][2], hidden_size


class RichLogprobCollector(LogitsProcessor):
    """Collect per-step [top1_logp, margin, entropy] on GPU with zero CPU sync per token."""

    def __init__(self, batch_size: int, max_steps: int, device: torch.device | str) -> None:
        self.batch_size = int(batch_size)
        self.max_steps = int(max_steps)
        self.device = torch.device(device)
        # [top1_logp, top1_minus_top2, entropy]
        self.stats = torch.zeros((self.batch_size, self.max_steps, 3), dtype=torch.float32, device=self.device)
        self.step = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.step < self.max_steps:
            with torch.no_grad():
                logits = scores.float()
                log_probs = F.log_softmax(logits, dim=-1)
                probs = log_probs.exp()
                top2_lp, _ = torch.topk(log_probs, k=2, dim=-1)
                top1_lp = top2_lp[:, 0]
                margin = top2_lp[:, 0] - top2_lp[:, 1]
                entropy = -(probs * log_probs).sum(dim=-1)
                self.stats[: logits.shape[0], self.step, 0] = top1_lp
                self.stats[: logits.shape[0], self.step, 1] = margin
                self.stats[: logits.shape[0], self.step, 2] = entropy
        self.step += 1
        return scores


class ZeroOverheadHSRMCollector:
    """Forward hook collector capturing (L/2, 3L/4, L) hidden states in preallocated GPU buffer."""

    def __init__(
        self,
        model: nn.Module,
        batch_size: int,
        max_steps: int,
        layer_indices: tuple[int, ...] = DEFAULT_HSRM_LAYERS,
        device: torch.device | str = "cuda",
    ) -> None:
        self.layers, self.hidden_size = find_qwen_decoder_layers(model)
        n_layers = len(self.layers)
        self.layer_indices = tuple(int(idx if idx >= 0 else n_layers + idx) for idx in layer_indices)
        for idx in self.layer_indices:
            if not (0 <= idx < n_layers):
                raise ValueError(f"Layer index {idx} out of range for {n_layers} decoder layers")

        self.batch_size = int(batch_size)
        self.max_steps = int(max_steps)
        self.device = torch.device(device)
        self.buffer = torch.zeros(
            (self.batch_size, self.max_steps, len(self.layer_indices), self.hidden_size),
            dtype=torch.float16,
            device=self.device,
        )
        self._step = 0
        self._handles: list[Any] = []

    def _make_hook(self, slot: int):
        def hook(_mod: nn.Module, _inp: Any, output: Any) -> None:
            hs = output[0] if isinstance(output, (tuple, list)) else output
            if not torch.is_tensor(hs) or hs.ndim != 3 or hs.shape[-1] != self.hidden_size:
                return
            if slot == 0:
                cur_step = self._step
                self._step += 1
            else:
                cur_step = self._step - 1
            if 0 <= cur_step < self.max_steps:
                bsz = min(int(hs.shape[0]), self.batch_size)
                last_vec = hs[:bsz, -1, :].detach().to(device=self.device, dtype=torch.float16)
                self.buffer[:bsz, cur_step, slot, :].copy_(last_vec)

        return hook

    def __enter__(self) -> "ZeroOverheadHSRMCollector":
        self._step = 0
        self.buffer.zero_()
        self._handles = []
        for slot, layer_idx in enumerate(self.layer_indices):
            handle = self.layers[layer_idx].register_forward_hook(self._make_hook(slot))
            self._handles.append(handle)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles = []

    def extract_sample_states(
        self,
        batch_idx: int,
        gen_ids: list[int],
        id_z_end: int,
        eos_ids: set[int] | None = None,
    ) -> torch.Tensor:
        """Extract 4 anchored multi-layer states (4, num_layers, hidden_size) in fp16."""
        n_steps = min(self._step, self.max_steps)
        n_layers = len(self.layer_indices)
        if n_steps <= 0:
            return torch.zeros((4, n_layers, self.hidden_size), dtype=torch.float16, device=self.device)

        eos_set = eos_ids or set()
        effective_len = len(gen_ids)
        for idx, tid in enumerate(gen_ids):
            if tid in eos_set:
                effective_len = idx + 1
                break
        max_valid_step = min(max(0, effective_len - 1), n_steps - 1)

        # Step 0 holds prompt-end hidden state (used to predict gen_ids[0]).
        # Forward step k+1 holds hidden state of gen_ids[k].
        h_prompt = self.buffer[batch_idx, 0]

        z_end_pos = None
        for idx, tid in enumerate(gen_ids[:effective_len]):
            if tid == id_z_end:
                z_end_pos = idx
                break

        if z_end_pos is not None:
            z_end_step = min(z_end_pos + 1, max_valid_step)
        else:
            z_end_step = 0
        h_z_end = self.buffer[batch_idx, z_end_step]

        ans_start = (z_end_pos + 2) if z_end_pos is not None else 1
        # Exclude trailing EOS hidden-input step if > 1 answer token exists
        ans_end = max_valid_step
        if ans_start <= ans_end:
            h_ans_mean = self.buffer[batch_idx, ans_start : ans_end + 1].float().mean(dim=0).to(torch.float16)
        else:
            h_ans_mean = self.buffer[batch_idx, max_valid_step]

        h_last = self.buffer[batch_idx, max_valid_step]
        return torch.stack([h_prompt, h_z_end, h_ans_mean, h_last], dim=0)


def _safe_mean(vals: list[float], default: float = 0.0) -> float:
    return float(sum(vals) / len(vals)) if vals else default


def _safe_std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    mu = sum(vals) / len(vals)
    return float(math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)))


def _cos_mean(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    sim = F.cosine_similarity(af, bf, dim=-1)
    return float(sim.mean().item())


def _drift_mean(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float()
    bf = b.float()
    diff = torch.linalg.vector_norm(bf - af, dim=-1)
    base = torch.linalg.vector_norm(af, dim=-1).clamp_min(1e-5)
    return float((diff / base).mean().item())


def extract_scalar_features(
    token_stats: torch.Tensor,
    gen_ids: list[int],
    id_z_end: int,
    eos_ids: set[int] | None,
    z_tok_count: int,
    ans_tok_count: int,
    n_steps: int,
    sympy_ok: int,
    sympy_fail: int,
    answer_consistency: float,
    has_z_end: bool,
    has_empty_ans: bool,
    sample_states: torch.Tensor,
    n_hyp: int = 0,
    det_parity_ok: bool = True,
) -> list[float]:
    """Build deterministic 24-dim feature vector combining token uncertainty, SymPy, Evidentiality, and hidden geometry."""
    eos_set = eos_ids or set()
    effective_len = len(gen_ids)
    for idx, tid in enumerate(gen_ids):
        if tid in eos_set:
            effective_len = idx + 1
            break

    z_end_pos = None
    for idx, tid in enumerate(gen_ids[:effective_len]):
        if tid == id_z_end:
            z_end_pos = idx
            break

    max_row = min(effective_len, int(token_stats.shape[0]))
    arr = token_stats[:max_row].detach().cpu().tolist() if max_row > 0 else []

    if z_end_pos is not None:
        z_rows = arr[: min(z_end_pos + 1, len(arr))]
        ans_rows = arr[min(z_end_pos + 1, len(arr)) :]
    else:
        z_rows = []
        ans_rows = arr

    ans_lps = [float(r[0]) for r in ans_rows]
    ans_mgs = [float(r[1]) for r in ans_rows]
    ans_ents = [float(r[2]) for r in ans_rows]

    z_lps = [float(r[0]) for r in z_rows]
    z_mgs = [float(r[1]) for r in z_rows]
    z_ents = [float(r[2]) for r in z_rows]

    total_sympy = max(1, sympy_ok + sympy_fail)
    sympy_ok_ratio = float(sympy_ok / total_sympy) if (sympy_ok + sympy_fail) > 0 else 0.0
    sympy_fail_ratio = float(sympy_fail / total_sympy) if (sympy_ok + sympy_fail) > 0 else 0.0

    cos_p_z = _cos_mean(sample_states[0], sample_states[1])
    drift_z_l = _drift_mean(sample_states[1], sample_states[3])
    n_hyp_ratio = float(n_hyp / max(1, n_steps)) if n_steps > 0 else 1.0

    feats = [
        _safe_mean(ans_lps, -2.0),                 # 0
        min(ans_lps) if ans_lps else -5.0,         # 1
        _safe_std(ans_lps),                        # 2
        _safe_mean(ans_mgs, 0.0),                  # 3
        min(ans_mgs) if ans_mgs else 0.0,          # 4
        _safe_mean(ans_ents, 2.0),                 # 5
        max(ans_ents) if ans_ents else 5.0,        # 6
        _safe_mean(z_lps, -2.0),                   # 7
        min(z_lps) if z_lps else -5.0,             # 8
        _safe_mean(z_mgs, 0.0),                    # 9
        _safe_mean(z_ents, 2.0),                   # 10
        max(z_ents) if z_ents else 5.0,            # 11
        float(z_tok_count) / 48.0,                 # 12
        float(ans_tok_count) / 256.0,              # 13
        float(n_steps) / 16.0,                     # 14
        sympy_ok_ratio,                            # 15
        sympy_fail_ratio,                          # 16
        float(answer_consistency),                 # 17
        1.0 if has_z_end else 0.0,                 # 18
        1.0 if has_empty_ans else 0.0,             # 19
        cos_p_z,                                   # 20
        drift_z_l,                                 # 21
        n_hyp_ratio,                               # 22
        1.0 if det_parity_ok else 0.0,             # 23
    ]
    return [0.0 if not math.isfinite(x) else float(x) for x in feats]


SCALAR_FEATURE_DIM = 24


class HSRMProbe(nn.Module):
    """Lightweight (< 0.4M params) 0-ms verifier over anchored hidden states + token uncertainty."""

    def __init__(
        self,
        hidden_size: int = 2560,
        num_layers: int = 3,
        proj_dim: int = 16,
        scalar_dim: int = SCALAR_FEATURE_DIM,
        mode: Literal["full", "hidden_only", "scalar_only"] = "full",
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.proj_dim = int(proj_dim)
        self.scalar_dim = int(scalar_dim)
        self.mode = mode

        self.in_dropout = nn.Dropout(dropout)
        self.layer_norms = nn.ModuleList([nn.LayerNorm(self.hidden_size) for _ in range(self.num_layers)])
        self.layer_projs = nn.ModuleList([nn.Linear(self.hidden_size, self.proj_dim) for _ in range(self.num_layers)])
        self.register_buffer("scalar_mean", torch.zeros(self.scalar_dim))
        self.register_buffer("scalar_std", torch.ones(self.scalar_dim))
        self.register_buffer("temperature", torch.tensor(1.0))

        # 4 positions (prompt, z_end, ans_mean, ans_last) + 2 contrast diffs (z_end-prompt, ans_last-z_end) + 9 cos/drift
        hidden_feat_dim = 6 * self.num_layers * self.proj_dim + 3 * self.num_layers
        if mode == "full":
            in_dim = hidden_feat_dim + self.scalar_dim
        elif mode == "hidden_only":
            in_dim = hidden_feat_dim
        elif mode == "scalar_only":
            in_dim = self.scalar_dim
        else:
            raise ValueError(f"Unsupported HSRMProbe mode: {mode}")

        self.scalar_skip = nn.Linear(self.scalar_dim, 1) if mode != "hidden_only" else None
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_scalar_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.scalar_mean.copy_(mean.detach().to(self.scalar_mean.device, dtype=torch.float32))
        self.scalar_std.copy_(std.detach().clamp_min(1e-4).to(self.scalar_std.device, dtype=torch.float32))

    def _encode_hidden(self, states: torch.Tensor) -> torch.Tensor:
        # states: (B, 4, L, D)
        bsz = states.shape[0]
        x = states.float()
        per_layer = []
        for l_idx in range(self.num_layers):
            xl = self.in_dropout(self.layer_norms[l_idx](x[:, :, l_idx, :]))
            pl = self.layer_projs[l_idx](xl)  # (B, 4, proj_dim)
            per_layer.append(pl)
        proj = torch.stack(per_layer, dim=2)  # (B, 4, L, proj_dim)

        pos_flat = proj.reshape(bsz, 4 * self.num_layers * self.proj_dim)
        diff_pz = (proj[:, 1] - proj[:, 0]).reshape(bsz, self.num_layers * self.proj_dim)
        diff_zl = (proj[:, 3] - proj[:, 1]).reshape(bsz, self.num_layers * self.proj_dim)

        cos_pz = F.cosine_similarity(x[:, 0], x[:, 1], dim=-1)
        cos_zl = F.cosine_similarity(x[:, 1], x[:, 3], dim=-1)
        cos_pl = F.cosine_similarity(x[:, 0], x[:, 3], dim=-1)
        return torch.cat([pos_flat, diff_pz, diff_zl, cos_pz, cos_zl, cos_pl], dim=-1)

    def forward_logits(self, states: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        if self.mode == "hidden_only":
            return self.mlp(self._encode_hidden(states)).squeeze(-1)
        s_feat = (scalars.float() - self.scalar_mean) / self.scalar_std
        if self.mode == "scalar_only":
            feat = s_feat
        else:
            feat = torch.cat([self._encode_hidden(states), s_feat], dim=-1)
        out = self.mlp(feat).squeeze(-1)
        if self.scalar_skip is not None:
            out = out + 0.5 * self.scalar_skip(s_feat).squeeze(-1)
        return out

    def predict_proba(self, states: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        logits = self.forward_logits(states, scalars) / self.temperature.clamp(0.2, 5.0)
        return torch.sigmoid(logits)


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact Mann-Whitney U ROC-AUC without requiring sklearn runtime dependency."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    n = len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(ranks[y == 1].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    best_t = 1.0
    best_nll = float("inf")
    y = labels.float()
    for t in np.linspace(0.4, 2.5, 43):
        loss = float(F.binary_cross_entropy_with_logits(logits / float(t), y).item())
        if loss < best_nll:
            best_nll = loss
            best_t = float(t)
    return best_t


@dataclass
class HSRMCVResult:
    mode: str
    param_count: int
    proj_dim: int
    cv_oof_auroc: float
    cv_gsm_oof_auroc: float
    val_auroc_overall: float
    val_auroc_gsm8k: float
    val_auroc_math500: float
    val_auroc_vr: float
    val_ece: float
    ensemble_state_dicts: list[dict[str, Any]]
    val_probs: list[float]


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(y_prob, dtype=np.float64)
    if len(y) == 0:
        return 0.0
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if mask.any():
            ece += (float(mask.sum()) / len(y)) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


def _train_single_fold(
    tr_states: torch.Tensor,
    tr_scalars: torch.Tensor,
    tr_labels: torch.Tensor,
    va_states: torch.Tensor,
    va_scalars: torch.Tensor,
    va_labels: torch.Tensor,
    mode: Literal["full", "hidden_only", "scalar_only"],
    seed: int,
    device: torch.device,
    proj_dim: int = 16,
    dropout: float = 0.25,
    epochs: int = 45,
    batch_size: int = 64,
    lr: float = 8e-4,
    weight_decay: float = 0.05,
) -> tuple[HSRMProbe, np.ndarray]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    probe = HSRMProbe(
        hidden_size=int(tr_states.shape[-1]),
        num_layers=int(tr_states.shape[2]),
        proj_dim=proj_dim,
        mode=mode,
        dropout=dropout,
    ).to(device)

    mean = tr_scalars.float().mean(dim=0)
    std = tr_scalars.float().std(dim=0).clamp_min(1e-4)
    probe.set_scalar_stats(mean, std)

    pos_cnt = max(1.0, float((tr_labels == 1).sum().item()))
    neg_cnt = max(1.0, float((tr_labels == 0).sum().item()))
    # Balanced mild reweighting when dataset is skewed
    pos_weight = torch.tensor([min(3.0, max(0.35, neg_cnt / pos_cnt))], device=device, dtype=torch.float32)

    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1e9
    best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

    n_tr = int(tr_states.shape[0])
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for epoch in range(epochs):
        probe.train()
        perm = torch.randperm(n_tr, generator=gen)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            sb = tr_states[idx].to(device)
            sc = tr_scalars[idx].to(device)
            yb = tr_labels[idx].to(device).float()
            # Mild label smoothing (0.03) prevents overconfident collapse
            yb_smooth = yb * 0.94 + 0.03
            logits = probe.forward_logits(sb, sc)
            loss = F.binary_cross_entropy_with_logits(logits, yb_smooth, pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            opt.step()
        sched.step()

        probe.eval()
        with torch.no_grad():
            va_logits = probe.forward_logits(va_states.to(device), va_scalars.to(device))
            va_probs = torch.sigmoid(va_logits).cpu().numpy()
            va_bce = float(F.binary_cross_entropy_with_logits(va_logits.cpu(), va_labels.cpu().float()).item())
        auc = compute_roc_auc(va_labels.cpu().numpy(), va_probs)
        score = auc - 0.05 * va_bce
        if epoch >= 3 and score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

    probe.load_state_dict(best_state)
    probe.eval()
    with torch.no_grad():
        va_logits = probe.forward_logits(va_states.to(device), va_scalars.to(device)).cpu()
    best_t = _fit_temperature(va_logits, va_labels.cpu())
    probe.temperature.fill_(best_t)
    with torch.no_grad():
        final_probs = probe.predict_proba(va_states.to(device), va_scalars.to(device)).cpu().numpy()
    return probe, final_probs


def train_hsrm_5fold_cv(
    train_states: torch.Tensor,
    train_scalars: torch.Tensor,
    train_labels: torch.Tensor,
    train_domains: list[str],
    val_states: torch.Tensor,
    val_scalars: torch.Tensor,
    val_labels: torch.Tensor,
    val_domains: list[str],
    mode: Literal["full", "hidden_only", "scalar_only"] = "full",
    n_folds: int = 5,
    seed: int = 2026,
    device: str | torch.device = "cuda",
) -> HSRMCVResult:
    """Train stratified 5-fold CV HSRM ensemble strictly on train split, evaluate on Disjoint Val."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    n = len(train_labels)
    y_np = train_labels.cpu().numpy()

    # Stratified fold assignment per (domain, label)
    rng = np.random.default_rng(seed)
    fold_ids = np.zeros(n, dtype=np.int64)
    strata: dict[tuple[str, int], list[int]] = {}
    for idx in range(n):
        strata.setdefault((str(train_domains[idx]), int(y_np[idx])), []).append(idx)
    for idxs in strata.values():
        arr = np.array(idxs, dtype=np.int64)
        rng.shuffle(arr)
        for pos, item_idx in enumerate(arr):
            fold_ids[item_idx] = pos % n_folds

    def _run_cv_cfg(proj_dim: int, dropout: float, weight_decay: float) -> tuple[float, HSRMCVResult]:
        oof_probs = np.zeros(n, dtype=np.float64)
        val_fold_probs = np.zeros((n_folds, len(val_labels)), dtype=np.float64)
        state_dicts: list[dict[str, Any]] = []
        param_count = 0

        for f in range(n_folds):
            va_mask = fold_ids == f
            tr_mask = ~va_mask
            tr_idx = torch.as_tensor(np.where(tr_mask)[0], dtype=torch.long)
            va_idx = torch.as_tensor(np.where(va_mask)[0], dtype=torch.long)

            probe, fold_oof = _train_single_fold(
                train_states[tr_idx],
                train_scalars[tr_idx],
                train_labels[tr_idx],
                train_states[va_idx],
                train_scalars[va_idx],
                train_labels[va_idx],
                mode=mode,
                seed=seed + f * 37,
                device=dev,
                proj_dim=proj_dim,
                dropout=dropout,
                weight_decay=weight_decay,
            )
            param_count = probe.count_trainable_parameters()
            oof_probs[va_mask] = fold_oof
            state_dicts.append({k: v.detach().cpu() for k, v in probe.state_dict().items()})

            with torch.no_grad():
                vp = probe.predict_proba(val_states.to(dev), val_scalars.to(dev)).cpu().numpy()
            val_fold_probs[f] = vp

        val_probs = val_fold_probs.mean(axis=0)
        val_y = val_labels.cpu().numpy()

        gsm_tr_mask = np.array([d == "gsm8k" for d in train_domains])
        gsm_va_mask = np.array([d == "gsm8k" for d in val_domains])
        math_va_mask = np.array([d == "math500" for d in val_domains])
        vr_va_mask = np.array([d in ("vr", "verifiable_reasoning") for d in val_domains])

        oof_auc = compute_roc_auc(y_np, oof_probs)
        cv_res = HSRMCVResult(
            mode=mode,
            param_count=param_count,
            proj_dim=proj_dim,
            cv_oof_auroc=oof_auc,
            cv_gsm_oof_auroc=compute_roc_auc(y_np[gsm_tr_mask], oof_probs[gsm_tr_mask]) if gsm_tr_mask.any() else 0.5,
            val_auroc_overall=compute_roc_auc(val_y, val_probs),
            val_auroc_gsm8k=compute_roc_auc(val_y[gsm_va_mask], val_probs[gsm_va_mask]) if gsm_va_mask.any() else 0.5,
            val_auroc_math500=compute_roc_auc(val_y[math_va_mask], val_probs[math_va_mask]) if math_va_mask.any() else 0.5,
            val_auroc_vr=compute_roc_auc(val_y[vr_va_mask], val_probs[vr_va_mask]) if vr_va_mask.any() else 0.5,
            val_ece=compute_ece(val_y, val_probs),
            ensemble_state_dicts=state_dicts,
            val_probs=val_probs.tolist(),
        )
        return oof_auc, cv_res

    # Strictly select regularization & bottleneck strictly by 5-fold train OOF AUROC (zero Val peeking)
    if mode == "full" and n >= 150:
        best_oof = -1.0
        best_res: HSRMCVResult | None = None
        for pdim in (16, 32):
            for dp in (0.25, 0.40):
                for wd in (0.02, 0.08, 0.20):
                    oof_auc, res = _run_cv_cfg(pdim, dp, wd)
                    if oof_auc > best_oof:
                        best_oof = oof_auc
                        best_res = res
        assert best_res is not None
        return best_res

    _, single_res = _run_cv_cfg(proj_dim=16, dropout=0.25, weight_decay=0.05)
    return single_res


class BatchedHSRMEnsemble(nn.Module):
    """Single-kernel vectorized K-fold HSRM ensemble eliminating Python dispatch overhead (< 0.3ms at B=1)."""

    def __init__(
        self,
        num_folds: int,
        hidden_size: int,
        num_layers: int,
        proj_dim: int,
        scalar_dim: int,
        mode: Literal["full", "hidden_only", "scalar_only"],
        mlp_in_dim: int,
    ) -> None:
        super().__init__()
        self.num_folds = int(num_folds)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.proj_dim = int(proj_dim)
        self.scalar_dim = int(scalar_dim)
        self.mode = mode
        k = self.num_folds

        # Folded LayerNorm scale * Linear proj weight: (K, L, D, C) and folded bias (K, L, C)
        self.register_buffer("eff_proj_w", torch.zeros((k, num_layers, hidden_size, proj_dim), dtype=torch.float32))
        self.register_buffer("eff_proj_b", torch.zeros((k, num_layers, proj_dim), dtype=torch.float32))
        self.register_buffer("scalar_mean", torch.zeros((k, scalar_dim), dtype=torch.float32))
        self.register_buffer("scalar_std", torch.ones((k, scalar_dim), dtype=torch.float32))
        self.register_buffer("skip_w", torch.zeros((k, scalar_dim, 1), dtype=torch.float32))
        self.register_buffer("skip_b", torch.zeros((k, 1), dtype=torch.float32))

        self.register_buffer("w1", torch.zeros((k, mlp_in_dim, 128), dtype=torch.float32))
        self.register_buffer("b1", torch.zeros((k, 128), dtype=torch.float32))
        self.register_buffer("ln1_w", torch.ones((k, 128), dtype=torch.float32))
        self.register_buffer("ln1_b", torch.zeros((k, 128), dtype=torch.float32))

        self.register_buffer("w2", torch.zeros((k, 128, 64), dtype=torch.float32))
        self.register_buffer("b2", torch.zeros((k, 64), dtype=torch.float32))
        self.register_buffer("ln2_w", torch.ones((k, 64), dtype=torch.float32))
        self.register_buffer("ln2_b", torch.zeros((k, 64), dtype=torch.float32))

        self.register_buffer("w3", torch.zeros((k, 64, 1), dtype=torch.float32))
        self.register_buffer("b3", torch.zeros((k, 1), dtype=torch.float32))
        self.register_buffer("temperature", torch.ones((k, 1), dtype=torch.float32))
        self._graphs: dict[tuple[int, str], tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_probes(cls, probes: list[HSRMProbe]) -> "BatchedHSRMEnsemble":
        if not probes:
            raise ValueError("probes list must be non-empty")
        p0 = probes[0]
        mlp_in_dim = int(p0.mlp[0].in_features)
        ens = cls(
            num_folds=len(probes),
            hidden_size=p0.hidden_size,
            num_layers=p0.num_layers,
            proj_dim=p0.proj_dim,
            scalar_dim=p0.scalar_dim,
            mode=p0.mode,
            mlp_in_dim=mlp_in_dim,
        )
        dev = next(p0.parameters()).device
        ens = ens.to(dev)
        with torch.no_grad():
            for k_idx, pr in enumerate(probes):
                for l_idx in range(p0.num_layers):
                    ln_w = pr.layer_norms[l_idx].weight.detach().float()
                    ln_b = pr.layer_norms[l_idx].bias.detach().float()
                    pw_t = pr.layer_projs[l_idx].weight.detach().float().t()  # (D, C)
                    pb = pr.layer_projs[l_idx].bias.detach().float()
                    ens.eff_proj_w[k_idx, l_idx].copy_(ln_w.unsqueeze(-1) * pw_t)
                    ens.eff_proj_b[k_idx, l_idx].copy_(ln_b @ pw_t + pb)
                ens.scalar_mean[k_idx].copy_(pr.scalar_mean.detach().float())
                ens.scalar_std[k_idx].copy_(pr.scalar_std.detach().float())
                if pr.scalar_skip is not None:
                    ens.skip_w[k_idx].copy_(pr.scalar_skip.weight.detach().float().t())
                    ens.skip_b[k_idx].copy_(pr.scalar_skip.bias.detach().float())
                ens.w1[k_idx].copy_(pr.mlp[0].weight.detach().float().t())
                ens.b1[k_idx].copy_(pr.mlp[0].bias.detach().float())
                ens.ln1_w[k_idx].copy_(pr.mlp[1].weight.detach().float())
                ens.ln1_b[k_idx].copy_(pr.mlp[1].bias.detach().float())
                ens.w2[k_idx].copy_(pr.mlp[4].weight.detach().float().t())
                ens.b2[k_idx].copy_(pr.mlp[4].bias.detach().float())
                ens.ln2_w[k_idx].copy_(pr.mlp[5].weight.detach().float())
                ens.ln2_b[k_idx].copy_(pr.mlp[5].bias.detach().float())
                ens.w3[k_idx].copy_(pr.mlp[8].weight.detach().float().t())
                ens.b3[k_idx].copy_(pr.mlp[8].bias.detach().float())
                ens.temperature[k_idx].fill_(float(pr.temperature.detach().clamp(0.2, 5.0).item()))
        ens.eval()
        return ens

    def forward(self, states: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        bsz = int(states.shape[0])
        k = self.num_folds
        parts: list[torch.Tensor] = []

        if self.mode != "scalar_only":
            x = states.float()  # (B, 4, L, D)
            mu = x.mean(dim=-1, keepdim=True)
            inv_std = torch.rsqrt(((x - mu) ** 2).mean(dim=-1, keepdim=True) + 1e-5)
            x_norm = (x - mu) * inv_std
            proj = torch.einsum("bpld,kldc->kbplc", x_norm, self.eff_proj_w) + self.eff_proj_b[:, None, None, :, :]

            pos_flat = proj.reshape(k, bsz, 4 * self.num_layers * self.proj_dim)
            diff_pz = (proj[:, :, 1] - proj[:, :, 0]).reshape(k, bsz, self.num_layers * self.proj_dim)
            diff_zl = (proj[:, :, 3] - proj[:, :, 1]).reshape(k, bsz, self.num_layers * self.proj_dim)

            cos_pz = F.cosine_similarity(x[:, 0], x[:, 1], dim=-1)
            cos_zl = F.cosine_similarity(x[:, 1], x[:, 3], dim=-1)
            cos_pl = F.cosine_similarity(x[:, 0], x[:, 3], dim=-1)
            cos_cat = torch.cat([cos_pz, cos_zl, cos_pl], dim=-1).unsqueeze(0).expand(k, -1, -1)
            parts.extend([pos_flat, diff_pz, diff_zl, cos_cat])

        s_feat: torch.Tensor | None = None
        if self.mode != "hidden_only":
            s_feat = (scalars.float().unsqueeze(0) - self.scalar_mean.unsqueeze(1)) / self.scalar_std.unsqueeze(1)
            parts.append(s_feat)

        feat = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)  # (K, B, in_dim)

        h = torch.bmm(feat, self.w1) + self.b1.unsqueeze(1)
        m1 = h.mean(dim=-1, keepdim=True)
        h = (h - m1) * torch.rsqrt(((h - m1) ** 2).mean(dim=-1, keepdim=True) + 1e-5) * self.ln1_w.unsqueeze(1) + self.ln1_b.unsqueeze(1)
        h = F.silu(h)

        h = torch.bmm(h, self.w2) + self.b2.unsqueeze(1)
        m2 = h.mean(dim=-1, keepdim=True)
        h = (h - m2) * torch.rsqrt(((h - m2) ** 2).mean(dim=-1, keepdim=True) + 1e-5) * self.ln2_w.unsqueeze(1) + self.ln2_b.unsqueeze(1)
        h = F.silu(h)

        logits = (torch.bmm(h, self.w3) + self.b3.unsqueeze(1)).squeeze(-1)  # (K, B)
        if s_feat is not None:
            skip = (torch.bmm(s_feat, self.skip_w) + self.skip_b.unsqueeze(1)).squeeze(-1)
            logits = logits + 0.5 * skip

        probs = torch.sigmoid(logits / self.temperature)
        return probs.mean(dim=0)

    def forward_fast(self, states: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        """CUDA Graph accelerated inference (exact forward parity, < 0.15ms per sample at B=1)."""
        if not states.is_cuda or torch.is_grad_enabled():
            return self.forward(states, scalars)
        key = (int(states.shape[0]), str(states.dtype))
        entry = self._graphs.get(key)
        if entry is None:
            st_buf = states.contiguous().clone()
            sc_buf = scalars.float().contiguous().clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    _ = self.forward(st_buf, sc_buf)
            torch.cuda.current_stream().wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_buf = self.forward(st_buf, sc_buf)
            self._graphs[key] = (g, st_buf, sc_buf, out_buf)
            entry = self._graphs[key]
        g, st_buf, sc_buf, out_buf = entry
        st_buf.copy_(states)
        sc_buf.copy_(scalars)
        g.replay()
        return out_buf.clone()


def load_hsrm_ensemble(
    checkpoint_path: str,
    device: str | torch.device = "cuda",
) -> tuple[list[HSRMProbe], dict[str, Any]]:
    """Load saved 5-fold HSRM ensemble probes for < 0.5ms inference."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    probes: list[HSRMProbe] = []
    for sd in ckpt["state_dicts"]:
        p = HSRMProbe(
            hidden_size=int(ckpt["hidden_size"]),
            num_layers=int(ckpt["num_layers"]),
            proj_dim=int(ckpt.get("proj_dim", 16)),
            scalar_dim=int(ckpt.get("scalar_dim", SCALAR_FEATURE_DIM)),
            mode=ckpt.get("mode", "full"),
        ).to(dev)
        p.load_state_dict(sd)
        p.eval()
        probes.append(p)
    return probes, ckpt


def score_hsrm_ensemble(
    probes: list[HSRMProbe],
    states: torch.Tensor,
    scalars: torch.Tensor,
    device: str | torch.device = "cuda",
) -> np.ndarray:
    """Run vectorized 5-fold ensemble probability prediction over states (B,4,L,D) and scalars (B,24)."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    ens = BatchedHSRMEnsemble.from_probes(probes).to(dev)
    st = states.to(dev)
    sc = scalars.to(dev)
    with torch.inference_mode():
        mean_p = ens.forward_fast(st, sc)
    return mean_p.detach().cpu().numpy()


def benchmark_hsrm_latency_ms(
    probes: list[HSRMProbe],
    hidden_size: int = 2560,
    num_layers: int = 3,
    device: str | torch.device = "cuda",
    n_iters: int = 200,
    batch_size: int = 1,
) -> float:
    """Measure per-sample forward latency (ms) of CUDA-Graph BatchedHSRMEnsemble (copy + replay)."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    ens = BatchedHSRMEnsemble.from_probes(probes).to(dev)
    st = torch.randn((batch_size, 4, num_layers, hidden_size), dtype=torch.float16, device=dev)
    sc = torch.randn((batch_size, SCALAR_FEATURE_DIM), dtype=torch.float32, device=dev)
    with torch.inference_mode():
        for _ in range(25):
            _ = ens.forward_fast(st, sc)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = ens.forward_fast(st, sc)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
    return float((t1 - t0) * 1000.0 / (n_iters * batch_size))

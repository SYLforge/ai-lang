"""Unified efficiency metrics, Zipf law analysis, 4-way causal audit, and FLOPs accounting."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Callable, Sequence

import numpy as np
import torch

from ai_lang.protocol.sigreg import effective_rank


@dataclass
class FourWayCausalAudit:
    """Mandatory 2026 causal audit metrics for emergent reasoning/communication protocols."""

    clean_acc: float
    ablation_acc: float
    cross_swap_acc: float
    perm_shuffle_acc: float
    ablation_drop: float
    cross_swap_drop: float
    perm_shuffle_drop: float
    pat_control_gap: float | None = None

    def to_dict(self) -> dict[str, float | None]:
        return asdict(self)


def compute_zipf_alpha(code_ids: Sequence[int]) -> float:
    """Fit power-law rank-frequency Zipf exponent alpha via log-log OLS: freq ~ rank^(-alpha).

    Returns 0.0 if fewer than 2 distinct codes are emitted.
    """
    if not code_ids:
        return 0.0
    counts = Counter(int(c) for c in code_ids)
    if len(counts) < 2:
        return 0.0
    freqs = sorted(counts.values(), reverse=True)
    ranks = np.arange(1, len(freqs) + 1, dtype=np.float64)
    log_r = np.log(ranks)
    log_f = np.log(np.asarray(freqs, dtype=np.float64))
    slope, _ = np.polyfit(log_r, log_f, 1)
    return float(max(0.0, -slope))


def compute_geometry_vocab_audit(
    jamo_ids: Sequence[int],
    codebook_size: int,
    hidden_vecs: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute codebook utilization, Shannon entropy, Zipf alpha, and spectral effective rank."""
    n_tot = len(jamo_ids)
    if n_tot == 0:
        out = {
            "codebook_utilization": 0.0,
            "unique_codes": 0.0,
            "shannon_entropy_bits": 0.0,
            "zipf_alpha": 0.0,
            "eRank": 0.0,
        }
    else:
        counts = Counter(int(c) for c in jamo_ids)
        probs = np.asarray(list(counts.values()), dtype=np.float64) / float(n_tot)
        entropy_bits = float(-(probs * np.log2(np.clip(probs, 1e-12, None))).sum())
        uniq = len(counts)
        out = {
            "codebook_utilization": float(uniq) / float(max(1, codebook_size)),
            "unique_codes": float(uniq),
            "shannon_entropy_bits": entropy_bits,
            "zipf_alpha": compute_zipf_alpha(jamo_ids),
            "eRank": 0.0,
        }

    if hidden_vecs is not None and hidden_vecs.numel() > 0:
        flat = hidden_vecs.reshape(-1, hidden_vecs.shape[-1])
        if flat.shape[0] >= 2:
            out["eRank"] = float(effective_rank(flat))
    return out


def compute_efficiency_metrics(
    correct_flags: Sequence[bool],
    token_counts: Sequence[int | float],
    bits_list: Sequence[float],
    latencies_ms: Sequence[float],
    pat_acc: float | None = None,
) -> dict[str, float | None]:
    """Compute mandatory efficiency metrics including retry-adjusted tokens (avg_tokens / acc)."""
    n = max(1, len(correct_flags))
    acc = float(sum(1 for ok in correct_flags if ok)) / float(n)
    avg_tok = float(sum(token_counts)) / float(n)
    avg_bits = float(sum(bits_list)) / float(n)
    avg_lat = float(sum(latencies_ms)) / float(max(1, len(latencies_ms)))
    retry_adj = avg_tok / max(acc, 1e-4)
    return {
        "accuracy": acc,
        "tokens_per_sample": avg_tok,
        "retry_adjusted_tokens": retry_adj,
        "wall_clock_ms": avg_lat,
        "bits_per_sample": avg_bits,
        "pat_control_gap": (acc - pat_acc) if pat_acc is not None else None,
    }


def estimate_train_tflops(active_params: int, total_tokens: int) -> float:
    """Standard 6 * N_active * D_tokens training FLOPs estimate in TFLOPs."""
    return float(6.0 * float(active_params) * float(total_tokens) / 1e12)


def run_four_way_causal_audit(
    eval_fn: Callable[[str], float],
    pat_acc: float | None = None,
) -> FourWayCausalAudit:
    """Execute clean, ablation (K->0), cross_swap, and perm_shuffle evaluations."""
    clean = float(eval_fn("clean"))
    abl = float(eval_fn("ablation"))
    swap = float(eval_fn("cross_swap"))
    shuf = float(eval_fn("perm_shuffle"))
    return FourWayCausalAudit(
        clean_acc=clean,
        ablation_acc=abl,
        cross_swap_acc=swap,
        perm_shuffle_acc=shuf,
        ablation_drop=clean - abl,
        cross_swap_drop=clean - swap,
        perm_shuffle_drop=clean - shuf,
        pat_control_gap=(clean - pat_acc) if pat_acc is not None else None,
    )


def bits_for_text_or_dual_track(
    token_ids: Sequence[int],
    tokenizer: object,
    jamo_start: int = 248100,
    jamo_end: int = 248228,
    bits_per_jamo: float = 7.0,
) -> float:
    """Exact bit accounting: Jamo codes count bits_per_jamo; natural tokens count UTF-8 * 8 bits."""
    total_bits = 0.0
    text_ids: list[int] = []
    for tid in token_ids:
        t = int(tid)
        if 248096 <= t < 248100:
            total_bits += 2.0  # 4 structural marker/register tokens
        elif jamo_start <= t < jamo_end:
            total_bits += bits_per_jamo
        else:
            text_ids.append(t)
    if text_ids:
        decoded = tokenizer.decode(text_ids, skip_special_tokens=True)  # type: ignore[attr-defined]
        total_bits += float(len(decoded.encode("utf-8")) * 8)
    return total_bits

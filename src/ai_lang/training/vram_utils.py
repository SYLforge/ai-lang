"""VRAM safety monitoring, deterministic seeding, and GPU memory reporting."""

from __future__ import annotations

import gc
import random

import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_vram_stats_gb() -> dict[str, float]:
    """Return current and peak allocated/reserved CUDA memory in GiB."""
    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "peak_allocated_gb": 0.0, "reserved_gb": 0.0}
    gib = float(1024 ** 3)
    return {
        "allocated_gb": float(torch.cuda.memory_allocated() / gib),
        "peak_allocated_gb": float(torch.cuda.max_memory_allocated() / gib),
        "reserved_gb": float(torch.cuda.memory_reserved() / gib),
    }


def check_vram_guard(limit_gb: float = 14.5, context: str = "") -> float:
    """Verify peak VRAM stays strictly below ``limit_gb``; raises RuntimeError if breached."""
    stats = get_vram_stats_gb()
    peak = stats["peak_allocated_gb"]
    if peak > limit_gb:
        raise RuntimeError(
            f"VRAM guard breached ({peak:.2f} GiB > {limit_gb:.2f} GiB) during {context}"
        )
    return peak


def clear_cuda_cache() -> None:
    """Release cached GPU memory between models or stages."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

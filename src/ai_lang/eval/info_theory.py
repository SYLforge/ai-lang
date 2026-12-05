"""Information-theoretic, spectral, and linguistic compositionality diagnostics."""

from __future__ import annotations

import numpy as np
import torch
from scipy.stats import spearmanr

from ai_lang.protocol.fsq import FSQ
from ai_lang.protocol.sigreg import effective_rank, isotropy_score


def topographic_similarity(
    meaning_vectors: torch.Tensor,
    message_vectors: torch.Tensor,
    max_samples: int = 256,
) -> float:
    """Compute Topographic Similarity (Spearman correlation of pairwise distances).

    Classic emergent communication metric (Brighton & Kirby, 2006) measuring
    compositionality: whether semantically closer meanings map to closer AI-Lang packets.
    """
    n = min(int(meaning_vectors.shape[0]), int(message_vectors.shape[0]), max_samples)
    if n < 4:
        return 0.0
    m_vec = meaning_vectors[:n].reshape(n, -1).detach().float().cpu()
    z_vec = message_vectors[:n].reshape(n, -1).detach().float().cpu()

    # Cosine distance in meaning space, Euclidean distance in packet space
    m_norm = torch.nn.functional.normalize(m_vec, dim=-1)
    cos_sim = m_norm @ m_norm.T
    d_meaning = (1.0 - cos_sim).numpy()
    d_message = torch.cdist(z_vec, z_vec, p=2).numpy()

    triu = np.triu_indices(n, k=1)
    v1 = d_meaning[triu]
    v2 = d_message[triu]
    if np.std(v1) < 1e-12 or np.std(v2) < 1e-12:
        return 0.0
    corr, _ = spearmanr(v1, v2)
    return float(0.0 if np.isnan(corr) else corr)


def evaluate_protocol_metrics(
    fsq_indices: torch.Tensor,
    codebook_size: int,
    residual_vectors: torch.Tensor | None,
    meaning_vectors: torch.Tensor | None = None,
    accuracy: float = 0.0,
    bits_per_transmission: float = 1.0,
    baseline_nl_bits: float | None = None,
) -> dict[str, float]:
    """Aggregate information-theoretic & geometric diagnostics for a batch of transmissions."""
    cb_stats = FSQ.codebook_stats(fsq_indices, codebook_size)
    metrics: dict[str, float] = {
        "shannon_entropy_bits": cb_stats["entropy_bits"],
        "perplexity": cb_stats["perplexity"],
        "codebook_utilization": cb_stats["utilization"],
        "unique_codes": float(cb_stats["unique_codes"]),
        "bits_per_transmission": float(bits_per_transmission),
        "bits_per_correct_answer": (
            float(bits_per_transmission) / max(accuracy, 1e-4)
        ),
    }
    if baseline_nl_bits is not None and bits_per_transmission > 0:
        metrics["compression_vs_nl"] = float(baseline_nl_bits) / float(bits_per_transmission)

    if residual_vectors is not None and residual_vectors.numel() > 0:
        flat_res = residual_vectors.reshape(-1, residual_vectors.shape[-1])
        metrics["effective_rank"] = effective_rank(flat_res)
        metrics["isotropy"] = isotropy_score(flat_res)
    else:
        metrics["effective_rank"] = 0.0
        metrics["isotropy"] = 0.0

    if meaning_vectors is not None:
        msg_repr = (
            residual_vectors
            if (residual_vectors is not None and residual_vectors.numel() > 0)
            else fsq_indices.float()
        )
        metrics["topographic_similarity"] = topographic_similarity(meaning_vectors, msg_repr)
    else:
        metrics["topographic_similarity"] = 0.0

    return metrics

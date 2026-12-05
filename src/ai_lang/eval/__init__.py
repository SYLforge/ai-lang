"""Evaluation metrics, causal faithfulness audits, and verifiable communication benchmarks."""

from .causal_audit import CausalAuditResult, apply_prefix_intervention, run_causal_audit
from .info_theory import evaluate_protocol_metrics, topographic_similarity
from .tasks import (
    CommExample,
    build_asymmetric_multihop_dataset,
    build_structured_scenario_dataset,
    build_verifiable_reasoning_dataset,
    extract_final_answer,
    load_gsm8k_subset,
    match_answer,
    token_f1_score,
)

__all__ = [
    "CausalAuditResult",
    "apply_prefix_intervention",
    "run_causal_audit",
    "evaluate_protocol_metrics",
    "topographic_similarity",
    "CommExample",
    "build_asymmetric_multihop_dataset",
    "build_structured_scenario_dataset",
    "build_verifiable_reasoning_dataset",
    "extract_final_answer",
    "load_gsm8k_subset",
    "match_answer",
    "token_f1_score",
]

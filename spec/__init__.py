"""Formal AI-Lang Spec v3 package: grammar, parser, validator, firewall, and constrained decoder."""

from spec.validator import (
    ALLOWED_OPS,
    ALLOWED_SPEECH_ACTS,
    EVID_TAGS,
    MAX_STEPS_CEILING,
    AILangV3Packet,
    RegStep,
    SpecV3ConstrainedLogitsProcessor,
    ValidationReport,
    build_repair_envelope,
    extract_packet_from_response,
    lint_tokenizer_hygiene,
    parse_packet,
    select_truncation_index,
    validate_packet,
    verify_reg_step_sympy,
)

__all__ = [
    "ALLOWED_OPS",
    "ALLOWED_SPEECH_ACTS",
    "EVID_TAGS",
    "MAX_STEPS_CEILING",
    "AILangV3Packet",
    "RegStep",
    "SpecV3ConstrainedLogitsProcessor",
    "ValidationReport",
    "build_repair_envelope",
    "extract_packet_from_response",
    "lint_tokenizer_hygiene",
    "parse_packet",
    "select_truncation_index",
    "validate_packet",
    "verify_reg_step_sympy",
]

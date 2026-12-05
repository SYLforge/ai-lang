"""Model wrappers for causal LMs, multimodal text decoders, and text-only LoRA adapters."""

from .backbone import (
    apply_text_lora,
    extract_hidden_states,
    extract_speaker_slots,
    forward_in_turn_ailang,
    forward_with_prefix,
    generate_in_turn_ailang,
    generate_with_prefix,
    get_embed_rms,
    get_text_hidden_size,
    load_causal_lm,
    make_text_lora_config,
)

__all__ = [
    "load_causal_lm",
    "get_text_hidden_size",
    "get_embed_rms",
    "make_text_lora_config",
    "apply_text_lora",
    "extract_speaker_slots",
    "forward_in_turn_ailang",
    "generate_in_turn_ailang",
    "extract_hidden_states",
    "forward_with_prefix",
    "generate_with_prefix",
]

"""Model backbone wrappers supporting 2026 causal LMs & multimodal text decoders
(Qwen3.5, Gemma 4, MiniCPM5, LFM2.5), end-to-end speaker slots, contiguous in-turn
AI-Lang injection, and text-only Dual-LoRA adapters within 15GB VRAM.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
)


def get_text_hidden_size(model: nn.Module) -> int:
    """Resolve text hidden size across both CausalLM and Multimodal configs."""
    cfg = model.config
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        return int(cfg.text_config.hidden_size)
    if hasattr(cfg, "hidden_size"):
        return int(cfg.hidden_size)
    raise AttributeError(f"Cannot resolve text hidden_size from {type(cfg)}")


def get_embed_rms(model: nn.Module) -> float:
    """Measure average RMS norm of the model's token embedding vectors."""
    emb_w = model.get_input_embeddings().weight.detach().float()
    return float(emb_w.pow(2).mean(dim=-1).sqrt().mean().item())


def _is_multimodal_vlm_config(cfg: object) -> bool:
    archs = getattr(cfg, "architectures", None) or []
    return any("ConditionalGeneration" in a for a in archs) or hasattr(cfg, "vision_config")


def load_causal_lm(
    model_id: str,
    dtype: torch.dtype = torch.bfloat16,
    load_in_4bit: bool = False,
    gradient_checkpointing: bool = False,
    device_map: str = "cuda",
) -> tuple[nn.Module, AutoTokenizer]:
    """Load an open-weight HuggingFace model (CausalLM or Multimodal text decoder)."""
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    kwargs: dict = {"trust_remote_code": False, "device_map": device_map}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    else:
        kwargs["dtype"] = dtype

    loader = AutoModelForImageTextToText if _is_multimodal_vlm_config(cfg) else AutoModelForCausalLM
    model = loader.from_pretrained(model_id, **kwargs)
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
    return model, tokenizer


def _reset_stale_rope_deltas(model: nn.Module) -> None:
    """Clear cached ``rope_deltas`` left over from prior ``generate()`` batches.

    Multimodal mRoPE models (e.g., Qwen3.5) store ``self.rope_deltas`` keyed by the
    last batch size. A subsequent ``inputs_embeds`` forward pass with a different batch
    size divides ``new_bsz // rope_deltas.shape[0] == 0`` and crashes in RoPE.
    """
    for mod in model.modules():
        if hasattr(mod, "rope_deltas"):
            mod.rope_deltas = None


def make_text_lora_config(
    model: nn.Module,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
) -> LoraConfig:
    """Create a LoRA config strictly targeting text-decoder projections (never vision/audio)."""
    candidate_suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    matched_targets: list[str] = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        lower_n = name.lower()
        if any(skip in lower_n for skip in ("visual", "vision", "audio", "merger", "connector", "mm_")):
            continue
        if any(name.endswith(f".{suf}") or name == suf for suf in candidate_suffixes):
            matched_targets.append(name)

    if not matched_targets:
        matched_targets = list(candidate_suffixes)

    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=matched_targets,
        task_type="CAUSAL_LM",
    )


def apply_text_lora(
    model: nn.Module,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    adapter_name: str = "default",
) -> nn.Module:
    """Wrap ``model`` with text-only PEFT LoRA adapter."""
    lora_cfg = make_text_lora_config(model, r=r, alpha=alpha, dropout=dropout)
    return get_peft_model(model, lora_cfg, adapter_name=adapter_name)


def extract_speaker_slots(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    slot_embeds: torch.Tensor,
) -> torch.Tensor:
    """Append ``M`` learnable summary slots after left-padded prompt and extract final hidden states.

    Produces a contiguous ``[0..0, 1..1, 1..1]`` mask with zero padding holes so
    Gated DeltaNet and mRoPE models process the slots cleanly with full gradient flow.
    """
    _reset_stale_rope_deltas(model)
    embed_layer = model.get_input_embeddings()
    prompt_embeds = embed_layer(input_ids)
    bsz = prompt_embeds.shape[0]
    m_len = slot_embeds.shape[1]

    if slot_embeds.shape[0] == 1 and bsz > 1:
        slots = slot_embeds.expand(bsz, -1, -1)
    else:
        slots = slot_embeds
    slots = slots.to(dtype=prompt_embeds.dtype, device=prompt_embeds.device)

    inputs_embeds = torch.cat([prompt_embeds, slots], dim=1)
    slot_mask = torch.ones((bsz, m_len), dtype=attention_mask.dtype, device=attention_mask.device)
    full_mask = torch.cat([attention_mask, slot_mask], dim=1)

    outputs = model(
        inputs_embeds=inputs_embeds,
        attention_mask=full_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    return outputs.hidden_states[-1][:, -m_len:, :]


def forward_in_turn_ailang(
    model: nn.Module,
    tok: AutoTokenizer,
    pre_texts: list[str],
    post_texts: list[str],
    target_texts: list[str],
    ailang_embeds: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Splice ``ailang_embeds`` ``[B, M, D]`` contiguously between ``pre`` and ``post``,
    append ``target``, and RIGHT-pad ``[1..1, 0..0]`` with zero padding holes.
    """
    _reset_stale_rope_deltas(model)
    embed_layer = model.get_input_embeddings()
    device = ailang_embeds.device
    emb_dtype = embed_layer.weight.dtype
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pad_embed = embed_layer(torch.tensor([[pad_id]], device=device, dtype=torch.long))[0, 0]

    seqs: list[torch.Tensor] = []
    lbls: list[torch.Tensor] = []
    bsz, m_len, _ = ailang_embeds.shape

    for b in range(bsz):
        pre_ids = tok.encode(pre_texts[b], add_special_tokens=False)
        post_ids = tok.encode(post_texts[b], add_special_tokens=False)
        tgt_ids = tok.encode(target_texts[b], add_special_tokens=False)

        e_pre = embed_layer(torch.tensor(pre_ids, device=device, dtype=torch.long))
        e_post = embed_layer(torch.tensor(post_ids, device=device, dtype=torch.long))
        e_tgt = embed_layer(torch.tensor(tgt_ids, device=device, dtype=torch.long))
        e_ai = ailang_embeds[b].to(dtype=emb_dtype, device=device)

        seq = torch.cat([e_pre, e_ai, e_post, e_tgt], dim=0)
        ignore_n = len(pre_ids) + m_len + len(post_ids)
        lbl = torch.cat(
            [
                torch.full((ignore_n,), -100, device=device, dtype=torch.long),
                torch.tensor(tgt_ids, device=device, dtype=torch.long),
            ],
            dim=0,
        )
        seqs.append(seq)
        lbls.append(lbl)

    max_len = max(s.shape[0] for s in seqs)
    dim = seqs[0].shape[1]
    batch_embeds = pad_embed.view(1, 1, dim).expand(bsz, max_len, dim).clone()
    batch_mask = torch.zeros((bsz, max_len), device=device, dtype=torch.long)
    batch_labels = torch.full((bsz, max_len), -100, device=device, dtype=torch.long)

    for b, (seq, lbl) in enumerate(zip(seqs, lbls)):
        cur_len = seq.shape[0]
        batch_embeds[b, :cur_len] = seq
        batch_mask[b, :cur_len] = 1
        batch_labels[b, :cur_len] = lbl

    outputs = model(
        inputs_embeds=batch_embeds,
        attention_mask=batch_mask,
        labels=batch_labels,
        use_cache=False,
    )
    return outputs.loss, outputs.logits


@torch.no_grad()
def generate_in_turn_ailang(
    model: nn.Module,
    tok: AutoTokenizer,
    pre_texts: list[str],
    post_texts: list[str],
    ailang_embeds: torch.Tensor,
    max_new_tokens: int = 24,
) -> list[str]:
    """Splice ``ailang_embeds`` contiguously between ``pre`` and ``post``,
    LEFT-pad ``[0..0, 1..1]`` cleanly, and generate continuation tokens.
    """
    _reset_stale_rope_deltas(model)
    embed_layer = model.get_input_embeddings()
    device = ailang_embeds.device
    emb_dtype = embed_layer.weight.dtype
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    pad_embed = embed_layer(torch.tensor([[pad_id]], device=device, dtype=torch.long))[0, 0]

    seqs: list[torch.Tensor] = []
    bsz = len(pre_texts)
    for b in range(bsz):
        pre_ids = tok.encode(pre_texts[b], add_special_tokens=False)
        post_ids = tok.encode(post_texts[b], add_special_tokens=False)
        e_pre = embed_layer(torch.tensor(pre_ids, device=device, dtype=torch.long))
        e_post = embed_layer(torch.tensor(post_ids, device=device, dtype=torch.long))
        e_ai = ailang_embeds[b].to(dtype=emb_dtype, device=device)
        seqs.append(torch.cat([e_pre, e_ai, e_post], dim=0))

    max_len = max(s.shape[0] for s in seqs)
    dim = seqs[0].shape[1]
    batch_embeds = pad_embed.view(1, 1, dim).expand(bsz, max_len, dim).clone()
    batch_mask = torch.zeros((bsz, max_len), device=device, dtype=torch.long)

    for b, seq in enumerate(seqs):
        cur_len = seq.shape[0]
        batch_embeds[b, -cur_len:] = seq
        batch_mask[b, -cur_len:] = 1

    gen_ids = model.generate(
        inputs_embeds=batch_embeds,
        attention_mask=batch_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_id,
        eos_token_id=tok.eos_token_id,
        use_cache=True,
    )
    return [tok.decode(seq, skip_special_tokens=True) for seq in gen_ids]


@torch.no_grad()
def extract_hidden_states(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    layer_idx: int = -1,
) -> torch.Tensor:
    """Run forward pass and return text hidden states ``[B, T, D]`` from the specified layer."""
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    return outputs.hidden_states[layer_idx]


def forward_with_prefix(
    model: nn.Module,
    prefix_embeds: torch.Tensor | None,
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    labels: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Run forward pass with optional continuous soft-prefix embeddings ``[B, M, D]``."""
    _reset_stale_rope_deltas(model)
    if prefix_embeds is None or prefix_embeds.shape[1] == 0:
        outputs = model(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            labels=labels,
            use_cache=False,
        )
        return outputs.loss, outputs.logits

    embed_layer = model.get_input_embeddings()
    prompt_embeds = embed_layer(prompt_ids)
    bsz, m_len, _ = prefix_embeds.shape
    prefix_embeds = prefix_embeds.to(dtype=prompt_embeds.dtype, device=prompt_embeds.device)
    inputs_embeds = torch.cat([prefix_embeds, prompt_embeds], dim=1)
    prefix_mask = torch.ones((bsz, m_len), dtype=prompt_mask.dtype, device=prompt_mask.device)
    full_mask = torch.cat([prefix_mask, prompt_mask], dim=1)
    if labels is not None:
        ignore_prefix = torch.full(
            (bsz, m_len), -100, dtype=labels.dtype, device=labels.device
        )
        full_labels = torch.cat([ignore_prefix, labels], dim=1)
    else:
        full_labels = None

    outputs = model(
        inputs_embeds=inputs_embeds,
        attention_mask=full_mask,
        labels=full_labels,
        use_cache=False,
    )
    return outputs.loss, outputs.logits


@torch.no_grad()
def generate_with_prefix(
    model: nn.Module,
    tokenizer: AutoTokenizer,
    prefix_embeds: torch.Tensor | None,
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    max_new_tokens: int = 32,
) -> list[str]:
    """Greedily generate continuation tokens conditioned on optional AI-Lang soft prefix."""
    _reset_stale_rope_deltas(model)
    embed_layer = model.get_input_embeddings()
    prompt_embeds = embed_layer(prompt_ids)

    if prefix_embeds is not None and prefix_embeds.shape[1] > 0:
        bsz, m_len, _ = prefix_embeds.shape
        prefix_embeds = prefix_embeds.to(dtype=prompt_embeds.dtype, device=prompt_embeds.device)
        inputs_embeds = torch.cat([prefix_embeds, prompt_embeds], dim=1)
        prefix_mask = torch.ones((bsz, m_len), dtype=prompt_mask.dtype, device=prompt_mask.device)
        full_mask = torch.cat([prefix_mask, prompt_mask], dim=1)
    else:
        inputs_embeds = prompt_embeds
        full_mask = prompt_mask

    gen_ids = model.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=full_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )
    return [tokenizer.decode(seq, skip_special_tokens=True) for seq in gen_ids]

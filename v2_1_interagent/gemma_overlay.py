"""Gemma-4-E4B-it Dual-Track overlay, CPU PLE offload, text-only OPLoRA (k=16), and chunked FP32 RL."""

from __future__ import annotations

import gc
import math
import re
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig, LogitsProcessor

from v2_hangul.stage3_oplora import (
    audit_oplora_interference,
    extract_oplora_svd_cache,
    folded_oplora_eval,
    install_oplora_projections,
)
from v2_hangul.stage3_sympy_prm import (
    SymPyPRMResult,
    _has_math_op,
    _is_bare_number,
    _is_pure_ident,
    check_equation_sympy,
)
from v2_1_interagent.protocol import COMP_ATOM_COUNT, GEMMA4_DIALECT

GEMMA4_MODEL_ID = "google/gemma-4-E4B-it"
GEMMA4_Z_START = GEMMA4_DIALECT.z_start      # 262100
GEMMA4_Z_END = GEMMA4_DIALECT.z_end          # 262101
GEMMA4_REG = GEMMA4_DIALECT.reg              # 262102
GEMMA4_PAUSE = GEMMA4_DIALECT.pause          # 262103
GEMMA4_OP_BASE = GEMMA4_DIALECT.op_base      # 262104..262119
GEMMA4_ROLE_BASE = GEMMA4_DIALECT.role_base  # 262120..262127
GEMMA4_SOFTCAP = 30.0
GEMMA4_END_OF_TURN_ID = 106  # <turn|>

# Regex strictly matching Gemma-4 text decoder Attention + MLP linear projections (42 * 7 = 294 layers),
# completely excluding vision_tower, audio_tower, embed_tokens_per_layer, and per_layer_model_projection.
GEMMA4_TEXT_LORA_REGEX = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$"
)


class CPUOffloadPLE(nn.Module):
    """Stores frozen Gemma-4 5.64 GB Per-Layer Embeddings in CPU RAM with bit-exact GPU transfer.

    Cuts Gemma-4 4-bit GPU footprint from ~9.3 GB down to ~3.43 GB while matching native GPU
    `embed_tokens_per_layer` output to 0.00e+00 max logit difference.
    """

    def __init__(self, orig_ple_embed: nn.Module) -> None:
        super().__init__()
        self.weight_cpu = orig_ple_embed.weight.detach().to("cpu", copy=True)
        if hasattr(orig_ple_embed, "embed_scale"):
            sc = orig_ple_embed.embed_scale
            self.embed_scale_val = float(sc.item() if isinstance(sc, torch.Tensor) else sc)
        else:
            self.embed_scale_val = 1.0
        self.padding_idx = getattr(orig_ple_embed, "padding_idx", None)

    @property
    def weight(self) -> torch.Tensor:
        return self.weight_cpu

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        dev = input_ids.device
        out_cpu = F.embedding(input_ids.to("cpu"), self.weight_cpu, self.padding_idx)
        scale_t = torch.tensor(self.embed_scale_val, device=dev, dtype=out_cpu.dtype)
        return out_cpu.to(dev, non_blocking=True) * scale_t


def prune_gemma4_multimodal_and_offload_ple(model: nn.Module) -> float:
    """Drop unused vision/audio towers and offload PLE table to CPU; return allocated VRAM in GB."""
    inner = getattr(model, "model", model)
    for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if hasattr(inner, attr):
            setattr(inner, attr, None)

    lm = getattr(inner, "language_model", inner)
    if hasattr(lm, "embed_tokens_per_layer") and not isinstance(lm.embed_tokens_per_layer, CPUOffloadPLE):
        lm.embed_tokens_per_layer = CPUOffloadPLE(lm.embed_tokens_per_layer)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        return float(torch.cuda.memory_allocated() / (1024.0 ** 3))
    return 0.0


def format_gemma4_chat(tok: Any, system_txt: str, user_txt: str) -> str:
    """Apply Gemma-4 chat template with thinking disabled for fast direct control."""
    messages = [{"role": "system", "content": system_txt}, {"role": "user", "content": user_txt}]
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def get_gemma4_eos_ids(tok: Any) -> list[int]:
    """Return `[eos_token_id, <turn|> id]` so greedy/sampling generation terminates on turn end."""
    ids = [int(tok.eos_token_id)]
    try:
        turn_id = int(tok.convert_tokens_to_ids("<turn|>"))
        if turn_id >= 0 and turn_id not in ids:
            ids.append(turn_id)
    except Exception:
        if GEMMA4_END_OF_TURN_ID not in ids:
            ids.append(GEMMA4_END_OF_TURN_ID)
    return ids


def load_gemma4_text_4bit(
    model_id: str = GEMMA4_MODEL_ID,
    gradient_checkpointing: bool = False,
    offload_ple_to_cpu: bool = True,
) -> tuple[nn.Module, Any]:
    """Load `google/gemma-4-E4B-it` in 4-bit NF4, prune vision/audio, and enable CPU-PLE (~3.43 GB)."""
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        quantization_config=bnb_cfg,
        dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=False,
        local_files_only=True,
    )
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = not gradient_checkpointing

    inner = getattr(model, "model", model)
    for attr in ("vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if hasattr(inner, attr):
            setattr(inner, attr, None)
    if offload_ple_to_cpu:
        prune_gemma4_multimodal_and_offload_ple(model)
    else:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # Allow grad propagation cleanly without upcasting 1.34 GB embed_tokens to FP32
        def _make_inputs_require_grad(_module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            if torch.is_grad_enabled() and isinstance(out, torch.Tensor) and out.is_floating_point() and not out.requires_grad:
                out.requires_grad_(True)

        emb_mod = model.get_input_embeddings()
        emb_mod.register_forward_hook(_make_inputs_require_grad)

    return model, tok


def make_gemma_text_lora_config(r: int = 16, alpha: int = 32, dropout: float = 0.0) -> LoraConfig:
    """LoRA targeting exclusively the 294 text decoder Attention+MLP linear layers."""
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=int(r),
        lora_alpha=int(alpha),
        lora_dropout=float(dropout),
        target_modules=GEMMA4_TEXT_LORA_REGEX,
        bias="none",
    )


class GemmaDualTrackEmbedWrapper(nn.Module):
    """Reserved-slot wrapper for `Gemma4TextScaledWordEmbedding` preserving `embed_scale = sqrt(D)`."""

    def __init__(
        self,
        base_embed: nn.Module,
        start_id: int = GEMMA4_Z_START,
        codebook_size: int = COMP_ATOM_COUNT,
        init_unscaled_std: float = 0.025,
    ) -> None:
        super().__init__()
        self.base_embed = base_embed
        for p in self.base_embed.parameters():
            p.requires_grad_(False)

        self.start_id = int(start_id)
        self.codebook_size = int(codebook_size)
        self.num_extra = 4 + self.codebook_size
        self.end_id = self.start_id + self.num_extra

        dim = int(base_embed.weight.shape[1])
        dtype = base_embed.weight.dtype
        dev = base_embed.weight.device
        if hasattr(base_embed, "embed_scale"):
            sc = base_embed.embed_scale
            scale_val = float(sc.item() if isinstance(sc, torch.Tensor) else sc)
        else:
            scale_val = math.sqrt(float(dim))
        self.register_buffer("embed_scale_t", torch.tensor(scale_val, device=dev, dtype=dtype), persistent=False)

        self.jamo_embed = nn.Embedding(self.num_extra, dim).to(device=dev, dtype=dtype)
        with torch.no_grad():
            self.jamo_embed.weight.normal_(mean=0.0, std=float(init_unscaled_std))

    @property
    def weight(self) -> torch.Tensor:
        return self.base_embed.weight

    @property
    def embed_scale(self) -> torch.Tensor:
        return self.embed_scale_t

    def jamo_code_table(self) -> torch.Tensor:
        """Return scaled `[24, D]` embeddings for Op(16)+Role(8) atoms."""
        return self.jamo_embed.weight[4 : 4 + self.codebook_size] * self.embed_scale_t.to(
            device=self.jamo_embed.weight.device, dtype=self.jamo_embed.weight.dtype
        )

    def structural_embed(self, token_id: int) -> torch.Tensor:
        """Return scaled `[D]` embedding for `<Z_START>`, `<Z_END>`, `<REG>`, `<PAUSE>`."""
        idx = int(token_id) - self.start_id
        return self.jamo_embed.weight[idx] * self.embed_scale_t.to(
            device=self.jamo_embed.weight.device, dtype=self.jamo_embed.weight.dtype
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids >= self.start_id) & (input_ids < self.end_id)
        safe_base_ids = torch.where(mask, torch.zeros_like(input_ids), input_ids)
        with torch.no_grad():
            base_out = self.base_embed(safe_base_ids)

        if not bool(mask.any().item()):
            return base_out

        rel_ids = (input_ids - self.start_id).clamp(0, self.num_extra - 1)
        sc = self.embed_scale_t.to(device=base_out.device, dtype=base_out.dtype)
        jamo_out = self.jamo_embed(rel_ids).to(dtype=base_out.dtype) * sc
        return torch.where(mask.unsqueeze(-1), jamo_out, base_out)


class GemmaDualTrackLMHeadWrapper(nn.Module):
    """Splices trainable `[262100..262128)` logits into frozen BF16 base LM head logits."""

    def __init__(
        self,
        base_head: nn.Linear,
        start_id: int = GEMMA4_Z_START,
        codebook_size: int = COMP_ATOM_COUNT,
        init_scale: float = 0.025,
    ) -> None:
        super().__init__()
        self.base_head = base_head
        for p in self.base_head.parameters():
            p.requires_grad_(False)

        self.start_id = int(start_id)
        self.codebook_size = int(codebook_size)
        self.num_extra = 4 + self.codebook_size
        self.end_id = self.start_id + self.num_extra

        in_features = int(base_head.in_features)
        dtype = base_head.weight.dtype
        dev = base_head.weight.device
        self.jamo_head = nn.Linear(in_features, self.num_extra, bias=False).to(device=dev, dtype=dtype)
        with torch.no_grad():
            self.jamo_head.weight.normal_(mean=0.0, std=float(init_scale))

    @property
    def weight(self) -> torch.Tensor:
        return self.base_head.weight

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        base_logits = self.base_head(hidden_states.to(dtype=self.base_head.weight.dtype))
        jamo_logits = self.jamo_head(hidden_states.to(dtype=self.jamo_head.weight.dtype)).to(
            dtype=base_logits.dtype
        )
        return torch.cat(
            [
                base_logits[..., : self.start_id],
                jamo_logits,
                base_logits[..., self.end_id :],
            ],
            dim=-1,
        )


def install_gemma_dual_track_overlay(
    model: nn.Module,
    start_id: int = GEMMA4_Z_START,
    codebook_size: int = COMP_ATOM_COUNT,
) -> tuple[GemmaDualTrackEmbedWrapper, GemmaDualTrackLMHeadWrapper]:
    """Attach `GemmaDualTrackEmbedWrapper` + `GemmaDualTrackLMHeadWrapper` onto Gemma-4."""
    base_in = model.get_input_embeddings()  # type: ignore[operator]
    base_out = model.get_output_embeddings()  # type: ignore[operator]
    if isinstance(base_in, GemmaDualTrackEmbedWrapper) and isinstance(base_out, GemmaDualTrackLMHeadWrapper):
        return base_in, base_out

    with torch.no_grad():
        native_std = float(base_in.weight[:10000].float().std().item())
        init_std = max(0.015, min(0.04, native_std))

    emb_wrap = GemmaDualTrackEmbedWrapper(
        base_in, start_id=start_id, codebook_size=codebook_size, init_unscaled_std=init_std
    )
    head_wrap = GemmaDualTrackLMHeadWrapper(
        base_out, start_id=start_id, codebook_size=codebook_size, init_scale=init_std
    )
    if getattr(model, "is_gradient_checkpointing", False):
        def _emb_wrap_require_grad(_module: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            if torch.is_grad_enabled() and isinstance(out, torch.Tensor) and out.is_floating_point() and not out.requires_grad:
                out.requires_grad_(True)

        emb_wrap.register_forward_hook(_emb_wrap_require_grad)
    model.set_input_embeddings(emb_wrap)  # type: ignore[operator]
    model.set_output_embeddings(head_wrap)  # type: ignore[operator]
    return emb_wrap, head_wrap


def get_gemma_text_model(model: nn.Module) -> nn.Module:
    """Return `Gemma4TextModel` (handles PEFT wrapper + `Gemma4ForConditionalGeneration`)."""
    base_m = model.get_base_model() if hasattr(model, "get_base_model") else model  # type: ignore[operator]
    inner = getattr(base_m, "model", base_m)
    return getattr(inner, "language_model", inner)


def get_gemma_softcap(model: nn.Module) -> float | None:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return GEMMA4_SOFTCAP
    tcfg = getattr(cfg, "text_config", cfg)
    val = getattr(tcfg, "final_logit_softcapping", None)
    if val is None:
        val = getattr(cfg, "final_logit_softcapping", None)
    return float(val) if val is not None else None


def _apply_softcap(logits: torch.Tensor, softcap: float | None) -> torch.Tensor:
    if softcap is None or softcap <= 0.0:
        return logits
    return torch.tanh(logits / float(softcap)) * float(softcap)


def compute_gemma_sparse_causal_loss(
    model: nn.Module,
    emb_wrap: GemmaDualTrackEmbedWrapper,
    head_wrap: GemmaDualTrackLMHeadWrapper,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor | None = None,
    softcap: float | None = GEMMA4_SOFTCAP,
) -> torch.Tensor:
    """Compute exact Gemma-4 causal CE loss ONLY on `labels != -100` with mandatory PLE & softcap=30."""
    lm = get_gemma_text_model(model)
    if inputs_embeds is None:
        out = lm(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    else:
        ple = lm.get_per_layer_inputs(input_ids)
        out = lm(
            inputs_embeds=inputs_embeds,
            per_layer_inputs=ple,
            attention_mask=attention_mask,
            use_cache=False,
        )
    hidden = out.last_hidden_state
    shift_h = hidden[:, :-1, :]
    shift_l = labels[:, 1:]
    valid = shift_l != -100
    if not bool(valid.any().item()):
        return hidden.sum() * 0.0
    valid_logits = _apply_softcap(head_wrap(shift_h[valid]).float(), softcap)
    return F.cross_entropy(valid_logits, shift_l[valid])


def extract_gemma_generated_hidden(
    model: nn.Module,
    full_ids: torch.Tensor,
    prompt_len: int,
    gen_len: int,
) -> torch.Tensor:
    """Return `[B, gen_len, D]` shifted hidden states predicting generated tokens."""
    attn_mask = torch.ones_like(full_ids, dtype=torch.long)
    lm = get_gemma_text_model(model)
    out = lm(input_ids=full_ids, attention_mask=attn_mask, use_cache=False)
    return out.last_hidden_state[:, prompt_len - 1 : prompt_len - 1 + gen_len, :]


def _chunk_fp32_softcapped_logits(
    head_wrap: GemmaDualTrackLMHeadWrapper,
    hidden_chunk: torch.Tensor,
    softcap: float | None = GEMMA4_SOFTCAP,
) -> torch.Tensor:
    base_l = head_wrap.base_head(hidden_chunk.to(dtype=head_wrap.base_head.weight.dtype)).float()
    jamo_l = head_wrap.jamo_head(hidden_chunk.to(dtype=head_wrap.jamo_head.weight.dtype)).float()
    logits = torch.cat(
        [
            base_l[..., : head_wrap.start_id],
            jamo_l,
            base_l[..., head_wrap.end_id :],
        ],
        dim=-1,
    )
    return _apply_softcap(logits, softcap)


@torch.no_grad()
def compute_gemma_chunked_fp32_logprobs_no_grad(
    model: nn.Module,
    head_wrap: GemmaDualTrackLMHeadWrapper,
    full_ids: torch.Tensor,
    prompt_len: int,
    gen_len: int,
    chunk_size: int = 12,
    softcap: float | None = GEMMA4_SOFTCAP,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-safe chunked FP32 logprobs & entropy `[B, gen_len]` matching Gemma-4 softcap=30."""
    gen_hidden = extract_gemma_generated_hidden(model, full_ids, prompt_len, gen_len)
    targets = full_ids[:, prompt_len : prompt_len + gen_len]

    eff_chunk = max(4, min(int(chunk_size), 8 if gen_len > 140 else int(chunk_size)))
    lp_chunks: list[torch.Tensor] = []
    ent_chunks: list[torch.Tensor] = []
    for t0 in range(0, gen_len, eff_chunk):
        t1 = min(gen_len, t0 + eff_chunk)
        sub_l = _chunk_fp32_softcapped_logits(head_wrap, gen_hidden[:, t0:t1, :], softcap=softcap)
        log_probs = F.log_softmax(sub_l, dim=-1)
        tok_lp = log_probs.gather(dim=-1, index=targets[:, t0:t1].unsqueeze(-1)).squeeze(-1)
        tok_ent = -(log_probs.exp() * log_probs).sum(dim=-1)
        lp_chunks.append(tok_lp)
        ent_chunks.append(tok_ent)
    return torch.cat(lp_chunks, dim=1), torch.cat(ent_chunks, dim=1)


def compute_gemma_chunked_fp32_dapo_rft_backward(
    model: nn.Module,
    head_wrap: GemmaDualTrackLMHeadWrapper,
    full_ids: torch.Tensor,
    prompt_len: int,
    gen_len: int,
    old_lp: torch.Tensor,
    ref_lp: torch.Tensor,
    rewards: torch.Tensor,
    acc_rewards: torch.Tensor,
    tok_mask: torch.Tensor,
    verified_step_mask: torch.Tensor | None = None,
    chunk_size: int = 12,
    loss_scale: float = 1.0,
    gamma: float = 1.0,
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_beta: float = 0.025,
    dapo_filter: bool = True,
    rft_anchor_weight: float = 0.25,
    softcap: float | None = GEMMA4_SOFTCAP,
) -> dict[str, float]:
    """Chunked FP32 EP-GRPO + CISPO + DAPO + RFT backward respecting Gemma-4 softcap=30."""
    eff_rft = 0.0
    best_g = 0
    if dapo_filter:
        max_acc = float(acc_rewards.max().item()) if acc_rewards.numel() > 0 else 0.0
        min_acc = float(acc_rewards.min().item()) if acc_rewards.numel() > 0 else 0.0
        if max_acc < 0.5:
            return {"dapo_skipped": 1.0, "rft_applied": 0.0, "mean_kl_anchor": 0.0}
        r_std_chk = float(rewards.std().item()) if rewards.numel() > 1 else 0.0
        if min_acc > 0.5 and r_std_chk < 1e-4 and float(rft_anchor_weight) <= 0.0:
            return {"dapo_skipped": 1.0, "rft_applied": 0.0, "mean_kl_anchor": 0.0}

    gen_hidden = extract_gemma_generated_hidden(model, full_ids, prompt_len, gen_len)
    targets = full_ids[:, prompt_len : prompt_len + gen_len]
    eff_chunk = max(4, min(int(chunk_size), 8 if gen_len > 140 else int(chunk_size)))

    with torch.no_grad():
        lp_chunks: list[torch.Tensor] = []
        ent_chunks: list[torch.Tensor] = []
        for t0 in range(0, gen_len, eff_chunk):
            t1 = min(gen_len, t0 + eff_chunk)
            sub_l = _chunk_fp32_softcapped_logits(head_wrap, gen_hidden[:, t0:t1, :], softcap=softcap)
            log_probs = F.log_softmax(sub_l, dim=-1)
            lp_chunks.append(log_probs.gather(dim=-1, index=targets[:, t0:t1].unsqueeze(-1)).squeeze(-1))
            ent_chunks.append(-(log_probs.exp() * log_probs).sum(dim=-1))

        pol_lp_det = torch.cat(lp_chunks, dim=1)
        entropy = torch.cat(ent_chunks, dim=1)

        min_acc = float(acc_rewards.min().item()) if acc_rewards.numel() > 0 else 0.0
        seq_lens = tok_mask.sum(dim=1)
        if dapo_filter and min_acc > 0.5:
            adv_seq = torch.zeros_like(rewards)
            if float(rft_anchor_weight) > 0.0:
                eff_rft = 0.35 * float(rft_anchor_weight)
                best_g = int(torch.argmax(rewards - 5e-4 * seq_lens).item())
        else:
            r_std = float(rewards.std().item()) if rewards.numel() > 1 else 0.0
            if r_std < 1e-4:
                adv_seq = 0.25 * torch.sign(rewards - 0.5)
            else:
                adv_seq = (rewards - rewards.mean()) / (rewards.std() + 1e-4)
            if dapo_filter and float(rft_anchor_weight) > 0.0:
                eff_rft = float(rft_anchor_weight)
                valid_scores = torch.where(
                    acc_rewards > 0.5,
                    rewards - 5e-4 * seq_lens,
                    torch.full_like(rewards, -1e9),
                )
                best_g = int(torch.argmax(valid_scores).item())

        adv_tok = adv_seq.unsqueeze(1).expand_as(pol_lp_det)
        if verified_step_mask is not None:
            is_wrong_neg = (acc_rewards < 0.5).unsqueeze(1) & (adv_tok < 0.0) & (verified_step_mask > 0.5)
            adv_tok = torch.where(is_wrong_neg, 0.25 * adv_tok, adv_tok)

        denom = tok_mask.sum().clamp(min=1.0)
        mu_h = (entropy * tok_mask).sum() / denom
        var_h = (((entropy - mu_h).pow(2)) * tok_mask).sum() / denom
        sig_h = (var_h + 1e-6).sqrt()
        w_ent = torch.sigmoid(float(gamma) * (entropy - mu_h) / sig_h) * tok_mask
        w_ent = w_ent / ((w_ent.sum() / denom).clamp(min=1e-4))

        delta = (pol_lp_det - ref_lp.detach()).clamp(-5.0, 5.0)
        polarity = torch.clamp(1.0 - 0.15 * torch.tanh(torch.sign(adv_tok) * delta), 0.80, 1.25)

        ratio = torch.exp((pol_lp_det - old_lp.detach()).clamp(-10.0, 10.0))
        w_cispo = ratio.clamp(1.0 - float(eps_low), 1.0 + float(eps_high))
        kl_anchor = (0.5 * (pol_lp_det - ref_lp.detach()).pow(2) * tok_mask).sum() / denom

        dL_dlp = (
            -(w_cispo * w_ent * polarity * adv_tok) + float(kl_beta) * (pol_lp_det - ref_lp.detach())
        ) * tok_mask / denom
        if eff_rft > 0.0:
            best_denom = tok_mask[best_g].sum().clamp(min=1.0)
            dL_dlp[best_g] = dL_dlp[best_g] - (eff_rft / best_denom) * tok_mask[best_g]
        dL_dlp = dL_dlp / float(loss_scale)

    h_leaf = gen_hidden.detach().requires_grad_(True)
    for t0 in range(0, gen_len, eff_chunk):
        t1 = min(gen_len, t0 + eff_chunk)
        sub_l = _chunk_fp32_softcapped_logits(head_wrap, h_leaf[:, t0:t1, :], softcap=softcap)
        sub_logp = F.log_softmax(sub_l, dim=-1).gather(
            dim=-1, index=targets[:, t0:t1].unsqueeze(-1)
        ).squeeze(-1)
        (sub_logp * dL_dlp[:, t0:t1]).sum().backward()

    assert h_leaf.grad is not None
    gen_hidden.backward(h_leaf.grad)
    return {
        "dapo_skipped": 0.0,
        "rft_applied": 1.0 if eff_rft > 0.0 else 0.0,
        "mean_kl_anchor": float(kl_anchor.item()),
    }


class GemmaSelectiveLoopBreaker(LogitsProcessor):
    """Penalizes repeated Gemma `<Op>/<Role>` atoms and stops duplicate/overlong `<REG>` loops."""

    def __init__(
        self,
        prompt_len: int,
        start_id: int = GEMMA4_Z_START,
        jamo_base_id: int = GEMMA4_OP_BASE,
        codebook_size: int = COMP_ATOM_COUNT,
        id_z_end: int = GEMMA4_Z_END,
        id_reg: int = GEMMA4_REG,
        jamo_penalty: float = 1.05,
        max_reg_tokens: int = 48,
    ) -> None:
        super().__init__()
        self.prompt_len = int(prompt_len)
        self.start_id = int(start_id)
        self.jamo_base_id = int(jamo_base_id)
        self.codebook_size = int(codebook_size)
        self.jamo_end = self.jamo_base_id + self.codebook_size
        self.id_z_end = int(id_z_end)
        self.id_reg = int(id_reg)
        self.jamo_penalty = float(jamo_penalty)
        self.max_reg_tokens = int(max_reg_tokens)

    def _parse_reg_segments(self, gen: list[int]) -> tuple[bool, list[tuple[int, ...]], list[int] | None]:
        seen_z_end = False
        completed: list[tuple[int, ...]] = []
        cur_reg: list[int] | None = None
        for tid in gen:
            if tid == self.id_z_end:
                if cur_reg is not None:
                    completed.append(tuple(cur_reg))
                    cur_reg = None
                seen_z_end = True
                break
            if tid == self.id_reg:
                if cur_reg is not None:
                    completed.append(tuple(cur_reg))
                cur_reg = []
            elif tid >= self.start_id:
                if cur_reg is not None:
                    completed.append(tuple(cur_reg))
                    cur_reg = None
            elif cur_reg is not None:
                cur_reg.append(int(tid))
        return seen_z_end, completed, cur_reg

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if input_ids.shape[1] <= self.prompt_len:
            return scores
        bsz = input_ids.shape[0]
        gen_gpu = input_ids[:, self.prompt_len :]

        if self.jamo_penalty != 1.0:
            is_jamo = (gen_gpu >= self.jamo_base_id) & (gen_gpu < self.jamo_end)
            rel = (gen_gpu - self.jamo_base_id).clamp(0, self.codebook_size - 1)
            seen = torch.zeros((bsz, self.codebook_size), dtype=torch.bool, device=scores.device)
            seen.scatter_(1, rel, is_jamo)
            j_scores = scores[:, self.jamo_base_id : self.jamo_end]
            penalized = torch.where(j_scores > 0, j_scores / self.jamo_penalty, j_scores * self.jamo_penalty)
            scores[:, self.jamo_base_id : self.jamo_end] = torch.where(seen, penalized, j_scores)

        open_reg_mask = (gen_gpu == self.id_reg).any(dim=1) & ~(gen_gpu == self.id_z_end).any(dim=1)
        if bool(open_reg_mask.any().item()):
            open_idx = torch.nonzero(open_reg_mask, as_tuple=False).squeeze(-1).tolist()
            gen_rows = gen_gpu[open_reg_mask].detach().cpu().tolist()
            for b, gen in zip(open_idx, gen_rows):
                seen_z_end, completed, cur_reg = self._parse_reg_segments(gen)
                if seen_z_end:
                    continue
                dup_completed = len(completed) >= 2 and len(completed[-1]) >= 1 and completed[-1] == completed[-2]
                dup_active = (
                    cur_reg is not None
                    and len(completed) >= 1
                    and len(cur_reg) >= 2
                    and tuple(cur_reg) == completed[-1]
                )
                if dup_completed or dup_active:
                    scores[b].fill_(-1e4)
                    scores[b, self.id_z_end] = 20.0
                elif cur_reg is not None and len(cur_reg) >= self.max_reg_tokens:
                    jamo_scores = scores[b, self.jamo_base_id : self.jamo_end].clone()
                    z_end_score = scores[b, self.id_z_end].clone()
                    scores[b].fill_(-1e4)
                    scores[b, self.jamo_base_id : self.jamo_end] = jamo_scores
                    scores[b, self.id_z_end] = z_end_score + 2.0
        return scores


def split_gemma_z_and_answer(
    gen_ids: Sequence[int],
    tokenizer: Any,
    dialect: Any = GEMMA4_DIALECT,
) -> tuple[list[int], list[int], str]:
    """Split generated Gemma-4 tokens into `<Z>` IDs, Op/Role atom IDs, and answer string."""
    seq = [int(x) for x in gen_ids]
    zs, ze = dialect.z_start, dialect.z_end
    if zs in seq:
        s_i = seq.index(zs)
        if ze in seq[s_i + 1 :]:
            e_i = seq.index(ze, s_i + 1)
            z_ids = seq[s_i : e_i + 1]
            y_ids = seq[e_i + 1 :]
        else:
            z_ids = [t for t in seq if dialect.is_reserved(t)]
            y_ids = [t for t in seq if not dialect.is_reserved(t)]
    elif ze in seq:
        e_i = seq.index(ze)
        z_ids = seq[: e_i + 1]
        y_ids = seq[e_i + 1 :]
    else:
        z_ids = [t for t in seq if dialect.is_reserved(t)]
        y_ids = [t for t in seq if not dialect.is_reserved(t)]

    atom_ids = [t for t in z_ids if dialect.op_base <= t < dialect.end_id]
    ans_txt = tokenizer.decode(y_ids, skip_special_tokens=True).strip()
    return z_ids, atom_ids, ans_txt


def save_gemma_ailang_ckpt(
    ckpt_dir: Path,
    model: nn.Module,
    emb_wrap: GemmaDualTrackEmbedWrapper,
    head_wrap: GemmaDualTrackLMHeadWrapper,
    compressor: nn.Module | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    """Save PEFT OPLoRA `policy` adapter + Dual-Track reserved-slot weights."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.set_adapter("policy")  # type: ignore[operator]
    model.save_pretrained(str(ckpt_dir / "lora"), selected_adapters=["policy"])  # type: ignore[operator]
    state: dict[str, Any] = {
        "jamo_embed": emb_wrap.jamo_embed.state_dict(),
        "jamo_head": head_wrap.jamo_head.state_dict(),
    }
    if compressor is not None:
        state["compressor"] = compressor.state_dict()
    if extra_meta:
        state["meta"] = extra_meta
    torch.save(state, ckpt_dir / "gemma_state.pt")


def load_gemma_ailang_ckpt(
    ckpt_dir: Path,
    model: nn.Module,
    emb_wrap: GemmaDualTrackEmbedWrapper,
    head_wrap: GemmaDualTrackLMHeadWrapper,
    compressor: nn.Module | None = None,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Load PEFT OPLoRA `policy` adapter + Dual-Track overlay weights into Gemma-4."""
    adapter_file = ckpt_dir / "lora" / "policy" / "adapter_model.safetensors"
    if not adapter_file.exists():
        adapter_file = ckpt_dir / "lora" / "adapter_model.safetensors"
    state_file = ckpt_dir / "gemma_state.pt"
    if not adapter_file.exists() or not state_file.exists():
        raise FileNotFoundError(f"Incomplete Gemma AI-Lang checkpoint in {ckpt_dir}")

    sd = load_file(str(adapter_file), device="cpu")
    load_res = set_peft_model_state_dict(model, sd, adapter_name="policy")
    assert not load_res.unexpected_keys, f"Unexpected keys: {load_res.unexpected_keys[:5]}"
    miss = [k for k in load_res.missing_keys if "lora_" in k and ".policy." in k]
    assert not miss, f"Missing policy keys: {miss[:5]}"

    st = torch.load(state_file, map_location=device, weights_only=False)
    emb_wrap.jamo_embed.load_state_dict(st["jamo_embed"])
    head_wrap.jamo_head.load_state_dict(st["jamo_head"])
    if compressor is not None and "compressor" in st:
        compressor.load_state_dict(st["compressor"])
    return st.get("meta", {})


def setup_gemma4_oplora_model(
    svd_cache_path: Path,
    lora_r: int = 16,
    lora_alpha: int = 32,
    oplora_k: int = 16,
    gradient_checkpointing: bool = False,
) -> tuple[nn.Module, Any, GemmaDualTrackEmbedWrapper, GemmaDualTrackLMHeadWrapper, int, dict[str, float]]:
    """Load CPU-PLE 4-bit Gemma-4 + text-only OPLoRA (294 layers) + Dual-Track overlay."""
    svd_cache = extract_oplora_svd_cache(svd_cache_path, model_id=GEMMA4_MODEL_ID, k=oplora_k)
    model, tok = load_gemma4_text_4bit(
        model_id=GEMMA4_MODEL_ID,
        gradient_checkpointing=gradient_checkpointing,
        offload_ple_to_cpu=True,
    )
    lora_cfg = make_gemma_text_lora_config(r=lora_r, alpha=lora_alpha)
    model = get_peft_model(model, lora_cfg, adapter_name="policy")
    attached = install_oplora_projections(model, svd_cache, adapter_names=("policy",))
    init_audit = audit_oplora_interference(model, "policy")
    assert init_audit["max_rho_k"] < 1e-5, f"OPLoRA init violation: {init_audit}"

    emb_wrap, head_wrap = install_gemma_dual_track_overlay(model)
    return model, tok, emb_wrap, head_wrap, attached, init_audit


def _extract_dialect_reg_spans(
    gen_ids: Sequence[int],
    dialect: Any = GEMMA4_DIALECT,
) -> list[tuple[int, int, list[int]]]:
    """Extract `(start_pos, end_pos_excl, token_ids)` for `<REG>` payloads in `dialect`."""
    spans: list[tuple[int, int, list[int]]] = []
    cur_start: int | None = None
    cur_toks: list[int] = []
    for idx, raw_tid in enumerate(gen_ids):
        tid = int(raw_tid)
        if tid == dialect.z_end:
            if cur_start is not None and cur_toks:
                spans.append((cur_start, idx, list(cur_toks)))
            cur_start = None
            cur_toks = []
            break
        if tid == dialect.reg:
            if cur_start is not None and cur_toks:
                spans.append((cur_start, idx, list(cur_toks)))
            cur_start = idx
            cur_toks = []
        elif dialect.is_reserved(tid):
            if cur_start is not None and cur_toks:
                spans.append((cur_start, idx, list(cur_toks)))
            cur_start = None
            cur_toks = []
        elif cur_start is not None:
            cur_toks.append(tid)
    if cur_start is not None and cur_toks:
        spans.append((cur_start, len(gen_ids), list(cur_toks)))
    return spans


def verify_gemma_reg_equations_sympy(
    gen_ids: Sequence[int],
    tokenizer: Any,
    dialect: Any = GEMMA4_DIALECT,
    timeout_s: float = 0.08,
) -> SymPyPRMResult:
    """SymPy NS-PRM verifier over Gemma-dialect `<REG>` spans (`[262100..262127]`)."""
    spans = _extract_dialect_reg_spans(gen_ids, dialect=dialect)
    n_eq = 0
    n_ok = 0
    n_timeout = 0
    verified_spans: list[tuple[int, int]] = []

    for s_idx, e_idx, toks in spans:
        txt = tokenizer.decode(toks, skip_special_tokens=True).strip()
        if not txt or txt.lower().startswith("chk:"):
            continue
        if ":" in txt and txt.find(":") <= 28:
            _, expr_part = txt.split(":", 1)
        else:
            expr_part = txt

        span_eq = 0
        span_ok = 0
        for clause in re.split(r"[;\n]+", expr_part):
            cl = clause.strip()
            if "=" not in cl or any(op in cl for op in ("<=", ">=", "!=", "\\equiv")):
                continue
            sides = [p.strip() for p in cl.split("=") if p.strip()]
            if len(sides) < 2:
                continue
            for lhs, rhs in zip(sides[:-1], sides[1:]):
                if (_is_pure_ident(lhs) and _is_bare_number(rhs)) or (
                    _is_pure_ident(rhs) and _is_bare_number(lhs)
                ):
                    continue
                if not (_has_math_op(lhs) or _has_math_op(rhs) or (_is_bare_number(lhs) and _is_bare_number(rhs))):
                    continue
                n_eq += 1
                span_eq += 1
                ok, to = check_equation_sympy(lhs, rhs, timeout_s=timeout_s)
                if ok:
                    n_ok += 1
                    span_ok += 1
                if to:
                    n_timeout += 1

        if span_eq > 0 and span_ok == span_eq:
            verified_spans.append((s_idx, e_idx))

    r_sym = (0.25 * (float(n_ok) / float(n_eq)) * min(1.0, float(n_eq) / 2.0)) if n_eq > 0 else 0.0
    return SymPyPRMResult(
        r_sym=float(r_sym),
        n_eq=n_eq,
        n_ok=n_ok,
        n_timeout=n_timeout,
        verified_token_spans=verified_spans,
    )

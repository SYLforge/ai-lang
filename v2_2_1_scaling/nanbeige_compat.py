"""Isolated compatibility wrapper for Nanbeige/Nanbeige4.2-3B under transformers 5.x + OPLoRA/LoopedHSRM."""

from __future__ import annotations

import functools
import importlib
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from transformers.cache_utils import Cache, DynamicCache


def _safe_cache_get_max_length(cache: Any) -> int | None:
    if cache is None:
        return None
    layers = getattr(cache, "layers", None)
    if not layers:
        return None
    try:
        mx = cache.get_max_length()
    except (ValueError, IndexError, TypeError):
        return None
    if mx is None or int(mx) < 0:
        return None
    return int(mx)


def patch_transformers_for_nanbeige() -> None:
    """Idempotently restore DynamicCache legacy conversion helpers & safe get_max_length."""
    if not hasattr(DynamicCache, "from_legacy_cache"):
        @classmethod  # type: ignore[misc]
        def _from_legacy_cache(cls, past_key_values=None):
            if past_key_values is None:
                return cls()
            if isinstance(past_key_values, Cache):
                return past_key_values
            return cls(ddp_cache_data=past_key_values)

        DynamicCache.from_legacy_cache = _from_legacy_cache  # type: ignore[attr-defined]

    if not hasattr(DynamicCache, "to_legacy_cache"):
        def _to_legacy_cache(self):
            return tuple((getattr(layer, "keys", None), getattr(layer, "values", None)) for layer in self.layers)

        DynamicCache.to_legacy_cache = _to_legacy_cache  # type: ignore[attr-defined]


def patch_nanbeige_instance(model: nn.Module) -> dict[str, Any]:
    """Patch Rotary inv_freq buffers & wrap cache/generate/forward on base NanbeigeForCausalLM."""
    patch_transformers_for_nanbeige()

    target_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    mod_name = target_model.__class__.__module__
    nb_mod = sys.modules.get(mod_name)
    nb_dc_cls = DynamicCache
    if nb_mod is not None and hasattr(nb_mod, "DynamicCache"):
        orig_dc = nb_mod.DynamicCache
        if not getattr(orig_dc, "_nanbeige_patched", False):
            class _NanbeigeDynamicCache(DynamicCache):  # type: ignore[valid-type]
                _nanbeige_patched = True

                def get_max_length(self, layer_idx: int | None = None) -> int | None:  # type: ignore[override]
                    if not getattr(self, "layers", None):
                        return None
                    try:
                        val = super().get_max_length(layer_idx=layer_idx)
                    except (ValueError, IndexError):
                        return None
                    if val is None or int(val) < 0:
                        return None
                    return int(val)

                def get_seq_length(self, layer_idx: int = 0) -> int:  # type: ignore[override]
                    if not getattr(self, "layers", None) or layer_idx >= len(self.layers):
                        return 0
                    return int(super().get_seq_length(layer_idx=layer_idx))

            nb_mod.DynamicCache = _NanbeigeDynamicCache
        nb_dc_cls = nb_mod.DynamicCache

    # Patch NanbeigeForCausalLM class forward & generate for transformers 5.x ('cache' vs 'past_key_values')
    from transformers.generation.utils import GenerationMixin

    if not isinstance(target_model, GenerationMixin):
        base_cls = target_model.__class__
        gen_cls = getattr(base_cls, "_nanbeige_with_gen_mixin_cls", None)
        if gen_cls is None:
            gen_cls = type(base_cls.__name__, (base_cls, GenerationMixin), {**base_cls.__dict__})
            base_cls._nanbeige_with_gen_mixin_cls = gen_cls
        target_model.__class__ = gen_cls

    nb_cls = target_model.__class__
    if not getattr(nb_cls, "_nanbeige_cls_v5_patched", False):

        orig_cls_forward = nb_cls.forward
        orig_cls_prep = nb_cls.prepare_inputs_for_generation

        def _patched_cls_forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            cache=None,
            inputs_embeds=None,
            labels=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            cache_position=None,
        ):
            pkv = past_key_values if past_key_values is not None else cache
            return orig_cls_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=pkv,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
                cache_position=cache_position,
            )

        def _patched_cls_generate(self, *args, **kwargs):
            use_cache = kwargs.get("use_cache", getattr(self.config, "use_cache", True))
            kwargs.pop("past_key_values", None) if "cache" in kwargs else None
            if use_cache and "cache" not in kwargs and "past_key_values" not in kwargs:
                kwargs["cache"] = nb_dc_cls()
            elif "past_key_values" in kwargs and "cache" not in kwargs:
                kwargs["cache"] = kwargs.pop("past_key_values")
            return GenerationMixin.generate(self, *args, **kwargs)

        def _patched_cls_prep(self, input_ids, past_key_values=None, cache=None, **kwargs):
            pkv = past_key_values if past_key_values is not None else cache
            if pkv is not None and type(pkv) is DynamicCache:
                pkv.__class__ = nb_dc_cls
            res = orig_cls_prep(self, input_ids, past_key_values=pkv, **kwargs)
            if "past_key_values" in res and "cache" not in res:
                res["cache"] = res.pop("past_key_values")
            if "input_ids" in res and res["input_ids"] is not None:
                cur_seq = int(res["input_ids"].shape[1])
                if res.get("position_ids") is not None and int(res["position_ids"].shape[-1]) != cur_seq:
                    res["position_ids"] = res["position_ids"][:, -cur_seq:].contiguous()
                if res.get("cache_position") is not None and int(res["cache_position"].shape[0]) != cur_seq:
                    res["cache_position"] = res["cache_position"][-cur_seq:].contiguous()
            return res

        def _patched_validate_model_kwargs(self, model_kwargs):
            cleaned = {k: v for k, v in model_kwargs.items() if k != "cache"}
            return GenerationMixin._validate_model_kwargs(self, cleaned)

        nb_cls.forward = _patched_cls_forward
        nb_cls.generate = _patched_cls_generate
        nb_cls.prepare_inputs_for_generation = _patched_cls_prep
        nb_cls._validate_model_kwargs = _patched_validate_model_kwargs
        nb_cls.can_generate = classmethod(lambda cls: True)
        nb_cls._nanbeige_cls_v5_patched = True

    if getattr(target_model, "generation_config", None) is None:
        from transformers import GenerationConfig

        try:
            target_model.generation_config = GenerationConfig.from_model_config(target_model.config)
        except Exception:
            target_model.generation_config = GenerationConfig()

    # Recompute RotaryEmbedding inv_freq buffers if zeroed/NaN on load
    rope_repaired = 0
    for mod in model.modules():
        if hasattr(mod, "inv_freq") and hasattr(mod, "dim") and hasattr(mod, "base"):
            buf = mod.inv_freq
            if torch.is_tensor(buf):
                is_bad = (buf.numel() == 0) or bool(torch.isnan(buf).any()) or bool((buf == 0).all())
                expected = 1.0 / (
                    float(mod.base)
                    ** (torch.arange(0, int(mod.dim), 2, dtype=torch.int64, device=buf.device).float() / float(mod.dim))
                )
                if is_bad or buf.device.type == "meta":
                    target_dev = next(model.parameters()).device
                    expected = expected.to(target_dev)
                    mod.register_buffer("inv_freq", expected, persistent=False)
                    rope_repaired += 1

    layers, hidden_size, num_loops = get_nanbeige_decoder_layers(model)
    return {
        "rope_repaired": rope_repaired,
        "physical_layers": len(layers),
        "hidden_size": hidden_size,
        "num_loops": num_loops,
    }


def get_nanbeige_decoder_layers(model: nn.Module) -> tuple[nn.ModuleList, int, int]:
    """Locate physical decoder ModuleList (22 layers) and loop count (num_loops=2) across PEFT wrappers."""
    cfg = getattr(model, "config", None)
    hidden_size = int(getattr(cfg, "hidden_size", 3072))
    num_loops = max(1, int(getattr(cfg, "num_loops", 1)))

    candidates: list[tuple[int, str, nn.ModuleList]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 16:
            if name.endswith("layers"):
                candidates.append((len(mod), name, mod))
    if not candidates:
        for name, mod in model.named_modules():
            if isinstance(mod, nn.ModuleList) and len(mod) >= 16:
                candidates.append((len(mod), name, mod))
    if not candidates:
        raise RuntimeError("Could not find Nanbeige decoder layers ModuleList")
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][2], hidden_size, num_loops


def load_nanbeige_4bit(
    model_id: str = "Nanbeige/Nanbeige4.2-3B",
    device_map: str | dict[str, Any] = "cuda:0",
    adapter_dir: str | Path | None = None,
) -> tuple[AutoModelForCausalLM, Any, dict[str, Any]]:
    """Load Nanbeige4.2-3B in 4-bit NF4 with compatibility shims and optional PEFT adapter."""
    patch_transformers_for_nanbeige()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, use_fast=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        quantization_config=bnb_cfg,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=device_map,
    )
    info = patch_nanbeige_instance(model)

    if adapter_dir is not None:
        from peft import PeftModel

        ad_path = Path(adapter_dir)
        if not (ad_path / "adapter_config.json").exists() and (ad_path / "policy" / "adapter_config.json").exists():
            ad_path = ad_path / "policy"
        model = PeftModel.from_pretrained(model, str(ad_path), is_trainable=False)
        info["adapter_loaded"] = str(ad_path)

    model.eval()
    return model, tok, info


def format_nanbeige_chat(
    tok: Any,
    user_prompt: str,
    system_prompt: str = "You are a helpful, concise reasoning assistant.",
    add_generation_prompt: bool = True,
) -> str:
    msgs = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)

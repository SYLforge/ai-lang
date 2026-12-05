"""Standalone Universal Inference Wrapper for AI-Lang 2.0 (`Qwen/Qwen3.5-4B`).

Zero dependencies on training scripts, SVD caches, or `stage4_state.pt`: loads strictly
from a packaged Hugging Face adapter directory (default: `release/hf_adapter/`).
"""

from __future__ import annotations

import json
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import torch
import torch.nn as nn
from peft import PeftModel
from safetensors import safe_open
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
    LogitsProcessor,
    LogitsProcessorList,
)

ModeChoice = Literal["ai_lang", "text", "auto"]

_DEFAULT_Z_START = 248096
_DEFAULT_Z_END = 248097
_DEFAULT_REG = 248098
_DEFAULT_PAUSE = 248099
_DEFAULT_JAMO_BASE = 248100
_DEFAULT_CODEBOOK_SIZE = 24

_HARD_MATH_KEYWORDS = (
    "prove",
    "modulo",
    "mod ",
    "remainder",
    "integer",
    "divisible",
    "polynomial",
    "triangle",
    "circle",
    "radius",
    "tangent",
    "probability",
    "permutation",
    "combination",
    "sequence",
    "matrix",
    "eigen",
    "complex",
    "logarithm",
    "inequality",
    "coefficient",
    "\\frac",
    "\\sqrt",
    "\\binom",
    "\\sum",
    "\\prod",
    "\\equiv",
    "^",
)

_HARD_CODE_KEYWORDS = (
    "regex",
    "matrix",
    "sort",
    "binary",
    "tree",
    "graph",
    "sublist",
    "subarray",
    "tuple",
    "dictionary",
    "palindrome",
    "prime",
    "fibonacci",
    "permutation",
    "nested",
    "overlap",
)

_REASONING_VERBS = (
    "solve",
    "calculate",
    "compute",
    "find the value",
    "how many",
    "how much",
    "equation",
    "factor",
    "remainder",
    "\\boxed",
    "[graph]",
    "node_",
    "def ",
    "write a python function",
    "example test case",
)


def _reset_stale_rope_deltas(model: nn.Module) -> None:
    """Clear cached `rope_deltas` in multimodal mRoPE models between variable batch sizes."""
    for mod in model.modules():
        if hasattr(mod, "rope_deltas"):
            mod.rope_deltas = None


def _is_multimodal_vlm_config(cfg: object) -> bool:
    archs = getattr(cfg, "architectures", None) or []
    return any("ConditionalGeneration" in a for a in archs) or hasattr(cfg, "vision_config")


class DualTrackInferEmbedWrapper(nn.Module):
    """Routes `[start_id .. end_id)` through trained Jamo/structural embeddings."""

    def __init__(self, base_embed: nn.Embedding, jamo_weight: torch.Tensor, start_id: int) -> None:
        super().__init__()
        self.base_embed = base_embed
        for p in self.base_embed.parameters():
            p.requires_grad_(False)
        self.start_id = int(start_id)
        self.num_extra = int(jamo_weight.shape[0])
        self.end_id = self.start_id + self.num_extra
        self.jamo_embed = nn.Embedding(self.num_extra, int(jamo_weight.shape[1])).to(
            device=base_embed.weight.device, dtype=base_embed.weight.dtype
        )
        with torch.no_grad():
            self.jamo_embed.weight.copy_(jamo_weight.to(device=base_embed.weight.device, dtype=base_embed.weight.dtype))

    @property
    def weight(self) -> torch.Tensor:
        return self.base_embed.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids >= self.start_id) & (input_ids < self.end_id)
        safe_ids = torch.where(mask, torch.zeros_like(input_ids), input_ids)
        base_out = self.base_embed(safe_ids)
        if not bool(mask.any().item()):
            return base_out
        rel_ids = (input_ids - self.start_id).clamp(0, self.num_extra - 1)
        jamo_out = self.jamo_embed(rel_ids).to(dtype=base_out.dtype)
        return torch.where(mask.unsqueeze(-1), jamo_out, base_out)


class DualTrackInferLMHeadWrapper(nn.Module):
    """Splices trained `[start_id .. end_id)` logits into frozen base LM head logits."""

    def __init__(self, base_head: nn.Linear, head_weight: torch.Tensor, start_id: int) -> None:
        super().__init__()
        self.base_head = base_head
        for p in self.base_head.parameters():
            p.requires_grad_(False)
        self.start_id = int(start_id)
        self.num_extra = int(head_weight.shape[0])
        self.end_id = self.start_id + self.num_extra
        self.jamo_head = nn.Linear(base_head.in_features, self.num_extra, bias=False).to(
            device=base_head.weight.device, dtype=base_head.weight.dtype
        )
        with torch.no_grad():
            self.jamo_head.weight.copy_(head_weight.to(device=base_head.weight.device, dtype=base_head.weight.dtype))

    @property
    def weight(self) -> torch.Tensor:
        return self.base_head.weight

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        base_l = self.base_head(hidden_states.to(dtype=self.base_head.weight.dtype))
        jamo_l = self.jamo_head(hidden_states.to(dtype=self.jamo_head.weight.dtype)).to(dtype=base_l.dtype)
        return torch.cat(
            [base_l[..., : self.start_id], jamo_l, base_l[..., self.end_id :]],
            dim=-1,
        )


class SelectiveJamoLoopBreaker(LogitsProcessor):
    """Penalizes repeated `<Jamo>` tokens while halting duplicate/overlong `<REG>` loops."""

    def __init__(
        self,
        prompt_len: int,
        start_id: int = _DEFAULT_Z_START,
        jamo_base_id: int = _DEFAULT_JAMO_BASE,
        codebook_size: int = _DEFAULT_CODEBOOK_SIZE,
        id_z_end: int = _DEFAULT_Z_END,
        id_reg: int = _DEFAULT_REG,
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


def predict_goldilocks_budget(
    query: str,
    tokenizer: Any | None = None,
    math_budgets: dict[str, int] | None = None,
    code_budgets: dict[str, int] | None = None,
) -> tuple[str, int, float]:
    """Predict dynamic Goldilocks token budget from observable complexity Q (R ~ sqrt(Q))."""
    m_bud = math_budgets or {"easy": 96, "medium": 160, "hard": 288}
    c_bud = code_budgets or {"medium": 224, "hard": 320}

    q_low = query.lower()
    if tokenizer is not None and hasattr(tokenizer, "encode"):
        n_tok = float(len(tokenizer.encode(query, add_special_tokens=False)))
    else:
        n_tok = float(len(query.split())) * 1.4

    is_task1b = ("[graph]" in q_low or "node_" in q_low or "노드_" in q_low) and "problem:" not in q_low
    if is_task1b:
        q_val = max(1.0, 0.03 * n_tok)
        return "easy", int(m_bud["easy"]), float(math.sqrt(q_val))

    is_code = ("example test case:" in q_low) or ("def " in q_low) or ("assert " in q_low)
    math_hits = sum(1 for kw in _HARD_MATH_KEYWORDS if kw in q_low)
    code_hits = sum(1 for kw in _HARD_CODE_KEYWORDS if kw in q_low) if is_code else 0
    num_tokens = len(re.findall(r"\d+(?:\.\d+)?", query))
    sym_marks = query.count(",") + query.count(";") + 1.5 * query.count("\\") + 1.2 * query.count("$") + 1.4 * query.count("=")

    base_q = 0.06 * n_tok + 0.35 * num_tokens + 0.30 * sym_marks
    q_score = float(max(0.5, base_q + (2.2 * code_hits + 4.5 if is_code else 3.2 * math_hits)))
    r_val = math.sqrt(q_score)

    if is_code:
        tier = "medium" if r_val < 3.4 else "hard"
        return tier, int(c_bud[tier]), float(r_val)
    if r_val < 2.6:
        tier = "easy"
    elif r_val < 3.3:
        tier = "medium"
    else:
        tier = "hard"
    return tier, int(m_bud[tier]), float(r_val)


def route_prompt_mode(prompt: str, requested_mode: ModeChoice = "auto") -> Literal["ai_lang", "text"]:
    """Route general QA prompts to `text` mode and quantitative/symbolic/code tasks to `ai_lang`."""
    if requested_mode in ("ai_lang", "text"):
        return requested_mode  # type: ignore[return-value]

    q_low = prompt.lower()
    is_mc = ("a." in q_low and "b." in q_low and ("capital letter" in q_low or "c." in q_low))
    if is_mc and "problem:" not in q_low and "solve" not in q_low and "\\boxed" not in q_low:
        return "text"

    has_trigger = any(v in q_low for v in _REASONING_VERBS) or any(kw in q_low for kw in _HARD_MATH_KEYWORDS)
    num_count = len(re.findall(r"\d+(?:\.\d+)?", prompt))
    has_arith_op = any(op in prompt for op in ("+", "=", "*", "/")) and num_count >= 2
    if has_trigger or has_arith_op or num_count >= 3:
        return "ai_lang"
    return "text"


def split_z_and_answer(
    gen_ids: Sequence[int],
    tokenizer: Any,
    id_z_start: int = _DEFAULT_Z_START,
    id_z_end: int = _DEFAULT_Z_END,
) -> tuple[list[int], str]:
    """Split generated tokens into machine `<Z>` IDs and decoded natural-language answer."""
    seq = [int(x) for x in gen_ids]
    if id_z_start in seq:
        s_i = seq.index(id_z_start)
        if id_z_end in seq[s_i + 1 :]:
            e_i = seq.index(id_z_end, s_i + 1)
            z_ids = seq[s_i : e_i + 1]
            y_ids = seq[e_i + 1 :]
        else:
            z_ids = [t for t in seq if t >= id_z_start]
            y_ids = [t for t in seq if t < id_z_start]
    elif id_z_end in seq:
        e_i = seq.index(id_z_end)
        z_ids = seq[: e_i + 1]
        y_ids = seq[e_i + 1 :]
    else:
        z_ids = [t for t in seq if t >= id_z_start]
        y_ids = [t for t in seq if t < id_z_start]
    ans_txt = tokenizer.decode(y_ids, skip_special_tokens=True).strip()
    return z_ids, ans_txt


def format_pretty_trace(
    z_ids: Sequence[int],
    tokenizer: Any,
    slot_map: dict[str, str] | None = None,
    start_id: int = _DEFAULT_Z_START,
) -> str:
    """Render raw `<Z>` token IDs into human-readable primitive + `<REG>` trace."""
    if not z_ids:
        return ""
    smap = slot_map or {}
    parts: list[str] = []
    text_buf: list[int] = []

    def _flush_buf() -> None:
        if text_buf:
            txt = tokenizer.decode(text_buf, skip_special_tokens=True).strip()
            if txt:
                parts.append(txt)
            text_buf.clear()

    for raw_t in z_ids:
        t = int(raw_t)
        if t >= start_id:
            _flush_buf()
            parts.append(smap.get(str(t), f"<Z_{t}>"))
        else:
            text_buf.append(t)
    _flush_buf()
    return " ".join(parts)


@dataclass
class ReasoningResult:
    """Structured inference output from `AILangReasoner`."""

    answer: str
    raw_text: str
    z_token_ids: list[int]
    trace_pretty: str
    mode_used: str
    tier: str
    budget: int
    tokens: int
    z_tokens: int
    latency_ms: float
    vram_gb: float


class AILangReasoner:
    """Universal 5-line inference API for folded AI-Lang 2.0 `Qwen/Qwen3.5-4B` adapters."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        ai_cfg: dict[str, Any],
        slot_map: dict[str, str],
        device: str = "cuda",
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.ai_cfg = ai_cfg
        self.slot_map = slot_map
        self.device = device
        self.start_id = int(ai_cfg.get("start_id", _DEFAULT_Z_START))
        self.end_id = int(ai_cfg.get("end_id", _DEFAULT_Z_START + 4 + _DEFAULT_CODEBOOK_SIZE))
        self.id_z_start = int(ai_cfg.get("id_z_start", _DEFAULT_Z_START))
        self.id_z_end = int(ai_cfg.get("id_z_end", _DEFAULT_Z_END))
        self.id_reg = int(ai_cfg.get("id_reg", _DEFAULT_REG))
        self.jamo_base_id = int(ai_cfg.get("jamo_base_id", _DEFAULT_JAMO_BASE))
        self.codebook_size = int(ai_cfg.get("codebook_size", _DEFAULT_CODEBOOK_SIZE))
        self.sys_ai = str(ai_cfg["system_prompt_ai_lang"])
        self.sys_text = str(ai_cfg["system_prompt_text"])
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    @classmethod
    def from_pretrained(
        cls,
        adapter_dir: str | Path = "release/hf_adapter",
        base_model_id: str | None = None,
        load_in_4bit: bool = True,
        device: str = "cuda",
    ) -> "AILangReasoner":
        """Load standalone folded OPLoRA adapter + Dual-Track overlay from `adapter_dir`."""
        adir = Path(adapter_dir)
        if not adir.exists():
            from huggingface_hub import snapshot_download

            adir = Path(snapshot_download(repo_id=str(adapter_dir)))
        with open(adir / "ai_lang_config.json", "r", encoding="utf-8") as f:
            ai_cfg = json.load(f)
        with open(adir / "tokenizer_overlay.json", "r", encoding="utf-8") as f:
            slot_map = dict(json.load(f).get("slots", {}))

        model_id = base_model_id or str(ai_cfg["base_model_name_or_path"])
        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=False)
        tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"

        kwargs: dict[str, Any] = {"trust_remote_code": False, "device_map": device}
        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["dtype"] = torch.bfloat16 if str(device).startswith("cuda") else torch.float32

        loader = AutoModelForImageTextToText if _is_multimodal_vlm_config(cfg) else AutoModelForCausalLM
        base_model = loader.from_pretrained(model_id, **kwargs)
        peft_model = PeftModel.from_pretrained(base_model, str(adir), is_trainable=False)

        overlay_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(adir / "dual_track_overlay.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                overlay_tensors[k] = f.get_tensor(k)

        start_id = int(ai_cfg.get("start_id", _DEFAULT_Z_START))
        base_in = peft_model.get_input_embeddings()
        base_out = peft_model.get_output_embeddings()
        peft_model.set_input_embeddings(DualTrackInferEmbedWrapper(base_in, overlay_tensors["jamo_embed.weight"], start_id))
        peft_model.set_output_embeddings(DualTrackInferLMHeadWrapper(base_out, overlay_tensors["jamo_head.weight"], start_id))
        peft_model.eval()
        return cls(model=peft_model, tokenizer=tok, ai_cfg=ai_cfg, slot_map=slot_map, device=device)

    def _format_chat(self, prompt: str, system_txt: str) -> str:
        messages = [{"role": "system", "content": system_txt}, {"role": "user", "content": prompt}]
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        mode: ModeChoice = "auto",
        max_new_tokens: int | None = None,
        do_sample: bool = False,
        temperature: float = 0.0,
    ) -> ReasoningResult:
        """Generate a single response in `ai_lang`, `text`, or `auto` routed mode."""
        eff_mode = route_prompt_mode(prompt, mode)
        return self.generate_batch(
            [prompt],
            mode=eff_mode,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            batch_size=1,
        )[0]

    @torch.no_grad()
    def generate_batch(
        self,
        prompts: Sequence[str],
        mode: ModeChoice = "ai_lang",
        max_new_tokens: int | None = None,
        do_sample: bool = False,
        temperature: float = 0.0,
        batch_size: int = 8,
    ) -> list[ReasoningResult]:
        """Batch inference grouping prompts cleanly by routed mode and Goldilocks budget."""
        if not prompts:
            return []

        eff_modes = [route_prompt_mode(p, mode) for p in prompts]
        tier_info = [
            predict_goldilocks_budget(
                p,
                self.tokenizer,
                math_budgets=self.ai_cfg.get("goldilocks_math_budgets"),
                code_budgets=self.ai_cfg.get("goldilocks_code_budgets"),
            )
            for p in prompts
        ]
        results: list[ReasoningResult | None] = [None] * len(prompts)
        indexed = list(range(len(prompts)))
        indexed.sort(key=lambda idx: (eff_modes[idx], int(max_new_tokens or tier_info[idx][1])))

        pos = 0
        while pos < len(indexed):
            first_i = indexed[pos]
            cur_mode = eff_modes[first_i]
            cur_bud = int(max_new_tokens if max_new_tokens is not None else (256 if cur_mode == "text" else tier_info[first_i][1]))
            chunk_idx: list[int] = []
            while pos < len(indexed) and len(chunk_idx) < batch_size:
                nxt = indexed[pos]
                nxt_bud = int(max_new_tokens if max_new_tokens is not None else (256 if eff_modes[nxt] == "text" else tier_info[nxt][1]))
                if eff_modes[nxt] != cur_mode or nxt_bud != cur_bud:
                    break
                chunk_idx.append(nxt)
                pos += 1

            sys_txt = self.sys_ai if cur_mode == "ai_lang" else self.sys_text
            chats = [self._format_chat(prompts[i], sys_txt) for i in chunk_idx]
            enc = self.tokenizer(
                chats, return_tensors="pt", padding=True, truncation=True, max_length=512, add_special_tokens=False
            ).to(self.model.device)
            plen = int(enc["input_ids"].shape[1])

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": cur_bud,
                "do_sample": bool(do_sample),
                "repetition_penalty": 1.0,
                "pad_token_id": self.pad_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            if do_sample and temperature > 0.0:
                gen_kwargs["temperature"] = float(temperature)
            if cur_mode == "ai_lang":
                gen_kwargs["logits_processor"] = LogitsProcessorList(
                    [
                        SelectiveJamoLoopBreaker(
                            prompt_len=plen,
                            start_id=self.start_id,
                            jamo_base_id=self.jamo_base_id,
                            codebook_size=self.codebook_size,
                            id_z_end=self.id_z_end,
                            id_reg=self.id_reg,
                            jamo_penalty=float(self.ai_cfg.get("jamo_repetition_penalty", 1.05)),
                            max_reg_tokens=int(self.ai_cfg.get("max_reg_tokens", 48)),
                        )
                    ]
                )
            else:
                gen_kwargs["suppress_tokens"] = list(range(self.start_id, self.end_id))

            _reset_stale_rope_deltas(self.model)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen = self.model.generate(**enc, **gen_kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(chunk_idx))
            vram_gb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0

            for bi, orig_i in enumerate(chunk_idx):
                oids: list[int] = []
                for tid in gen[bi, plen:].tolist():
                    if tid in (self.pad_id, self.tokenizer.eos_token_id):
                        break
                    oids.append(int(tid))
                z_ids, ans_txt = split_z_and_answer(oids, self.tokenizer, self.id_z_start, self.id_z_end)
                raw_txt = self.tokenizer.decode(oids, skip_special_tokens=True).strip()
                pretty_z = format_pretty_trace(z_ids, self.tokenizer, self.slot_map, self.start_id)
                results[orig_i] = ReasoningResult(
                    answer=ans_txt if cur_mode == "ai_lang" else raw_txt,
                    raw_text=raw_txt,
                    z_token_ids=z_ids,
                    trace_pretty=pretty_z,
                    mode_used=cur_mode,
                    tier="text" if cur_mode == "text" else tier_info[orig_i][0],
                    budget=cur_bud,
                    tokens=len(oids),
                    z_tokens=len(z_ids),
                    latency_ms=dt_ms,
                    vram_gb=vram_gb,
                )

        return [r for r in results if r is not None]

    @torch.no_grad()
    def generate_base(
        self,
        prompt: str,
        max_new_tokens: int = 512,
        system_prompt: str | None = None,
    ) -> ReasoningResult:
        """Run base `Qwen/Qwen3.5-4B` (adapter disabled & `<Z>` suppressed) for apples-to-apples comparisons."""
        sys_txt = system_prompt or "You are a helpful AI assistant. Solve carefully step by step."
        chat = self._format_chat(prompt, sys_txt)
        enc = self.tokenizer([chat], return_tensors="pt", add_special_tokens=False).to(self.model.device)
        plen = int(enc["input_ids"].shape[1])

        with self.model.disable_adapter():
            _reset_stale_rope_deltas(self.model)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen = self.model.generate(
                **enc,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                repetition_penalty=1.0,
                suppress_tokens=list(range(self.start_id, self.end_id)),
                pad_token_id=self.pad_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0

        oids = [int(t) for t in gen[0, plen:].tolist() if t not in (self.pad_id, self.tokenizer.eos_token_id)]
        raw_txt = self.tokenizer.decode(oids, skip_special_tokens=True).strip()
        vram_gb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
        return ReasoningResult(
            answer=raw_txt,
            raw_text=raw_txt,
            z_token_ids=[],
            trace_pretty="",
            mode_used="base_en_cot",
            tier="base",
            budget=int(max_new_tokens),
            tokens=len(oids),
            z_tokens=0,
            latency_ms=dt_ms,
            vram_gb=vram_gb,
        )

"""PARSE 1-Pass Parallel Prefill Verification + MASPrism Full-Attention Root-Cause Backtracing."""

from __future__ import annotations

from collections.abc import Mapping
import math
import re
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb, repeat_kv

from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache
from v2_1_interagent.gemma_overlay import format_gemma4_chat
from v2_1_interagent.protocol import AILangPacketV21


SYS_PARSE_PREFILL = (
    "You are a strict mathematical verifier. "
    "Evaluate whether the candidate steps and final answer solve the problem without any semantic or arithmetic error. "
    "Reply with a single word: Correct or Incorrect."
)

# Upper full_attention layers in Gemma-4-E4B (layer_types[i] == "full_attention", L=42)
FULL_ATTN_LAYERS: tuple[int, ...] = (17, 23, 29, 35, 41)

_ASSIGN_LHS_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$")
_COLON_LBL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_ ]{0,24})\s*:\s*(.+)$")


def _locate_text_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the transformer text decoder layers ModuleList cleanly for Gemma-4 or test mocks."""
    inner = getattr(model, "model", model)
    lm = getattr(inner, "language_model", inner)
    layers = getattr(lm, "layers", None)
    if isinstance(layers, nn.ModuleList) and len(layers) > 0:
        return layers
    for name, mod in model.named_modules():
        low = name.lower()
        if any(skip in low for skip in ("vision", "audio", "embed")):
            continue
        if isinstance(mod, nn.ModuleList) and len(mod) > 0:
            return mod
    raise RuntimeError("Could not locate decoder layers ModuleList on model.")


def _math_char_subspan(payload: str) -> tuple[int, int]:
    """Return `[start, end)` character subspan of the mathematical core inside a `<REG>` payload."""
    n = len(payload)
    if n == 0:
        return 0, 0
    m_col = _COLON_LBL_RE.match(payload)
    if m_col and not re.match(r"^\d+:\d+$", payload.strip()):
        rhs_start = payload.find(":", len(m_col.group(1))) + 1
        while rhs_start < n and payload[rhs_start].isspace():
            rhs_start += 1
        if rhs_start < n:
            return rhs_start, n
    m_eq = _ASSIGN_LHS_RE.match(payload)
    if m_eq:
        eq_pos = payload.find("=")
        rhs_start = eq_pos + 1
        while rhs_start < n and payload[rhs_start].isspace():
            rhs_start += 1
        if rhs_start < n:
            return rhs_start, n
    return 0, n


def format_packet_for_prefill(
    tok: Any,
    query: str,
    pkt: AILangPacketV21 | dict[str, Any],
    qwen_ans: str,
) -> dict[str, Any]:
    """Format problem + `<REG>` steps + answer into 1 Gemma-4 verifier Prefill and map token spans."""
    if isinstance(pkt, dict):
        pkt_obj = AILangPacketV21.from_dict(pkt)
    else:
        pkt_obj = pkt

    steps = [s.strip() for s in pkt_obj.reg_payloads() if str(s).strip()]
    ans_clean = str(qwen_ans or "").strip() or "none"

    cand_hdr = "Candidate derivation:\n"
    cursor = 0
    cand_parts: list[str] = [cand_hdr]
    cursor += len(cand_hdr)

    rel_step_spans: list[tuple[int, int]] = []
    rel_math_spans: list[tuple[int, int]] = []
    for idx, st in enumerate(steps):
        hdr = f"Step {idx + 1}: "
        st_start = cursor + len(hdr)
        st_end = st_start + len(st)
        m_rel_s, m_rel_e = _math_char_subspan(st)
        rel_step_spans.append((st_start, st_end))
        rel_math_spans.append((st_start + m_rel_s, st_start + m_rel_e))
        line = hdr + st + "\n"
        cand_parts.append(line)
        cursor += len(line)

    ans_hdr = "Final Answer: "
    rel_ans_start = cursor + len(ans_hdr)
    rel_ans_end = rel_ans_start + len(ans_clean)
    cand_parts.append(ans_hdr + ans_clean)
    cand_block = "".join(cand_parts)

    user_txt = (
        f"Problem:\n{(query or '').strip()}\n\n"
        f"{cand_block}\n\n"
        "Is the candidate derivation and final answer completely correct?"
    )
    full_str = format_gemma4_chat(tok, SYS_PARSE_PREFILL, user_txt)

    block_off = full_str.find(cand_block)
    if block_off < 0:
        block_off = max(0, len(full_str) - len(cand_block) - 64)

    step_char_spans = [(block_off + a, block_off + b) for a, b in rel_step_spans]
    math_char_spans = [(block_off + a, block_off + b) for a, b in rel_math_spans]
    ans_start, ans_end = block_off + rel_ans_start, block_off + rel_ans_end

    try:
        enc = tok(full_str, return_offsets_mapping=True, add_special_tokens=False)
        input_ids: list[int] = [int(x) for x in enc["input_ids"]]
        offsets: list[tuple[int, int]] = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
    except Exception:
        input_ids = [int(x) for x in tok.encode(full_str, add_special_tokens=False)]
        offsets = []
        pos = 0
        for tid in input_ids:
            piece = tok.decode([tid], skip_special_tokens=False)
            ln = max(1, len(piece))
            offsets.append((pos, pos + ln))
            pos += ln

    cand_start_char = block_off + len(cand_hdr)
    q_start = len(input_ids)
    for ti, (_cs, ce) in enumerate(offsets):
        if ce > cand_start_char:
            q_start = ti
            break
    q_start = max(1, min(q_start, max(1, len(input_ids) - 1)))

    def _char_span_to_tok_span(cs: int, ce: int) -> tuple[int, int]:
        hits = [ti for ti, (oa, ob) in enumerate(offsets) if ti >= q_start and ob > cs and oa < ce]
        if not hits:
            near = [ti for ti, (oa, _ob) in enumerate(offsets) if ti >= q_start and oa >= cs]
            if near:
                return near[0], near[0] + 1
            return len(input_ids) - 1, len(input_ids)
        return hits[0], hits[-1] + 1

    step_spans = [_char_span_to_tok_span(cs, ce) for cs, ce in step_char_spans]
    math_spans = [_char_span_to_tok_span(cs, ce) for cs, ce in math_char_spans]
    ans_span = _char_span_to_tok_span(ans_start, ans_end)
    if step_spans:
        q_start = max(1, min(step_spans[0][0], ans_span[0]))
    else:
        q_start = max(1, min(q_start, ans_span[0]))

    return {
        "input_ids": input_ids,
        "steps": steps,
        "q_start": int(q_start),
        "step_spans": step_spans,
        "math_spans": math_spans,
        "ans_span": ans_span,
        "verdict_pos": len(input_ids) - 1,
        "seq_len": len(input_ids),
    }


class Gemma4FullAttentionCapture:
    """Capture causal mean attention maps over trace queries from selected full-attention layers.

    Avoids `output_attentions=True` (SDPA stays active on all 42 layers; only trace query slice
    `[q_start:, :]` is projected for exact QK^T attention across `FULL_ATTN_LAYERS`).
    """

    def __init__(self, model: nn.Module, layer_indices: Sequence[int] = FULL_ATTN_LAYERS) -> None:
        self.layers = _locate_text_layers(model)
        n_layers = len(self.layers)
        self.layer_indices = tuple(int(i) for i in layer_indices if 0 <= int(i) < n_layers)
        self._handles: list[Any] = []
        self.enabled: bool = False
        self.q_start: int = 0
        self.attention_mask: torch.Tensor | None = None
        self._accum: torch.Tensor | None = None
        self._count: int = 0

    def __enter__(self) -> "Gemma4FullAttentionCapture":
        self.attach()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.detach()

    def attach(self) -> None:
        self.detach()
        for lidx in self.layer_indices:
            layer = self.layers[lidx]
            attn_mod = getattr(layer, "self_attn", layer)

            def _make_hook():
                def _hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], _out: Any) -> None:
                    if not self.enabled:
                        return
                    hidden_states = kwargs.get("hidden_states", args[0] if args else None)
                    pos_emb = kwargs.get("position_embeddings", args[1] if len(args) > 1 else None)
                    if hidden_states is None or pos_emb is None:
                        return
                    cos, sin = pos_emb
                    bsz, seq_len, _ = hidden_states.shape
                    qs = max(0, min(int(self.q_start), seq_len - 1))
                    q_len = seq_len - qs
                    head_dim = int(getattr(mod, "head_dim"))
                    n_kv_groups = int(getattr(mod, "num_key_value_groups", 1))
                    scaling = float(getattr(mod, "scaling", 1.0))

                    # Trace queries only: [B, q_len, H_q, D_head] -> [B, H_q, q_len, D_head]
                    h_q = hidden_states[:, qs:, :]
                    cos_q = cos[:, qs:, :] if cos.shape[1] == seq_len else cos
                    sin_q = sin[:, qs:, :] if sin.shape[1] == seq_len else sin
                    q = mod.q_proj(h_q).view(bsz, q_len, -1, head_dim)
                    if hasattr(mod, "q_norm") and mod.q_norm is not None:
                        q = mod.q_norm(q)
                    q = apply_rotary_pos_emb(q, cos_q, sin_q, unsqueeze_dim=2).transpose(1, 2)

                    # Read shared KV (`KVSharingDict(UserDict)` is a `Mapping`, NOT `dict`) for store/reuse layers
                    use_shared = bool(getattr(mod, "is_kv_shared_layer", False) or getattr(mod, "store_full_length_kv", False))
                    shared_kv = kwargs.get("shared_kv_states")
                    layer_type = getattr(mod, "layer_type", "full_attention")
                    if use_shared and isinstance(shared_kv, Mapping) and layer_type in shared_kv:
                        k = shared_kv[layer_type][0]
                    elif hasattr(mod, "k_proj") and mod.k_proj is not None:
                        k = mod.k_proj(hidden_states).view(bsz, seq_len, -1, head_dim)
                        if hasattr(mod, "k_norm") and mod.k_norm is not None:
                            k = mod.k_norm(k)
                        k = apply_rotary_pos_emb(k, cos, sin, unsqueeze_dim=2).transpose(1, 2)
                    else:
                        raise RuntimeError(f"KV state missing for layer_type={layer_type} on shared attention layer")

                    k_rep = repeat_kv(k, n_kv_groups)
                    scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * scaling

                    # Exact causal mask for query positions [qs .. seq_len-1] against keys [0 .. seq_len-1]
                    dev = scores.device
                    q_pos = torch.arange(qs, seq_len, device=dev).unsqueeze(1)
                    k_pos = torch.arange(seq_len, device=dev).unsqueeze(0)
                    invalid = (k_pos > q_pos).unsqueeze(0).unsqueeze(0)
                    if self.attention_mask is not None:
                        pad_invalid = (self.attention_mask[:, :seq_len].to(dev) == 0).unsqueeze(1).unsqueeze(1)
                        invalid = invalid | pad_invalid
                    scores = scores.masked_fill(invalid, -1e9)
                    probs = F.softmax(scores, dim=-1).mean(dim=1).detach().cpu()  # [B, q_len, seq_len]

                    if self._accum is None:
                        self._accum = probs
                    else:
                        self._accum = self._accum + probs
                    self._count += 1

                return _hook

            self._handles.append(attn_mod.register_forward_hook(_make_hook(), with_kwargs=True))

    def detach(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()
        self.reset()

    def reset(self) -> None:
        self._accum = None
        self._count = 0

    def mean_attention(self) -> torch.Tensor | None:
        if self._accum is None or self._count <= 0:
            return None
        return self._accum / float(self._count)


def _to_np1d(arr: Any) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().float().numpy().reshape(-1)
    return np.asarray(arr, dtype=np.float32).reshape(-1)


def compute_parse_and_masprism_from_arrays(
    tok_nll: Any,
    tok_margin: Any,
    mean_attn: Any,
    q_start: int,
    step_spans: Sequence[tuple[int, int]],
    math_spans: Sequence[tuple[int, int]],
    ans_span: tuple[int, int],
    sympy_fail_idx: int | None = None,
    verdict_pos: int | None = None,
    p_prefill_valid: float = 0.5,
) -> dict[str, Any]:
    """Compute PARSE prefill confidence metrics and MASPrism verdict/symptom attention backtracing."""
    nll = _to_np1d(tok_nll)
    margin = np.clip(_to_np1d(tok_margin), 1e-6, 1.0)
    if isinstance(mean_attn, torch.Tensor):
        attn = mean_attn.detach().cpu().float().numpy()
    else:
        attn = np.asarray(mean_attn, dtype=np.float32)

    q_len = int(nll.shape[0])
    k_steps = len(step_spans)
    v_rel = (int(verdict_pos) - int(q_start)) if verdict_pos is not None else (q_len - 1)
    v_rel = max(0, min(v_rel, attn.shape[0] - 1))

    def _slice_stats(span: tuple[int, int]) -> dict[str, Any]:
        ts, te = int(span[0]) - int(q_start), int(span[1]) - int(q_start)
        ts = max(0, min(ts, q_len - 1))
        te = max(ts + 1, min(te, q_len))
        s_nll = nll[ts:te]
        s_mar = margin[ts:te]
        mean_nll = float(np.mean(s_nll))
        max_nll = float(np.max(s_nll))
        mean_mar = float(np.mean(s_mar))
        geom_mar = float(np.exp(np.mean(np.log(np.clip(s_mar, 1e-6, 1.0)))))
        min_mar = float(np.min(s_mar))
        return {
            "tok_len": int(te - ts),
            "mean_nll": mean_nll,
            "max_nll": max_nll,
            "mean_margin": mean_mar,
            "geom_margin": geom_mar,
            "min_margin": min_mar,
        }

    step_metrics: list[dict[str, Any]] = []
    anomalies: list[float] = []
    for idx in range(k_steps):
        full_st = _slice_stats(step_spans[idx])
        math_st = _slice_stats(math_spans[idx]) if idx < len(math_spans) else full_st
        anom = float(math_st["mean_nll"] * (1.0 - math_st["geom_margin"]))
        step_metrics.append(
            {
                "step_idx": idx,
                **full_st,
                "math_mean_nll": float(math_st["mean_nll"]),
                "math_geom_margin": float(math_st["geom_margin"]),
                "math_min_margin": float(math_st["min_margin"]),
                "anomaly": anom,
            }
        )
        anomalies.append(anom)

    ans_st = _slice_stats(ans_span)
    ans_anom = float(ans_st["mean_nll"] * (1.0 - ans_st["geom_margin"]))
    all_anom = anomalies + [ans_anom]

    # Identify primary symptom step s* in 0..K (where K denotes Answer span)
    if sympy_fail_idx is not None and 0 <= int(sympy_fail_idx) < k_steps:
        s_star = int(sympy_fail_idx)
    else:
        s_star = int(np.argmax(all_anom))

    symptom_span = step_spans[s_star] if s_star < k_steps else ans_span
    qs_rel = max(0, min(int(symptom_span[0]) - int(q_start), q_len - 1))
    qe_rel = max(qs_rel + 1, min(int(symptom_span[1]) - int(q_start), q_len))

    # Full-trace Verdict-to-Step attention shares across all K steps
    v_norm_all: list[float] = []
    for j in range(k_steps):
        ks, ke = int(step_spans[j][0]), int(step_spans[j][1])
        ks = max(0, min(ks, attn.shape[1] - 1))
        ke = max(ks + 1, min(ke, attn.shape[1]))
        v_mass = float(attn[v_rel, ks:ke].sum())
        v_norm_all.append(v_mass / math.sqrt(float(max(1, ke - ks))))
    v_sum = sum(v_norm_all) + 1e-8
    verdict_attn_shares = [nv / v_sum for nv in v_norm_all]

    # MASPrism root-cause backtracing across earlier steps j < min(s*, K)
    upper_j = min(s_star, k_steps)
    sym_norm_attn: list[float] = []
    for j in range(upper_j):
        ks, ke = int(step_spans[j][0]), int(step_spans[j][1])
        ks = max(0, min(ks, attn.shape[1] - 1))
        ke = max(ks + 1, min(ke, attn.shape[1]))
        mass_per_q = attn[qs_rel:qe_rel, ks:ke].sum(axis=1)
        sym_norm_attn.append(float(np.mean(mass_per_q)) / math.sqrt(float(max(1, ke - ks))))

    sym_sum = sum(sym_norm_attn) + 1e-8
    sym_shares = [nv / sym_sum for nv in sym_norm_attn]
    v_sub = [verdict_attn_shares[j] for j in range(upper_j)]
    v_sub_sum = sum(v_sub) + 1e-8
    v_sub_shares = [x / v_sub_sum for x in v_sub]

    combined_attn = [
        v_sub_shares[j] if s_star == k_steps else (0.60 * v_sub_shares[j] + 0.40 * sym_shares[j])
        for j in range(upper_j)
    ]
    backtrace_scores = [combined_attn[j] * (0.25 + anomalies[j]) for j in range(upper_j)]

    if upper_j == 0:
        j_star = 0
        backtraced = False
    else:
        j_bt = int(np.argmax(backtrace_scores))
        if s_star == k_steps:
            if verdict_attn_shares[j_bt] >= (1.10 / float(max(1, k_steps))) or anomalies[j_bt] >= 0.20:
                j_star = j_bt
                backtraced = True
            else:
                j_star = k_steps
                backtraced = False
        else:
            if combined_attn[j_bt] >= (1.15 / float(max(1, s_star))) and anomalies[j_bt] >= 0.25 * anomalies[s_star]:
                j_star = j_bt
                backtraced = True
            else:
                j_star = s_star
                backtraced = False

    if k_steps > 0:
        worst_step_nll = float(max(sm["math_mean_nll"] for sm in step_metrics))
        min_step_geom_margin = float(min(sm["math_geom_margin"] for sm in step_metrics))
        min_step_margin = float(min(sm["math_min_margin"] for sm in step_metrics))
    else:
        worst_step_nll = float(ans_st["mean_nll"])
        min_step_geom_margin = float(ans_st["geom_margin"])
        min_step_margin = float(ans_st["min_margin"])

    trace_mean_nll = float(np.mean(nll))
    trace_geom_margin = float(np.exp(np.mean(np.log(margin))))
    pv = float(max(1e-4, min(1.0 - 1e-4, p_prefill_valid)))
    verdict_margin = float(min(1.0, pv / max(pv, 1.0 - pv)))

    return {
        "n_steps": int(k_steps),
        "step_metrics": step_metrics,
        "p_prefill_valid": pv,
        "verdict_margin": verdict_margin,
        "ans_mean_nll": float(ans_st["mean_nll"]),
        "ans_geom_margin": float(ans_st["geom_margin"]),
        "ans_min_margin": float(ans_st["min_margin"]),
        "ans_anomaly": float(ans_anom),
        "worst_step_mean_nll": worst_step_nll,
        "min_step_geom_margin": min_step_geom_margin,
        "min_step_margin": min_step_margin,
        "trace_mean_nll": trace_mean_nll,
        "trace_geom_margin": trace_geom_margin,
        "symptom_step": int(s_star),
        "root_cause_step": int(j_star),
        "backtraced": bool(backtraced),
        "prefix_keep_len": int(j_star),
        "prefill_only_keep_len": int(min(s_star, k_steps)),
        "verdict_attn_shares": [round(float(x), 5) for x in verdict_attn_shares],
        "attn_shares": [round(float(x), 5) for x in sym_shares],
        "attn_backtrace_scores": [round(float(x), 5) for x in backtrace_scores],
    }


def _first_sympy_fail_idx(pkt: AILangPacketV21 | dict[str, Any], rec: dict[str, Any]) -> int | None:
    ev = rec.get("evidentiality")
    if isinstance(ev, dict):
        steps = ev.get("tagged_steps")
        if isinstance(steps, list):
            for i, st in enumerate(steps):
                if isinstance(st, dict) and str(st.get("sympy_status", "")) == "fail":
                    return int(st.get("index", i))
        hyp = ev.get("earliest_hyp_idx")
        if int(rec.get("sympy_fail", 0)) > 0 and hyp is not None:
            return int(hyp)
    return None


def _run_prefill_forward_chunk(
    model: nn.Module,
    tok: Any,
    cap: Gemma4FullAttentionCapture,
    items: Sequence[dict[str, Any]],
    formatted_items: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], float]:
    """Run one padded batch through Gemma-4 with causal trace-only full-attention capture."""
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    max_len = max(f["seq_len"] for f in formatted_items)
    bsz = len(items)
    inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device="cuda")
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device="cuda")

    left_pads: list[int] = []
    q_starts_padded: list[int] = []
    for bi, f in enumerate(formatted_items):
        lpad = max_len - int(f["seq_len"])
        left_pads.append(lpad)
        q_starts_padded.append(lpad + int(f["q_start"]))
        inp[bi, lpad:] = torch.tensor(f["input_ids"], dtype=torch.long, device="cuda")
        attn_mask[bi, lpad:] = 1

    min_q_start = max(1, min(q_starts_padded))
    cap.reset()
    cap.q_start = int(min_q_start)
    cap.attention_mask = attn_mask
    cap.enabled = True

    _reset_stale_rope_deltas(model)
    id_cor = int(tok.encode("Correct", add_special_tokens=False)[0])
    id_yes = int(tok.encode("Yes", add_special_tokens=False)[0])
    id_inc = int(tok.encode("Incorrect", add_special_tokens=False)[0])
    id_no = int(tok.encode("No", add_special_tokens=False)[0])

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model(input_ids=inp, attention_mask=attn_mask, use_cache=False)
        last_logits = out.logits[:, -1, :].float()
        l_ok = torch.logsumexp(last_logits[:, [id_cor, id_yes]], dim=-1)
        l_bad = torch.logsumexp(last_logits[:, [id_inc, id_no]], dim=-1)
        p_valid_all = torch.sigmoid(l_ok - l_bad).cpu().tolist()
        # Slice trace prediction logits BEFORE log_softmax so prompt vocab tensor is never materialized in fp32
        trace_logits = out.logits[:, min_q_start - 1 : max_len - 1, :].float()
        del out, last_logits
        log_probs = F.log_softmax(trace_logits, dim=-1)
        top1_lp = log_probs.max(dim=-1).values  # [B, q_len_padded]
        targets = inp[:, min_q_start:max_len].unsqueeze(-1)
        draft_lp = log_probs.gather(-1, targets).squeeze(-1)  # [B, q_len_padded]
        tok_nll_all = (-draft_lp).detach().cpu().numpy()
        tok_margin_all = torch.clamp(torch.exp(draft_lp - top1_lp), min=1e-6, max=1.0).detach().cpu().numpy()
        del trace_logits, log_probs, top1_lp, draft_lp, targets
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    cap.enabled = False

    mean_attn = cap.mean_attention()
    if mean_attn is None:
        raise RuntimeError("Gemma4FullAttentionCapture collected zero layers.")
    mean_attn_np = mean_attn.numpy()  # [B, q_len_padded, max_len]
    cap.reset()
    cap.attention_mask = None
    del inp, attn_mask

    trace_lens = [int(f["seq_len"] - f["q_start"]) for f in formatted_items]
    sum_trace_len = max(1, sum(trace_lens))
    # Amortized batch ms weighted fairly by trace length (and report total seq_len too)
    results: list[dict[str, Any]] = []
    for bi, (rec, f) in enumerate(zip(items, formatted_items)):
        lpad = left_pads[bi]
        qs_unpad = int(f["q_start"])
        qs_pad = q_starts_padded[bi]
        offset_q = qs_pad - min_q_start
        q_len_i = int(f["seq_len"] - qs_unpad)

        nll_i = tok_nll_all[bi, offset_q : offset_q + q_len_i]
        mar_i = tok_margin_all[bi, offset_q : offset_q + q_len_i]
        attn_i = mean_attn_np[bi, offset_q : offset_q + q_len_i, lpad:]

        pkt = AILangPacketV21.from_dict(rec["packet"])
        sym_fail_idx = _first_sympy_fail_idx(pkt, rec)
        parsed = compute_parse_and_masprism_from_arrays(
            tok_nll=nll_i,
            tok_margin=mar_i,
            mean_attn=attn_i,
            q_start=qs_unpad,
            step_spans=f["step_spans"],
            math_spans=f["math_spans"],
            ans_span=f["ans_span"],
            sympy_fail_idx=sym_fail_idx,
            verdict_pos=int(f["verdict_pos"]),
            p_prefill_valid=float(p_valid_all[bi]),
        )
        parsed["example_id"] = str(rec["example_id"])
        parsed["steps"] = list(f["steps"])
        parsed["seq_len"] = int(f["seq_len"])
        parsed["trace_len"] = int(q_len_i)
        parsed["prefill_ms_b8"] = float(wall_ms * (trace_lens[bi] / float(sum_trace_len)))
        results.append(parsed)

    return results, float(wall_ms)


def run_gemma_parse_prefill_batch(
    model: nn.Module,
    tok: Any,
    records: Sequence[dict[str, Any]],
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
    tag: str = "parse_prefill",
) -> tuple[dict[str, dict[str, Any]], float]:
    """Run 1-pass PARSE + MASPrism parallel prefill across all records, verifying VRAM guard."""
    if not records:
        return {}, 0.0
    tok.padding_side = "left"
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id

    formatted: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for rec in records:
        f = format_packet_for_prefill(tok, rec["query"], rec["packet"], rec.get("qwen_ans", ""))
        formatted.append((rec, f))

    # Length-sort to minimize left padding waste without changing semantics
    order = sorted(range(len(formatted)), key=lambda idx: formatted[idx][1]["seq_len"])
    out_map: dict[str, dict[str, Any]] = {}
    peak_vram = 0.0
    done = 0

    model.eval()
    with Gemma4FullAttentionCapture(model, layer_indices=FULL_ATTN_LAYERS) as cap:
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            b_recs = [formatted[i][0] for i in idxs]
            b_fmts = [formatted[i][1] for i in idxs]
            res_list, _ = _run_prefill_forward_chunk(model, tok, cap, b_recs, b_fmts)
            for res in res_list:
                out_map[res["example_id"]] = res
            clear_cuda_cache()
            peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_{start}"))
            done += len(idxs)
            if done % 80 == 0 or done == len(order):
                print(f"[{tag}] {done}/{len(order)} vram={peak_vram:.2f}GB", flush=True)

    return out_map, float(peak_vram)


def benchmark_prefill_b1(
    model: nn.Module,
    tok: Any,
    sample_records: Sequence[dict[str, Any]],
    n_warmup: int = 3,
    n_iters: int = 15,
) -> dict[str, Any]:
    """Measure real B=1 1-pass PARSE+MASPrism latency on Gemma-4."""
    if not sample_records:
        raise ValueError("benchmark_prefill_b1 requires at least 1 sample record.")
    model.eval()
    fmts = [format_packet_for_prefill(tok, r["query"], r["packet"], r.get("qwen_ans", "")) for r in sample_records]
    times_ms: list[float] = []
    with Gemma4FullAttentionCapture(model, layer_indices=FULL_ATTN_LAYERS) as cap:
        for i in range(n_warmup):
            idx = i % len(sample_records)
            _run_prefill_forward_chunk(model, tok, cap, [sample_records[idx]], [fmts[idx]])
        for i in range(n_iters):
            idx = i % len(sample_records)
            _, wall_ms = _run_prefill_forward_chunk(model, tok, cap, [sample_records[idx]], [fmts[idx]])
            times_ms.append(float(wall_ms))
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "n_iters": int(n_iters),
        "prefill_b1_median_ms": round(float(np.median(arr)), 2),
        "prefill_b1_mean_ms": round(float(np.mean(arr)), 2),
        "prefill_b1_min_ms": round(float(np.min(arr)), 2),
        "prefill_b1_max_ms": round(float(np.max(arr)), 2),
        "mean_seq_len": round(float(np.mean([f["seq_len"] for f in fmts])), 1),
    }

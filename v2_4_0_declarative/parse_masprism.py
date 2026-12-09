"""1-Pass PARSE Prefill Verification + MASPrism Full-Attention Root-Cause Backtracing for Pure Declarative Traces."""

from __future__ import annotations

import re
import time
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache
from v2_1_interagent.gemma_overlay import format_gemma4_chat
from v2_4_0_declarative.declarative_format import (
    SYS_DECL_PARSE,
    check_declarative_sympy_consistency,
    format_parse_user_prompt,
    parse_declarative_trace,
)
from v2_4_pareto.prefill_verifier import (
    FULL_ATTN_LAYERS,
    Gemma4FullAttentionCapture,
    _math_char_subspan,
    compute_parse_and_masprism_from_arrays,
)


def _first_token_ids(tok: Any, words: Sequence[str]) -> list[int]:
    ids: list[int] = []
    for w in words:
        enc = tok.encode(w, add_special_tokens=False)
        if enc:
            tid = int(enc[0])
            if tid not in ids:
                ids.append(tid)
    if not ids and tok.eos_token_id is not None:
        ids.append(int(tok.eos_token_id))
    return ids


def format_declarative_for_prefill(
    tok: Any,
    query: str,
    steps: Sequence[str],
    candidate_ans: str,
) -> dict[str, Any]:
    """Encode declarative steps + answer into Gemma-4 chat prefill and map per-step token spans."""
    clean_steps = [str(s).strip() for s in steps if str(s).strip()]
    if not clean_steps:
        clean_steps = [f"result = {candidate_ans or 'none'}"]
    ans_clean = str(candidate_ans or "").strip() or "none"

    user_txt = format_parse_user_prompt(query, clean_steps, ans_clean)
    full_str = format_gemma4_chat(tok, SYS_DECL_PARSE, user_txt)

    cand_hdr = "Candidate derivation:\n"
    block_off = full_str.find(cand_hdr)
    if block_off < 0:
        block_off = max(0, len(full_str) - len(user_txt))

    cursor = full_str.find(cand_hdr, max(0, block_off))
    if cursor < 0:
        cursor = block_off
    else:
        cursor += len(cand_hdr)

    step_char_spans: list[tuple[int, int]] = []
    math_char_spans: list[tuple[int, int]] = []
    for st in clean_steps:
        pos_st = full_str.find(st, cursor)
        if pos_st < 0:
            pos_st = cursor
        st_start = pos_st
        st_end = pos_st + len(st)
        m_rel_s, m_rel_e = _math_char_subspan(st)
        step_char_spans.append((st_start, st_end))
        math_char_spans.append((st_start + m_rel_s, st_start + m_rel_e))
        cursor = st_end

    ans_hdr = "Final Answer: "
    ans_hdr_pos = full_str.find(ans_hdr, cursor)
    if ans_hdr_pos >= 0:
        ans_start = ans_hdr_pos + len(ans_hdr)
    else:
        ans_start = max(cursor, len(full_str) - len(ans_clean) - 16)
    ans_end = min(len(full_str), ans_start + len(ans_clean))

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

    # Bound max prefill length safely at 896 tokens from left if ever needed
    q_start = len(input_ids)
    first_step_c = step_char_spans[0][0] if step_char_spans else ans_start
    for ti, (_cs, ce) in enumerate(offsets):
        if ce > first_step_c:
            q_start = ti
            break
    q_start = max(1, min(q_start, max(1, len(input_ids) - 1)))

    def _char_to_tok(cs: int, ce: int) -> tuple[int, int]:
        hits = [ti for ti, (oa, ob) in enumerate(offsets) if ti >= q_start and ob > cs and oa < ce]
        if not hits:
            near = [ti for ti, (oa, _ob) in enumerate(offsets) if ti >= q_start and oa >= cs]
            if near:
                return near[0], near[0] + 1
            return len(input_ids) - 1, len(input_ids)
        return hits[0], hits[-1] + 1

    step_spans = [_char_to_tok(cs, ce) for cs, ce in step_char_spans]
    math_spans = [_char_to_tok(cs, ce) for cs, ce in math_char_spans]
    ans_span = _char_to_tok(ans_start, ans_end)
    if step_spans:
        q_start = max(1, min(step_spans[0][0], ans_span[0]))
    else:
        q_start = max(1, min(q_start, ans_span[0]))

    return {
        "input_ids": input_ids,
        "steps": clean_steps,
        "q_start": int(q_start),
        "step_spans": step_spans,
        "math_spans": math_spans,
        "ans_span": ans_span,
        "verdict_pos": len(input_ids) - 1,
        "seq_len": len(input_ids),
    }


@torch.no_grad()
def run_declarative_parse_masprism_batch(
    model: nn.Module,
    tok: Any,
    items: Sequence[dict[str, Any]],
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
    tag: str = "decl_parse",
) -> tuple[list[dict[str, Any]], float]:
    """Run 1-pass PARSE Prefill (0 decode tokens) + MASPrism Full-Attention Backtracing."""
    if not items:
        return [], 0.0
    tok.padding_side = "left"
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    pos_ids = _first_token_ids(tok, ("Valid", " Valid", "Correct", " Correct"))
    neg_ids = _first_token_ids(tok, ("Invalid", " Invalid", "Incorrect", " Incorrect"))

    prepared: list[tuple[int, dict[str, Any], int | None]] = []
    for idx, it in enumerate(items):
        raw_txt = str(it.get("qwen_text", "") or "")
        tr = parse_declarative_trace(raw_txt)
        sym = check_declarative_sympy_consistency(tr)
        sym_idx = sym["first_fail_idx"]
        enc_info = format_declarative_for_prefill(
            tok,
            str(it.get("query", "")),
            tr.steps,
            str(it.get("qwen_ans", tr.answer) or ""),
        )
        prepared.append((idx, enc_info, sym_idx))

    # Process length-sorted batches for minimal padding overhead
    # Keep B=1 for attention capture per item inside prefill pass or B=chunk when shapes match cleanly.
    # For clean exact QK^T attention slicing with minimal padding, run forward B=batch_size for logits & P_valid,
    # and compute per-sample MASPrism attention via Gemma4FullAttentionCapture!
    prepared_sorted = sorted(prepared, key=lambda x: x[1]["seq_len"])
    out_rows: dict[int, dict[str, Any]] = {}
    peak_vram = 0.0
    model.eval()

    with Gemma4FullAttentionCapture(model, layer_indices=FULL_ATTN_LAYERS) as cap:
        idx_cursor = 0
        while idx_cursor < len(prepared_sorted):
            raw_chunk = prepared_sorted[idx_cursor : idx_cursor + batch_size]
            max_len_probe = min(896, max(c[1]["seq_len"] for c in raw_chunk))
            # Cap prefill token-vocab footprint (`bsz * max_len <= 2048`) to keep Gemma4 GPU-PLE logits <= 1.07 GB
            safe_bsz = max(1, min(len(raw_chunk), 2048 // max(1, max_len_probe)))
            chunk = raw_chunk[:safe_bsz]
            idx_cursor += len(chunk)

            bsz = len(chunk)
            max_len = min(896, max(c[1]["seq_len"] for c in chunk))
            inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros((bsz, max_len), dtype=torch.long, device="cuda")
            lp_list: list[int] = []
            q_starts_padded: list[int] = []

            for bi, (_idx, einfo, _sfi) in enumerate(chunk):
                ids = einfo["input_ids"]
                if len(ids) > max_len:
                    drop = len(ids) - max_len
                    ids = ids[drop:]
                    qs = max(1, einfo["q_start"] - drop)
                else:
                    drop = 0
                    qs = einfo["q_start"]
                lp = max_len - len(ids)
                inp[bi, lp:] = torch.tensor(ids, dtype=torch.long, device="cuda")
                mask[bi, lp:] = 1
                lp_list.append(lp)
                q_starts_padded.append(lp + qs)

            batch_qs = max(1, min(q_starts_padded))
            cap.reset()
            cap.q_start = batch_qs
            cap.attention_mask = mask
            cap.enabled = True
            _reset_stale_rope_deltas(model)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(input_ids=inp, attention_mask=mask, use_cache=False)
            last_logits = out.logits[:, -1, :].float()
            l_ok = torch.logsumexp(last_logits[:, pos_ids], dim=-1)
            l_bad = torch.logsumexp(last_logits[:, neg_ids], dim=-1)
            p_valids = torch.sigmoid(l_ok - l_bad).detach().cpu().tolist()

            # Exact token NLL & top-2 probability margin per sample (avoids 3x [B, L, 262k] fp32 allocations)
            shift_targets = inp[:, batch_qs:max_len]
            nll_rows: list[np.ndarray] = []
            mar_rows: list[np.ndarray] = []
            for bi in range(bsz):
                s_bi = out.logits[bi, batch_qs - 1 : max_len - 1, :].float()
                lse_bi = torch.logsumexp(s_bi, dim=-1, keepdim=True)
                tgt_l = s_bi.gather(-1, shift_targets[bi].unsqueeze(-1)).squeeze(-1)
                nll_rows.append((lse_bi.squeeze(-1) - tgt_l).detach().cpu().numpy())
                top2_l = s_bi.topk(2, dim=-1).values
                top2_p = torch.exp(top2_l - lse_bi)
                mar_rows.append((top2_p[:, 0] - top2_p[:, 1]).detach().cpu().numpy())
                del s_bi, lse_bi, tgt_l, top2_l, top2_p
            tok_nll_all = np.stack(nll_rows, axis=0)
            tok_mar_all = np.stack(mar_rows, axis=0)
            mean_attn_all = cap.mean_attention()  # [B, q_len_all, max_len]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            cap.enabled = False

            tot_toks = max(1, sum(min(c[1]["seq_len"], max_len) for c in chunk))
            for bi, (orig_idx, einfo, sym_fail_idx) in enumerate(chunk):
                lp = lp_list[bi]
                orig_seq = einfo["seq_len"]
                drop = max(0, orig_seq - max_len)
                shift = lp - drop
                q_s_pad = max(batch_qs, lp + max(1, einfo["q_start"] - drop))
                rel_off = q_s_pad - batch_qs

                def _adj_span(sp_pair: tuple[int, int]) -> tuple[int, int]:
                    a = max(q_s_pad, min(max_len - 1, sp_pair[0] + shift))
                    b = max(a + 1, min(max_len, sp_pair[1] + shift))
                    return int(a), int(b)

                adj_steps = [_adj_span(s) for s in einfo["step_spans"]]
                adj_maths = [_adj_span(s) for s in einfo["math_spans"]]
                adj_ans = _adj_span(einfo["ans_span"])

                nll_i = tok_nll_all[bi, rel_off:]
                mar_i = tok_mar_all[bi, rel_off:]
                attn_i = mean_attn_all[bi, rel_off:, :] if mean_attn_all is not None else np.ones((max(1, len(nll_i)), max_len), dtype=np.float32) / float(max_len)

                mp = compute_parse_and_masprism_from_arrays(
                    tok_nll=nll_i,
                    tok_margin=mar_i,
                    mean_attn=attn_i,
                    q_start=q_s_pad,
                    step_spans=adj_steps,
                    math_spans=adj_maths,
                    ans_span=adj_ans,
                    p_prefill_valid=float(p_valids[bi]),
                    verdict_pos=max_len - 1,
                    sympy_fail_idx=sym_fail_idx,
                )
                mp["steps"] = einfo["steps"]
                mp["prefill_tokens"] = int(min(orig_seq, max_len))
                mp["prefill_ms"] = float(wall_ms * (mp["prefill_tokens"] / float(tot_toks)))
                out_rows[orig_idx] = mp

            del out, last_logits, l_ok, l_bad, shift_targets, inp, mask, mean_attn_all
            clear_cuda_cache()
            peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_{idx_cursor}"))

    ordered = [out_rows[i] for i in range(len(items))]
    return ordered, peak_vram


@torch.no_grad()
def benchmark_decl_parse_b1(
    model: nn.Module,
    tok: Any,
    items: Sequence[dict[str, Any]],
    n_iters: int = 12,
) -> dict[str, Any]:
    """Measure isolated B=1 1-Pass PARSE Prefill latency (ms) on GPU-PLE RTX 5080."""
    sample = list(items[: max(1, min(n_iters, len(items)))])
    if not sample:
        return {"n_iters": 0, "prefill_b1_median_ms": 0.0}
    # Warmup
    _, _ = run_declarative_parse_masprism_batch(model, tok, sample[:2], batch_size=1, tag="bench_warm")
    lats: list[float] = []
    toks: list[int] = []
    for it in sample:
        res, _ = run_declarative_parse_masprism_batch(model, tok, [it], batch_size=1, tag="bench_b1")
        lats.append(float(res[0]["prefill_ms"]))
        toks.append(int(res[0]["prefill_tokens"]))
    return {
        "n_iters": len(lats),
        "prefill_b1_median_ms": round(float(np.median(lats)), 2),
        "prefill_b1_mean_ms": round(float(np.mean(lats)), 2),
        "prefill_b1_min_ms": round(float(np.min(lats)), 2),
        "prefill_b1_max_ms": round(float(np.max(lats)), 2),
        "mean_seq_len": round(float(np.mean(toks)), 1),
    }

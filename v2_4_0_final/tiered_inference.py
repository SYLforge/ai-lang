"""Step 2: Domain-Agnostic 3-Tier Continuation Batching (`128 -> 256 -> 512`), Relay, & B=1 Audit."""

from __future__ import annotations

import gc
import time
from typing import Any, Sequence

import numpy as np
import torch
from transformers import LogitsProcessorList

from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache
from v2_1_interagent.gemma_overlay import format_gemma4_chat, get_gemma4_eos_ids, load_gemma4_text_4bit
from v2_1_interagent.stageA_textmas import _format_qwen_chat
from v2_2_ecc_hsrm.hsrm import (
    DEFAULT_HSRM_LAYERS,
    SCALAR_FEATURE_DIM,
    BatchedHSRMEnsemble,
    RichLogprobCollector,
    ZeroOverheadHSRMCollector,
    benchmark_hsrm_latency_ms,
    extract_scalar_features,
    load_hsrm_ensemble,
)
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
from v2_4_0_declarative.declarative_format import (
    SYS_DECL_RELAY_RECV,
    SYS_DECL_RELAY_SEND,
    SYS_DECL_REPAIR_PREFIX,
    SYS_DECL_SOLVE,
    check_declarative_sympy_consistency,
    format_repair_prefix_user_prompt,
    parse_declarative_trace,
    truncate_steps_from_masprism,
)
from v2_4_0_declarative.train_declarative_oplora import _find_ans_token_start
from v2_4_0_tournament.ai_kernel import build_ai_kernel_prompt, execute_ai_kernel
from v2_hangul.data import CommExample, verify_answer


def _pack_anchored_states(
    h_seq: torch.Tensor,
    gen_ids: list[int],
    id_z_end: int,
    eos_ids: set[int],
) -> torch.Tensor:
    """Assemble `(4, num_layers, hidden_size)` fp16 anchored states from concatenated tier steps."""
    n_steps, n_layers, h_dim = int(h_seq.shape[0]), int(h_seq.shape[1]), int(h_seq.shape[2])
    if n_steps <= 0:
        return torch.zeros((4, n_layers, h_dim), dtype=torch.float16)

    effective_len = len(gen_ids)
    for idx, tid in enumerate(gen_ids):
        if tid in eos_ids:
            effective_len = idx + 1
            break
    max_valid_step = min(max(0, effective_len - 1), n_steps - 1)

    h_prompt = h_seq[0]
    z_end_pos = None
    for idx, tid in enumerate(gen_ids[:effective_len]):
        if tid == id_z_end:
            z_end_pos = idx
            break
    z_end_step = min(z_end_pos + 1, max_valid_step) if z_end_pos is not None else 0
    h_z_end = h_seq[z_end_step]

    ans_start = (z_end_pos + 2) if z_end_pos is not None else 1
    ans_end = max_valid_step
    if ans_start <= ans_end:
        h_ans_mean = h_seq[ans_start : ans_end + 1].float().mean(dim=0).to(torch.float16)
    else:
        h_ans_mean = h_seq[max_valid_step]
    h_last = h_seq[max_valid_step]
    return torch.stack([h_prompt, h_z_end, h_ans_mean, h_last], dim=0).to(torch.float16)


@torch.no_grad()
def extract_prompt_hidden_states_prefill(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    group_keys: Sequence[str],
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
    tag: str = "pregen_prefill",
) -> tuple[torch.Tensor, list[float], list[int], float]:
    """Run ~18ms/item 1-pass prompt prefill to capture prompt-end `(3, 2560)` states."""
    n = len(prompts)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    pad_id = int(tok.pad_token_id)

    h_buf = torch.zeros((n, len(DEFAULT_HSRM_LAYERS), 2560), dtype=torch.float16)
    ms_out = [0.0] * n
    plens = [0] * n
    peak_vram = 0.0
    model.eval()

    suite_groups: dict[str, list[int]] = {}
    for i, gk in enumerate(group_keys):
        suite_groups.setdefault(str(gk), []).append(i)

    batches: list[list[int]] = []
    for idxs in suite_groups.values():
        idxs_s = sorted(idxs, key=lambda idx: len(prompts[idx]))
        for st in range(0, len(idxs_s), batch_size):
            batches.append(idxs_s[st : st + batch_size])

    for b_no, b_idxs in enumerate(batches):
        enc = tok(
            [prompts[i] for i in b_idxs],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
            add_special_tokens=False,
        ).to("cuda")
        plen = int(enc["input_ids"].shape[1])
        with ZeroOverheadHSRMCollector(model, batch_size=len(b_idxs), max_steps=1, layer_indices=DEFAULT_HSRM_LAYERS) as col:
            _reset_stale_rope_deltas(model)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            torch.cuda.synchronize()
            b_ms = (time.perf_counter() - t0) * 1000.0
            for bi, orig_i in enumerate(b_idxs):
                h_buf[orig_i].copy_(col.buffer[bi, 0].detach().cpu())
                tok_len = int(enc["attention_mask"][bi].sum().item())
                plens[orig_i] = tok_len
                ms_out[orig_i] = float(b_ms * (max(1, tok_len) / float(max(1, plen * len(b_idxs)))))
        del enc
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_{b_no}"))

    return h_buf, ms_out, plens, peak_vram


@torch.no_grad()
def run_qwen_3tier_with_hsrm(
    model: Any,
    tok: Any,
    examples: Sequence[CommExample],
    group_keys: Sequence[str],
    hsrm_ckpt_path: str | None = None,
    batch_size: int = 8,
    tiers: tuple[int, ...] = (128, 128, 256),
    vram_limit_gb: float = 10.0,
    tag: str = "qwen_3tier",
) -> dict[str, Any]:
    """Run 3-tier continuation batching (`128 -> 256 -> 512`) collecting exact multi-tier HSRM + `h_prompt`."""
    n = len(examples)
    tok.padding_side = "left"
    eos_set = get_qwen_eos_ids(tok)
    eos_list = sorted(eos_set)
    primary_eos = int(tok.eos_token_id if tok.eos_token_id is not None else eos_list[0])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)

    base_prompts = [_format_qwen_chat(tok, SYS_DECL_SOLVE, ex.receiver_query) for ex in examples]

    acc_ids: list[list[int]] = [[] for _ in range(n)]
    acc_h: list[list[torch.Tensor]] = [[] for _ in range(n)]
    acc_lp: list[list[torch.Tensor]] = [[] for _ in range(n)]
    item_ms: list[float] = [0.0] * n
    item_plen: list[int] = [0] * n
    hit_eos_flag: list[bool] = [False] * n
    last_eos_tid: list[int] = [primary_eos] * n
    h_prompt_buf = torch.zeros((n, len(DEFAULT_HSRM_LAYERS), 2560), dtype=torch.float16)

    suite_groups: dict[str, list[int]] = {}
    for i, gk in enumerate(group_keys):
        suite_groups.setdefault(str(gk), []).append(i)

    peak_vram = 0.0
    suite_wall_ms: dict[str, float] = {k: 0.0 for k in suite_groups}
    model.eval()

    for gk, suite_idxs in suite_groups.items():
        active = list(suite_idxs)
        for t_idx, tier_cap in enumerate(tiers):
            if not active:
                break
            cur_prompts = {
                i: (base_prompts[i] if t_idx == 0 else (base_prompts[i] + tok.decode(acc_ids[i], skip_special_tokens=False)))
                for i in active
            }
            active_sorted = sorted(active, key=lambda idx: len(cur_prompts[idx]))
            next_active: list[int] = []

            for st in range(0, len(active_sorted), batch_size):
                b_idxs = active_sorted[st : st + batch_size]
                max_ctx = 1024 + sum(tiers[:t_idx])
                enc = tok(
                    [cur_prompts[i] for i in b_idxs],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_ctx,
                    add_special_tokens=False,
                ).to("cuda")
                plen = int(enc["input_ids"].shape[1])

                with ZeroOverheadHSRMCollector(model, batch_size=len(b_idxs), max_steps=tier_cap, layer_indices=DEFAULT_HSRM_LAYERS) as col:
                    lp_col = RichLogprobCollector(batch_size=len(b_idxs), max_steps=tier_cap, device="cuda")
                    _reset_stale_rope_deltas(model)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    out = model.generate(
                        **enc,
                        max_new_tokens=tier_cap,
                        do_sample=False,
                        pad_token_id=pad_id,
                        eos_token_id=eos_list,
                        logits_processor=LogitsProcessorList([lp_col]),
                        use_cache=True,
                    )
                    torch.cuda.synchronize()
                    batch_ms = (time.perf_counter() - t0) * 1000.0
                    suite_wall_ms[gk] += batch_ms

                    tier_seqs: list[list[int]] = []
                    tier_hit_eos: list[bool] = []
                    for bi, orig_i in enumerate(b_idxs):
                        if t_idx == 0:
                            item_plen[orig_i] = plen
                            h_prompt_buf[orig_i].copy_(col.buffer[bi, 0].detach().cpu())
                        seq: list[int] = []
                        hit_eos = False
                        for tid in out[bi, plen:].tolist():
                            t_int = int(tid)
                            if t_int in eos_set or t_int == pad_id:
                                hit_eos = True
                                if t_int in eos_set:
                                    last_eos_tid[orig_i] = t_int
                                break
                            seq.append(t_int)
                        tier_seqs.append(seq)
                        tier_hit_eos.append(hit_eos)

                    sum_l = max(1, sum(max(1, len(s)) for s in tier_seqs))
                    for bi, orig_i in enumerate(b_idxs):
                        seq = tier_seqs[bi]
                        item_ms[orig_i] += float(batch_ms * (max(1, len(seq)) / float(sum_l)))
                        n_take_lp = len(seq)
                        # On terminal EOS, keep up to len(seq)+1 hidden steps matching HSRM collector; on tier continuation, keep len(seq) steps
                        is_last_tier = t_idx == len(tiers) - 1
                        n_take_h = min(col._step, len(seq) + (1 if (tier_hit_eos[bi] or is_last_tier) else 0))
                        if n_take_h > 0:
                            acc_h[orig_i].append(col.buffer[bi, :n_take_h].detach().cpu())
                        if n_take_lp > 0:
                            acc_lp[orig_i].append(lp_col.stats[bi, :n_take_lp].detach().cpu())
                        acc_ids[orig_i].extend(seq)
                        if tier_hit_eos[bi]:
                            hit_eos_flag[orig_i] = True
                        else:
                            next_active.append(orig_i)

                del enc, out
                clear_cuda_cache()
                peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_{gk}_t{t_idx}_{st}"))
            active = next_active

    records: list[dict[str, Any]] = []
    states_buf = torch.zeros((n, 4, len(DEFAULT_HSRM_LAYERS), 2560), dtype=torch.float16)
    scalars_buf = torch.zeros((n, SCALAR_FEATURE_DIM), dtype=torch.float32)
    labels_buf = torch.zeros((n,), dtype=torch.long)

    for i in range(n):
        ex = examples[i]
        gk = str(group_keys[i])
        seq = acc_ids[i]
        txt = tok.decode(seq, skip_special_tokens=True).strip()
        tr = parse_declarative_trace(txt)
        sym = check_declarative_sympy_consistency(tr)
        is_ok = bool(tr.answer and verify_answer(tr.answer, ex.answer, ex.task_type))

        h_cat = torch.cat(acc_h[i], dim=0) if acc_h[i] else torch.zeros((1, len(DEFAULT_HSRM_LAYERS), 2560), dtype=torch.float16)
        lp_cat = torch.cat(acc_lp[i], dim=0) if acc_lp[i] else torch.zeros((1, 3), dtype=torch.float32)
        seq_with_eos = seq + ([last_eos_tid[i]] if hit_eos_flag[i] else [])

        ans_tok_idx = _find_ans_token_start(tok, seq)
        marker_tid = seq[ans_tok_idx] if (0 <= ans_tok_idx < len(seq)) else -1
        sample_st = _pack_anchored_states(h_cat, seq_with_eos, id_z_end=marker_tid, eos_ids=eos_set)

        sc_vec = extract_scalar_features(
            token_stats=lp_cat,
            gen_ids=seq,
            id_z_end=marker_tid,
            eos_ids=eos_set,
            z_tok_count=ans_tok_idx,
            ans_tok_count=max(1, len(seq) - ans_tok_idx),
            n_steps=len(tr.steps),
            sympy_ok=int(sym["checked_numeric_equalities"] - sym["sympy_fail"]),
            sympy_fail=int(sym["sympy_fail"]),
            answer_consistency=1.0 if tr.check_line else 0.5,
            has_z_end=tr.has_explicit_answer,
            has_empty_ans=(not bool(tr.answer)),
            sample_states=sample_st,
            n_hyp=0,
            det_parity_ok=(sym["sympy_fail"] == 0),
        )
        states_buf[i].copy_(sample_st)
        scalars_buf[i].copy_(torch.tensor(sc_vec, dtype=torch.float32))
        labels_buf[i] = 1 if is_ok else 0

        records.append(
            {
                "example_id": ex.example_id,
                "domain": gk,
                "task_type": ex.task_type,
                "query": ex.receiver_query,
                "gold": ex.answer,
                "qwen_text": txt,
                "qwen_ans": tr.answer,
                "has_explicit_answer": tr.has_explicit_answer,
                "n_steps": len(tr.steps),
                "sympy_fail": int(sym["sympy_fail"]),
                "qwen_ok": is_ok,
                "total_gen_tokens": len(seq),
                "qwen_prefill_tokens": item_plen[i],
                "qwen_prompt_len": len(tok.encode(base_prompts[i], add_special_tokens=False)),
                "qwen_ms": float(item_ms[i]),
            }
        )

    hsrm_b1_bench = None
    if hsrm_ckpt_path is not None:
        probes, _ = load_hsrm_ensemble(hsrm_ckpt_path, device="cuda")
        ens = BatchedHSRMEnsemble.from_probes(probes).to("cuda")
        probs_h = ens(states_buf.to("cuda"), scalars_buf.to("cuda")).detach().cpu().tolist()
        for rec, hp in zip(records, probs_h):
            rec["hsrm_prob"] = float(hp)
        hsrm_b1_bench = benchmark_hsrm_latency_ms(
            probes, hidden_size=2560, num_layers=len(DEFAULT_HSRM_LAYERS), device="cuda", n_iters=200, batch_size=1
        )
        del ens, probes
        clear_cuda_cache()

    return {
        "records": records,
        "states": states_buf,
        "scalars": scalars_buf,
        "labels": labels_buf,
        "h_prompt": h_prompt_buf,
        "suite_wall_ms": suite_wall_ms,
        "hsrm_b1_bench": hsrm_b1_bench,
        "peak_vram_gb": round(peak_vram, 4),
    }


@torch.no_grad()
def run_ai_kernel_3tier(
    model_q_base: Any,
    tok_q: Any,
    items: Sequence[dict[str, Any]],
    batch_size: int = 8,
    tiers: tuple[int, ...] = (128, 128, 128),
    vram_limit_gb: float = 10.0,
    tag: str = "ai_kernel_3tier",
) -> tuple[list[dict[str, Any]], float]:
    """Run 3-tier continuation batching (`128 -> 256 -> 384`) for AI-Kernel + 1-shot syntax fix."""
    tok_q.padding_side = "left"
    eos_set = get_qwen_eos_ids(tok_q)
    eos_list = sorted(eos_set)
    primary_eos = int(tok_q.eos_token_id if tok_q.eos_token_id is not None else eos_list[0])
    pad_id = int(tok_q.pad_token_id if tok_q.pad_token_id is not None else primary_eos)

    n = len(items)
    base_prompts: list[str] = []
    for it in items:
        s_k, u_k = build_ai_kernel_prompt(str(it["query"]))
        base_prompts.append(_format_qwen_chat(tok_q, s_k, u_k))

    acc_ids: list[list[int]] = [[] for _ in range(n)]
    gen_ms = [0.0] * n
    pre_toks = [0] * n
    peak_vram = 0.0
    model_q_base.eval()

    suite_groups: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        suite_groups.setdefault(str(it.get("domain", "")), []).append(i)

    for gk, s_idxs in suite_groups.items():
        active = list(s_idxs)
        for t_idx, tier_cap in enumerate(tiers):
            if not active:
                break
            cur_p = {
                i: (base_prompts[i] if t_idx == 0 else (base_prompts[i] + tok_q.decode(acc_ids[i], skip_special_tokens=False)))
                for i in active
            }
            active_sorted = sorted(active, key=lambda idx: len(cur_p[idx]))
            next_active: list[int] = []
            for st in range(0, len(active_sorted), batch_size):
                b_idxs = active_sorted[st : st + batch_size]
                max_ctx = 1024 + sum(tiers[:t_idx])
                enc = tok_q([cur_p[i] for i in b_idxs], return_tensors="pt", padding=True, truncation=True, max_length=max_ctx, add_special_tokens=False).to("cuda")
                plen = int(enc["input_ids"].shape[1])
                _reset_stale_rope_deltas(model_q_base)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model_q_base.generate(**enc, max_new_tokens=tier_cap, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_list, use_cache=True)
                torch.cuda.synchronize()
                b_ms = (time.perf_counter() - t0) * 1000.0

                t_seqs: list[list[int]] = []
                t_eos: list[bool] = []
                for bi, orig_i in enumerate(b_idxs):
                    if t_idx == 0:
                        pre_toks[orig_i] = plen
                    seq: list[int] = []
                    hit = False
                    for tid in out[bi, plen:].tolist():
                        t_int = int(tid)
                        if t_int in eos_set or t_int == pad_id:
                            hit = True
                            break
                        seq.append(t_int)
                    t_seqs.append(seq)
                    t_eos.append(hit)
                sum_l = max(1, sum(max(1, len(s)) for s in t_seqs))
                for bi, orig_i in enumerate(b_idxs):
                    seq = t_seqs[bi]
                    acc_ids[orig_i].extend(seq)
                    gen_ms[orig_i] += float(b_ms * (max(1, len(seq)) / float(sum_l)))
                    if not t_eos[bi]:
                        next_active.append(orig_i)
                del enc, out
                clear_cuda_cache()
                peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_{gk}_t{t_idx}_{st}"))
            active = next_active

    first_pass: list[dict[str, Any]] = []
    for i in range(n):
        seq = acc_ids[i]
        raw_code = tok_q.decode(seq, skip_special_tokens=True).strip()
        k_res = execute_ai_kernel(raw_code, timeout_s=2.0)
        first_pass.append(
            {
                "ans": k_res.ans,
                "exec_ok": bool(k_res.exec_ok),
                "cert_ok": bool(k_res.cert_ok),
                "exec_ms": float(k_res.exec_ms),
                "code": k_res.code,
                "wire_line": k_res.wire_line,
                "exec_status": k_res.exec_status,
                "raw_code": raw_code,
                "gen_ms": float(gen_ms[i]),
                "prefill_tokens": int(pre_toks[i]),
                "decode_tokens": len(seq),
            }
        )

    # 1-shot syntax fix ONLY for failed executions (128 -> 128 tiers)
    fail_idxs = [i for i, r in enumerate(first_pass) if not r["exec_ok"]]
    if fail_idxs:
        fix_base: dict[int, str] = {}
        fix_groups: dict[str, list[int]] = {}
        for i in fail_idxs:
            prev_i = first_pass[i]
            s_fix, u_fix = build_ai_kernel_prompt(
                str(items[i]["query"]),
                failed_code=str(prev_i["code"] or prev_i["raw_code"][:600]),
                error_status=str(prev_i["exec_status"]),
            )
            fix_base[i] = _format_qwen_chat(tok_q, s_fix, u_fix)
            fix_groups.setdefault(str(items[i].get("domain", "")), []).append(i)

        fix_ids: dict[int, list[int]] = {i: [] for i in fail_idxs}
        for gk, s_idxs in fix_groups.items():
            active = list(s_idxs)
            for t_idx, tier_cap in enumerate((128, 192)):
                if not active:
                    break
                cur_p = {i: (fix_base[i] if t_idx == 0 else (fix_base[i] + tok_q.decode(fix_ids[i], skip_special_tokens=False))) for i in active}
                active_s = sorted(active, key=lambda idx: len(cur_p[idx]))
                next_active = []
                for st in range(0, len(active_s), batch_size):
                    b_idxs = active_s[st : st + batch_size]
                    enc = tok_q([cur_p[i] for i in b_idxs], return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False).to("cuda")
                    plen = int(enc["input_ids"].shape[1])
                    _reset_stale_rope_deltas(model_q_base)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    out = model_q_base.generate(**enc, max_new_tokens=tier_cap, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_list, use_cache=True)
                    torch.cuda.synchronize()
                    b_ms = (time.perf_counter() - t0) * 1000.0
                    t_seqs: list[list[int]] = []
                    t_eos: list[bool] = []
                    for bi in range(len(b_idxs)):
                        seq = []
                        hit = False
                        for tid in out[bi, plen:].tolist():
                            t_int = int(tid)
                            if t_int in eos_set or t_int == pad_id:
                                hit = True
                                break
                            seq.append(t_int)
                        t_seqs.append(seq)
                        t_eos.append(hit)
                    sum_l = max(1, sum(max(1, len(s)) for s in t_seqs))
                    for bi, orig_i in enumerate(b_idxs):
                        seq = t_seqs[bi]
                        fix_ids[orig_i].extend(seq)
                        add_ms = float(b_ms * (max(1, len(seq)) / float(sum_l)))
                        prev = first_pass[orig_i]
                        prev["gen_ms"] = float(prev["gen_ms"] + (prev["exec_ms"] if t_idx == 0 else 0.0) + add_ms)
                        if t_idx == 0:
                            prev["exec_ms"] = 0.0
                            prev["prefill_tokens"] = int(prev["prefill_tokens"] + plen)
                        prev["decode_tokens"] = int(prev["decode_tokens"] + len(seq))
                        if not t_eos[bi]:
                            next_active.append(orig_i)
                    del enc, out
                    clear_cuda_cache()
                    peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_fix_{gk}_{st}"))
                active = next_active

        for orig_i in fail_idxs:
            fix_code = tok_q.decode(fix_ids[orig_i], skip_special_tokens=True).strip()
            k_fix = execute_ai_kernel(fix_code, timeout_s=2.0)
            prev = first_pass[orig_i]
            prev["exec_ms"] = float(prev["exec_ms"] + k_fix.exec_ms)
            if k_fix.exec_ok:
                prev.update(
                    {
                        "ans": k_fix.ans,
                        "exec_ok": True,
                        "cert_ok": bool(k_fix.cert_ok),
                        "code": k_fix.code,
                        "wire_line": k_fix.wire_line,
                        "exec_status": k_fix.exec_status,
                        "raw_code": fix_code,
                    }
                )

    final_rows: list[dict[str, Any]] = []
    for r in first_pass:
        final_rows.append(
            {
                "kernel_ans": str(r.get("ans", "") or "").strip(),
                "kernel_exec_ok": bool(r.get("exec_ok", False)),
                "kernel_cert_ok": bool(r.get("cert_ok", False)),
                "kernel_ms": float(r.get("gen_ms", 0.0) + r.get("exec_ms", 0.0)),
                "kernel_prefill_tokens": int(r.get("prefill_tokens", 0)),
                "kernel_decode_tokens": int(r.get("decode_tokens", 0)),
                "kernel_wire": str(r.get("wire_line", "") or r.get("raw_code", "")[:320]),
            }
        )
    return final_rows, peak_vram


@torch.no_grad()
def run_gemma_repair_3tier(
    model_g: Any,
    tok_g: Any,
    items: Sequence[dict[str, Any]],
    batch_size: int = 6,
    tiers: tuple[int, ...] = (128, 128, 192),
    vram_limit_gb: float = 10.0,
    tag: str = "gemma_repair_3tier",
) -> tuple[list[dict[str, Any]], float]:
    """Run 3-tier continuation (`128 -> 256 -> 448`) for Merged Gemma GPU-PLE MASPrism repair."""
    tok_g.padding_side = "left"
    eos_g = get_gemma4_eos_ids(tok_g)
    eos_set = set(eos_g)
    pad_g = int(tok_g.pad_token_id if tok_g.pad_token_id is not None else eos_g[0])

    n = len(items)
    base_prompts: list[str] = []
    prefixes: list[list[str]] = []
    for it in items:
        steps = it.get("steps", [])
        k_keep = int(it.get("prefix_keep_len", 0))
        pref = truncate_steps_from_masprism(steps, k_keep)
        prefixes.append(pref)
        if pref:
            u_txt = format_repair_prefix_user_prompt(str(it["query"]), pref)
            base_prompts.append(format_gemma4_chat(tok_g, SYS_DECL_REPAIR_PREFIX, u_txt))
        else:
            base_prompts.append(format_gemma4_chat(tok_g, SYS_DECL_SOLVE, str(it["query"])))

    acc_ids: list[list[int]] = [[] for _ in range(n)]
    rep_ms = [0.0] * n
    rep_plen = [0] * n
    peak_vram = 0.0
    model_g.eval()

    suite_groups: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        suite_groups.setdefault(str(it.get("domain", "")), []).append(i)

    for gk, s_idxs in suite_groups.items():
        active = list(s_idxs)
        for t_idx, tier_cap in enumerate(tiers):
            if not active:
                break
            cur_p = {
                i: (base_prompts[i] if t_idx == 0 else (base_prompts[i] + tok_g.decode(acc_ids[i], skip_special_tokens=False)))
                for i in active
            }
            active_sorted = sorted(active, key=lambda idx: len(cur_p[idx]))
            next_active: list[int] = []
            for st in range(0, len(active_sorted), batch_size):
                b_idxs = active_sorted[st : st + batch_size]
                max_ctx = 1024 + sum(tiers[:t_idx])
                enc = tok_g([cur_p[i] for i in b_idxs], return_tensors="pt", padding=True, truncation=True, max_length=max_ctx, add_special_tokens=False).to("cuda")
                plen = int(enc["input_ids"].shape[1])
                _reset_stale_rope_deltas(model_g)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                out = model_g.generate(**enc, max_new_tokens=tier_cap, do_sample=False, pad_token_id=pad_g, eos_token_id=eos_g, use_cache=True)
                torch.cuda.synchronize()
                b_ms = (time.perf_counter() - t0) * 1000.0

                t_seqs: list[list[int]] = []
                t_eos: list[bool] = []
                for bi, orig_i in enumerate(b_idxs):
                    if t_idx == 0:
                        rep_plen[orig_i] = plen
                    seq: list[int] = []
                    hit = False
                    for tid in out[bi, plen:].tolist():
                        t_int = int(tid)
                        if t_int in eos_set or t_int == pad_g:
                            hit = True
                            break
                        seq.append(t_int)
                    t_seqs.append(seq)
                    t_eos.append(hit)
                sum_l = max(1, sum(max(1, len(s)) for s in t_seqs))
                for bi, orig_i in enumerate(b_idxs):
                    seq = t_seqs[bi]
                    acc_ids[orig_i].extend(seq)
                    rep_ms[orig_i] += float(b_ms * (max(1, len(seq)) / float(sum_l)))
                    if not t_eos[bi]:
                        next_active.append(orig_i)
                del enc, out
                clear_cuda_cache()
                peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_{gk}_t{t_idx}_{st}"))
            active = next_active

    out_rows: list[dict[str, Any]] = []
    for i in range(n):
        raw_txt = tok_g.decode(acc_ids[i], skip_special_tokens=True).strip()
        pref_txt = "\n".join(prefixes[i])
        full_repair = f"{pref_txt}\n{raw_txt}".strip() if pref_txt else raw_txt
        tr = parse_declarative_trace(full_repair)
        out_rows.append(
            {
                "gemma_repair_text": full_repair,
                "gemma_repair_ans": tr.answer,
                "gemma_repair_tokens": len(acc_ids[i]),
                "gemma_repair_prefill_tokens": rep_plen[i],
                "gemma_repair_ms": float(rep_ms[i]),
            }
        )
    return out_rows, peak_vram


@torch.no_grad()
def run_task1b_relay_bidirectional(
    examples: Sequence[CommExample],
    qwen_merged_dir: str,
    qwen_4bit: bool,
    gemma_merged_dir: str,
    swap_roles: bool = False,
    vram_limit_gb: float = 10.0,
) -> tuple[list[dict[str, Any]], float]:
    """Run bidirectional relay using merged models (default sender->receiver or swapped roles)."""
    if not examples:
        return [], 0.0
    gc.collect()
    clear_cuda_cache()
    peak_vram = 0.0

    # Stage 1: Sender emits declarative ledger wire
    if not swap_roles:
        from v2_4_0_final.merge_oplora import load_merged_qwen

        m_s, tok_s = load_merged_qwen(load_in_4bit=qwen_4bit)
        fmt_s = _format_qwen_chat
        eos_s = sorted(get_qwen_eos_ids(tok_s))
    else:
        m_s, tok_s = load_gemma4_text_4bit(model_id=gemma_merged_dir, gradient_checkpointing=False, offload_ple_to_cpu=False)
        fmt_s = format_gemma4_chat
        eos_s = get_gemma4_eos_ids(tok_s)

    m_s.eval()
    tok_s.padding_side = "left"
    eos_s_set = set(eos_s)
    pad_s = int(tok_s.pad_token_id if tok_s.pad_token_id is not None else eos_s[0])

    s_prompts = [fmt_s(tok_s, SYS_DECL_RELAY_SEND, ex.sender_input) for ex in examples]
    wires: list[str] = []
    s_ms_list: list[float] = []
    for st in range(0, len(examples), 8):
        bp = s_prompts[st : st + 8]
        enc = tok_s(bp, return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False).to("cuda")
        plen = int(enc["input_ids"].shape[1])
        _reset_stale_rope_deltas(m_s)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = m_s.generate(**enc, max_new_tokens=128, do_sample=False, pad_token_id=pad_s, eos_token_id=eos_s, use_cache=True)
        torch.cuda.synchronize()
        b_ms = (time.perf_counter() - t0) * 1000.0
        seqs = [[int(t) for t in out[bi, plen:].tolist() if int(t) not in eos_s_set and int(t) != pad_s] for bi in range(len(bp))]
        sum_l = max(1, sum(max(1, len(s)) for s in seqs))
        for seq in seqs:
            wires.append(tok_s.decode(seq, skip_special_tokens=True).strip())
            s_ms_list.append(float(b_ms * (max(1, len(seq)) / float(sum_l))))
        del enc, out
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"relay_send_{swap_roles}_{st}"))
    del m_s
    gc.collect()
    clear_cuda_cache()

    # Stage 2: Receiver answers query from declarative wire
    if not swap_roles:
        m_r, tok_r = load_gemma4_text_4bit(model_id=gemma_merged_dir, gradient_checkpointing=False, offload_ple_to_cpu=False)
        fmt_r = format_gemma4_chat
        eos_r = get_gemma4_eos_ids(tok_r)
    else:
        from v2_4_0_final.merge_oplora import load_merged_qwen

        m_r, tok_r = load_merged_qwen(load_in_4bit=qwen_4bit)
        fmt_r = _format_qwen_chat
        eos_r = sorted(get_qwen_eos_ids(tok_r))

    m_r.eval()
    tok_r.padding_side = "left"
    eos_r_set = set(eos_r)
    pad_r = int(tok_r.pad_token_id if tok_r.pad_token_id is not None else eos_r[0])

    r_prompts = [fmt_r(tok_r, SYS_DECL_RELAY_RECV, f"State records:\n{w}\n\n{ex.receiver_query}") for w, ex in zip(wires, examples)]
    relay_out: list[dict[str, Any]] = []
    for st in range(0, len(examples), 8):
        bp = r_prompts[st : st + 8]
        b_exs = examples[st : st + 8]
        b_w = wires[st : st + 8]
        b_sms = s_ms_list[st : st + 8]
        enc = tok_r(bp, return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False).to("cuda")
        plen = int(enc["input_ids"].shape[1])
        _reset_stale_rope_deltas(m_r)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = m_r.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=pad_r, eos_token_id=eos_r, use_cache=True)
        torch.cuda.synchronize()
        b_ms = (time.perf_counter() - t0) * 1000.0
        seqs = [[int(t) for t in out[bi, plen:].tolist() if int(t) not in eos_r_set and int(t) != pad_r] for bi in range(len(bp))]
        sum_l = max(1, sum(max(1, len(s)) for s in seqs))
        for ex, seq, wire_txt, s_ms in zip(b_exs, seqs, b_w, b_sms):
            r_txt = tok_r.decode(seq, skip_special_tokens=True).strip()
            tr = parse_declarative_trace(r_txt)
            r_ms = float(b_ms * (max(1, len(seq)) / float(sum_l)))
            relay_out.append(
                {
                    "example_id": ex.example_id,
                    "final_ans": tr.answer,
                    "correct": bool(tr.answer and verify_answer(tr.answer, ex.answer, ex.task_type)),
                    "sender_ms": float(s_ms),
                    "receiver_ms": float(r_ms),
                    "e2e_ms": float(s_ms + r_ms),
                    "wire_bytes": len(wire_txt.encode("utf-8")),
                    "wire_text": wire_txt,
                }
            )
        del enc, out
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"relay_recv_{swap_roles}_{st}"))

    del m_r
    gc.collect()
    clear_cuda_cache()
    return relay_out, round(peak_vram, 4)


@torch.no_grad()
def benchmark_b1_merged_qwen(
    model_q_merged: Any,
    tok_qm: Any,
    sample_items: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Measure B=1 single-request latency (`n_iters=12`, 2 warmup) for Merged Qwen Prefill & Stage 1."""
    sample = list(sample_items[:12])
    eos_m = sorted(get_qwen_eos_ids(tok_qm))
    pad_m = int(tok_qm.pad_token_id if tok_qm.pad_token_id is not None else eos_m[0])
    q_prompts = [_format_qwen_chat(tok_qm, SYS_DECL_SOLVE, str(it["query"])) for it in sample]
    prefill_lats: list[float] = []
    q_solve_lats: list[float] = []
    model_q_merged.eval()
    for idx, p in enumerate(q_prompts):
        enc = tok_qm([p], return_tensors="pt", truncation=True, max_length=768, add_special_tokens=False).to("cuda")
        _reset_stale_rope_deltas(model_q_merged)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model_q_merged(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        torch.cuda.synchronize()
        dt_pf = (time.perf_counter() - t0) * 1000.0

        _reset_stale_rope_deltas(model_q_merged)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        _ = model_q_merged.generate(**enc, max_new_tokens=512, do_sample=False, pad_token_id=pad_m, eos_token_id=eos_m, use_cache=True)
        torch.cuda.synchronize()
        dt_gen = (time.perf_counter() - t1) * 1000.0
        if idx >= 2:
            prefill_lats.append(dt_pf)
            q_solve_lats.append(dt_gen)
        del enc
        clear_cuda_cache()
    return {
        "n_measured": len(q_solve_lats),
        "pregen_prefill_b1_median_ms": round(float(np.median(prefill_lats)), 2),
        "qwen_merged_solve_b1_median_ms": round(float(np.median(q_solve_lats)), 2),
    }


@torch.no_grad()
def benchmark_b1_base_qwen(
    model_q_base: Any,
    tok_qb: Any,
    sample_items: Sequence[dict[str, Any]],
    sys_tm_send: str,
) -> dict[str, Any]:
    """Measure B=1 single-request latency (`n_iters=12`, 2 warmup) for AI-Kernel & TextMAS NL Sender."""
    sample = list(sample_items[:12])
    eos_b = sorted(get_qwen_eos_ids(tok_qb))
    pad_b = int(tok_qb.pad_token_id if tok_qb.pad_token_id is not None else eos_b[0])
    kern_lats: list[float] = []
    tm_send_lats: list[float] = []
    tm_drafts: list[str] = []
    model_q_base.eval()
    for idx, it in enumerate(sample):
        sk, uk = build_ai_kernel_prompt(str(it["query"]))
        pk = _format_qwen_chat(tok_qb, sk, uk)
        enc_k = tok_qb([pk], return_tensors="pt", truncation=True, max_length=768, add_special_tokens=False).to("cuda")
        _reset_stale_rope_deltas(model_q_base)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model_q_base.generate(**enc_k, max_new_tokens=384, do_sample=False, pad_token_id=pad_b, eos_token_id=eos_b, use_cache=True)
        torch.cuda.synchronize()
        dt_k = (time.perf_counter() - t0) * 1000.0

        ptm = _format_qwen_chat(tok_qb, sys_tm_send, str(it["query"]))
        enc_t = tok_qb([ptm], return_tensors="pt", truncation=True, max_length=768, add_special_tokens=False).to("cuda")
        plen_t = int(enc_t["input_ids"].shape[1])
        _reset_stale_rope_deltas(model_q_base)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        out_t = model_q_base.generate(**enc_t, max_new_tokens=512, do_sample=False, pad_token_id=pad_b, eos_token_id=eos_b, use_cache=True)
        torch.cuda.synchronize()
        dt_tm = (time.perf_counter() - t1) * 1000.0
        tm_drafts.append(tok_qb.decode(out_t[0, plen_t:], skip_special_tokens=True).strip())
        if idx >= 2:
            kern_lats.append(dt_k)
            tm_send_lats.append(dt_tm)
        del enc_k, enc_t, out_t
        clear_cuda_cache()
    return {
        "ai_kernel_b1_median_ms": round(float(np.median(kern_lats)), 2),
        "textmas_sender_b1_median_ms": round(float(np.median(tm_send_lats)), 2),
        "textmas_drafts_for_gemma": tm_drafts,
    }


@torch.no_grad()
def benchmark_b1_merged_gemma(
    model_g_merged: Any,
    tok_gm: Any,
    sample_items: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Measure B=1 single-request latency (`n_iters=12`, 2 warmup) for Merged Gemma MASPrism Repair."""
    sample = list(sample_items[:12])
    eos_gm = get_gemma4_eos_ids(tok_gm)
    pad_gm = int(tok_gm.pad_token_id if tok_gm.pad_token_id is not None else eos_gm[0])
    rep_lats: list[float] = []
    model_g_merged.eval()
    for idx, it in enumerate(sample):
        pref = truncate_steps_from_masprism(it.get("steps", []), int(it.get("prefix_keep_len", 0)))
        if pref:
            pr_txt = format_gemma4_chat(tok_gm, SYS_DECL_REPAIR_PREFIX, format_repair_prefix_user_prompt(str(it["query"]), pref))
        else:
            pr_txt = format_gemma4_chat(tok_gm, SYS_DECL_SOLVE, str(it["query"]))
        enc_r = tok_gm([pr_txt], return_tensors="pt", truncation=True, max_length=896, add_special_tokens=False).to("cuda")
        _reset_stale_rope_deltas(model_g_merged)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model_g_merged.generate(**enc_r, max_new_tokens=448, do_sample=False, pad_token_id=pad_gm, eos_token_id=eos_gm, use_cache=True)
        torch.cuda.synchronize()
        dt_r = (time.perf_counter() - t0) * 1000.0
        if idx >= 2:
            rep_lats.append(dt_r)
        del enc_r
        clear_cuda_cache()
    return {"gemma_repair_b1_median_ms": round(float(np.median(rep_lats)), 2)}


@torch.no_grad()
def benchmark_b1_base_gemma_textmas(
    model_g_base: Any,
    tok_gb: Any,
    sample_items: Sequence[dict[str, Any]],
    tm_drafts: Sequence[str],
    sys_tm_recv: str,
) -> dict[str, Any]:
    """Measure B=1 single-request latency (`n_iters=12`, 2 warmup) for TextMAS NL Gemma Receiver."""
    sample = list(sample_items[:12])
    eos_gb = get_gemma4_eos_ids(tok_gb)
    pad_gb = int(tok_gb.pad_token_id if tok_gb.pad_token_id is not None else eos_gb[0])
    tm_recv_lats: list[float] = []
    model_g_base.eval()
    for idx, (it, draft) in enumerate(zip(sample, tm_drafts)):
        u_tm = f"Problem:\n{it['query']}\n\n[Agent 1 Solution Draft]\n{draft}\n\nVerify every step, fix any error, and give the final answer."
        ptm = format_gemma4_chat(tok_gb, sys_tm_recv, u_tm)
        enc_t = tok_gb([ptm], return_tensors="pt", truncation=True, max_length=1024, add_special_tokens=False).to("cuda")
        _reset_stale_rope_deltas(model_g_base)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        _ = model_g_base.generate(**enc_t, max_new_tokens=384, do_sample=False, pad_token_id=pad_gb, eos_token_id=eos_gb, use_cache=True)
        torch.cuda.synchronize()
        dt_tm = (time.perf_counter() - t1) * 1000.0
        if idx >= 2:
            tm_recv_lats.append(dt_tm)
        del enc_t
        clear_cuda_cache()
    return {"textmas_receiver_b1_median_ms": round(float(np.median(tm_recv_lats)), 2)}

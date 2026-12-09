"""Domain-Agnostic Inference & Benchmarking Engine for Release Pipeline (AST Zero-Domain-Rule Audited)."""

from __future__ import annotations

import gc
import time
from typing import Any, Sequence

import numpy as np
import torch
from transformers import LogitsProcessorList

from ai_lang.models import load_causal_lm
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
    SYS_DECL_SOLVE,
    check_declarative_sympy_consistency,
    parse_declarative_trace,
)
from v2_4_0_declarative.parse_masprism import benchmark_decl_parse_b1
from v2_4_0_declarative.train_declarative_oplora import _find_ans_token_start
from v2_4_0_final.tiered_inference import (
    _pack_anchored_states,
    run_ai_kernel_3tier,
    run_gemma_repair_3tier,
)
from v2_4_0_tournament.ai_kernel import build_ai_kernel_prompt
from v2_hangul.data import CommExample, verify_answer


def load_qwen_bf16_text_only(
    model_path: str = "Qwen/Qwen3.5-4B",
    gradient_checkpointing: bool = False,
) -> tuple[Any, Any]:
    """Load Qwen text model in native `bfloat16`, pruning vision/audio towers before resetting CUDA stats."""
    model, tok = load_causal_lm(
        model_path,
        dtype=torch.bfloat16,
        load_in_4bit=False,
        gradient_checkpointing=gradient_checkpointing,
    )
    inner = getattr(model, "model", model)
    for attr in ("visual", "vision_tower", "audio_tower", "embed_vision", "embed_audio"):
        if hasattr(inner, attr):
            setattr(inner, attr, None)
    gc.collect()
    clear_cuda_cache()
    return model, tok


@torch.no_grad()
def run_qwen_3tier_with_hsrm_release(
    model: Any,
    tok: Any,
    examples: Sequence[CommExample],
    group_keys: Sequence[str],
    hsrm_ckpt_path: str | None = None,
    batch_size: int = 8,
    tiers: tuple[int, ...] = (128, 128, 256),
    vram_limit_gb: float = 10.0,
    tag: str = "rel_qwen_3t",
) -> dict[str, Any]:
    """Run 3-tier continuation batching (`128 -> 256 -> 512`) collecting anchored HSRM states & logprobs."""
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
        "suite_wall_ms": suite_wall_ms,
        "hsrm_b1_bench": hsrm_b1_bench,
        "peak_vram_gb": round(peak_vram, 4),
    }


@torch.no_grad()
def run_ai_kernel_3tier_bf16(
    model_q_base: Any,
    tok_q: Any,
    items: Sequence[dict[str, Any]],
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
    tag: str = "rel_kern_bf16",
) -> tuple[list[dict[str, Any]], float]:
    """Run AI-Kernel 3-tier execution (`128 -> 256 -> 384`) + 1-shot syntax fix using BF16 Qwen."""
    return run_ai_kernel_3tier(
        model_q_base,
        tok_q,
        items,
        batch_size=batch_size,
        tiers=(128, 128, 192),
        vram_limit_gb=vram_limit_gb,
        tag=tag,
    )


@torch.no_grad()
def run_gemma_repair_3tier_release(
    model_g: Any,
    tok_g: Any,
    items: Sequence[dict[str, Any]],
    batch_size: int = 6,
    vram_limit_gb: float = 10.0,
    tag: str = "rel_gem_rep3t",
) -> tuple[list[dict[str, Any]], float]:
    """Run Merged Gemma GPU-PLE MASPrism repair up to `512` tokens (`128 -> 256 -> 512`)."""
    return run_gemma_repair_3tier(
        model_g,
        tok_g,
        items,
        batch_size=batch_size,
        tiers=(128, 128, 256),
        vram_limit_gb=vram_limit_gb,
        tag=tag,
    )


@torch.no_grad()
def run_relay_bidirectional_release(
    examples: Sequence[CommExample],
    qwen_bf16_dir: str,
    gemma_dir: str,
    swap_roles: bool = False,
    vram_limit_gb: float = 10.0,
) -> tuple[list[dict[str, Any]], float]:
    """Run bidirectional asymmetric relay using BF16 Merged Qwen and GPU-PLE Merged Gemma."""
    if not examples:
        return [], 0.0
    gc.collect()
    clear_cuda_cache()
    peak_vram = 0.0

    if not swap_roles:
        m_s, tok_s = load_qwen_bf16_text_only(qwen_bf16_dir)
        fmt_s = _format_qwen_chat
        eos_s = sorted(get_qwen_eos_ids(tok_s))
    else:
        m_s, tok_s = load_gemma4_text_4bit(model_id=gemma_dir, gradient_checkpointing=False, offload_ple_to_cpu=False)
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
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"rel_send_{swap_roles}_{st}"))
    del m_s
    gc.collect()
    clear_cuda_cache()

    if not swap_roles:
        m_r, tok_r = load_gemma4_text_4bit(model_id=gemma_dir, gradient_checkpointing=False, offload_ple_to_cpu=False)
        fmt_r = format_gemma4_chat
        eos_r = get_gemma4_eos_ids(tok_r)
    else:
        m_r, tok_r = load_qwen_bf16_text_only(qwen_bf16_dir)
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
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"rel_recv_{swap_roles}_{st}"))

    del m_r
    gc.collect()
    clear_cuda_cache()
    return relay_out, round(peak_vram, 4)


@torch.no_grad()
def benchmark_b1_release_qwen(
    model_q_merged: Any,
    tok_qm: Any,
    sample_items: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Measure B=1 single-request latency (`n_iters=12`, 2 warmup) for BF16 Merged Qwen Stage 1."""
    sample = list(sample_items[:12])
    eos_m = sorted(get_qwen_eos_ids(tok_qm))
    pad_m = int(tok_qm.pad_token_id if tok_qm.pad_token_id is not None else eos_m[0])
    q_prompts = [_format_qwen_chat(tok_qm, SYS_DECL_SOLVE, str(it["query"])) for it in sample]
    lats: list[float] = []
    model_q_merged.eval()
    for idx, p in enumerate(q_prompts):
        enc = tok_qm([p], return_tensors="pt", truncation=True, max_length=768, add_special_tokens=False).to("cuda")
        _reset_stale_rope_deltas(model_q_merged)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model_q_merged.generate(**enc, max_new_tokens=512, do_sample=False, pad_token_id=pad_m, eos_token_id=eos_m, use_cache=True)
        torch.cuda.synchronize()
        dt_gen = (time.perf_counter() - t0) * 1000.0
        if idx >= 2:
            lats.append(dt_gen)
        del enc
        clear_cuda_cache()
    return {"n_measured": len(lats), "qwen_bf16_solve_b1_median_ms": round(float(np.median(lats)), 2)}


@torch.no_grad()
def benchmark_b1_release_kernel(
    model_q_base: Any,
    tok_qb: Any,
    sample_items: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Measure B=1 single-request latency (`n_iters=12`, 2 warmup) for BF16 Base Qwen AI-Kernel."""
    sample = list(sample_items[:12])
    eos_b = sorted(get_qwen_eos_ids(tok_qb))
    pad_b = int(tok_qb.pad_token_id if tok_qb.pad_token_id is not None else eos_b[0])
    lats: list[float] = []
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
        if idx >= 2:
            lats.append(dt_k)
        del enc_k
        clear_cuda_cache()
    return {"ai_kernel_bf16_b1_median_ms": round(float(np.median(lats)), 2)}


@torch.no_grad()
def benchmark_b1_release_gemma(
    model_g_merged: Any,
    tok_gm: Any,
    sample_items: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Measure B=1 PARSE prefill and Gemma repair latency (`n_iters=12`, 2 warmup)."""
    from v2_4_0_declarative.declarative_format import SYS_DECL_REPAIR_PREFIX, format_repair_prefix_user_prompt, truncate_steps_from_masprism

    sample = list(sample_items[:12])
    b1_parse = benchmark_decl_parse_b1(model_g_merged, tok_gm, sample, n_iters=len(sample))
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
        enc_r = tok_gm([pr_txt], return_tensors="pt", truncation=True, max_length=1024, add_special_tokens=False).to("cuda")
        _reset_stale_rope_deltas(model_g_merged)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model_g_merged.generate(**enc_r, max_new_tokens=512, do_sample=False, pad_token_id=pad_gm, eos_token_id=eos_gm, use_cache=True)
        torch.cuda.synchronize()
        dt_r = (time.perf_counter() - t0) * 1000.0
        if idx >= 2:
            rep_lats.append(dt_r)
        del enc_r
        clear_cuda_cache()
    return {
        "parse_prefill_b1_median_ms": b1_parse["prefill_b1_median_ms"],
        "gemma_repair_b1_median_ms": round(float(np.median(rep_lats)), 2),
    }

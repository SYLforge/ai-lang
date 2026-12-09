"""Phase 3: Val (N=190) Minimal Viable Core Collection, Stratified 5-Fold OOF CV (DOF<=2), Bootstrap 95% CI, McNemar & locked_config.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
from peft import PeftModel
import torch

from ai_lang.models import load_causal_lm
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_1_interagent.gemma_overlay import format_gemma4_chat, get_gemma4_eos_ids, load_gemma4_text_4bit
from v2_1_interagent.stageA_textmas import _format_qwen_chat
from v2_2_ecc_hsrm.hsrm import compute_roc_auc
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
from v2_4_0_tournament.ai_kernel import (
    build_ai_kernel_prompt,
    execute_ai_kernel,
)
from v2_4_0_tournament.pte_and_policies import PTEBenchmarkProfile
from v2_4_0_declarative.declarative_format import (
    SYS_DECL_RELAY_RECV,
    SYS_DECL_RELAY_SEND,
    SYS_DECL_REPAIR_PREFIX,
    SYS_DECL_SOLVE,
    format_repair_prefix_user_prompt,
    parse_declarative_trace,
    truncate_steps_from_masprism,
)
from v2_4_0_declarative.parse_masprism import benchmark_decl_parse_b1, run_declarative_parse_masprism_batch
from v2_4_0_declarative.router import decide_item_v240, evaluate_policy_records
from v2_4_0_declarative.train_declarative_oplora import (
    CACHE_DIR,
    GEMMA_CKPT_DIR,
    GEMMA_SVD_CACHE,
    QWEN_CKPT_DIR,
    QWEN_MODEL_ID,
    QWEN_SVD_CACHE,
    RESULTS_DIR,
    _assert_no_expandable_segments,
    _cleanup_cuda,
    load_oplora_adapter,
    load_val_190,
    retime_val_qwen_solo_per_suite,
)
from v2_hangul.data import CommExample, verify_answer


ROOT_DIR = Path(__file__).resolve().parent
LOCKED_CONFIG_PATH = ROOT_DIR / "locked_config.json"

# Frozen TextMAS NL reference latencies per domain (from v2_4_0_tournament_eval.json)
TEXTMAS_REF_MS = {
    "gsm8k": 2942.56,
    "math500": 4595.80,
    "v1_p3_mix": 2856.81,
    "vr": 2856.81,
    "task1b_solve": 2278.64,
    "task1b_relay": 1073.87,
    "svamp_ood": 2942.56,
}


def compute_summary_metrics(
    outcomes: Sequence[dict[str, Any]],
    relay_records: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute exact 3-Dom Math, 5-Dom Overall, SVAMP OOD, and speedups strictly from per-item outcomes."""
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for o in outcomes:
        by_dom.setdefault(str(o["domain"]), []).append(o)

    dom_stats: dict[str, Any] = {}
    for dom, lst in by_dom.items():
        n = len(lst)
        acc = float(sum(1 for x in lst if x["correct"]) / max(1, n))
        avg_ms = float(sum(float(x["e2e_ms"]) for x in lst) / max(1, n))
        ref_ms = float(TEXTMAS_REF_MS.get(dom, 2942.56))
        spd = ref_ms / max(1e-3, avg_ms)
        avg_pte = float(sum(float(x.get("pte", 0.0)) for x in lst) / max(1, n))
        avg_wire = float(sum(float(x.get("wire_bytes", 0.0)) for x in lst) / max(1, n))
        dom_stats[dom] = {
            "n": n,
            "acc": acc,
            "e2e_ms": avg_ms,
            "speedup": spd,
            "avg_pte": avg_pte,
            "avg_wire_bytes": avg_wire,
        }

    if relay_records:
        rn = len(relay_records)
        r_acc = float(sum(1 for x in relay_records if x["correct"]) / max(1, rn))
        r_ms = float(sum(float(x["e2e_ms"]) for x in relay_records) / max(1, rn))
        r_spd = float(TEXTMAS_REF_MS["task1b_relay"] / max(1e-3, r_ms))
        r_wire = float(sum(float(x.get("wire_bytes", 0.0)) for x in relay_records) / max(1, rn))
        dom_stats["task1b_relay"] = {
            "n": rn,
            "acc": r_acc,
            "e2e_ms": r_ms,
            "speedup": r_spd,
            "avg_wire_bytes": r_wire,
        }

    # 3-Dom Math domains = everything except task1b_* and svamp_*
    math_3 = [o for o in outcomes if o["domain"] not in ("task1b_solve", "task1b_relay", "svamp_ood")]
    w3_acc = float(sum(1 for x in math_3 if x["correct"]) / max(1, len(math_3)))
    math_3_doms = [d for d in dom_stats if d not in ("task1b_solve", "task1b_relay", "svamp_ood")]
    if math_3_doms:
        spd_3 = float(sum(dom_stats[d]["speedup"] for d in math_3_doms) / max(1, len(math_3_doms)))
        avg_e2e_3 = sum(dom_stats[d]["e2e_ms"] * dom_stats[d]["n"] for d in math_3_doms) / max(1, len(math_3))
        avg_ref_3 = sum(TEXTMAS_REF_MS.get(d, 2942.56) * dom_stats[d]["n"] for d in math_3_doms) / max(1, len(math_3))
        spd_3_wall_ratio = avg_ref_3 / max(1e-3, avg_e2e_3)
    else:
        spd_3 = 1.0
        spd_3_wall_ratio = 1.0

    # 5-Dom Overall (exclude svamp_ood)
    all_5 = [o for o in outcomes if o["domain"] != "svamp_ood"] + list(relay_records or [])
    w5_acc = float(sum(1 for x in all_5 if x["correct"]) / max(1, len(all_5)))
    dom5_keys = [d for d in dom_stats if d != "svamp_ood"]
    spd_5 = float(sum(dom_stats[d]["speedup"] for d in dom5_keys) / max(1, len(dom5_keys)))

    svamp_acc = float(dom_stats["svamp_ood"]["acc"]) if "svamp_ood" in dom_stats else None

    return {
        "weighted_3dom_math_acc": round(w3_acc, 6),
        "speedup_3dom_math": round(spd_3, 4),
        "speedup_3dom_wall_ratio": round(spd_3_wall_ratio, 4),
        "weighted_5dom_acc": round(w5_acc, 6),
        "speedup_5dom_mean": round(spd_5, 4),
        "svamp_ood_acc": round(svamp_acc, 6) if svamp_acc is not None else None,
        "domains": dom_stats,
    }


@torch.no_grad()
def run_ai_kernel_batch(
    model_q_base: Any,
    tok_q: Any,
    items: Sequence[dict[str, Any]],
    batch_size: int = 8,
    max_new_tokens: int = 384,
    vram_limit_gb: float = 10.0,
    tag: str = "ai_kernel",
) -> tuple[list[dict[str, Any]], float]:
    """Generate concise Python programs with Qwen, apply 1-shot runtime fix if needed, execute deterministically."""
    tok_q.padding_side = "left"
    eos_set = get_qwen_eos_ids(tok_q)
    eos_list = sorted(eos_set)
    primary_eos = int(tok_q.eos_token_id if tok_q.eos_token_id is not None else eos_list[0])
    pad_id = int(tok_q.pad_token_id if tok_q.pad_token_id is not None else primary_eos)

    n = len(items)
    prompts = []
    for it in items:
        s_k, u_k = build_ai_kernel_prompt(str(it["query"]))
        prompts.append(_format_qwen_chat(tok_q, s_k, u_k))
    suite_groups: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        suite_groups.setdefault(str(it.get("domain", "")), []).append(i)
    suite_batches: list[list[int]] = []
    for idxs in suite_groups.values():
        idxs_sorted = sorted(idxs, key=lambda idx: len(prompts[idx]))
        for st in range(0, len(idxs_sorted), batch_size):
            suite_batches.append(idxs_sorted[st : st + batch_size])
    first_pass: list[dict[str, Any] | None] = [None] * n
    peak_vram = 0.0
    model_q_base.eval()

    for b_idx_num, b_idxs in enumerate(suite_batches):
        enc = tok_q([prompts[i] for i in b_idxs], return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False).to("cuda")
        plen = int(enc["input_ids"].shape[1])
        _reset_stale_rope_deltas(model_q_base)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model_q_base.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_list, use_cache=True)
        torch.cuda.synchronize()
        b_ms = (time.perf_counter() - t0) * 1000.0
        seqs = []
        for bi in range(len(b_idxs)):
            seq = [int(tid) for tid in out[bi, plen:].tolist() if int(tid) not in eos_set and int(tid) != pad_id]
            seqs.append(seq)
        sum_l = max(1, sum(max(1, len(s)) for s in seqs))
        for bi, orig_i in enumerate(b_idxs):
            seq = seqs[bi]
            raw_code = tok_q.decode(seq, skip_special_tokens=True).strip()
            k_res = execute_ai_kernel(raw_code, timeout_s=2.0)
            first_pass[orig_i] = {
                "ans": k_res.ans,
                "exec_ok": bool(k_res.exec_ok),
                "cert_ok": bool(k_res.cert_ok),
                "exec_ms": float(k_res.exec_ms),
                "code": k_res.code,
                "wire_line": k_res.wire_line,
                "exec_status": k_res.exec_status,
                "raw_code": raw_code,
                "gen_ms": float(b_ms * (max(1, len(seq)) / float(sum_l))),
                "prefill_tokens": plen,
                "decode_tokens": len(seq),
            }
        del enc, out
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_{b_idx_num}"))

    # 1-shot syntax/runtime fix ONLY for scripts that failed execution
    fail_idxs = [i for i, r in enumerate(first_pass) if r is not None and not r["exec_ok"]]
    if fail_idxs:
        fix_prompt_map: dict[int, str] = {}
        fix_groups: dict[str, list[int]] = {}
        for i in fail_idxs:
            prev_i = first_pass[i]
            assert prev_i is not None
            s_fix, u_fix = build_ai_kernel_prompt(
                str(items[i]["query"]),
                failed_code=str(prev_i["code"] or prev_i["raw_code"][:600]),
                error_status=str(prev_i["exec_status"]),
            )
            fix_prompt_map[i] = _format_qwen_chat(tok_q, s_fix, u_fix)
            fix_groups.setdefault(str(items[i].get("domain", "")), []).append(i)
        fix_batches: list[list[int]] = []
        for idxs in fix_groups.values():
            idxs_sorted = sorted(idxs, key=lambda idx: len(fix_prompt_map[idx]))
            for st in range(0, len(idxs_sorted), batch_size):
                fix_batches.append(idxs_sorted[st : st + batch_size])
        for b_idx_num, chunk_i in enumerate(fix_batches):
            chunk_p = [fix_prompt_map[i] for i in chunk_i]
            enc = tok_q(chunk_p, return_tensors="pt", padding=True, truncation=True, max_length=896, add_special_tokens=False).to("cuda")
            plen = int(enc["input_ids"].shape[1])
            _reset_stale_rope_deltas(model_q_base)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model_q_base.generate(**enc, max_new_tokens=320, do_sample=False, pad_token_id=pad_id, eos_token_id=eos_list, use_cache=True)
            torch.cuda.synchronize()
            b_ms = (time.perf_counter() - t0) * 1000.0
            seqs = []
            for bi in range(len(chunk_i)):
                seqs.append([int(tid) for tid in out[bi, plen:].tolist() if int(tid) not in eos_set and int(tid) != pad_id])
            sum_l = max(1, sum(max(1, len(s)) for s in seqs))
            for bi, orig_i in enumerate(chunk_i):
                seq = seqs[bi]
                fix_code = tok_q.decode(seq, skip_special_tokens=True).strip()
                k_fix = execute_ai_kernel(fix_code, timeout_s=2.0)
                prev = first_pass[orig_i]
                assert prev is not None
                add_ms = float(b_ms * (max(1, len(seq)) / float(sum_l)))
                prev_tot_ms = float(prev["gen_ms"] + prev.get("exec_ms", 0.0))
                if k_fix.exec_ok:
                    first_pass[orig_i] = {
                        "ans": k_fix.ans,
                        "exec_ok": True,
                        "cert_ok": bool(k_fix.cert_ok),
                        "exec_ms": float(k_fix.exec_ms),
                        "code": k_fix.code,
                        "wire_line": k_fix.wire_line,
                        "exec_status": k_fix.exec_status,
                        "raw_code": fix_code,
                        "gen_ms": prev_tot_ms + add_ms,
                        "prefill_tokens": int(prev["prefill_tokens"] + plen),
                        "decode_tokens": int(prev["decode_tokens"] + len(seq)),
                    }
                else:
                    prev["gen_ms"] = prev_tot_ms + add_ms
                    prev["prefill_tokens"] = int(prev["prefill_tokens"] + plen)
                    prev["decode_tokens"] = int(prev["decode_tokens"] + len(seq))
            del enc, out
            clear_cuda_cache()
            peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_fix_{b_idx_num}"))

    final_rows: list[dict[str, Any]] = []
    for r in first_pass:
        assert r is not None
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
def run_gemma_masprism_repair_batch(
    model_g: Any,
    tok_g: Any,
    items: Sequence[dict[str, Any]],
    batch_size: int = 6,
    max_new_tokens: int = 448,
    vram_limit_gb: float = 10.0,
    tag: str = "gemma_repair",
) -> tuple[list[dict[str, Any]], float]:
    """Run Gemma GPU-PLE MASPrism prefix continuation (`steps[:k*]`) or fresh declarative solve."""
    tok_g.padding_side = "left"
    eos_g = get_gemma4_eos_ids(tok_g)
    eos_set = set(eos_g)
    pad_g = int(tok_g.pad_token_id if tok_g.pad_token_id is not None else eos_g[0])

    prompts: list[str] = []
    prefixes: list[list[str]] = []
    for it in items:
        steps = it.get("steps", [])
        k_keep = int(it.get("prefix_keep_len", 0))
        pref = truncate_steps_from_masprism(steps, k_keep)
        prefixes.append(pref)
        if pref:
            u_txt = format_repair_prefix_user_prompt(str(it["query"]), pref)
            prompts.append(format_gemma4_chat(tok_g, SYS_DECL_REPAIR_PREFIX, u_txt))
        else:
            prompts.append(format_gemma4_chat(tok_g, SYS_DECL_SOLVE, str(it["query"])))

    n = len(items)
    suite_groups: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        suite_groups.setdefault(str(it.get("domain", "")), []).append(i)
    suite_batches: list[list[int]] = []
    for idxs in suite_groups.values():
        idxs_sorted = sorted(idxs, key=lambda idx: len(prompts[idx]))
        for st in range(0, len(idxs_sorted), batch_size):
            suite_batches.append(idxs_sorted[st : st + batch_size])
    out_rows: list[dict[str, Any] | None] = [None] * n
    peak_vram = 0.0
    model_g.eval()

    for b_idx_num, b_idxs in enumerate(suite_batches):
        enc = tok_g([prompts[i] for i in b_idxs], return_tensors="pt", padding=True, truncation=True, max_length=896, add_special_tokens=False).to("cuda")
        plen = int(enc["input_ids"].shape[1])
        _reset_stale_rope_deltas(model_g)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model_g.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_g, eos_token_id=eos_g, use_cache=True)
        torch.cuda.synchronize()
        b_ms = (time.perf_counter() - t0) * 1000.0

        seqs = []
        for bi in range(len(b_idxs)):
            seqs.append([int(tid) for tid in out[bi, plen:].tolist() if int(tid) not in eos_set and int(tid) != pad_g])
        sum_l = max(1, sum(max(1, len(s)) for s in seqs))

        for bi, orig_i in enumerate(b_idxs):
            seq = seqs[bi]
            raw_txt = tok_g.decode(seq, skip_special_tokens=True).strip()
            pref_txt = "\n".join(prefixes[orig_i])
            full_repair = f"{pref_txt}\n{raw_txt}".strip() if pref_txt else raw_txt
            tr = parse_declarative_trace(full_repair)
            out_rows[orig_i] = {
                "gemma_repair_text": full_repair,
                "gemma_repair_ans": tr.answer,
                "gemma_repair_tokens": len(seq),
                "gemma_repair_prefill_tokens": plen,
                "gemma_repair_ms": float(b_ms * (max(1, len(seq)) / float(sum_l))),
            }
        del enc, out
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_{b_idx_num}"))

    return [r for r in out_rows if r is not None], peak_vram


@torch.no_grad()
def run_task1b_relay_pair(
    examples: Sequence[CommExample],
    qwen_ckpt: Path,
    gemma_ckpt: Path,
    vram_limit_gb: float = 10.0,
) -> tuple[list[dict[str, Any]], float]:
    """Run live end-to-end Task1B-Relay (`Qwen Declarative OPLoRA` -> `Gemma GPU-PLE OPLoRA`)."""
    if not examples:
        return [], 0.0
    _cleanup_cuda()

    # Sender: Qwen Declarative OPLoRA
    base_q, tok_q = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    model_q = load_oplora_adapter(base_q, qwen_ckpt, QWEN_SVD_CACHE, fold_for_eval=True)
    tok_q.padding_side = "left"
    eos_q = sorted(get_qwen_eos_ids(tok_q))
    eos_q_set = set(eos_q)
    pad_q = int(tok_q.pad_token_id if tok_q.pad_token_id is not None else eos_q[0])

    s_prompts = [_format_qwen_chat(tok_q, SYS_DECL_RELAY_SEND, ex.sender_input) for ex in examples]
    wires: list[str] = []
    s_ms_list: list[float] = []
    peak_vram = 0.0
    for st in range(0, len(examples), 8):
        bp = s_prompts[st : st + 8]
        enc = tok_q(bp, return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False).to("cuda")
        plen = int(enc["input_ids"].shape[1])
        _reset_stale_rope_deltas(model_q)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model_q.generate(**enc, max_new_tokens=128, do_sample=False, pad_token_id=pad_q, eos_token_id=eos_q, use_cache=True)
        torch.cuda.synchronize()
        b_ms = (time.perf_counter() - t0) * 1000.0
        seqs = [[int(t) for t in out[bi, plen:].tolist() if int(t) not in eos_q_set and int(t) != pad_q] for bi in range(len(bp))]
        sum_l = max(1, sum(max(1, len(s)) for s in seqs))
        for seq in seqs:
            wires.append(tok_q.decode(seq, skip_special_tokens=True).strip())
            s_ms_list.append(float(b_ms * (max(1, len(seq)) / float(sum_l))))
        del enc, out
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"relay_qwen_{st}"))
    del model_q, base_q
    _cleanup_cuda()

    # Receiver: Gemma GPU-PLE Declarative OPLoRA
    base_g, tok_g = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=False)
    model_g = load_oplora_adapter(base_g, gemma_ckpt, GEMMA_SVD_CACHE, fold_for_eval=True)
    tok_g.padding_side = "left"
    eos_g = get_gemma4_eos_ids(tok_g)
    eos_g_set = set(eos_g)
    pad_g = int(tok_g.pad_token_id if tok_g.pad_token_id is not None else eos_g[0])

    r_prompts = [format_gemma4_chat(tok_g, SYS_DECL_RELAY_RECV, f"State records:\n{w}\n\n{ex.receiver_query}") for w, ex in zip(wires, examples)]
    relay_out: list[dict[str, Any]] = []
    for st in range(0, len(examples), 8):
        bp = r_prompts[st : st + 8]
        b_exs = examples[st : st + 8]
        b_w = wires[st : st + 8]
        b_sms = s_ms_list[st : st + 8]
        enc = tok_g(bp, return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False).to("cuda")
        plen = int(enc["input_ids"].shape[1])
        _reset_stale_rope_deltas(model_g)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model_g.generate(**enc, max_new_tokens=48, do_sample=False, pad_token_id=pad_g, eos_token_id=eos_g, use_cache=True)
        torch.cuda.synchronize()
        b_ms = (time.perf_counter() - t0) * 1000.0
        seqs = [[int(t) for t in out[bi, plen:].tolist() if int(t) not in eos_g_set and int(t) != pad_g] for bi in range(len(bp))]
        sum_l = max(1, sum(max(1, len(s)) for s in seqs))
        for bi, (ex, seq, wire_txt, s_ms) in enumerate(zip(b_exs, seqs, b_w, b_sms)):
            r_txt = tok_g.decode(seq, skip_special_tokens=True).strip()
            tr = parse_declarative_trace(r_txt)
            r_ms = float(b_ms * (max(1, len(seq)) / float(sum_l)))
            relay_out.append(
                {
                    "example_id": ex.example_id,
                    "domain": "task1b_relay",
                    "final_ans": tr.answer,
                    "correct": bool(tr.answer and verify_answer(tr.answer, ex.answer, ex.task_type)),
                    "e2e_ms": float(s_ms + r_ms),
                    "wire_bytes": len(wire_txt.encode("utf-8")),
                    "wire_text": wire_txt,
                }
            )
        del enc, out
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"relay_gemma_{st}"))
    del model_g, base_g
    _cleanup_cuda()
    return relay_out, peak_vram


def collect_val_cache() -> dict[str, Any]:
    """Collect full Val (N=190) telemetry across per-suite Qwen, PARSE+MASPrism, Gemma repair, AI-Kernel, and Relay."""
    _assert_no_expandable_segments()
    _cleanup_cuda()
    val_records: list[dict[str, Any]] = retime_val_qwen_solo_per_suite()

    val_items, val_doms, _ = load_val_190()
    relay_exs = [ex for ex, d in zip(val_items, val_doms) if d == "task1b_relay"]

    # 1. AI-Kernel (Base Qwen3.5-4B) on all 175 Val Solve items
    base_q, tok_q = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    ak_rows, ak_vram = run_ai_kernel_batch(base_q, tok_q, val_records, batch_size=8, max_new_tokens=384, tag="val_kernel")
    for rec, akr in zip(val_records, ak_rows):
        rec.update(akr)
    del base_q
    _cleanup_cuda()

    # 2. PARSE + MASPrism (both FT Gemma and Base Gemma PARSE AUROC check!) + Gemma MASPrism Repair
    base_g, tok_g = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=False)
    # Check Base Gemma PARSE AUROC first
    base_parse, bp_vram = run_declarative_parse_masprism_batch(base_g, tok_g, val_records, batch_size=8, tag="val_base_parse")
    base_parse_auroc = compute_roc_auc(
        np.array([1 if r["qwen_ok"] else 0 for r in val_records]),
        np.array([p["p_prefill_valid"] for p in base_parse]),
    )

    model_g = load_oplora_adapter(base_g, GEMMA_CKPT_DIR, GEMMA_SVD_CACHE, fold_for_eval=True)
    ft_parse, fp_vram = run_declarative_parse_masprism_batch(model_g, tok_g, val_records, batch_size=8, tag="val_ft_parse")
    ft_parse_auroc = compute_roc_auc(
        np.array([1 if r["qwen_ok"] else 0 for r in val_records]),
        np.array([p["p_prefill_valid"] for p in ft_parse]),
    )
    b1_parse_bench = benchmark_decl_parse_b1(model_g, tok_g, val_records, n_iters=12)

    use_ft_parse = bool(ft_parse_auroc >= base_parse_auroc)
    chosen_parse = ft_parse if use_ft_parse else base_parse
    for rec, pr in zip(val_records, chosen_parse):
        rec["parse_p_valid"] = float(pr["p_prefill_valid"])
        rec["parse_prefill_ms"] = float(pr["prefill_ms"])
        rec["parse_prefill_tokens"] = int(pr["prefill_tokens"])
        rec["steps"] = pr["steps"]
        rec["prefix_keep_len"] = int(pr["prefix_keep_len"])
        rec["backtraced"] = bool(pr["backtraced"])

    rep_rows, rep_vram = run_gemma_masprism_repair_batch(model_g, tok_g, val_records, batch_size=6, max_new_tokens=448, tag="val_gemma_repair")
    for rec, rr in zip(val_records, rep_rows):
        rec.update(rr)

    del model_g, base_g
    _cleanup_cuda()

    # 3. Task1B-Relay Val (15 items)
    relay_val, rel_vram = run_task1b_relay_pair(relay_exs, QWEN_CKPT_DIR, GEMMA_CKPT_DIR)

    bundle = {
        "val_solve_records": val_records,
        "val_relay_records": relay_val,
        "parse_auroc_comparison": {
            "base_gemma_parse_auroc": round(float(base_parse_auroc), 4),
            "ft_gemma_parse_auroc": round(float(ft_parse_auroc), 4),
            "use_ft_gemma_parse": use_ft_parse,
        },
        "b1_parse_bench": b1_parse_bench,
        "peak_vram_gb": round(max(ak_vram, bp_vram, fp_vram, rep_vram, rel_vram), 4),
    }
    (CACHE_DIR / "val_full_cache.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def _make_stratified_folds(records: Sequence[dict[str, Any]], n_folds: int = 5, seed: int = 20261) -> list[int]:
    rng = np.random.default_rng(seed)
    by_dom: dict[str, list[int]] = {}
    for idx, r in enumerate(records):
        by_dom.setdefault(str(r["domain"]), []).append(idx)
    fold_ids = [0] * len(records)
    for idxs in by_dom.values():
        arr = np.array(idxs, dtype=np.int64)
        rng.shuffle(arr)
        for pos, i in enumerate(arr.tolist()):
            fold_ids[i] = pos % n_folds
    return fold_ids


def _mcnemar_exact(a_ok: Sequence[bool], b_ok: Sequence[bool]) -> dict[str, Any]:
    n01 = sum(1 for a, b in zip(a_ok, b_ok) if (not a) and b)
    n10 = sum(1 for a, b in zip(a_ok, b_ok) if a and (not b))
    n_disc = n01 + n10
    if n_disc == 0:
        return {"n01": 0, "n10": 0, "p_value": 1.0}
    # Two-sided exact binomial test
    k = min(n01, n10)
    p = min(1.0, 2.0 * sum(math.comb(n_disc, j) for j in range(0, k + 1)) * (0.5 ** n_disc))
    return {"n01": n01, "n10": n10, "p_value": round(float(p), 6)}


def calibrate_oof_and_lock() -> dict[str, Any]:
    """Run Stratified 5-Fold OOF CV (DOF=2 coarse 11x11 + 1-DOF ablation), Bootstrap 95% CI, McNemar, and lock."""
    bundle = json.loads((CACHE_DIR / "val_full_cache.json").read_text(encoding="utf-8"))
    val_records: list[dict[str, Any]] = bundle["val_solve_records"]
    val_relay: list[dict[str, Any]] = bundle["val_relay_records"]
    fold_ids = _make_stratified_folds(val_records, n_folds=5, seed=20261)

    grid_fast = [round(float(x), 2) for x in np.linspace(0.20, 0.90, 11)]
    grid_parse = [round(float(x), 2) for x in np.linspace(0.25, 0.85, 11)]

    pte_prof = PTEBenchmarkProfile()
    results_tracks: dict[str, Any] = {}
    has_relay = len(val_relay) > 0
    speed_ladder = (
        ((2.15, 2.95), (2.05, 2.90), (1.80, 2.60), (0.0, 0.0))
        if has_relay
        else ((2.15, 0.0), (2.05, 0.0), (1.90, 0.0), (0.0, 0.0))
    )

    for track_mode in ("pure", "kernel"):
        oof_outcomes: list[dict[str, Any]] = [None] * len(val_records)  # type: ignore
        fold_optima: list[dict[str, Any]] = []

        for f in range(5):
            tr_recs = [r for i, r in enumerate(val_records) if fold_ids[i] != f]
            va_pairs = [(i, r) for i, r in enumerate(val_records) if fold_ids[i] == f]
            va_recs = [r for _, r in va_pairs]

            # Search coarse 11x11 grid ONLY on 4/5 train folds
            best_pair = (0.75, 0.65)
            best_score = (-1.0, -1.0, -1.0)
            for req_spd3, req_spd5 in speed_ladder:
                found = False
                for tf in grid_fast:
                    for tp in grid_parse:
                        outs = evaluate_policy_records(tr_recs, tau_fast=tf, tau_parse=tp, mode=track_mode, pte_prof=pte_prof)
                        summ = compute_summary_metrics(outs, relay_records=val_relay)
                        if summ["speedup_3dom_math"] >= req_spd3 and ((not has_relay) or summ["speedup_5dom_mean"] >= req_spd5):
                            found = True
                            key = (summ["weighted_3dom_math_acc"], summ["weighted_5dom_acc"], summ["speedup_3dom_math"])
                            if key > best_score:
                                best_score = key
                                best_pair = (tf, tp)
                if found:
                    break

            fold_optima.append({"fold": f, "tau_fast": best_pair[0], "tau_parse": best_pair[1], "train_3dom_acc": best_score[0]})
            va_outs = evaluate_policy_records(va_recs, tau_fast=best_pair[0], tau_parse=best_pair[1], mode=track_mode, pte_prof=pte_prof)
            for (orig_i, _), out in zip(va_pairs, va_outs):
                oof_outcomes[orig_i] = out

        # Fold-centroid parameters (median across the 5 fold optima)
        med_fast = float(np.median([x["tau_fast"] for x in fold_optima]))
        med_parse = float(np.median([x["tau_parse"] for x in fold_optima]))
        locked_val_outs = evaluate_policy_records(val_records, tau_fast=med_fast, tau_parse=med_parse, mode=track_mode, pte_prof=pte_prof)

        oof_summ = compute_summary_metrics(oof_outcomes, relay_records=val_relay)
        locked_summ = compute_summary_metrics(locked_val_outs, relay_records=val_relay)

        # 1,000-resample Stratified Bootstrap 95% CI on OOF outcomes
        rng_bs = np.random.default_rng(20261)
        by_dom_idx: dict[str, list[int]] = {}
        for i, o in enumerate(oof_outcomes):
            by_dom_idx.setdefault(str(o["domain"]), []).append(i)
        bs_3acc: list[float] = []
        bs_3spd: list[float] = []
        bs_5acc: list[float] = []
        for _ in range(1000):
            sampled: list[dict[str, Any]] = []
            for idxs in by_dom_idx.values():
                picks = rng_bs.choice(idxs, size=len(idxs), replace=True)
                for p in picks:
                    sampled.append(oof_outcomes[int(p)])
            ms = compute_summary_metrics(sampled, relay_records=val_relay)
            bs_3acc.append(ms["weighted_3dom_math_acc"])
            bs_3spd.append(ms["speedup_3dom_math"])
            bs_5acc.append(ms["weighted_5dom_acc"])

        # 1-DOF Single-Threshold Ablation (`0.5*hsrm + 0.5*parse >= tau_single`)
        oof_1dof: list[dict[str, Any]] = [None] * len(val_records)  # type: ignore
        grid_1dof = [round(float(x), 2) for x in np.linspace(0.20, 0.90, 11)]
        for f in range(5):
            tr_recs = [r for i, r in enumerate(val_records) if fold_ids[i] != f]
            va_pairs = [(i, r) for i, r in enumerate(val_records) if fold_ids[i] == f]
            best_tau1 = 0.70
            best_sc1 = (-1.0, -1.0)
            for req1_spd3 in (2.05, 1.90, 0.0):
                found1 = False
                for t1 in grid_1dof:
                    # Approximate 1-DOF by coupled threshold tau_fast = tau_parse = t1
                    outs1 = evaluate_policy_records(tr_recs, tau_fast=t1, tau_parse=t1, mode=track_mode, pte_prof=pte_prof)
                    sm1 = compute_summary_metrics(outs1, relay_records=val_relay)
                    if sm1["speedup_3dom_math"] >= req1_spd3 and (sm1["weighted_3dom_math_acc"], sm1["speedup_3dom_math"]) > best_sc1:
                        found1 = True
                        best_sc1 = (sm1["weighted_3dom_math_acc"], sm1["speedup_3dom_math"])
                        best_tau1 = t1
                if found1:
                    break
            va_outs1 = evaluate_policy_records([r for _, r in va_pairs], tau_fast=best_tau1, tau_parse=best_tau1, mode=track_mode, pte_prof=pte_prof)
            for (orig_i, _), out in zip(va_pairs, va_outs1):
                oof_1dof[orig_i] = out
        oof_1dof_summ = compute_summary_metrics(oof_1dof, relay_records=val_relay)

        # McNemar vs Qwen Solo (on 3-dom Math Val N=160)
        math_mask = [i for i, r in enumerate(val_records) if r["domain"] != "task1b_solve"]
        mcnemar_vs_qwen = _mcnemar_exact(
            [bool(val_records[i]["qwen_ok"]) for i in math_mask],
            [bool(oof_outcomes[i]["correct"]) for i in math_mask],
        )

        results_tracks[track_mode] = {
            "locked_params": {"tau_fast": med_fast, "tau_parse": med_parse, "mode": track_mode, "dof": 2},
            "fold_optima": fold_optima,
            "oof_summary": oof_summ,
            "locked_val_summary": locked_summ,
            "bootstrap_95ci": {
                "oof_3dom_acc": [round(float(np.percentile(bs_3acc, 2.5)), 4), round(float(np.percentile(bs_3acc, 97.5)), 4)],
                "oof_3dom_speedup": [round(float(np.percentile(bs_3spd, 2.5)), 4), round(float(np.percentile(bs_3spd, 97.5)), 4)],
                "oof_5dom_acc": [round(float(np.percentile(bs_5acc, 2.5)), 4), round(float(np.percentile(bs_5acc, 97.5)), 4)],
            },
            "ablation_1dof_oof": oof_1dof_summ,
            "mcnemar_oof_vs_qwen_solo_3dom": mcnemar_vs_qwen,
        }

    cfg_payload = {
        "version": "2.4.0-declarative",
        "dof_cap": 2,
        "use_ft_gemma_parse": bool(bundle["parse_auroc_comparison"]["use_ft_gemma_parse"]),
        "parse_auroc_comparison": bundle["parse_auroc_comparison"],
        "b1_parse_bench": bundle["b1_parse_bench"],
        "tracks": {
            "pure": results_tracks["pure"]["locked_params"],
            "kernel": results_tracks["kernel"]["locked_params"],
        },
        "calibration_diagnostics": results_tracks,
        "val_peak_vram_gb": bundle["peak_vram_gb"],
    }
    canon_bytes = json.dumps(cfg_payload["tracks"], sort_keys=True).encode("utf-8")
    cfg_payload["locked_config_sha256"] = hashlib.sha256(canon_bytes).hexdigest()

    LOCKED_CONFIG_PATH.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
    print(f"[Phase 3 LOCKED] sha256={cfg_payload['locked_config_sha256']}", flush=True)
    for k in ("pure", "kernel"):
        oof_s = results_tracks[k]["oof_summary"]
        print(f"  Track {k:6s}: OOF 3-dom={oof_s['weighted_3dom_math_acc']*100:.2f}% @ {oof_s['speedup_3dom_math']:.2f}x | 5-dom={oof_s['weighted_5dom_acc']*100:.2f}% @ {oof_s['speedup_5dom_mean']:.2f}x | params={cfg_payload['tracks'][k]}", flush=True)
    return cfg_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3 Val Collection & Low-DOF OOF Calibration")
    parser.add_argument("--stage", choices=("collect", "calibrate", "all"), default="all")
    args = parser.parse_args()

    if args.stage in ("collect", "all"):
        collect_val_cache()
    if args.stage in ("calibrate", "all"):
        calibrate_oof_and_lock()


if __name__ == "__main__":
    main()

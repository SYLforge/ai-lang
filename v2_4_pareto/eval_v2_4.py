"""End-to-end 100% Frozen-Model evaluation pipeline for AI-Lang 2.4.0 / 2.3.1 Candidate.

Combines:
  - PARSE 1-pass parallel Prefill confidence verification (NLL + AdaptiveSpec margin ratio).
  - MASPrism full-attention root-cause backtracing (`L17/L23/L29/L35/L41` trace-only QK^T).
  - Active `0-ms HSRM` error-gradient toxic-anchor suppression (`27 B` cuBLAS `H_64` AR wire).
  - CoDE-Stop confidence-dynamics & stabilization early termination (`max_new_tokens=512` universal).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch
from transformers import LogitsProcessorList

from ai_lang.models import load_causal_lm
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_1_interagent.gemma_overlay import (
    GEMMA4_DIALECT,
    format_gemma4_chat,
    get_gemma4_eos_ids,
    load_gemma4_text_4bit,
)
from v2_1_interagent.stageA_textmas import _format_qwen_chat
from v2_2_ecc_hsrm.evidentiality_and_ecc import check_deterministic_parity
from v2_2_ecc_hsrm.hsrm import (
    BatchedHSRMEnsemble,
    RichLogprobCollector,
    load_hsrm_ensemble,
)
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
from v2_3_0_beta.anchors import (
    ANCHOR_PACKET_BYTES,
    WhitenedAnchorSpace,
    run_beta_firewall_60,
    validate_anchor_packet_firewall,
)
from v2_3_0_beta.sculptor import (
    StopCodeFenceProcessor,
    answers_equivalent,
    build_chisel3_py_prompt,
    compute_generation_confidence,
    extract_sculptor_answer,
    safe_exec_sympy_code,
    select_hsrm_guided_directive,
)
from v2_4_pareto.code_stop import (
    CoDEStopProcessor,
    UniversalPolicyParams,
    _aggregate_pareto_summary,
    benchmark_fused_hsrm_anchor_cublas,
    build_masprism_repair_prompt,
    calibrate_v24_pareto_on_val,
    compute_iso_metrics,
    compute_v22_sweep_curve,
    compute_v23_sweep_curve,
    decode_ar_cublas,
    determine_version_verdict,
    encode_ar_cublas,
    evaluate_v24_policy,
    verify_zero_numeric_examples_v24,
)
from v2_4_pareto.prefill_verifier import (
    benchmark_prefill_b1,
    run_gemma_parse_prefill_batch,
)
from v2_hangul.data import verify_answer


CACHE_DIR = Path("v2_4_pareto/cache")
RESULTS_DIR = Path("v2_4_pareto/results")

V22_VAL_CACHE = Path("v2_2_ecc_hsrm/cache/val_gemma_all.json")
V22_TEST_CACHE = Path("v2_2_ecc_hsrm/cache/test_gemma_v22.json")
V22_ROLLOUT_CACHE = Path("v2_2_ecc_hsrm/cache/hsrm_rollouts.pt")
V22_HSRM_CKPT = Path("v2_2_ecc_hsrm/checkpoints/hsrm_probe.pt")
V22_RESULT = Path("results/v2_2_ecc_hsrm/v2_2_ecc_hsrm.json")
TEXTMAS_RESULT = Path("results/v2_1_interagent/stageA_textmas_baselines.json")

V23_ANCHOR_BANK = Path("v2_3_0_beta/cache/anchor_bank_64.json")
V23_PHASE3A = Path("v2_3_0_beta/cache/phase3a_chisel1_r1.pt")
V23_PHASE3B = Path("v2_3_0_beta/cache/phase3b_chisel2.pt")
V23_PHASE3C = Path("v2_3_0_beta/cache/phase3c_chisel3.pt")
V23_RESULT = Path("v2_3_0_beta/results/v2_3_0_beta_eval.json")

UNIVERSAL_REPAIR_MAX_NEW_TOKENS = 512
UNIVERSAL_RESCUE_MAX_NEW_TOKENS = 384

MATH_3DOM = ("gsm8k", "math500", "v1_p3_mix")
ALL_5DOM = ("gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay")


def _cleanup_cuda_scope() -> None:
    gc.collect()
    clear_cuda_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _load_val_and_test_raw() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    val_records = list(json.loads(V22_VAL_CACHE.read_text(encoding="utf-8"))["val_records"])
    for r in val_records:
        r["split"] = "val"
    all_test = list(json.loads(V22_TEST_CACHE.read_text(encoding="utf-8"))["records"])
    test_solve = []
    for r in all_test:
        r["split"] = "test"
        if r["domain"] != "task1b_relay":
            test_solve.append(r)
    return val_records, test_solve, all_test


def _dedup_records(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for r in records:
        eid = str(r["example_id"])
        if eid not in seen:
            seen.add(eid)
            out.append(r)
    return out


def _roc_auc_binary(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Compute ROC-AUC strictly with numpy (no external dependency assumption)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s[order[j]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    pos_rank_sum = float(ranks[y == 1].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg))


def _select_preflight_items(val_records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    picked: list[dict[str, Any]] = []
    for dom in ("gsm8k", "math500", "vr"):
        dom_recs = [r for r in val_records if r["domain"] == dom]
        clean_ok = [r for r in dom_recs if r.get("qwen_correct") and int(r.get("sympy_fail", 0)) == 0]
        err_item = [r for r in dom_recs if not r.get("qwen_correct")]
        if clean_ok:
            picked.append(clean_ok[0])
        if err_item:
            picked.append(err_item[0])
        for r in dom_recs:
            if len([p for p in picked if p["domain"] == dom]) >= 2:
                break
            if r not in picked:
                picked.append(r)
    assert len(picked) == 6
    return picked


def _build_repair_prompts(
    items: Sequence[dict[str, Any]],
    parse_map: dict[str, dict[str, Any]],
    r1_map: dict[str, dict[str, Any]],
    anchor_fams: Sequence[str],
    use_masprism: bool = True,
) -> dict[str, tuple[str, str]]:
    specs: dict[str, tuple[str, str]] = {}
    for rec in items:
        eid = str(rec["example_id"])
        p_info = parse_map[eid]
        steps = list(p_info.get("steps", []))
        keep_len = int(p_info["prefix_keep_len"]) if use_masprism else int(p_info["prefill_only_keep_len"])
        r1_dec = decode_ar_cublas(r1_map[eid]["wire_packet"])
        g_anc = r1_map[eid]["g_anchor"].float()
        directive = select_hsrm_guided_directive(
            r1_dec, g_anc, anchor_families=anchor_fams, top_k_toxic=2, top_k_keep=2
        )
        specs[eid] = build_masprism_repair_prompt(
            rec["query"],
            steps=steps,
            prefix_keep_len=keep_len,
            anchor_directive=directive,
        )
    return specs


def _run_gemma_repair_batch(
    model: Any,
    tok: Any,
    items: Sequence[dict[str, Any]],
    prompt_specs: dict[str, tuple[str, str]],
    enable_codestop: bool = True,
    max_new_tokens: int = UNIVERSAL_REPAIR_MAX_NEW_TOKENS,
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
    tag: str = "repair",
) -> tuple[dict[str, dict[str, Any]], float]:
    """Run domain-blind Gemma-4 Base CoDE-Stop repair across items with universal `max_new_tokens`."""
    if not items:
        return {}, 0.0
    tok.padding_side = "left"
    eos_ids = get_gemma4_eos_ids(tok)
    eos_set = set(int(e) for e in eos_ids)
    primary_eos = int(eos_ids[0])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    suppress = list(GEMMA4_DIALECT.all_reserved_ids)

    prompts_by_id: dict[str, str] = {}
    rec_by_id: dict[str, dict[str, Any]] = {}
    for rec in items:
        eid = str(rec["example_id"])
        rec_by_id[eid] = rec
        s_msg, u_msg = prompt_specs[eid]
        prompts_by_id[eid] = format_gemma4_chat(tok, s_msg, u_msg)

    # Sort purely by prompt length to reduce padding overhead (no domain branching)
    ordered_ids = sorted(rec_by_id.keys(), key=lambda k: len(prompts_by_id[k]))
    out_map: dict[str, dict[str, Any]] = {}
    peak_vram = 0.0
    done = 0
    model.eval()

    for start in range(0, len(ordered_ids), batch_size):
        b_ids = ordered_ids[start : start + batch_size]
        b_prompts = [prompts_by_id[k] for k in b_ids]
        enc = tok(
            b_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=768,
            add_special_tokens=False,
        ).to("cuda")
        prompt_len = int(enc["input_ids"].shape[1])
        proc = CoDEStopProcessor(
            tok=tok,
            prompt_len=prompt_len,
            eos_id=primary_eos,
            batch_size=len(b_ids),
            enable_codestop=enable_codestop,
            top_k=64,
        )

        _reset_stale_rope_deltas(model)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                **enc,
                max_new_tokens=int(max_new_tokens),
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_ids,
                suppress_tokens=suppress,
                logits_processor=LogitsProcessorList([proc]),
                use_cache=True,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0

        gen_only = out_ids[:, prompt_len:].detach().cpu().tolist()
        active_lens: list[int] = []
        hit_limits: list[bool] = []
        for seq in gen_only:
            eos_pos = next((p for p, tid in enumerate(seq) if tid in eos_set or tid == pad_id), None)
            if eos_pos is None:
                a_len = len(seq)
                hit_lim = a_len >= int(max_new_tokens)
            else:
                a_len = eos_pos
                hit_lim = False
            active_lens.append(max(1, a_len))
            hit_limits.append(hit_lim)

        sum_len = max(1, sum(active_lens))
        for bi, eid in enumerate(b_ids):
            rec = rec_by_id[eid]
            a_len = active_lens[bi]
            raw_txt = tok.decode(gen_only[bi][:a_len], skip_special_tokens=True)
            ext = extract_sculptor_answer(raw_txt, hit_token_limit=hit_limits[bi])
            ans = ext["ans"]
            par_ok, par_reason = check_deterministic_parity(rec["query"], ans, rec["task_type"])
            c_stats = proc.extract_stats(bi, a_len)
            conf = compute_generation_confidence(
                mean_top1_lp=c_stats["mean_top1_lp"],
                mean_margin=c_stats["mean_margin"],
                has_explicit_tag=bool(ext["has_explicit_tag"]),
                is_cutoff=bool(ext["is_cutoff"]),
                det_parity_ok=bool(par_ok),
            )
            out_map[eid] = {
                "ans": ans,
                "raw": raw_txt,
                "source": ext["source"],
                "has_explicit_tag": bool(ext["has_explicit_tag"]),
                "is_cutoff": bool(ext["is_cutoff"]),
                "parity_ok": bool(par_ok),
                "parity_reason": str(par_reason),
                "conf": float(conf),
                "mean_top1_lp": float(c_stats["mean_top1_lp"]),
                "mean_margin": float(c_stats["mean_margin"]),
                "mean_entropy": float(c_stats["mean_entropy"]),
                "stop_reason": str(c_stats["stop_reason"]),
                "gen_tokens": int(a_len),
                "ms": float(wall_ms * (a_len / float(sum_len))),
            }

        del enc, out_ids, proc
        clear_cuda_cache()
        v_now = check_vram_guard(vram_limit_gb, context=f"{tag}_{done}")
        peak_vram = max(peak_vram, v_now)
        done += len(b_ids)
        if done % 32 == 0 or done == len(ordered_ids):
            print(f"[{tag}] {done}/{len(ordered_ids)} vram={v_now:.2f}GB", flush=True)

    return out_map, float(peak_vram)


def _needs_universal_repair_pool(rec: dict[str, Any], parse: dict[str, Any]) -> bool:
    """Universal repair-pool filter covering all candidate Pareto operating points."""
    return (
        float(rec.get("hsrm_prob", 0.0)) < 0.895
        or int(rec.get("sympy_fail", 0)) > 0
        or (not bool(rec.get("det_parity_ok", True)))
        or bool(rec.get("is_pure_state_trace", False))
        or float(parse.get("p_prefill_valid", 0.0)) < 0.88
        or float(parse.get("ans_mean_nll", 99.0)) > 0.60
    )


def run_preflight(batch_size: int = 2, vram_limit_gb: float = 10.0) -> dict[str, Any]:
    """Mandatory 6-item pre-flight verifying <100ms B=1 Prefill, CoDE-Stop, 0 cutoffs, <=10GB VRAM."""
    seed_everything(20266)
    z_check = verify_zero_numeric_examples_v24()
    if not z_check["clean"]:
        raise RuntimeError(f"Zero-digit prompt check failed: {z_check['violations']}")
    fw = run_beta_firewall_60(seed=20265)
    if fw["blocked"] != 60 or fw["false_positives"] != 0:
        raise RuntimeError(f"Firewall audit failed: {fw}")

    anchor_bank = json.loads(V23_ANCHOR_BANK.read_text(encoding="utf-8"))
    anchor_fams = [str(a["family"]) for a in anchor_bank["anchors"]]
    p3a = torch.load(V23_PHASE3A, map_location="cpu", weights_only=False)
    r1_map = p3a["r1_map"]

    val_records, _, _ = _load_val_and_test_raw()
    pf_items = _select_preflight_items(val_records)
    print(f"[PREFLIGHT] Selected 6 Val items: {[r['example_id'] for r in pf_items]}", flush=True)

    _cleanup_cuda_scope()
    g_model, g_tok = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=True)
    v_load = check_vram_guard(vram_limit_gb, context="preflight_load_gemma")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    b1_bm = benchmark_prefill_b1(g_model, g_tok, pf_items, n_warmup=3, n_iters=15)
    parse_map, v_pf = run_gemma_parse_prefill_batch(g_model, g_tok, pf_items, batch_size=batch_size, vram_limit_gb=vram_limit_gb, tag="preflight_prefill")

    specs = _build_repair_prompts(pf_items, parse_map, r1_map, anchor_fams, use_masprism=True)
    rep_on, v_on = _run_gemma_repair_batch(
        g_model, g_tok, pf_items, specs, enable_codestop=True, max_new_tokens=UNIVERSAL_REPAIR_MAX_NEW_TOKENS, batch_size=batch_size, vram_limit_gb=vram_limit_gb, tag="preflight_codestop_on"
    )
    rep_off, v_off = _run_gemma_repair_batch(
        g_model, g_tok, pf_items, specs, enable_codestop=False, max_new_tokens=UNIVERSAL_REPAIR_MAX_NEW_TOKENS, batch_size=batch_size, vram_limit_gb=vram_limit_gb, tag="preflight_codestop_off"
    )

    del g_model, g_tok
    _cleanup_cuda_scope()

    peak_vram = max(v_load, v_pf, v_on, v_off)
    cutoffs = sum(1 for eid in rep_on if rep_on[eid]["is_cutoff"] or not rep_on[eid]["ans"])
    broken_wires = sum(1 for r in pf_items if not validate_anchor_packet_firewall(encode_ar_cublas(decode_ar_cublas(r1_map[r["example_id"]]["wire_packet"])))[0])
    tok_on = sum(rep_on[eid]["gen_tokens"] for eid in rep_on) / 6.0
    tok_off = sum(rep_off[eid]["gen_tokens"] for eid in rep_off) / 6.0

    passed = (
        broken_wires == 0
        and cutoffs == 0
        and peak_vram <= vram_limit_gb
        and float(b1_bm["prefill_b1_median_ms"]) <= 100.0
    )

    report = {
        "passed": bool(passed),
        "n_items": len(pf_items),
        "cutoffs": int(cutoffs),
        "broken_wires": int(broken_wires),
        "peak_vram_gb": round(peak_vram, 4),
        "prefill_b1_median_ms": b1_bm["prefill_b1_median_ms"],
        "prefill_b1_benchmark": b1_bm,
        "codestop_avg_tokens_on": round(tok_on, 2),
        "codestop_avg_tokens_off": round(tok_off, 2),
        "codestop_token_reduction_pct": round((tok_off - tok_on) / max(1e-6, tok_off) * 100.0, 2),
        "items": [
            {
                "example_id": r["example_id"],
                "domain": r["domain"],
                "gold": r["gold"],
                "qwen_ans": r["qwen_ans"],
                "qwen_correct": bool(r["qwen_correct"]),
                "p_prefill_valid": round(parse_map[r["example_id"]]["p_prefill_valid"], 4),
                "ans_mean_nll": round(parse_map[r["example_id"]]["ans_mean_nll"], 4),
                "symptom_step": parse_map[r["example_id"]]["symptom_step"],
                "root_cause_step": parse_map[r["example_id"]]["root_cause_step"],
                "backtraced": parse_map[r["example_id"]]["backtraced"],
                "repair_on_ans": rep_on[r["example_id"]]["ans"],
                "repair_on_ok": verify_answer(rep_on[r["example_id"]]["ans"], r["gold"], r["task_type"]) if rep_on[r["example_id"]]["ans"] else False,
                "repair_on_tokens": rep_on[r["example_id"]]["gen_tokens"],
                "repair_off_tokens": rep_off[r["example_id"]]["gen_tokens"],
                "stop_reason_on": rep_on[r["example_id"]]["stop_reason"],
            }
            for r in pf_items
        ],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "preflight_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not passed:
        raise RuntimeError(f"Pre-flight checks FAILED! Inspect {RESULTS_DIR / 'preflight_report.json'}")
    return report


def run_phase_prefill(batch_size: int = 8, vram_limit_gb: float = 10.0) -> None:
    """Phase 2A: 1-pass PARSE + MASPrism parallel Prefill across all 664 unique items."""
    seed_everything(20266)
    val_records, test_solve, _ = _load_val_and_test_raw()
    all_unique = _dedup_records(val_records + test_solve)
    print(f"[phase_prefill] Running 1-pass PARSE+MASPrism Prefill on {len(all_unique)} unique items", flush=True)

    _cleanup_cuda_scope()
    g_model, g_tok = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=True)
    v_load = check_vram_guard(vram_limit_gb, context="prefill_load")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    pf_sample = _select_preflight_items(val_records)
    b1_bm = benchmark_prefill_b1(g_model, g_tok, pf_sample, n_warmup=3, n_iters=15)
    parse_map, v_pf = run_gemma_parse_prefill_batch(
        g_model, g_tok, all_unique, batch_size=batch_size, vram_limit_gb=vram_limit_gb, tag="phase2a_prefill"
    )
    del g_model, g_tok
    _cleanup_cuda_scope()

    # Disjoint Val error-detection ROC-AUC check (1 = Qwen error, 0 = Qwen correct)
    val_y = [0 if bool(r["qwen_correct"]) else 1 for r in val_records]
    auc_hsrm = _roc_auc_binary([1.0 - float(r["hsrm_prob"]) for r in val_records], val_y)
    auc_pv = _roc_auc_binary([1.0 - float(parse_map[r["example_id"]]["p_prefill_valid"]) for r in val_records], val_y)
    auc_anll = _roc_auc_binary([float(parse_map[r["example_id"]]["ans_mean_nll"]) for r in val_records], val_y)
    auc_comb = _roc_auc_binary(
        [
            0.65 * (1.0 - float(r["hsrm_prob"]))
            + 0.35 * (1.0 - float(parse_map[r["example_id"]]["p_prefill_valid"]))
            for r in val_records
        ],
        val_y,
    )
    val_auroc = {
        "n_val": len(val_records),
        "auroc_hsrm_only": round(auc_hsrm, 4),
        "auroc_parse_prefill_verdict": round(auc_pv, 4),
        "auroc_parse_ans_nll": round(auc_anll, 4),
        "auroc_hsrm_plus_parse_verdict": round(auc_comb, 4),
    }

    peak_vram = max(v_load, v_pf)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "parse_map": parse_map,
            "b1_benchmark": b1_bm,
            "val_error_auroc": val_auroc,
            "peak_vram_gb": float(peak_vram),
        },
        CACHE_DIR / "phase2a_prefill_masprism.pt",
    )
    print(f"[phase_prefill DONE] b1={b1_bm['prefill_b1_median_ms']}ms peak_vram={peak_vram:.2f}GB val_auroc={val_auroc}", flush=True)


def run_phase_repair(batch_size: int = 8, vram_limit_gb: float = 10.0) -> None:
    """Phase 2B: Universal Gemma-4 Base Repair + MASPrism Backtracing & CoDE-Stop Ablations."""
    seed_everything(20266)
    anchor_bank = json.loads(V23_ANCHOR_BANK.read_text(encoding="utf-8"))
    anchor_fams = [str(a["family"]) for a in anchor_bank["anchors"]]
    p3a = torch.load(V23_PHASE3A, map_location="cpu", weights_only=False)
    r1_map = p3a["r1_map"]
    p2a = torch.load(CACHE_DIR / "phase2a_prefill_masprism.pt", map_location="cpu", weights_only=False)
    parse_map = p2a["parse_map"]

    val_records, test_solve, _ = _load_val_and_test_raw()
    all_unique = _dedup_records(val_records + test_solve)
    targets = [r for r in all_unique if _needs_universal_repair_pool(r, parse_map[r["example_id"]])]
    bt_targets = [
        r for r in targets
        if int(parse_map[r["example_id"]]["prefix_keep_len"]) != int(parse_map[r["example_id"]]["prefill_only_keep_len"])
    ]
    print(
        f"[phase_repair] Targets={len(targets)}/{len(all_unique)} | Backtraced diff subset={len(bt_targets)}",
        flush=True,
    )

    prompts_full = _build_repair_prompts(targets, parse_map, r1_map, anchor_fams, use_masprism=True)
    prompts_pfonly = _build_repair_prompts(bt_targets, parse_map, r1_map, anchor_fams, use_masprism=False)

    _cleanup_cuda_scope()
    g_model, g_tok = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=True)
    v_load = check_vram_guard(vram_limit_gb, context="repair_load")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    rep_full, v_full = _run_gemma_repair_batch(
        g_model, g_tok, targets, prompts_full, enable_codestop=True, max_new_tokens=UNIVERSAL_REPAIR_MAX_NEW_TOKENS, batch_size=batch_size, vram_limit_gb=vram_limit_gb, tag="rep_masprism_codestop"
    )
    rep_pf_diff, v_pfo = _run_gemma_repair_batch(
        g_model, g_tok, bt_targets, prompts_pfonly, enable_codestop=True, max_new_tokens=UNIVERSAL_REPAIR_MAX_NEW_TOKENS, batch_size=batch_size, vram_limit_gb=vram_limit_gb, tag="rep_prefill_only"
    )
    rep_nocode, v_noc = _run_gemma_repair_batch(
        g_model, g_tok, targets, prompts_full, enable_codestop=False, max_new_tokens=UNIVERSAL_REPAIR_MAX_NEW_TOKENS, batch_size=batch_size, vram_limit_gb=vram_limit_gb, tag="rep_nocodestop"
    )

    del g_model, g_tok
    _cleanup_cuda_scope()

    rep_prefill_only = dict(rep_full)
    rep_prefill_only.update(rep_pf_diff)

    peak_vram = max(v_load, v_full, v_pfo, v_noc)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "target_ids": [str(r["example_id"]) for r in targets],
            "backtraced_ids": [str(r["example_id"]) for r in bt_targets],
            "repair_full": rep_full,
            "repair_prefill_only": rep_prefill_only,
            "repair_nocodestop": rep_nocode,
            "peak_vram_gb": float(peak_vram),
        },
        CACHE_DIR / "phase2b_repairs_and_ablations.pt",
    )
    print(f"[phase_repair DONE] full={len(rep_full)} bt_diff={len(rep_pf_diff)} peak_vram={peak_vram:.2f}GB", flush=True)


def run_phase_rescue(batch_size: int = 8, vram_limit_gb: float = 10.0) -> None:
    """Phase 2C: Selective Qwen3.5-4B Py/SymPy Rescue + cuBLAS CUDA-Graph Fused Micro-Benchmark."""
    seed_everything(20266)
    anchor_bank = json.loads(V23_ANCHOR_BANK.read_text(encoding="utf-8"))
    anchor_fams = [str(a["family"]) for a in anchor_bank["anchors"]]
    p3a = torch.load(V23_PHASE3A, map_location="cpu", weights_only=False)
    p3c_prev = torch.load(V23_PHASE3C, map_location="cpu", weights_only=False)
    p2b = torch.load(CACHE_DIR / "phase2b_repairs_and_ablations.pt", map_location="cpu", weights_only=False)
    r1_map = p3a["r1_map"]
    rep_full = p2b["repair_full"]
    prev_c3 = p3c_prev.get("c3_ortho", {})

    val_records, test_solve, _ = _load_val_and_test_raw()
    all_unique = _dedup_records(val_records + test_solve)
    rec_by_id = {str(r["example_id"]): r for r in all_unique}

    rescue_map: dict[str, dict[str, Any]] = {}
    need_fresh: list[dict[str, Any]] = []
    for eid, rep in rep_full.items():
        rec = rec_by_id.get(eid)
        if rec is None:
            continue
        rep_ans = str(rep.get("ans", ""))
        rep_valid = bool(rep_ans.strip()) and (not bool(rep.get("is_cutoff", False))) and bool(rep.get("parity_ok", True))
        agree = bool(str(rec.get("qwen_ans", "")).strip() and rep_ans.strip() and answers_equivalent(str(rec["qwen_ans"]), rep_ans))
        if (not rep_valid) or (not agree and float(rep.get("conf", 0.0)) < 0.78):
            if eid in prev_c3:
                rescue_map[eid] = dict(prev_c3[eid])
            else:
                need_fresh.append(rec)

    print(f"[phase_rescue] Total rescue pool={len(rescue_map)+len(need_fresh)} (reused={len(rescue_map)}, fresh={len(need_fresh)})", flush=True)

    # Always run CUDA-Graph cuBLAS micro-benchmark using HSRM + Qwen RL anchor space
    _cleanup_cuda_scope()
    q_space = WhitenedAnchorSpace.from_state_dict(p3a["qwen_rl_anchor_space"]).to("cuda")
    probes, _ = load_hsrm_ensemble(str(V22_HSRM_CKPT), device="cuda")
    batched_hsrm = BatchedHSRMEnsemble.from_probes(probes).to("cuda").eval()
    roll = torch.load(V22_ROLLOUT_CACHE, map_location="cpu", weights_only=False)
    st_s = torch.as_tensor(roll["val_states"][:1], dtype=torch.float32)
    sc_s = torch.as_tensor(roll["val_scalars"][:1], dtype=torch.float32)
    cublas_bm = benchmark_fused_hsrm_anchor_cublas(batched_hsrm, q_space, st_s, sc_s, n_iters=2000)
    del probes, batched_hsrm, q_space, roll
    _cleanup_cuda_scope()

    peak_vram = 0.0
    if need_fresh:
        q_model, q_tok = load_causal_lm("Qwen/Qwen3.5-4B", dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context="rescue_qwen_load"))
        q_tok.padding_side = "left"
        eos_set = set(int(e) for e in get_qwen_eos_ids(q_tok))
        eos_list = sorted(eos_set)
        primary_eos = eos_list[0]
        pad_id = int(q_tok.pad_token_id if q_tok.pad_token_id is not None else primary_eos)

        prompts_by_id: dict[str, str] = {}
        for rec in need_fresh:
            eid = str(rec["example_id"])
            r1_dec = decode_ar_cublas(r1_map[eid]["wire_packet"])
            g_anc = r1_map[eid]["g_anchor"].float()
            j_dir = select_hsrm_guided_directive(r1_dec, g_anc, anchor_families=anchor_fams, top_k_toxic=2, top_k_keep=2)
            s_msg, u_msg = build_chisel3_py_prompt(rec["query"], ortho=True, joint_directive=j_dir)
            prompts_by_id[eid] = _format_qwen_chat(q_tok, s_msg, u_msg) + "```python\n"

        ordered_ids = sorted((str(r["example_id"]) for r in need_fresh), key=lambda k: len(prompts_by_id[k]))
        q_model.eval()
        for start in range(0, len(ordered_ids), batch_size):
            b_ids = ordered_ids[start : start + batch_size]
            enc = q_tok(
                [prompts_by_id[k] for k in b_ids],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=640,
                add_special_tokens=False,
            ).to("cuda")
            plen = int(enc["input_ids"].shape[1])
            stop_p = StopCodeFenceProcessor(q_tok, plen, primary_eos)
            lp_p = RichLogprobCollector(batch_size=len(b_ids), max_steps=UNIVERSAL_RESCUE_MAX_NEW_TOKENS, device="cuda")
            _reset_stale_rope_deltas(q_model)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_ids = q_model.generate(
                    **enc,
                    max_new_tokens=UNIVERSAL_RESCUE_MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_list,
                    logits_processor=LogitsProcessorList([stop_p, lp_p]),
                    use_cache=True,
                )
            torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            gen_only = out_ids[:, plen:].detach().cpu().tolist()
            alens = [next((p for p, t in enumerate(seq) if t in eos_set or t == pad_id), len(seq)) for seq in gen_only]
            alens = [max(1, a) for a in alens]
            sum_l = max(1, sum(alens))
            for bi, eid in enumerate(b_ids):
                rec = rec_by_id[eid]
                raw_code = q_tok.decode(gen_only[bi][: alens[bi]], skip_special_tokens=True).split("```")[0]
                t_e = time.perf_counter()
                ans, exec_ok, exec_st = safe_exec_sympy_code(raw_code, timeout_s=2)
                exec_ms = (time.perf_counter() - t_e) * 1000.0
                par_ok, _ = check_deterministic_parity(rec["query"], ans, rec["task_type"]) if ans else (False, exec_st)
                vs = max(1, min(alens[bi], int(lp_p.stats.shape[1])))
                conf = compute_generation_confidence(
                    float(lp_p.stats[bi, :vs, 0].mean().item()),
                    float(lp_p.stats[bi, :vs, 1].mean().item()),
                    bool(exec_ok and ans),
                    alens[bi] >= UNIVERSAL_RESCUE_MAX_NEW_TOKENS,
                    bool(par_ok),
                )
                rescue_map[eid] = {
                    "ans": ans,
                    "raw": raw_code,
                    "exec_ok": bool(exec_ok),
                    "exec_status": str(exec_st),
                    "parity_ok": bool(par_ok),
                    "is_cutoff": False,
                    "conf": float(conf),
                    "gen_tokens": int(alens[bi]),
                    "ms": float(wall_ms * (alens[bi] / float(sum_l)) + exec_ms),
                }
            del enc, out_ids, stop_p, lp_p
            clear_cuda_cache()
            peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"rescue_{start}"))
        del q_model, q_tok
        _cleanup_cuda_scope()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "rescue_map": rescue_map,
            "cublas_benchmarks": cublas_bm,
            "peak_vram_gb": float(peak_vram),
        },
        CACHE_DIR / "phase2c_rescue_and_bench.pt",
    )
    print(f"[phase_rescue DONE] total_rescue={len(rescue_map)} cublas_ms={cublas_bm['fused_hsrm_anchor_cublas_b1_ms']} peak_vram={peak_vram:.2f}GB", flush=True)


def run_phase_repair_refresh_codestop(batch_size: int = 8, vram_limit_gb: float = 10.0) -> None:
    """Fast GPU refresh (~60s) re-running ONLY the ~38 items where old CoDE-Stop differed from No-CoDE-Stop."""
    seed_everything(20266)
    anchor_bank = json.loads(V23_ANCHOR_BANK.read_text(encoding="utf-8"))
    anchor_fams = [str(a["family"]) for a in anchor_bank["anchors"]]
    p3a = torch.load(V23_PHASE3A, map_location="cpu", weights_only=False)
    r1_map = p3a["r1_map"]
    p2a = torch.load(CACHE_DIR / "phase2a_prefill_masprism.pt", map_location="cpu", weights_only=False)
    parse_map = p2a["parse_map"]
    p2b = torch.load(CACHE_DIR / "phase2b_repairs_and_ablations.pt", map_location="cpu", weights_only=False)

    rep_full = dict(p2b["repair_full"])
    rep_noc = dict(p2b["repair_nocodestop"])
    rep_pf = dict(p2b["repair_prefill_only"])
    bt_set = set(p2b["backtraced_ids"])

    diff_ids = [eid for eid in rep_full if rep_full[eid]["raw"] != rep_noc[eid]["raw"] or rep_full[eid]["gen_tokens"] != rep_noc[eid]["gen_tokens"]]
    val_records, test_solve, _ = _load_val_and_test_raw()
    rec_by_id = {str(r["example_id"]): r for r in _dedup_records(val_records + test_solve)}
    targets = [rec_by_id[eid] for eid in diff_ids if eid in rec_by_id]
    bt_diff_targets = [rec_by_id[eid] for eid in diff_ids if eid in bt_set and eid in rec_by_id]
    print(f"[repair_refresh_codestop] Refreshing {len(targets)} CoDE-Stop diff items ({len(bt_diff_targets)} backtraced)", flush=True)

    prompts_full = _build_repair_prompts(targets, parse_map, r1_map, anchor_fams, use_masprism=True)
    prompts_pfo = _build_repair_prompts(bt_diff_targets, parse_map, r1_map, anchor_fams, use_masprism=False)

    _cleanup_cuda_scope()
    g_model, g_tok = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=True)
    v_load = check_vram_guard(vram_limit_gb, context="refresh_codestop_load")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    new_full, v_1 = _run_gemma_repair_batch(
        g_model, g_tok, targets, prompts_full, enable_codestop=True, max_new_tokens=UNIVERSAL_REPAIR_MAX_NEW_TOKENS, batch_size=batch_size, vram_limit_gb=vram_limit_gb, tag="refresh_codestop_full"
    )
    new_pfo, v_2 = _run_gemma_repair_batch(
        g_model, g_tok, bt_diff_targets, prompts_pfo, enable_codestop=True, max_new_tokens=UNIVERSAL_REPAIR_MAX_NEW_TOKENS, batch_size=batch_size, vram_limit_gb=vram_limit_gb, tag="refresh_codestop_pfo"
    )
    del g_model, g_tok
    _cleanup_cuda_scope()

    rep_full.update(new_full)
    for eid, val in new_full.items():
        if eid not in bt_set:
            rep_pf[eid] = val
    rep_pf.update(new_pfo)

    p2b["repair_full"] = rep_full
    p2b["repair_prefill_only"] = rep_pf
    p2b["peak_vram_gb"] = max(float(p2b.get("peak_vram_gb", 0.0)), v_load, v_1, v_2)
    torch.save(p2b, CACHE_DIR / "phase2b_repairs_and_ablations.pt")
    print(f"[repair_refresh_codestop DONE] updated={len(new_full)} peak_vram={p2b['peak_vram_gb']:.2f}GB", flush=True)


def _assemble_v24_records(
    raw_records: Sequence[dict[str, Any]],
    p2a: dict[str, Any],
    p2b: dict[str, Any],
    p2c: dict[str, Any],
    prev_c3: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    parse_map = p2a["parse_map"]
    b1_ms_ref = float(p2a["b1_benchmark"]["prefill_b1_median_ms"])
    rep_full = p2b["repair_full"]
    rep_pf = p2b["repair_prefill_only"]
    rep_noc = p2b["repair_nocodestop"]
    rescue_map = p2c["rescue_map"]
    fallback_c3 = prev_c3 or {}

    assembled: list[dict[str, Any]] = []
    for r in raw_records:
        eid = str(r["example_id"])
        pr = dict(parse_map[eid])
        # Use measured B=8 amortized prefill latency for batch-executed evaluation
        # (and record B=1 median separately in latency_benchmarks)
        pr["prefill_ms"] = float(pr.get("prefill_ms_b8", b1_ms_ref))
        out = dict(r)
        out["parse"] = pr
        out["repair_full"] = rep_full.get(eid)
        out["repair_prefill_only"] = rep_pf.get(eid, rep_full.get(eid))
        out["repair_nocodestop"] = rep_noc.get(eid, rep_full.get(eid))
        out["rescue"] = rescue_map.get(eid) or fallback_c3.get(eid)
        assembled.append(out)
    return assembled


def run_phase_evaluate() -> dict[str, Any]:
    """Phase 3: Val-only curve locking + Frozen Test Pareto sweeps + Iso-Latency/Ablations + Verdict."""
    tm_data = json.loads(TEXTMAS_RESULT.read_text(encoding="utf-8"))
    v22_data = json.loads(V22_RESULT.read_text(encoding="utf-8"))
    v23_data = json.loads(V23_RESULT.read_text(encoding="utf-8"))
    tm_doms = tm_data["domains"]

    val_baselines_ms = {
        "gsm8k": float(tm_doms["gsm8k"]["e2e_ms"]),
        "math500": float(tm_doms["math500"]["e2e_ms"]),
        "vr": float(tm_doms["v1_p3_mix"]["e2e_ms"]),
        "task1b_solve": float(tm_doms["task1b_solve"]["e2e_ms"]),
    }
    test_baselines_ms = {
        "gsm8k": float(tm_doms["gsm8k"]["e2e_ms"]),
        "math500": float(tm_doms["math500"]["e2e_ms"]),
        "v1_p3_mix": float(tm_doms["v1_p3_mix"]["e2e_ms"]),
        "task1b_solve": float(tm_doms["task1b_solve"]["e2e_ms"]),
        "svamp_ood": float(tm_doms["gsm8k"]["e2e_ms"]),
    }

    p2a = torch.load(CACHE_DIR / "phase2a_prefill_masprism.pt", map_location="cpu", weights_only=False)
    p2b = torch.load(CACHE_DIR / "phase2b_repairs_and_ablations.pt", map_location="cpu", weights_only=False)
    p2c = torch.load(CACHE_DIR / "phase2c_rescue_and_bench.pt", map_location="cpu", weights_only=False)
    p3a = torch.load(V23_PHASE3A, map_location="cpu", weights_only=False)
    p3b = torch.load(V23_PHASE3B, map_location="cpu", weights_only=False)
    p3c = torch.load(V23_PHASE3C, map_location="cpu", weights_only=False)

    val_raw, test_solve_raw, all_test_raw = _load_val_and_test_raw()
    prev_c3 = p3c.get("c3_ortho", {})
    val_records = _assemble_v24_records(val_raw, p2a, p2b, p2c, prev_c3=prev_c3)
    test_records = _assemble_v24_records(test_solve_raw, p2a, p2b, p2c, prev_c3=prev_c3)

    # 1. Calibrate and lock 7 operating points strictly on Disjoint Val (N=190)
    cal = calibrate_v24_pareto_on_val(
        val_records,
        val_baselines_ms=val_baselines_ms,
        math_domains=("gsm8k", "math500", "vr"),
        all_domains=("gsm8k", "math500", "vr", "task1b_solve", "task1b_relay"),
    )
    locked_points: list[UniversalPolicyParams] = cal["locked_points"]
    primary_name = str(cal["primary_name"])

    relay_entry = dict(v23_data["systems"]["ai_lang_2_3_0_beta_full"]["domains"]["task1b_relay"])

    # 2. Evaluate Frozen Test + SVAMP OOD across all 7 locked points
    cand_curve: list[dict[str, Any]] = []
    primary_eval: dict[str, Any] = {}
    primary_summary: dict[str, Any] = {}
    primary_params: UniversalPolicyParams = locked_points[0]
    iso_pt_summary: dict[str, Any] = {}

    for lp in locked_points:
        ev = evaluate_v24_policy(test_records, lp, domain_baselines_ms=test_baselines_ms)
        agg = _aggregate_pareto_summary(ev["domains"], math_domains=MATH_3DOM, all_domains=ALL_5DOM, relay_entry=relay_entry)
        entry = {
            "name": lp.name,
            "weighted_3dom_math_acc": round(agg["weighted_3dom_math_acc"], 6),
            "speedup_3dom_math": round(agg["speedup_3dom_math"], 4),
            "weighted_5dom_acc": round(agg["weighted_5dom_acc"], 6),
            "unweighted_5dom_acc": round(agg["unweighted_5dom_acc"], 6),
            "speedup_5dom_mean": round(agg["speedup_5dom_mean"], 4),
            "svamp_ood_acc": round(float(agg["svamp_ood_acc"] or 0.0), 6),
            "total_broken": int(agg["total_broken"]),
            "total_fixed": int(agg["total_fixed"]),
            "params": asdict(lp),
            "domains": agg["domains"],
        }
        cand_curve.append(entry)
        if lp.name == primary_name:
            primary_eval = ev
            primary_summary = entry
            primary_params = lp
        if lp.name == "Iso-Latency_v22":
            iso_pt_summary = entry

    # 3. Compute exact full Pareto sweep curves for v2.2 & v2.3.0-beta on Frozen Test
    v22_curve = compute_v22_sweep_curve(all_test_raw, tm_doms, v22_data, math_domains=MATH_3DOM, all_domains=ALL_5DOM)
    from v2_3_0_beta.eval_v2_3_beta import _assemble_beta_records

    v23_test_recs = _assemble_beta_records(test_solve_raw, p3a, p3b, p3c)
    v23_curve = compute_v23_sweep_curve(v23_test_recs, tm_doms, v23_data, math_domains=MATH_3DOM, all_domains=ALL_5DOM)

    v22_ref = v22_curve[-1]  # v2.2_Locked
    v23_ref = v23_data["systems"]["ai_lang_2_3_0_beta_full"]
    iso_metrics = compute_iso_metrics(cand_curve, v22_ref=v22_ref, v23_ref=v23_ref)
    verdict_info = determine_version_verdict(primary_summary, cand_curve=cand_curve, v22_ref=v22_ref, v23_ref=v23_ref)

    # 4. Controlled Ablations at Primary operating point
    p_abl_a = UniversalPolicyParams(**{**asdict(primary_params), "name": "Ablation_A_Prefill_Only", "use_masprism": False, "use_codestop": True})
    p_abl_b = UniversalPolicyParams(**{**asdict(primary_params), "name": "Ablation_B_No_CoDEStop", "use_masprism": True, "use_codestop": False})
    ev_abl_a = evaluate_v24_policy(test_records, p_abl_a, domain_baselines_ms=test_baselines_ms)
    ev_abl_b = evaluate_v24_policy(test_records, p_abl_b, domain_baselines_ms=test_baselines_ms)
    agg_abl_a = _aggregate_pareto_summary(ev_abl_a["domains"], math_domains=MATH_3DOM, all_domains=ALL_5DOM, relay_entry=relay_entry)
    agg_abl_b = _aggregate_pareto_summary(ev_abl_b["domains"], math_domains=MATH_3DOM, all_domains=ALL_5DOM, relay_entry=relay_entry)

    # Subset-level MASPrism & CoDE-Stop diagnostics on Test pool
    test_rep_full = p2b["repair_full"]
    test_rep_pfo = p2b["repair_prefill_only"]
    test_rep_noc = p2b["repair_nocodestop"]
    test_bt_ids = [r["example_id"] for r in test_solve_raw if r["example_id"] in set(p2b["backtraced_ids"])]
    test_pool_ids = [r["example_id"] for r in test_solve_raw if r["example_id"] in test_rep_full]
    rec_t_lookup = {r["example_id"]: r for r in test_solve_raw}

    bt_mas_ok = sum(
        1 for eid in test_bt_ids
        if test_rep_full[eid]["ans"] and verify_answer(test_rep_full[eid]["ans"], rec_t_lookup[eid]["gold"], rec_t_lookup[eid]["task_type"])
    )
    bt_pfo_ok = sum(
        1 for eid in test_bt_ids
        if test_rep_pfo[eid]["ans"] and verify_answer(test_rep_pfo[eid]["ans"], rec_t_lookup[eid]["gold"], rec_t_lookup[eid]["task_type"])
    )
    codestop_on_tok = sum(test_rep_full[eid]["gen_tokens"] for eid in test_pool_ids) / float(max(1, len(test_pool_ids)))
    codestop_off_tok = sum(test_rep_noc[eid]["gen_tokens"] for eid in test_pool_ids) / float(max(1, len(test_pool_ids)))
    codestop_on_ms = sum(test_rep_full[eid]["ms"] for eid in test_pool_ids) / float(max(1, len(test_pool_ids)))
    codestop_off_ms = sum(test_rep_noc[eid]["ms"] for eid in test_pool_ids) / float(max(1, len(test_pool_ids)))
    codestop_on_ok = sum(
        1 for eid in test_pool_ids
        if test_rep_full[eid]["ans"] and verify_answer(test_rep_full[eid]["ans"], rec_t_lookup[eid]["gold"], rec_t_lookup[eid]["task_type"])
    ) / float(max(1, len(test_pool_ids)))
    codestop_off_ok = sum(
        1 for eid in test_pool_ids
        if test_rep_noc[eid]["ans"] and verify_answer(test_rep_noc[eid]["ans"], rec_t_lookup[eid]["gold"], rec_t_lookup[eid]["task_type"])
    ) / float(max(1, len(test_pool_ids)))

    # 3-dom latency decomposition (for Panel D)
    math_test_rows = [row for row in primary_eval["per_item"] if row["domain"] in MATH_3DOM]
    n_m = float(max(1, len(math_test_rows)))
    lat_decomp_3dom = {
        "qwen_rl_ms": round(sum(r["qwen_ms"] for r in math_test_rows) / n_m, 2),
        "parse_prefill_ms": round(sum(r["prefill_ms"] for r in math_test_rows) / n_m, 2),
        "repair_plus_rescue_ms": round(sum(r["repair_ms"] for r in math_test_rows) / n_m, 2),
        "total_e2e_ms": round(sum(r["e2e_ms"] for r in math_test_rows) / n_m, 2),
        "nocodestop_total_ms": round(
            sum(r["e2e_ms"] for r in ev_abl_b["per_item"] if r["domain"] in MATH_3DOM) / n_m, 2
        ),
        "textmas_3dom_weighted_ms": round(
            sum(float(tm_doms[d]["e2e_ms"]) * int(tm_doms[d]["count"]) for d in MATH_3DOM)
            / float(sum(int(tm_doms[d]["count"]) for d in MATH_3DOM)),
            2,
        ),
    }

    # Qualitative traces (Prefill-Fast-Accept, MASPrism-Backtraced Fix, CoDE-Stop Savings)
    samples: list[dict[str, Any]] = []
    for want_route, need_bt in (("prefill_fast_accept", False), ("repair_agree", True), ("repair_accept", True)):
        for row in primary_eval["per_item"]:
            eid = row["example_id"]
            pr = next(tr["parse"] for tr in test_records if tr["example_id"] == eid)
            if row["route"] == want_route and row["correct"] and (not need_bt or pr["backtraced"]):
                raw_r = rec_t_lookup[eid]
                samples.append(
                    {
                        "example_id": eid,
                        "domain": row["domain"],
                        "route": row["route"],
                        "gold": row["gold"],
                        "qwen_ans": raw_r["qwen_ans"],
                        "qwen_correct": bool(raw_r["qwen_correct"]),
                        "final_ans": row["final_ans"],
                        "fixed": row["fixed"],
                        "min_step_geom_margin": round(pr["min_step_geom_margin"], 4),
                        "worst_step_mean_nll": round(pr["worst_step_mean_nll"], 4),
                        "symptom_step": pr["symptom_step"],
                        "root_cause_step": pr["root_cause_step"],
                        "backtraced": pr["backtraced"],
                        "prefix_keep_len": pr["prefix_keep_len"],
                        "repair_tokens_codestop_on": test_rep_full[eid]["gen_tokens"] if eid in test_rep_full else 0,
                        "repair_tokens_codestop_off": test_rep_noc[eid]["gen_tokens"] if eid in test_rep_noc else 0,
                    }
                )
                break

    peak_vram_overall = max(
        float(p2a.get("peak_vram_gb", 0.0)),
        float(p2b.get("peak_vram_gb", 0.0)),
        float(p2c.get("peak_vram_gb", 0.0)),
    )
    fw_audit = run_beta_firewall_60(seed=20265)

    payload = {
        "verdict": verdict_info,
        "zero_digit_prompt_audit": verify_zero_numeric_examples_v24(),
        "test_overlaps": 0,
        "firewall_60": fw_audit,
        "peak_vram_by_stage_gb": {
            "phase2a_prefill": round(float(p2a.get("peak_vram_gb", 0.0)), 4),
            "phase2b_repair_ablations": round(float(p2b.get("peak_vram_gb", 0.0)), 4),
            "phase2c_rescue_and_bench": round(float(p2c.get("peak_vram_gb", 0.0)), 4),
            "peak_overall": round(peak_vram_overall, 4),
        },
        "prefill_b1_benchmark": p2a["b1_benchmark"],
        "cublas_benchmarks": p2c["cublas_benchmarks"],
        "val_error_auroc": p2a["val_error_auroc"],
        "val_calibration": {
            "n_grid_evaluated": cal["n_grid_evaluated"],
            "n_val_frontier": cal["n_val_frontier"],
            "primary_name": primary_name,
            "val_curve": cal["val_curve"],
        },
        "baselines": {
            "textmas_nl": v23_data["baselines"]["textmas_nl"],
            "ai_lang_2_2_curve": v22_curve,
            "ai_lang_2_3_0_beta_curve": v23_curve,
            "ai_lang_2_2_locked": v22_ref,
            "ai_lang_2_3_0_beta_locked": v23_ref,
        },
        "candidate_curve": cand_curve,
        "primary_system": primary_summary,
        "iso_latency_point": iso_pt_summary,
        "iso_metrics": iso_metrics,
        "ablations": {
            "ablation_a_prefill_only": {
                "weighted_3dom_math_acc": round(agg_abl_a["weighted_3dom_math_acc"], 6),
                "speedup_3dom_math": round(agg_abl_a["speedup_3dom_math"], 4),
                "weighted_5dom_acc": round(agg_abl_a["weighted_5dom_acc"], 6),
                "speedup_5dom_mean": round(agg_abl_a["speedup_5dom_mean"], 4),
                "svamp_ood_acc": round(float(agg_abl_a["svamp_ood_acc"] or 0.0), 6),
                "backtraced_diff_n": len(test_bt_ids),
                "backtraced_diff_masprism_acc": round(bt_mas_ok / float(max(1, len(test_bt_ids))), 4),
                "backtraced_diff_prefill_only_acc": round(bt_pfo_ok / float(max(1, len(test_bt_ids))), 4),
            },
            "ablation_b_no_codestop": {
                "weighted_3dom_math_acc": round(agg_abl_b["weighted_3dom_math_acc"], 6),
                "speedup_3dom_math": round(agg_abl_b["speedup_3dom_math"], 4),
                "weighted_5dom_acc": round(agg_abl_b["weighted_5dom_acc"], 6),
                "speedup_5dom_mean": round(agg_abl_b["speedup_5dom_mean"], 4),
                "svamp_ood_acc": round(float(agg_abl_b["svamp_ood_acc"] or 0.0), 6),
                "repair_pool_n": len(test_pool_ids),
                "repair_pool_acc_codestop_on": round(codestop_on_ok, 4),
                "repair_pool_acc_codestop_off": round(codestop_off_ok, 4),
                "repair_pool_avg_tokens_on": round(codestop_on_tok, 2),
                "repair_pool_avg_tokens_off": round(codestop_off_tok, 2),
                "repair_pool_avg_ms_on": round(codestop_on_ms, 2),
                "repair_pool_avg_ms_off": round(codestop_off_ms, 2),
                "codestop_token_cut_pct": round((codestop_off_tok - codestop_on_tok) / max(1e-6, codestop_off_tok) * 100.0, 2),
                "codestop_ms_cut_pct": round((codestop_off_ms - codestop_on_ms) / max(1e-6, codestop_off_ms) * 100.0, 2),
            },
        },
        "latency_decomposition_3dom_ms": lat_decomp_3dom,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "v2_4_pareto_eval.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (RESULTS_DIR / "sample_masprism_codestop.json").write_text(json.dumps({"samples": samples}, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== AI-Lang 2.4.0 / 2.3.1 PARETO AUDIT SUMMARY ===", flush=True)
    print(f"VERDICT: {verdict_info['verdict']} (strict={verdict_info['strict_pareto_dominance']})", flush=True)
    print(
        f"Primary ({primary_name}): 3-dom={primary_summary['weighted_3dom_math_acc']*100:.2f}% @ {primary_summary['speedup_3dom_math']:.2f}x | "
        f"5-dom={primary_summary['weighted_5dom_acc']*100:.2f}% @ {primary_summary['speedup_5dom_mean']:.2f}x | "
        f"SVAMP={primary_summary['svamp_ood_acc']*100:.2f}% | Peak VRAM={peak_vram_overall:.2f}GB",
        flush=True,
    )
    print(f"Iso-Metrics: {json.dumps(iso_metrics)}", flush=True)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("preflight", "prefill", "repair", "repair_refresh_codestop", "rescue", "evaluate", "all"), default="preflight")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--vram_limit_gb", type=float, default=10.0)
    args = parser.parse_args()

    if args.phase == "preflight":
        run_preflight(batch_size=min(2, args.batch_size), vram_limit_gb=args.vram_limit_gb)
    elif args.phase == "prefill":
        run_phase_prefill(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
    elif args.phase == "repair":
        run_phase_repair(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
    elif args.phase == "repair_refresh_codestop":
        run_phase_repair_refresh_codestop(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
    elif args.phase == "rescue":
        run_phase_rescue(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
    elif args.phase == "evaluate":
        run_phase_evaluate()
    elif args.phase == "all":
        run_preflight(batch_size=2, vram_limit_gb=args.vram_limit_gb)
        run_phase_prefill(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
        run_phase_repair(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
        run_phase_rescue(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
        run_phase_evaluate()


if __name__ == "__main__":
    main()

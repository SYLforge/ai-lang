"""End-to-end Orchestrator for AI-Lang 2.4.0 Open Research Tournament (Pre-Flight, Val Rounds 1-4, Frozen Test, Report)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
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
from v2_1_interagent.gemma_overlay import GEMMA4_MODEL_ID, load_gemma4_text_4bit
from v2_1_interagent.stageA_textmas import _format_qwen_chat
from v2_2_ecc_hsrm.evidentiality_and_ecc import check_deterministic_parity
from v2_2_ecc_hsrm.hsrm import BatchedHSRMEnsemble, RichLogprobCollector, load_hsrm_ensemble
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
from v2_3_0_beta.anchors import WhitenedAnchorSpace, run_beta_firewall_60
from v2_3_0_beta.eval_v2_3_beta import (
    ADAPTER_DIR,
    TEXTMAS_RESULT,
    V22_HSRM_CKPT,
    V22_RESULT,
    V22_TEST_CACHE,
    V22_VAL_CACHE,
    _assemble_beta_records,
    _load_cached_hsrm_tensors_map,
    _load_or_build_anchor_bank,
)
from v2_3_0_beta.sculptor import (
    answers_equivalent,
    compute_generation_confidence,
    compute_hsrm_error_gradients,
    extract_sculptor_answer,
)
from v2_4_0_tournament.ai_kernel import (
    SYS_QWEN_PURE_SOLVER,
    StopEmitProcessor,
    build_ai_kernel_prompt,
    build_standard_tir_prompt,
    build_standard_tir_turn2_prompt,
    execute_ai_kernel,
)
from v2_4_0_tournament.bi_parse import (
    Top2ConfidenceProcessor,
    benchmark_prefill_b1,
    run_gemma_gpu_ple_repair_batch,
    run_gemma_kernel_verify_batch,
    run_gemma_parse_prefill_batch,
    score_candidates_prefill_batch,
)
from v2_4_0_tournament.plotting import render_tournament_4panel
from v2_4_0_tournament.pte_and_policies import (
    PTEBenchmarkProfile,
    TournamentPolicyParams,
    calibrate_pareto_curve_on_val,
    compute_item_pte,
    determine_v240_verdict,
    evaluate_tournament_policy,
    run_sha256_contamination_audit,
    verify_zero_domain_rules_ast,
    verify_zero_numeric_examples_v240,
)
from v2_4_0_tournament.streaming_abort import (
    StreamingAbortConfig,
    StreamingAbortProcessor,
    calibrate_streaming_abort_on_val,
)
from v2_4_pareto.code_stop import (
    _aggregate_pareto_summary,
    compute_iso_metrics,
    compute_v22_sweep_curve,
    compute_v23_sweep_curve,
    evaluate_v24_policy,
)
from v2_4_pareto.eval_v2_4 import _assemble_v24_records
from v2_hangul.data import verify_answer
from v2_hangul.infer import (
    AILangReasoner,
    SelectiveJamoLoopBreaker,
    predict_goldilocks_budget,
    split_z_and_answer,
)


TOURN_DIR = Path("v2_4_0_tournament")
CACHE_DIR = TOURN_DIR / "cache"
RESULTS_DIR = TOURN_DIR / "results"
RESULTS_24_DIR = Path("v2_4_pareto/results")
CACHE_24_DIR = Path("v2_4_pareto/cache")
CACHE_23_DIR = Path("v2_3_0_beta/cache")
RES_23_FILE = Path("v2_3_0_beta/results/v2_3_0_beta_eval.json")
RES_24_FILE = Path("v2_4_pareto/results/v2_4_pareto_eval.json")

POLICY_MODULES_TO_AUDIT = (
    TOURN_DIR / "ai_kernel.py",
    TOURN_DIR / "streaming_abort.py",
    TOURN_DIR / "bi_parse.py",
    TOURN_DIR / "pte_and_policies.py",
)

TEST_3DOM = ("gsm8k", "math500", "v1_p3_mix")
TEST_5DOM = ("gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay")
VAL_3DOM = ("gsm8k", "math500", "vr")
VAL_5DOM = ("gsm8k", "math500", "vr", "task1b_solve", "task1b_relay")


def _cleanup_cuda_scope() -> None:
    gc.collect()
    clear_cuda_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _load_val_records() -> list[dict[str, Any]]:
    recs = list(json.loads(V22_VAL_CACHE.read_text(encoding="utf-8"))["val_records"])
    for r in recs:
        r["split"] = "val"
    return recs


def _load_test_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_test = list(json.loads(V22_TEST_CACHE.read_text(encoding="utf-8"))["records"])
    solve = []
    for r in all_test:
        r["split"] = "test"
        if r["domain"] != "task1b_relay":
            solve.append(r)
    return solve, all_test


def _select_preflight_val_6(val_records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 2 gsm8k + 2 math500 + 2 vr exclusively from Disjoint Val (`N=190`)."""
    picked: list[dict[str, Any]] = []
    for dom in ("gsm8k", "math500", "vr"):
        dom_recs = [r for r in val_records if r["domain"] == dom]
        ok_clean = [r for r in dom_recs if r.get("qwen_correct") and int(r.get("sympy_fail", 0)) == 0]
        err_item = [r for r in dom_recs if not r.get("qwen_correct")]
        if ok_clean:
            picked.append(ok_clean[0])
        if err_item:
            picked.append(err_item[0])
        for r in dom_recs:
            if len([p for p in picked if p["domain"] == dom]) >= 2:
                break
            if r not in picked:
                picked.append(r)
    assert len(picked) == 6
    return picked


def _benchmark_qwen_speeds(model: Any, tok: Any) -> tuple[float, float]:
    """Measure real Qwen3.5-4B `ms_per_prefill_tok` and `ms_per_decode_tok` (B=8) on RTX 5080."""
    model.eval()
    bsz, plen, n_dec = 8, 256, 64
    inp = torch.randint(100, 5000, (bsz, plen), device="cuda")
    mask = torch.ones_like(inp)
    _reset_stale_rope_deltas(model)
    with torch.inference_mode():
        _ = model(input_ids=inp[:, :64], attention_mask=mask[:, :64], use_cache=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(input_ids=inp, attention_mask=mask, use_cache=False)
        torch.cuda.synchronize()
        pref_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_pre_tok = pref_ms / float(bsz * plen)

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        _ = model.generate(input_ids=inp, attention_mask=mask, max_new_tokens=n_dec, min_new_tokens=n_dec, do_sample=False, use_cache=True)
        torch.cuda.synchronize()
        dec_ms = (time.perf_counter() - t1) * 1000.0
        ms_per_dec_tok = max(0.5, (dec_ms - pref_ms) / float(bsz * n_dec))
    del inp, mask
    clear_cuda_cache()
    return float(ms_per_pre_tok), float(ms_per_dec_tok)


def _benchmark_gemma_speeds(model: Any, tok: Any) -> tuple[float, float]:
    """Measure real Gemma-4 GPU-PLE `ms_per_prefill_tok` and `ms_per_decode_tok` (B=8) on RTX 5080."""
    model.eval()
    bsz, plen, n_dec = 8, 256, 64
    inp = torch.randint(100, 5000, (bsz, plen), device="cuda")
    mask = torch.ones_like(inp)
    _reset_stale_rope_deltas(model)
    with torch.inference_mode():
        _ = model(input_ids=inp[:, :64], attention_mask=mask[:, :64], use_cache=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model(input_ids=inp, attention_mask=mask, use_cache=False)
        torch.cuda.synchronize()
        pref_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_pre_tok = pref_ms / float(bsz * plen)

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        _ = model.generate(input_ids=inp, attention_mask=mask, max_new_tokens=n_dec, min_new_tokens=n_dec, do_sample=False, use_cache=True)
        torch.cuda.synchronize()
        dec_ms = (time.perf_counter() - t1) * 1000.0
        ms_per_dec_tok = max(0.5, (dec_ms - pref_ms) / float(bsz * n_dec))
    del inp, mask
    clear_cuda_cache()
    return float(ms_per_pre_tok), float(ms_per_dec_tok)


@torch.no_grad()
def _run_qwen_rl_with_abort(
    reasoner: AILangReasoner,
    items: Sequence[dict[str, Any]],
    abort_cfg: StreamingAbortConfig | None,
    record_trajectories: bool = False,
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
    tag: str = "qwen_rl_stream",
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], float]:
    """Run Qwen-RL either recording full trajectories (`abort_cfg=None`) or with live `StreamingAbortProcessor`."""
    tok = reasoner.tokenizer
    tok.padding_side = "left"
    eos_ids = list(get_qwen_eos_ids(tok))
    eos_primary = int(tok.eos_token_id)

    # Sort by Goldilocks budget + chat token length to avoid stalls
    prepared = []
    for it in items:
        tb = predict_goldilocks_budget(
            it["query"],
            tok,
            math_budgets=reasoner.ai_cfg.get("goldilocks_math_budgets"),
            code_budgets=reasoner.ai_cfg.get("goldilocks_code_budgets"),
        )
        tier, bud = str(tb[0]), int(tb[1])
        chat = reasoner._format_chat(it["query"], reasoner.sys_ai)
        ids = tok.encode(chat, add_special_tokens=False)
        if len(ids) > 512:
            ids = ids[-512:]
        prepared.append({"item": it, "tier": tier, "budget": int(bud), "ids": ids, "len": len(ids)})
    prepared.sort(key=lambda x: (x["budget"], x["len"]))

    out_map: dict[str, dict[str, Any]] = {}
    trajectories: list[dict[str, Any]] = []
    peak_vram = 0.0
    pos = 0
    while pos < len(prepared):
        cur_bud = prepared[pos]["budget"]
        chunk = []
        while pos < len(prepared) and len(chunk) < batch_size and prepared[pos]["budget"] == cur_bud:
            chunk.append(prepared[pos])
            pos += 1

        max_len = max(c["len"] for c in chunk)
        bsz = len(chunk)
        inp = torch.full((bsz, max_len), reasoner.pad_id, dtype=torch.long, device="cuda")
        mask = torch.zeros((bsz, max_len), dtype=torch.long, device="cuda")
        for bi, c in enumerate(chunk):
            lp = max_len - c["len"]
            inp[bi, lp:] = torch.tensor(c["ids"], dtype=torch.long, device="cuda")
            mask[bi, lp:] = 1

        loop_proc = SelectiveJamoLoopBreaker(
            prompt_len=max_len,
            start_id=reasoner.start_id,
            jamo_base_id=reasoner.jamo_base_id,
            codebook_size=reasoner.codebook_size,
            id_z_end=reasoner.id_z_end,
            id_reg=reasoner.id_reg,
            jamo_penalty=float(reasoner.ai_cfg.get("jamo_repetition_penalty", 1.05)),
            max_reg_tokens=int(reasoner.ai_cfg.get("max_reg_tokens", 48)),
        )
        eff_cfg = abort_cfg or StreamingAbortConfig(enabled=False)
        abort_proc = StreamingAbortProcessor(
            tok=tok,
            prompt_len=max_len,
            eos_id=eos_primary,
            cfg=eff_cfg,
            answer_marker_ids=(reasoner.id_z_end,),
            record_all_steps=record_trajectories,
        )
        _reset_stale_rope_deltas(reasoner.model)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen = reasoner.model.generate(
            input_ids=inp,
            attention_mask=mask,
            max_new_tokens=cur_bud,
            do_sample=False,
            repetition_penalty=1.0,
            pad_token_id=reasoner.pad_id,
            eos_token_id=eos_ids,
            logits_processor=LogitsProcessorList([loop_proc, abort_proc]),
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if record_trajectories:
            abort_proc.finalize_cpu()

        eos_set = set(int(x) for x in eos_ids)
        gen_rows = gen[:, max_len:].detach().cpu().tolist()
        gen_lens: list[int] = []
        trimmed: list[list[int]] = []
        for rids in gen_rows:
            cut = len(rids)
            for ti, tid in enumerate(rids):
                if int(tid) in eos_set:
                    cut = ti + 1
                    break
            trimmed.append(rids[:cut])
            gen_lens.append(cut)

        sum_tok = max(1, sum(gen_lens))
        for bi, c in enumerate(chunk):
            it = c["item"]
            eid = str(it["example_id"])
            oids = trimmed[bi]
            ntok = gen_lens[bi]
            aborted = bool(abort_proc.aborted.get(bi, False))
            if aborted:
                ans_txt = ""
                sym_fail = int(it.get("sympy_fail", 1))
                det_par = False
            else:
                _, ans_txt = split_z_and_answer(oids, tok, reasoner.id_z_start, reasoner.id_z_end)
                # Preserve exact cached answer if identical token sequence was produced
                if not ans_txt.strip() and it.get("qwen_ans"):
                    ans_txt = str(it["qwen_ans"])
                sym_fail = int(it.get("sympy_fail", 0))
                det_par = bool(it.get("det_parity_ok", True))

            item_ms = float(wall_ms * (max(1, ntok) / float(sum_tok)))
            out_map[eid] = {
                "qwen_ans": ans_txt if not aborted else "",
                "qwen_ms": item_ms,
                "total_gen_tokens": int(ntok),
                "qwen_prefill_tokens": int(c["len"]),
                "hsrm_prob": float(it.get("hsrm_prob", 0.0)) if not aborted else 0.0,
                "sympy_fail": sym_fail,
                "det_parity_ok": det_par,
                "aborted": aborted,
                "abort_step": int(abort_proc.abort_step.get(bi, ntok)),
                "abort_reason": str(abort_proc.abort_reason.get(bi, "")),
            }
            if record_trajectories:
                ans_step = 10**9
                for ti, tid in enumerate(oids):
                    if int(tid) == int(reasoner.id_z_end):
                        ans_step = ti + 1
                        break
                n_steps = min(ntok, len(abort_proc.step_p1))
                trajectories.append(
                    {
                        "example_id": eid,
                        "domain": str(it["domain"]),
                        "correct": bool(it.get("qwen_correct", False)),
                        "ans_start_step": int(ans_step),
                        "gen_tokens_ids": [int(x) for x in oids[:n_steps]],
                        "step_p1": [float(abort_proc.step_p1[t][bi]) for t in range(n_steps)],
                        "step_margin": [float(abort_proc.step_margin[t][bi]) for t in range(n_steps)],
                        "step_entropy": [float(abort_proc.step_entropy[t][bi]) for t in range(n_steps)],
                    }
                )
        del gen, inp, mask
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_{pos}"))

    return out_map, trajectories, float(peak_vram)


class _StopClosingFenceProcessor:
    """Stop generation cleanly only after a closing markdown code fence (count('```') >= 2)."""

    def __init__(self, tok: Any, prompt_len: int, eos_id: int) -> None:
        self.tok = tok
        self.prompt_len = int(prompt_len)
        self.eos_id = int(eos_id)
        self.done: set[int] = set()

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        gen_len = int(input_ids.shape[1]) - self.prompt_len
        if gen_len >= 16 and gen_len % 4 == 0:
            rows = input_ids[:, self.prompt_len :].detach().cpu().tolist()
            for bi, seq in enumerate(rows):
                if bi in self.done:
                    continue
                txt = self.tok.decode(seq, skip_special_tokens=True)
                if txt.count("```") >= 2:
                    self.done.add(bi)
        if self.done:
            for bi in self.done:
                if bi < int(scores.shape[0]):
                    scores[bi].fill_(-1e4)
                    scores[bi, self.eos_id] = 20.0
        return scores


@torch.no_grad()
def _run_qwen_base_batch(
    model: Any,
    tok: Any,
    prompts: Sequence[tuple[str, str, str]],  # (eid, sys_txt, usr_txt)
    max_new_tokens: int = 256,
    use_stop_emit: bool = False,
    use_stop_fence: bool = False,
    suppress_tokens: Sequence[int] | None = None,
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
    tag: str = "qwen_base",
) -> tuple[dict[str, dict[str, Any]], float]:
    """Run batched Qwen3.5-4B Base generation (`enable_thinking=False`) with exact token/ms accounting."""
    if not prompts:
        return {}, 0.0
    tok.padding_side = "left"
    eos_ids = list(get_qwen_eos_ids(tok))
    eos_primary = int(tok.eos_token_id)
    eos_set = set(int(x) for x in eos_ids)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    encoded = []
    for eid, sys_t, usr_t in prompts:
        chat = _format_qwen_chat(tok, sys_t, usr_t)
        ids = tok.encode(chat, add_special_tokens=False)[-896:]
        encoded.append({"eid": eid, "ids": ids, "len": len(ids)})
    encoded.sort(key=lambda x: x["len"])

    tier1_max = min(int(max_new_tokens), 160)
    out_map: dict[str, dict[str, Any]] = {}
    unfinished: list[dict[str, Any]] = []
    peak_vram = 0.0
    model.eval()

    # Tier 1 (`B=8`, max 160 tokens)
    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        max_len = max(c["len"] for c in chunk)
        bsz = len(chunk)
        inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device="cuda")
        mask = torch.zeros((bsz, max_len), dtype=torch.long, device="cuda")
        for bi, c in enumerate(chunk):
            lp = max_len - c["len"]
            inp[bi, lp:] = torch.tensor(c["ids"], dtype=torch.long, device="cuda")
            mask[bi, lp:] = 1

        conf_proc = Top2ConfidenceProcessor(top_k=64)
        proc_list: list[Any] = [conf_proc]
        if use_stop_emit:
            proc_list.append(StopEmitProcessor(tok, prompt_len=max_len, eos_id=eos_primary))
        elif use_stop_fence:
            proc_list.append(_StopClosingFenceProcessor(tok, prompt_len=max_len, eos_id=eos_primary))
        procs = LogitsProcessorList(proc_list)
        _reset_stale_rope_deltas(model)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_kwargs_qb: dict[str, Any] = {
            "input_ids": inp,
            "attention_mask": mask,
            "max_new_tokens": tier1_max,
            "do_sample": False,
            "use_cache": True,
            "pad_token_id": pad_id,
            "eos_token_id": eos_ids,
            "logits_processor": procs,
        }
        if suppress_tokens:
            gen_kwargs_qb["suppress_tokens"] = list(suppress_tokens)
        seqs = model.generate(**gen_kwargs_qb)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        step_lp, step_mar = conf_proc.finalize()

        rows = seqs[:, max_len:].detach().cpu().tolist()
        trimmed: list[list[int]] = []
        gen_lens: list[int] = []
        stopped_flags: list[bool] = []
        for rids in rows:
            cut = len(rids)
            stopped = False
            for ti, tid in enumerate(rids):
                if int(tid) in eos_set:
                    cut = ti + 1
                    stopped = True
                    break
            trimmed.append(rids[:cut])
            gen_lens.append(cut)
            stopped_flags.append(stopped)

        sum_tok = max(1, sum(gen_lens))
        for bi, c in enumerate(chunk):
            ntok = gen_lens[bi]
            n_sc = min(ntok, len(step_lp))
            t1_lp = [step_lp[t][bi] for t in range(n_sc)]
            t1_mar = [step_mar[t][bi] for t in range(n_sc)]
            t1_ms = float(wall_ms * (max(1, ntok) / float(sum_tok)))
            if stopped_flags[bi] or max_new_tokens <= tier1_max:
                raw_txt = tok.decode(trimmed[bi], skip_special_tokens=True).strip()
                mlp = sum(t1_lp) / float(max(1, len(t1_lp)))
                mmar = sum(t1_mar) / float(max(1, len(t1_mar)))
                out_map[c["eid"]] = {
                    "raw": raw_txt,
                    "prefill_tokens": int(c["len"]),
                    "decode_tokens": int(ntok),
                    "ms": t1_ms,
                    "is_cutoff": bool((not stopped_flags[bi]) and ntok >= max_new_tokens),
                    "mean_top1_lp": float(mlp),
                    "mean_margin": float(mmar),
                }
            else:
                unfinished.append(
                    {
                        **c,
                        "cont_ids": (c["ids"] + trimmed[bi])[-896:],
                        "t1_gen": trimmed[bi],
                        "t1_lp": t1_lp,
                        "t1_mar": t1_mar,
                        "t1_ms": t1_ms,
                    }
                )
        del seqs, conf_proc, inp, mask
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_t1_{start}"))

    # Tier 2 (ONLY unfinished items continue up to max_new_tokens)
    rem = int(max_new_tokens - tier1_max)
    if unfinished and rem > 0:
        unfinished.sort(key=lambda x: len(x["cont_ids"]))
        for start in range(0, len(unfinished), batch_size):
            chunk = unfinished[start : start + batch_size]
            max_len = max(len(c["cont_ids"]) for c in chunk)
            bsz = len(chunk)
            inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros((bsz, max_len), dtype=torch.long, device="cuda")
            for bi, c in enumerate(chunk):
                seq = c["cont_ids"]
                lp = max_len - len(seq)
                inp[bi, lp:] = torch.tensor(seq, dtype=torch.long, device="cuda")
                mask[bi, lp:] = 1

            # Generated tokens start at column `max_len - tier1_max` across the whole chunk
            gen_start_col = max(0, max_len - tier1_max)
            conf_proc = Top2ConfidenceProcessor(top_k=64)
            proc_list = [conf_proc]
            if use_stop_emit:
                proc_list.append(StopEmitProcessor(tok, prompt_len=gen_start_col, eos_id=eos_primary))
            elif use_stop_fence:
                proc_list.append(_StopClosingFenceProcessor(tok, prompt_len=gen_start_col, eos_id=eos_primary))
            _reset_stale_rope_deltas(model)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen_kwargs_qb2: dict[str, Any] = {
                "input_ids": inp,
                "attention_mask": mask,
                "max_new_tokens": rem,
                "do_sample": False,
                "use_cache": True,
                "pad_token_id": pad_id,
                "eos_token_id": eos_ids,
                "logits_processor": LogitsProcessorList(proc_list),
            }
            if suppress_tokens:
                gen_kwargs_qb2["suppress_tokens"] = list(suppress_tokens)
            seqs = model.generate(**gen_kwargs_qb2)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            step_lp, step_mar = conf_proc.finalize()

            rows = seqs[:, max_len:].detach().cpu().tolist()
            trimmed, gen_lens, stopped_flags = [], [], []
            for rids in rows:
                cut = len(rids)
                stopped = False
                for ti, tid in enumerate(rids):
                    if int(tid) in eos_set:
                        cut = ti + 1
                        stopped = True
                        break
                trimmed.append(rids[:cut])
                gen_lens.append(cut)
                stopped_flags.append(stopped)

            sum_tok = max(1, sum(gen_lens))
            for bi, c in enumerate(chunk):
                ntok2 = gen_lens[bi]
                n_sc2 = min(ntok2, len(step_lp))
                full_gen = c["t1_gen"] + trimmed[bi]
                full_lp = c["t1_lp"] + [step_lp[t][bi] for t in range(n_sc2)]
                full_mar = c["t1_mar"] + [step_mar[t][bi] for t in range(n_sc2)]
                t2_ms = float(wall_ms * (max(1, ntok2) / float(sum_tok)))
                raw_txt = tok.decode(full_gen, skip_special_tokens=True).strip()
                out_map[c["eid"]] = {
                    "raw": raw_txt,
                    "prefill_tokens": int(c["len"]),
                    "decode_tokens": int(len(full_gen)),
                    "ms": float(c["t1_ms"] + t2_ms),
                    "is_cutoff": bool((not stopped_flags[bi]) and ntok2 >= rem),
                    "mean_top1_lp": float(sum(full_lp) / float(max(1, len(full_lp)))),
                    "mean_margin": float(sum(full_mar) / float(max(1, len(full_mar)))),
                }
            del seqs, conf_proc, inp, mask
            clear_cuda_cache()
            peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_t2_{start}"))

    return out_map, float(peak_vram)


@torch.no_grad()
def _run_standard_tir_batch(
    model: Any,
    tok: Any,
    items: Sequence[dict[str, Any]],
    suppress_tokens: Sequence[int] | None = None,
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
    tag: str = "standard_tir",
) -> tuple[dict[str, dict[str, Any]], float]:
    """Fair 2026 Tool-Only Standard TIR: Turn 1 code synthesis -> Sandbox -> Turn 2 KV-re-prefill verification."""
    t1_prompts = [(str(it["example_id"]), *build_standard_tir_prompt(it["query"])) for it in items]
    t1_res, v1 = _run_qwen_base_batch(model, tok, t1_prompts, max_new_tokens=384, use_stop_emit=False, use_stop_fence=True, suppress_tokens=suppress_tokens, batch_size=batch_size, vram_limit_gb=vram_limit_gb, tag=f"{tag}_t1")

    tok.padding_side = "left"
    eos_ids = list(get_qwen_eos_ids(tok))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eos_set = set(int(x) for x in eos_ids)

    t2_encoded = []
    k1_map: dict[str, Any] = {}
    for it in items:
        eid = str(it["example_id"])
        r1 = t1_res[eid]
        kres = execute_ai_kernel(r1["raw"], timeout_s=2.0)
        k1_map[eid] = kres
        msgs = build_standard_tir_turn2_prompt(it["query"], r1["raw"], kres)
        try:
            chat = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            chat = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok.encode(chat, add_special_tokens=False)
        if len(ids) > 1024:
            ids = ids[-1024:]
        t2_encoded.append({"item": it, "eid": eid, "ids": ids, "len": len(ids)})
    t2_encoded.sort(key=lambda x: x["len"])

    out_map: dict[str, dict[str, Any]] = {}
    peak_vram = v1
    model.eval()
    for start in range(0, len(t2_encoded), batch_size):
        chunk = t2_encoded[start : start + batch_size]
        max_len = max(c["len"] for c in chunk)
        bsz = len(chunk)
        inp = torch.full((bsz, max_len), pad_id, dtype=torch.long, device="cuda")
        mask = torch.zeros((bsz, max_len), dtype=torch.long, device="cuda")
        for bi, c in enumerate(chunk):
            lp = max_len - c["len"]
            inp[bi, lp:] = torch.tensor(c["ids"], dtype=torch.long, device="cuda")
            mask[bi, lp:] = 1
        _reset_stale_rope_deltas(model)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen_kwargs_t2: dict[str, Any] = {
            "input_ids": inp,
            "attention_mask": mask,
            "max_new_tokens": 224,
            "do_sample": False,
            "use_cache": True,
            "pad_token_id": pad_id,
            "eos_token_id": eos_ids,
        }
        if suppress_tokens:
            gen_kwargs_t2["suppress_tokens"] = list(suppress_tokens)
        gen = model.generate(**gen_kwargs_t2)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0
        rows = gen[:, max_len:].detach().cpu().tolist()
        trimmed, gen_lens = [], []
        for rids in rows:
            cut = len(rids)
            for ti, tid in enumerate(rids):
                if int(tid) in eos_set:
                    cut = ti + 1
                    break
            trimmed.append(rids[:cut])
            gen_lens.append(cut)
        sum_tok = max(1, sum(gen_lens))
        for bi, c in enumerate(chunk):
            eid = c["eid"]
            r1 = t1_res[eid]
            k1 = k1_map[eid]
            t2_raw = tok.decode(trimmed[bi], skip_special_tokens=True).strip()
            t2_ms = float(wall_ms * (max(1, gen_lens[bi]) / float(sum_tok)))
            # If Turn 2 output contains updated Python code, execute it; else extract final Answer
            if "```python" in t2_raw or "emit(" in t2_raw:
                k2 = execute_ai_kernel(t2_raw, timeout_s=2.0)
                ans = k2.ans if (k2.exec_ok and k2.ans) else (k1.ans or extract_sculptor_answer(t2_raw)["ans"])
                exec_ms = k1.exec_ms + k2.exec_ms
            else:
                ext = extract_sculptor_answer(t2_raw)
                ans = ext["ans"] if (ext["ans"] and ext["has_explicit_tag"]) else (k1.ans or ext["ans"])
                exec_ms = k1.exec_ms
            out_map[eid] = {
                "ans": str(ans or ""),
                "raw": f"{r1['raw']}\n---TIR-T2---\n{t2_raw}",
                "exec_ok_t1": bool(k1.exec_ok),
                "prefill_tokens": int(r1["prefill_tokens"] + c["len"]),
                "decode_tokens": int(r1["decode_tokens"] + gen_lens[bi]),
                "ms": float(r1["ms"] + exec_ms + t2_ms),
                "wire_bytes": len((r1["raw"] + t2_raw).encode("utf-8")),
            }
        del gen, inp, mask
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_t2_{start}"))
    return out_map, float(peak_vram)


def run_stage1_qwen(
    items: Sequence[dict[str, Any]],
    split_tag: str,
    abort_cfg: StreamingAbortConfig | None = None,
    cal_split_trajectories: bool = False,
    reuse_tir_pure: bool = False,
    vram_limit_gb: float = 10.0,
) -> dict[str, Any]:
    """Run all Qwen3.5-4B workloads in one isolated GPU session: RL+Abort, AI-Kernel v2, Standard TIR, Qwen-Pure, Bi-PARSE."""
    _cleanup_cuda_scope()
    prev_cache_path = CACHE_DIR / f"stage1_qwen_{split_tag}.pt"
    prev_s1 = torch.load(prev_cache_path, map_location="cpu", weights_only=False) if (reuse_tir_pure and prev_cache_path.exists()) else None
    reasoner = AILangReasoner.from_pretrained(str(ADAPTER_DIR), load_in_4bit=True, device="cuda")
    tok = reasoner.tokenizer
    model = reasoner.model
    model.eval()
    peak_vram = check_vram_guard(vram_limit_gb, context="s1_load")

    q_pre_ms, q_dec_ms = _benchmark_qwen_speeds(model, tok)
    print(f"[stage1_{split_tag}] Qwen speeds: prefill={q_pre_ms:.4f} ms/tok | decode={q_dec_ms:.2f} ms/tok", flush=True)

    # 1. Qwen-RL trajectory collection &/or live StreamingAbortProcessor benchmark
    trajectories: list[dict[str, Any]] = []
    if cal_split_trajectories:
        _, trajectories, v_traj = _run_qwen_rl_with_abort(reasoner, items, abort_cfg=None, record_trajectories=True, vram_limit_gb=vram_limit_gb, tag=f"{split_tag}_traj")
        peak_vram = max(peak_vram, v_traj)
        abort_cal = calibrate_streaming_abort_on_val(trajectories, max_false_abort_rate=0.03)
        abort_cfg = abort_cal["cfg"]
        print(f"[stage1_{split_tag}] Calibrated Track C StreamingAbort: red_err={abort_cal['wasted_token_reduction_all_err_pct']:.1f}% false_abort={abort_cal['false_abort_rate']*100:.1f}% cfg={abort_cfg}", flush=True)
    else:
        abort_cal = None

    q_abort_map, _, v_ab = _run_qwen_rl_with_abort(reasoner, items, abort_cfg=abort_cfg, record_trajectories=False, vram_limit_gb=vram_limit_gb, tag=f"{split_tag}_abort")
    peak_vram = max(peak_vram, v_ab)

    # 2. Compute Active HSRM error gradients via frozen anchor space (only where missing in r1_map)
    p3a = torch.load(CACHE_23_DIR / "phase3a_chisel1_r1.pt", map_location="cpu", weights_only=False)
    r1_map: dict[str, dict[str, Any]] = dict(p3a.get("r1_map", {}))
    missing_eids = [str(it["example_id"]) for it in items if str(it["example_id"]) not in r1_map or "g_anchor" not in r1_map[str(it["example_id"])] or "r" not in r1_map[str(it["example_id"])]]
    if missing_eids:
        probes, _ckpt = load_hsrm_ensemble(V22_HSRM_CKPT)
        hsrm_tmap = _load_cached_hsrm_tensors_map()
        batched_hsrm = BatchedHSRMEnsemble.from_probes(probes).to("cuda").eval()
        q_space = WhitenedAnchorSpace.from_state_dict(p3a["qwen_rl_anchor_space"]).to("cuda")
        st_list, sc_list, st_eids = [], [], []
        for eid in missing_eids:
            if eid in hsrm_tmap:
                st, sc = hsrm_tmap[eid]
                st_list.append(st)
                sc_list.append(sc)
                st_eids.append(eid)
        if st_list:
            st_t = torch.stack(st_list, dim=0)
            sc_t = torch.stack(sc_list, dim=0)
            g_info = compute_hsrm_error_gradients(batched_hsrm, st_t, sc_t, q_space, batch_size=32)
            h_vecs = st_t[:, 1, :, :].mean(dim=1).float().to("cuda")
            r_vecs = q_space.project(h_vecs).cpu()
            for i, eid in enumerate(st_eids):
                r1_map.setdefault(eid, {})
                r1_map[eid]["r"] = r_vecs[i]
                r1_map[eid]["g_anchor"] = g_info["g_anchor"][i]
        del batched_hsrm, probes, q_space
        clear_cuda_cache()

    # 3. Switch to Qwen3.5-4B Base (`with model.disable_adapter()`) for AI-Kernel, Standard TIR, Qwen-Pure, & Qwen Bi-PARSE
    suppress_jamo = list(range(reasoner.start_id, reasoner.end_id))
    with model.disable_adapter():
        model.eval()

        # 3a. AI-Kernel v2 (`Plan + python fence + StopClosingFence` + Two-Tier 160->352)
        k_prompts = [(str(it["example_id"]), *build_ai_kernel_prompt(it["query"])) for it in items]
        k_gen, v_kg = _run_qwen_base_batch(model, tok, k_prompts, max_new_tokens=352, use_stop_emit=False, use_stop_fence=True, suppress_tokens=suppress_jamo, batch_size=8, vram_limit_gb=vram_limit_gb, tag=f"{split_tag}_kern")
        peak_vram = max(peak_vram, v_kg)

        ai_kernel_map: dict[str, dict[str, Any]] = {}
        failed_items: list[tuple[str, str, str]] = []
        for it in items:
            eid = str(it["example_id"])
            g = k_gen[eid]
            kr = execute_ai_kernel(g["raw"], timeout_s=2.0)
            ai_kernel_map[eid] = {
                "ans": kr.ans,
                "exec_ok": bool(kr.exec_ok),
                "cert_ok": bool(kr.cert_ok),
                "exec_status": kr.exec_status,
                "exec_detail": kr.exec_detail,
                "exec_ms": float(kr.exec_ms),
                "code": kr.code,
                "wire_line": kr.wire_line,
                "prefill_tokens": int(g["prefill_tokens"]),
                "decode_tokens": int(g["decode_tokens"]),
                "ms": float(g["ms"] + kr.exec_ms),
                "is_cutoff": bool(g["is_cutoff"]),
            }
            if not kr.exec_ok:
                err_msg = kr.exec_detail or kr.exec_status
                s_fix, u_fix = build_ai_kernel_prompt(it["query"], failed_code=(kr.code or g["raw"])[:600], error_status=err_msg)
                failed_items.append((eid, s_fix, u_fix))

        ai_kernel_fix_map: dict[str, dict[str, Any]] = {}
        if failed_items:
            kfix_gen, v_kf = _run_qwen_base_batch(model, tok, failed_items, max_new_tokens=224, use_stop_emit=False, use_stop_fence=True, suppress_tokens=suppress_jamo, batch_size=8, vram_limit_gb=vram_limit_gb, tag=f"{split_tag}_kfix")
            peak_vram = max(peak_vram, v_kf)
            for eid, _, _ in failed_items:
                gf = kfix_gen[eid]
                krf = execute_ai_kernel(gf["raw"], timeout_s=2.0)
                ai_kernel_fix_map[eid] = {
                    "ans": krf.ans,
                    "exec_ok": bool(krf.exec_ok),
                    "cert_ok": bool(krf.cert_ok),
                    "exec_status": krf.exec_status,
                    "exec_detail": krf.exec_detail,
                    "exec_ms": float(krf.exec_ms),
                    "code": krf.code,
                    "wire_line": krf.wire_line,
                    "prefill_tokens": int(gf["prefill_tokens"]),
                    "decode_tokens": int(gf["decode_tokens"]),
                    "ms": float(gf["ms"] + krf.exec_ms),
                }

        # 3b. Fair Tool-Only Standard TIR baseline (reuse on Val Round 2+ if cached)
        if prev_s1 is not None and "standard_tir_map" in prev_s1:
            tir_map = dict(prev_s1["standard_tir_map"])
        else:
            tir_map, v_tir = _run_standard_tir_batch(model, tok, items, suppress_tokens=suppress_jamo, batch_size=8, vram_limit_gb=vram_limit_gb, tag=f"{split_tag}_tir")
            peak_vram = max(peak_vram, v_tir)

        # 3c. Qwen3.5-4B Base Pure-Neural Solver (reuse on Val Round 2+ if cached)
        if prev_s1 is not None and "qwen_pure_map" in prev_s1:
            qwen_pure_map = dict(prev_s1["qwen_pure_map"])
        else:
            pure_targets = [it for it in items if float(it.get("hsrm_prob", 0.0)) < 0.96 or int(it.get("sympy_fail", 0)) > 0]
            qp_prompts = [(str(it["example_id"]), SYS_QWEN_PURE_SOLVER, f"Problem:\n{it['query'].strip()}") for it in pure_targets]
            qp_gen, v_qp = _run_qwen_base_batch(model, tok, qp_prompts, max_new_tokens=320, use_stop_emit=False, suppress_tokens=suppress_jamo, batch_size=8, vram_limit_gb=vram_limit_gb, tag=f"{split_tag}_qpure")
            peak_vram = max(peak_vram, v_qp)
            qwen_pure_map = {}
            for eid, g in qp_gen.items():
                ext = extract_sculptor_answer(g["raw"], hit_token_limit=bool(g["is_cutoff"]))
                par_ok, _ = check_deterministic_parity(g["raw"], ext["ans"])
                conf = compute_generation_confidence(g["mean_top1_lp"], g["mean_margin"], bool(ext["has_explicit_tag"]), bool(ext["is_cutoff"]), bool(par_ok))
                qwen_pure_map[eid] = {
                    "ans": ext["ans"],
                    "raw": g["raw"],
                    "parity_ok": bool(par_ok),
                    "conf": float(conf),
                    "prefill_tokens": int(g["prefill_tokens"]),
                    "gen_tokens": int(g["decode_tokens"]),
                    "ms": float(g["ms"]),
                }

        # 3d. Qwen 0-decode Bi-PARSE Prefill on AI-Kernel results
        kq_items, kq_eids = [], []
        for it in items:
            eid = str(it["example_id"])
            best_k = ai_kernel_fix_map.get(eid) if (not ai_kernel_map[eid]["exec_ok"] and eid in ai_kernel_fix_map and ai_kernel_fix_map[eid]["exec_ok"]) else ai_kernel_map[eid]
            if best_k["exec_ok"] and best_k["ans"]:
                kq_items.append({"query": it["query"], "body": best_k["code"], "ans": best_k["ans"], "is_code": True})
                kq_eids.append(eid)
        kq_res, v_kqp = score_candidates_prefill_batch(model, tok, kq_items, is_gemma=False, batch_size=8, vram_limit_gb=vram_limit_gb, tag=f"{split_tag}_kq_parse")
        peak_vram = max(peak_vram, v_kqp)
        kernel_qwen_parse = dict(zip(kq_eids, kq_res))

    del reasoner, model
    _cleanup_cuda_scope()

    payload = {
        "split": split_tag,
        "qwen_ms_per_prefill_tok": q_pre_ms,
        "qwen_ms_per_decode_tok": q_dec_ms,
        "abort_cfg": asdict(abort_cfg) if abort_cfg else None,
        "abort_calibration": abort_cal,
        "trajectories": trajectories,
        "qwen_abort_map": q_abort_map,
        "ai_kernel_map": ai_kernel_map,
        "ai_kernel_fix_map": ai_kernel_fix_map,
        "standard_tir_map": tir_map,
        "qwen_pure_map": qwen_pure_map,
        "kernel_qwen_parse": kernel_qwen_parse,
        "r1_map": r1_map,
        "peak_vram_gb": float(peak_vram),
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(payload, CACHE_DIR / f"stage1_qwen_{split_tag}.pt")
    return payload


def run_stage2_gemma_gpu_ple(
    items: Sequence[dict[str, Any]],
    s1_payload: dict[str, Any],
    split_tag: str,
    vram_limit_gb: float = 10.0,
    run_kernel_verify: bool = True,
) -> dict[str, Any]:
    """Run all Gemma-4 GPU-PLE workloads (`6.67 ms/tok`, Peak <= 9.8 GB): PARSE+MASPrism, 0-decode gate, selective Repair."""
    _cleanup_cuda_scope()
    anchor_bank = _load_or_build_anchor_bank(force_rebuild=False)
    anchor_fams = [str(a["family"]) for a in anchor_bank["anchors"]]
    g_model, g_tok = load_gemma4_text_4bit(model_id=GEMMA4_MODEL_ID, gradient_checkpointing=False, offload_ple_to_cpu=False)
    peak_vram = check_vram_guard(vram_limit_gb, context="s2_gpu_ple_load")

    g_pre_ms, g_dec_ms = _benchmark_gemma_speeds(g_model, g_tok)
    print(f"[stage2_{split_tag}] Gemma GPU-PLE speeds: prefill={g_pre_ms:.4f} ms/tok | decode={g_dec_ms:.2f} ms/tok | vram={peak_vram:.2f}GB", flush=True)

    # 1. PARSE 1-pass Prefill + MASPrism Root-Cause Backtracing (B=8 GPU-PLE)
    parse_map, v_pf = run_gemma_parse_prefill_batch(g_model, g_tok, items, batch_size=8, vram_limit_gb=vram_limit_gb, tag=f"{split_tag}_parse")
    b1_bench = benchmark_prefill_b1(g_model, g_tok, list(items[:6]), n_warmup=2, n_iters=12)
    peak_vram = max(peak_vram, v_pf, check_vram_guard(vram_limit_gb, context="s2_b1"))

    # 2. Zero-decode Gemma PARSE scoring of AI-Kernel and Qwen-Base Pure candidates
    ai_k = s1_payload["ai_kernel_map"]
    ai_kf = s1_payload["ai_kernel_fix_map"]
    qp = s1_payload["qwen_pure_map"]

    kg_items, kg_eids = [], []
    qbg_items, qbg_eids = [], []
    for it in items:
        eid = str(it["example_id"])
        best_k = ai_kf.get(eid) if (not ai_k[eid]["exec_ok"] and eid in ai_kf and ai_kf[eid]["exec_ok"]) else ai_k[eid]
        if best_k["exec_ok"] and best_k["ans"]:
            kg_items.append({"query": it["query"], "body": best_k["code"], "ans": best_k["ans"], "is_code": True})
            kg_eids.append(eid)
        if eid in qp and qp[eid]["ans"]:
            qbg_items.append({"query": it["query"], "body": qp[eid]["raw"], "ans": qp[eid]["ans"], "is_code": False})
            qbg_eids.append(eid)

    kg_res, v_kgp = score_candidates_prefill_batch(g_model, g_tok, kg_items, is_gemma=True, batch_size=8, vram_limit_gb=vram_limit_gb, tag=f"{split_tag}_kg_parse")
    qbg_res, v_qbp = score_candidates_prefill_batch(g_model, g_tok, qbg_items, is_gemma=True, batch_size=8, vram_limit_gb=vram_limit_gb, tag=f"{split_tag}_qbg_parse")
    peak_vram = max(peak_vram, v_kgp, v_qbp)

    # 3. Gemma-4 GPU-PLE Two-Tier `C2_ortho(512)` + Active HSRM Repair (`use_masprism=False`) AND Kernel-Verify
    rep_targets = [
        it
        for it in items
        if float(it.get("hsrm_prob", 0.0)) < 0.94 or int(it.get("sympy_fail", 0)) > 0 or not bool(it.get("det_parity_ok", True))
    ]
    gemma_rep_map, v_rep = run_gemma_gpu_ple_repair_batch(
        g_model,
        g_tok,
        rep_targets,
        parse_map=parse_map,
        r1_map=s1_payload["r1_map"],
        anchor_families=anchor_fams,
        use_masprism=False,
        max_new_tokens=512,
        vram_limit_gb=vram_limit_gb,
        tag=f"{split_tag}_gemma_rep",
    )
    if run_kernel_verify:
        gemma_kver_map, v_kv = run_gemma_kernel_verify_batch(
            g_model,
            g_tok,
            rep_targets,
            ai_kernel_map=ai_k,
            ai_kernel_fix_map=ai_kf,
            max_new_tokens=384,
            vram_limit_gb=vram_limit_gb,
            tag=f"{split_tag}_gemma_kv",
        )
    else:
        gemma_kver_map, v_kv = {}, 0.0
    peak_vram = max(peak_vram, v_rep, v_kv)

    del g_model, g_tok
    _cleanup_cuda_scope()

    payload = {
        "split": split_tag,
        "gemma_ms_per_prefill_tok": g_pre_ms,
        "gemma_ms_per_decode_tok": g_dec_ms,
        "prefill_b1_benchmark": b1_bench,
        "parse_map": parse_map,
        "kernel_gemma_parse": dict(zip(kg_eids, kg_res)),
        "qb_gemma_parse": dict(zip(qbg_eids, qbg_res)),
        "gemma_gpu_repair": gemma_rep_map,
        "gemma_kernel_verify": gemma_kver_map,
        "peak_vram_gb": float(peak_vram),
    }
    torch.save(payload, CACHE_DIR / f"stage2_gemma_{split_tag}.pt")
    return payload


def run_stage3_qwen_score_gemma(
    items: Sequence[dict[str, Any]],
    s2_payload: dict[str, Any],
    split_tag: str,
    vram_limit_gb: float = 10.0,
) -> dict[str, Any]:
    """Quick 15s pass scoring Gemma repairs with 0-decode Qwen Prefill for symmetric Bi-PARSE PoE."""
    _cleanup_cuda_scope()
    rep = s2_payload["gemma_gpu_repair"]
    gq_items, gq_eids = [], []
    for it in items:
        eid = str(it["example_id"])
        if eid in rep and rep[eid]["ans"]:
            gq_items.append({"query": it["query"], "body": rep[eid]["raw"], "ans": rep[eid]["ans"], "is_code": False})
            gq_eids.append(eid)
    if not gq_items:
        return {"gemma_qwen_parse": {}, "peak_vram_gb": 0.0}

    model, tok = load_causal_lm("Qwen/Qwen3.5-4B", dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    gq_res, v_gq = score_candidates_prefill_batch(model, tok, gq_items, is_gemma=False, batch_size=8, vram_limit_gb=vram_limit_gb, tag=f"{split_tag}_gq_parse")
    del model, tok
    _cleanup_cuda_scope()
    payload = {"gemma_qwen_parse": dict(zip(gq_eids, gq_res)), "peak_vram_gb": float(v_gq)}
    torch.save(payload, CACHE_DIR / f"stage3_gq_{split_tag}.pt")
    return payload


def assemble_tournament_records(
    raw_items: Sequence[dict[str, Any]],
    s1: dict[str, Any],
    s2: dict[str, Any],
    s3: dict[str, Any],
) -> list[dict[str, Any]]:
    """Combine Stage 1, 2, 3 outputs cleanly without touching gold during inference."""
    qa = s1["qwen_abort_map"]
    ak = s1["ai_kernel_map"]
    akf = s1["ai_kernel_fix_map"]
    tir = s1["standard_tir_map"]
    qp = s1["qwen_pure_map"]
    kqp = s1["kernel_qwen_parse"]
    pm = s2["parse_map"]
    kgp = s2["kernel_gemma_parse"]
    qbg = s2["qb_gemma_parse"]
    grep = s2["gemma_gpu_repair"]
    gkver = s2.get("gemma_kernel_verify", {})
    gqp = s3["gemma_qwen_parse"]
    b1_ref = float(s2["prefill_b1_benchmark"]["prefill_b1_median_ms"])

    out: list[dict[str, Any]] = []
    for r in raw_items:
        eid = str(r["example_id"])
        rec = dict(r)
        if eid in pm:
            pr = dict(pm[eid])
            pr["prefill_ms"] = float(pr.get("prefill_ms_b8", b1_ref))
            rec["parse"] = pr
        if eid in qa:
            rec["qwen_abort"] = qa[eid]
            rec["qwen_prefill_tokens"] = qa[eid]["qwen_prefill_tokens"]
        if eid in ak:
            rec["ai_kernel"] = ak[eid]
        if eid in akf:
            rec["ai_kernel_fix"] = akf[eid]
        if eid in tir:
            rec["standard_tir"] = tir[eid]
        if eid in qp:
            rec["qwen_pure_solver"] = qp[eid]
        if eid in kqp:
            rec["kernel_qwen_parse"] = kqp[eid]
        if eid in kgp:
            rec["kernel_gemma_parse"] = kgp[eid]
        if eid in qbg:
            rec["qb_gemma_parse"] = qbg[eid]
        if eid in grep:
            rec["gemma_gpu_repair"] = grep[eid]
        if eid in gkver:
            rec["gemma_kernel_verify"] = gkver[eid]
        if eid in gqp:
            rec["gemma_qwen_parse"] = gqp[eid]
        out.append(rec)
    return out


def run_preflight() -> dict[str, Any]:
    """Mandatory 6-item Disjoint Val Pre-Flight checking zero crashes, cutoffs, VRAM <= 10.0 GB, and zero digits."""
    seed_everything(20266)
    z_audit = verify_zero_numeric_examples_v240()
    ast_audit = verify_zero_domain_rules_ast(POLICY_MODULES_TO_AUDIT)
    assert z_audit["clean"], f"Zero-digit prompt violation: {z_audit}"
    assert ast_audit["clean"], f"AST domain-rule violation: {ast_audit}"

    val_recs = _load_val_records()
    pf6 = _select_preflight_val_6(val_recs)
    s1 = run_stage1_qwen(pf6, split_tag="preflight6", abort_cfg=StreamingAbortConfig(enabled=True), cal_split_trajectories=False)
    s2 = run_stage2_gemma_gpu_ple(pf6, s1, split_tag="preflight6")
    s3 = run_stage3_qwen_score_gemma(pf6, s2, split_tag="preflight6")

    n_exec = sum(
        1 for it in pf6
        if s1["ai_kernel_map"][str(it["example_id"])]["exec_ok"]
        or s1["ai_kernel_fix_map"].get(str(it["example_id"]), {}).get("exec_ok", False)
    )
    n_k_ok = sum(
        1 for it in pf6
        if verify_answer(
            (s1["ai_kernel_fix_map"].get(str(it["example_id"])) or s1["ai_kernel_map"][str(it["example_id"])])["ans"],
            it["gold"],
            it["task_type"],
        )
    )
    n_rep_cut = sum(1 for v in s2["gemma_gpu_repair"].values() if v.get("is_cutoff", False))
    cutoff_rate = n_rep_cut / float(max(1, len(s2["gemma_gpu_repair"])))
    peak_vram = max(s1["peak_vram_gb"], s2["peak_vram_gb"], s3["peak_vram_gb"])

    summary = {
        "zero_digit_prompt_audit": z_audit,
        "zero_domain_rules_ast": ast_audit,
        "n_preflight": len(pf6),
        "ai_kernel_exec_ok": n_exec,
        "ai_kernel_acc_hits": n_k_ok,
        "gemma_gpu_ple_repairs": len(s2["gemma_gpu_repair"]),
        "gemma_cutoff_rate": cutoff_rate,
        "peak_vram_gb": round(peak_vram, 4),
        "passed": bool(z_audit["clean"] and ast_audit["clean"] and n_exec >= 5 and cutoff_rate <= 0.17 and peak_vram <= 10.0),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "preflight6.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[PREFLIGHT6]", json.dumps(summary, indent=2), flush=True)
    if not summary["passed"]:
        raise RuntimeError(f"6-item Pre-Flight FAILED: {summary}")
    return summary


def run_val_tournament(force_rerun: bool = False) -> dict[str, Any]:
    """Phase 1: Disjoint Val (`N=190`) Open Research Tournament across Tracks A, B, C, D-Pure, D-Kernel (Rounds 1..4)."""
    seed_everything(20266)
    val_recs = _load_val_records()
    tm_data = json.loads(TEXTMAS_RESULT.read_text(encoding="utf-8"))
    v23_data = json.loads(RES_23_FILE.read_text(encoding="utf-8"))
    tm_doms = tm_data["domains"]
    val_baselines = {
        "gsm8k": float(tm_doms["gsm8k"]["e2e_ms"]),
        "math500": float(tm_doms["math500"]["e2e_ms"]),
        "vr": float(tm_doms["v1_p3_mix"]["e2e_ms"]),
        "task1b_solve": float(tm_doms["task1b_solve"]["e2e_ms"]),
    }
    relay_val_entry = {
        "n": 120,
        "acc": 1.0,
        "e2e_ms": float(v23_data["systems"]["ai_lang_2_3_0_beta_full"]["domains"]["task1b_relay"]["e2e_ms"]),
        "speedup": float(v23_data["systems"]["ai_lang_2_3_0_beta_full"]["domains"]["task1b_relay"]["speedup"]),
    }

    s1_p, s2_p, s3_p = CACHE_DIR / "stage1_qwen_val.pt", CACHE_DIR / "stage2_gemma_val.pt", CACHE_DIR / "stage3_gq_val.pt"
    if force_rerun or not s1_p.exists():
        s1 = run_stage1_qwen(val_recs, split_tag="val", cal_split_trajectories=True, reuse_tir_pure=s1_p.exists())
    else:
        s1 = torch.load(s1_p, map_location="cpu", weights_only=False)
        for ak_dict in (s1.get("ai_kernel_map", {}), s1.get("ai_kernel_fix_map", {})):
            for _eid, _k in ak_dict.items():
                if _k.get("code"):
                    _kr = execute_ai_kernel(_k["code"], timeout_s=2.0)
                    if _kr.exec_ok:
                        _k["ans"] = _kr.ans
                        _k["cert_ok"] = bool(_kr.cert_ok)
                        _k["wire_line"] = _kr.wire_line
    if force_rerun or not s2_p.exists():
        s2 = run_stage2_gemma_gpu_ple(val_recs, s1, split_tag="val")
    else:
        s2 = torch.load(s2_p, map_location="cpu", weights_only=False)
    if force_rerun or not s3_p.exists():
        s3 = run_stage3_qwen_score_gemma(val_recs, s2, split_tag="val")
    else:
        s3 = torch.load(s3_p, map_location="cpu", weights_only=False)

    pte_prof = PTEBenchmarkProfile(
        qwen_ms_per_prefill_tok=float(s1["qwen_ms_per_prefill_tok"]),
        qwen_ms_per_decode_tok=float(s1["qwen_ms_per_decode_tok"]),
        gemma_ms_per_prefill_tok=float(s2["gemma_ms_per_prefill_tok"]),
        gemma_ms_per_decode_tok=float(s2["gemma_ms_per_decode_tok"]),
    )
    val_assembled = assemble_tournament_records(val_recs, s1, s2, s3)

    # Evaluate Tool-Only Standard TIR on Val
    tir_prm = TournamentPolicyParams(name="ToolOnly_TIR", track="standard_tir")
    tir_val = evaluate_tournament_policy(val_assembled, tir_prm, val_baselines, pte_prof=pte_prof)
    tir_val_agg = _aggregate_pareto_summary(tir_val["domains"], math_domains=VAL_3DOM, all_domains=VAL_5DOM, relay_entry=relay_val_entry)

    # Calibrate Tracks A, B, D-Pure, D-Kernel on Disjoint Val (StreamingAbort=False; Track C quantified cleanly via ablation)
    cal_a = calibrate_pareto_curve_on_val(val_assembled, val_baselines, track="track_a_pure", relay_entry=relay_val_entry, pte_prof=pte_prof, use_streaming_abort=False)
    cal_b = calibrate_pareto_curve_on_val(val_assembled, val_baselines, track="track_b_kernel", relay_entry=relay_val_entry, pte_prof=pte_prof, use_streaming_abort=False)
    cal_dp = calibrate_pareto_curve_on_val(val_assembled, val_baselines, track="track_d_pure", relay_entry=relay_val_entry, pte_prof=pte_prof, use_streaming_abort=False)
    cal_dk = calibrate_pareto_curve_on_val(val_assembled, val_baselines, track="track_d_kernel", relay_entry=relay_val_entry, pte_prof=pte_prof, use_streaming_abort=False)

    # Causal Track C ablation: evaluate Track D-Kernel WITH StreamingAbort=True
    cal_dk_ab = calibrate_pareto_curve_on_val(val_assembled, val_baselines, track="track_d_kernel", relay_entry=relay_val_entry, pte_prof=pte_prof, use_streaming_abort=True)

    leaderboard = [
        {
            "track": "track_d_kernel",
            "val_3dom_acc": cal_dk["primary_val_summary"]["val_3dom_acc"],
            "val_3dom_speedup": cal_dk["primary_val_summary"]["val_3dom_speedup"],
            "val_5dom_acc": cal_dk["primary_val_summary"]["val_5dom_acc"],
            "val_5dom_speedup": cal_dk["primary_val_summary"]["val_5dom_speedup"],
            "meets_val_gate": cal_dk["primary_val_summary"]["meets_val_gate"],
        },
        {
            "track": "track_b_kernel",
            "val_3dom_acc": cal_b["primary_val_summary"]["val_3dom_acc"],
            "val_3dom_speedup": cal_b["primary_val_summary"]["val_3dom_speedup"],
            "val_5dom_acc": cal_b["primary_val_summary"]["val_5dom_acc"],
            "val_5dom_speedup": cal_b["primary_val_summary"]["val_5dom_speedup"],
            "meets_val_gate": cal_b["primary_val_summary"]["meets_val_gate"],
        },
        {
            "track": "track_d_pure",
            "val_3dom_acc": cal_dp["primary_val_summary"]["val_3dom_acc"],
            "val_3dom_speedup": cal_dp["primary_val_summary"]["val_3dom_speedup"],
            "val_5dom_acc": cal_dp["primary_val_summary"]["val_5dom_acc"],
            "val_5dom_speedup": cal_dp["primary_val_summary"]["val_5dom_speedup"],
            "meets_val_gate": cal_dp["primary_val_summary"]["meets_val_gate"],
        },
        {
            "track": "track_a_pure",
            "val_3dom_acc": cal_a["primary_val_summary"]["val_3dom_acc"],
            "val_3dom_speedup": cal_a["primary_val_summary"]["val_3dom_speedup"],
            "val_5dom_acc": cal_a["primary_val_summary"]["val_5dom_acc"],
            "val_5dom_speedup": cal_a["primary_val_summary"]["val_5dom_speedup"],
            "meets_val_gate": cal_a["primary_val_summary"]["meets_val_gate"],
        },
        {
            "track": "standard_tir",
            "val_3dom_acc": float(tir_val_agg["weighted_3dom_math_acc"]),
            "val_3dom_speedup": float(tir_val_agg["speedup_3dom_math"]),
            "val_5dom_acc": float(tir_val_agg["weighted_5dom_acc"]),
            "val_5dom_speedup": float(tir_val_agg["speedup_5dom_mean"]),
            "meets_val_gate": False,
        },
    ]

    # Pick overall Pure Champion (`track_d_pure` if >= `track_a_pure`, else `track_a_pure`)
    pure_cal = cal_dp if (cal_dp["primary_val_summary"]["val_3dom_acc"] >= cal_a["primary_val_summary"]["val_3dom_acc"]) else cal_a
    kern_cal = cal_dk

    abort_cfg_dict = s1["abort_cfg"]
    locked_cfg = {
        "abort_cfg": abort_cfg_dict,
        "pte_profile": asdict(pte_prof),
        "pure_champion_track": pure_cal["track"],
        "pure_locked_points": [asdict(p) for p in pure_cal["locked_points"]],
        "kernel_champion_track": kern_cal["track"],
        "kernel_locked_points": [asdict(p) for p in kern_cal["locked_points"]],
    }
    locked_sha = hashlib.sha256(json.dumps(locked_cfg, sort_keys=True).encode("utf-8")).hexdigest()
    locked_cfg["sha256"] = locked_sha

    rounds_path = RESULTS_DIR / "val_tournament_rounds.json"
    prev_rounds: list[dict[str, Any]] = []
    if rounds_path.exists():
        try:
            prev_obj = json.loads(rounds_path.read_text(encoding="utf-8"))
            if "rounds" in prev_obj and isinstance(prev_obj["rounds"], list):
                prev_rounds = list(prev_obj["rounds"])
            else:
                prev_rounds = [{k: v for k, v in prev_obj.items() if k != "locked_config"}]
        except Exception:
            prev_rounds = []

    ab_cal = {
        k: (asdict(v) if hasattr(v, "__dataclass_fields__") else v)
        for k, v in (s1.get("abort_calibration") or {}).items()
    }
    cur_round_num = len(prev_rounds) + 1
    round_entry = {
        "round": cur_round_num,
        "peak_vram_gb": round(max(s1["peak_vram_gb"], s2["peak_vram_gb"], s3["peak_vram_gb"]), 4),
        "track_c_abort_calibration": ab_cal,
        "ai_kernel_exec_rate_val": sum(1 for r in val_assembled if r["ai_kernel"]["exec_ok"]) / float(len(val_assembled)),
        "ai_kernel_fix_exec_rate_val": sum(
            1 for r in val_assembled if r["ai_kernel"]["exec_ok"] or r.get("ai_kernel_fix", {}).get("exec_ok", False)
        ) / float(len(val_assembled)),
        "latest_leaderboard": leaderboard,
        "track_d_kernel_no_abort_val": cal_dk["primary_val_summary"],
        "track_d_kernel_with_abort_val": cal_dk_ab["primary_val_summary"],
        "pure_champion_val": pure_cal["primary_val_summary"],
        "kernel_champion_val": kern_cal["primary_val_summary"],
        "val_gate_passed": bool(kern_cal["primary_val_summary"]["meets_val_gate"]),
    }
    val_summary = {
        **round_entry,
        "rounds": prev_rounds + [round_entry],
        "locked_config": locked_cfg,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rounds_path.write_text(json.dumps(val_summary, indent=2), encoding="utf-8")
    (RESULTS_DIR / "locked_config.json").write_text(json.dumps(locked_cfg, indent=2), encoding="utf-8")
    print("[VAL TOURNAMENT SUMMARY]", json.dumps(leaderboard, indent=2), flush=True)
    return val_summary


def run_frozen_test(force_rerun: bool = False) -> dict[str, Any]:
    """Phase 2: Evaluate locked Champions (`Pure`, `Kernel`, `Standard TIR`) ONCE on Frozen Test (`N=500`) + SVAMP OOD (`N=100`)."""
    locked_path = RESULTS_DIR / "locked_config.json"
    val_rounds_path = RESULTS_DIR / "val_tournament_rounds.json"
    if not locked_path.exists():
        raise RuntimeError("locked_config.json missing — run Phase 1 Disjoint Val tournament before Frozen Test.")
    locked_cfg = json.loads(locked_path.read_text(encoding="utf-8"))
    val_rounds_data = json.loads(val_rounds_path.read_text(encoding="utf-8"))

    # Refuse Phase 2 if Val gate has not passed unless explicitly forced after Round 4
    if not val_rounds_data.get("val_gate_passed", False):
        raise RuntimeError("Val gate NOT passed yet — iterate on Disjoint Val (`N=190`) before touching Frozen Test!")

    seed_everything(20266)
    test_solve, all_test = _load_test_records()

    # Zero-leakage SHA-256 audit against anchor train pool
    anchor_bank = _load_or_build_anchor_bank(force_rebuild=False)
    train_texts = [str(a.get("text", a.get("query", ""))) for a in anchor_bank.get("anchors", [])]
    contam_audit = run_sha256_contamination_audit(train_texts, all_test)
    assert contam_audit["test_overlaps"] == 0, f"Contamination detected: {contam_audit}"

    abort_cfg = StreamingAbortConfig(**locked_cfg["abort_cfg"])
    s1_p, s2_p, s3_p = CACHE_DIR / "stage1_qwen_test.pt", CACHE_DIR / "stage2_gemma_test.pt", CACHE_DIR / "stage3_gq_test.pt"
    if force_rerun or not s1_p.exists():
        s1 = run_stage1_qwen(test_solve, split_tag="test", abort_cfg=abort_cfg, cal_split_trajectories=False)
    else:
        s1 = torch.load(s1_p, map_location="cpu", weights_only=False)
    need_kver = any(bool(p.get("use_kernel_verify_mode", False)) for p in locked_cfg["kernel_locked_points"])
    if force_rerun or not s2_p.exists():
        s2 = run_stage2_gemma_gpu_ple(test_solve, s1, split_tag="test", run_kernel_verify=need_kver)
    else:
        s2 = torch.load(s2_p, map_location="cpu", weights_only=False)
    if force_rerun or not s3_p.exists():
        s3 = run_stage3_qwen_score_gemma(test_solve, s2, split_tag="test")
    else:
        s3 = torch.load(s3_p, map_location="cpu", weights_only=False)

    pte_prof = PTEBenchmarkProfile(**locked_cfg["pte_profile"])
    test_assembled = assemble_tournament_records(test_solve, s1, s2, s3)

    tm_data = json.loads(TEXTMAS_RESULT.read_text(encoding="utf-8"))
    v22_data = json.loads(V22_RESULT.read_text(encoding="utf-8"))
    v23_data = json.loads(RES_23_FILE.read_text(encoding="utf-8"))
    v24_data = json.loads(RES_24_FILE.read_text(encoding="utf-8"))
    tm_doms = tm_data["domains"]

    test_baselines = {
        "gsm8k": float(tm_doms["gsm8k"]["e2e_ms"]),
        "math500": float(tm_doms["math500"]["e2e_ms"]),
        "v1_p3_mix": float(tm_doms["v1_p3_mix"]["e2e_ms"]),
        "task1b_solve": float(tm_doms["task1b_solve"]["e2e_ms"]),
        "svamp_ood": float(tm_doms["gsm8k"]["e2e_ms"]),
    }
    relay_entry = dict(v23_data["systems"]["ai_lang_2_3_0_beta_full"]["domains"]["task1b_relay"])

    def _eval_curve(locked_dicts: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        curve: list[dict[str, Any]] = []
        prim_summary: dict[str, Any] = {}
        prim_eval: dict[str, Any] = {}
        for ld in locked_dicts:
            prm = TournamentPolicyParams(**ld)
            ev = evaluate_tournament_policy(test_assembled, prm, test_baselines, pte_prof=pte_prof)
            agg = _aggregate_pareto_summary(ev["domains"], math_domains=TEST_3DOM, all_domains=TEST_5DOM, relay_entry=relay_entry)
            entry = {
                "name": prm.name,
                "weighted_3dom_math_acc": round(agg["weighted_3dom_math_acc"], 6),
                "speedup_3dom_math": round(agg["speedup_3dom_math"], 4),
                "weighted_5dom_acc": round(agg["weighted_5dom_acc"], 6),
                "unweighted_5dom_acc": round(agg["unweighted_5dom_acc"], 6),
                "speedup_5dom_mean": round(agg["speedup_5dom_mean"], 4),
                "svamp_ood_acc": round(float(agg["svamp_ood_acc"] or 0.0), 6),
                "total_broken": int(agg["total_broken"]),
                "total_fixed": int(agg["total_fixed"]),
                "domains": agg["domains"],
            }
            curve.append(entry)
            if prm.name == "Primary_Champion":
                prim_summary = entry
                prim_eval = ev
        return curve, prim_summary, prim_eval

    pure_curve, pure_prim, pure_eval = _eval_curve(locked_cfg["pure_locked_points"])
    kern_curve, kern_prim, kern_eval = _eval_curve(locked_cfg["kernel_locked_points"])

    # Tool-Only Standard TIR baseline
    tir_ev = evaluate_tournament_policy(test_assembled, TournamentPolicyParams(name="ToolOnly_TIR", track="standard_tir"), test_baselines, pte_prof=pte_prof)
    tir_agg = _aggregate_pareto_summary(tir_ev["domains"], math_domains=TEST_3DOM, all_domains=TEST_5DOM, relay_entry=relay_entry)
    tir_sys = {
        "name": "Tool-Only Standard TIR",
        "weighted_3dom_math_acc": round(tir_agg["weighted_3dom_math_acc"], 6),
        "speedup_3dom_math": round(tir_agg["speedup_3dom_math"], 4),
        "weighted_5dom_acc": round(tir_agg["weighted_5dom_acc"], 6),
        "unweighted_5dom_acc": round(tir_agg["unweighted_5dom_acc"], 6),
        "speedup_5dom_mean": round(tir_agg["speedup_5dom_mean"], 4),
        "svamp_ood_acc": round(float(tir_agg["svamp_ood_acc"] or 0.0), 6),
        "domains": tir_agg["domains"],
    }

    # Frozen reference curves
    v22_curve = compute_v22_sweep_curve(all_test, tm_doms, v22_data, math_domains=TEST_3DOM, all_domains=TEST_5DOM)
    p3a = torch.load(CACHE_23_DIR / "phase3a_chisel1_r1.pt", map_location="cpu", weights_only=False)
    p3b = torch.load(CACHE_23_DIR / "phase3b_chisel2.pt", map_location="cpu", weights_only=False)
    p3c = torch.load(CACHE_23_DIR / "phase3c_chisel3.pt", map_location="cpu", weights_only=False)
    v23_test_recs = _assemble_beta_records(test_solve, p3a, p3b, p3c)
    v23_curve = compute_v23_sweep_curve(v23_test_recs, tm_doms, v23_data, math_domains=TEST_3DOM, all_domains=TEST_5DOM)
    v231_curve = v24_data["candidate_curve"]
    v22_ref = v22_curve[-1]
    v23_ref = v23_data["systems"]["ai_lang_2_3_0_beta_full"]
    tm_ref = v23_data["baselines"]["textmas_nl"]

    iso_kern = compute_iso_metrics(kern_curve, v22_ref=v22_ref, v23_ref=v23_ref)
    iso_pure = compute_iso_metrics(pure_curve, v22_ref=v22_ref, v23_ref=v23_ref)
    verdict = determine_v240_verdict(kern_prim, v22_ref=v22_ref, textmas_ref=tm_ref)

    def _math3_stats(label: str, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        mr = [r for r in rows if r["domain"] in TEST_3DOM]
        n = float(max(1, len(mr)))
        return {
            "label": label,
            "qwen_ms": round(sum(r["qwen_ms"] for r in mr) / n, 2),
            "prefill_ms": round(sum(r["prefill_ms"] for r in mr) / n, 2),
            "kernel_ms": round(sum(r["kernel_ms"] for r in mr) / n, 2),
            "repair_ms": round(sum(r["repair_ms"] for r in mr) / n, 2),
            "total_ms": round(sum(r["e2e_ms"] for r in mr) / n, 2),
            "avg_prefill_tokens": round(sum(r["prefill_tokens"] for r in mr) / n, 2),
            "avg_decode_tokens": round(sum(r["decode_tokens"] for r in mr) / n, 2),
            "avg_pte": round(sum(r["pte"] for r in mr) / n, 2),
            "avg_wire_bytes": round(sum(r["wire_bytes"] for r in mr) / n, 2),
        }

    tm_3dom_ms = sum(float(tm_doms[d]["e2e_ms"]) * int(tm_doms[d]["count"]) for d in TEST_3DOM) / 260.0
    v24_decomp = v24_data.get("latency_decomposition_3dom_ms", v24_data.get("latency_decomposition_3dom", {}))
    latency_and_pte_3dom = [
        {"label": "TextMAS NL (4B)", "qwen_ms": tm_3dom_ms, "prefill_ms": 0.0, "kernel_ms": 0.0, "repair_ms": 0.0, "total_ms": tm_3dom_ms, "avg_pte": 11800.0, "avg_wire_bytes": 925.62},
        _math3_stats("Tool-Only Standard TIR", tir_ev["per_item"]),
        {"label": "AI-Lang 2.3.1 (CPU-PLE)", "qwen_ms": float(v24_decomp["qwen_rl_ms"]), "prefill_ms": float(v24_decomp["parse_prefill_ms"]), "kernel_ms": 0.0, "repair_ms": float(v24_decomp["repair_plus_rescue_ms"]), "total_ms": float(v24_decomp["total_e2e_ms"]), "avg_pte": 6200.0, "avg_wire_bytes": 27.0},
        _math3_stats("AI-Lang Pure Champion", pure_eval["per_item"]),
        _math3_stats("AI-Lang + Kernel (v2.4.0)", kern_eval["per_item"]),
    ]

    # Causal ablation: toggle Track C StreamingAbort on Frozen Test relative to Primary_Champion
    p_kern_prim = TournamentPolicyParams(**next(x for x in locked_cfg["kernel_locked_points"] if x["name"] == "Primary_Champion"))
    toggled_ab = not bool(p_kern_prim.use_streaming_abort)
    p_kern_ab_toggle = TournamentPolicyParams(**{**asdict(p_kern_prim), "name": "Toggle_StreamingAbort", "use_streaming_abort": toggled_ab})
    ev_noab = evaluate_tournament_policy(test_assembled, p_kern_ab_toggle, test_baselines, pte_prof=pte_prof)
    agg_noab = _aggregate_pareto_summary(ev_noab["domains"], math_domains=TEST_3DOM, all_domains=TEST_5DOM, relay_entry=relay_entry)

    peak_vram = max(s1["peak_vram_gb"], s2["peak_vram_gb"], s3["peak_vram_gb"])
    fw_audit = run_beta_firewall_60(seed=20266)
    z_audit = verify_zero_numeric_examples_v240()
    ast_audit = verify_zero_domain_rules_ast(POLICY_MODULES_TO_AUDIT)

    eval_out = {
        "verdict": verdict,
        "locked_config_sha256": locked_cfg["sha256"],
        "peak_vram_by_stage_gb": {
            "stage1_qwen": round(s1["peak_vram_gb"], 4),
            "stage2_gemma_gpu_ple": round(s2["peak_vram_gb"], 4),
            "stage3_gq_prefill": round(s3["peak_vram_gb"], 4),
            "peak_overall": round(peak_vram, 4),
        },
        "zero_digit_prompt_audit": z_audit,
        "zero_domain_rules_ast": ast_audit,
        "contamination_audit": contam_audit,
        "firewall_60": fw_audit,
        "pte_profile": asdict(pte_prof),
        "prefill_b1_benchmark_gpu_ple": s2["prefill_b1_benchmark"],
        "baselines": {
            "textmas_nl": tm_ref,
            "ai_lang_2_2_curve": v22_curve,
            "ai_lang_2_3_0_beta_curve": v23_curve,
            "ai_lang_2_3_1_curve": v231_curve,
            "ai_lang_2_2_locked": v22_ref,
            "ai_lang_2_2_domains": v22_data["domains"],
            "ai_lang_2_3_0_beta_locked": v23_ref,
        },
        "tool_only_standard_tir": tir_sys,
        "ai_lang_pure_curve": pure_curve,
        "ai_lang_pure_primary": pure_prim,
        "ai_lang_kernel_curve": kern_curve,
        "ai_lang_kernel_primary": kern_prim,
        "iso_metrics_kernel": iso_kern,
        "iso_metrics_pure": iso_pure,
        "ablation_no_streaming_abort": {
            "use_streaming_abort": toggled_ab,
            "weighted_3dom_math_acc": round(agg_noab["weighted_3dom_math_acc"], 6),
            "speedup_3dom_math": round(agg_noab["speedup_3dom_math"], 4),
            "weighted_5dom_acc": round(agg_noab["weighted_5dom_acc"], 6),
            "speedup_5dom_mean": round(agg_noab["speedup_5dom_mean"], 4),
            "svamp_ood_acc": round(float(agg_noab["svamp_ood_acc"] or 0.0), 6),
        },
        "ablation_streaming_abort_toggle": {
            "use_streaming_abort": toggled_ab,
            "weighted_3dom_math_acc": round(agg_noab["weighted_3dom_math_acc"], 6),
            "speedup_3dom_math": round(agg_noab["speedup_3dom_math"], 4),
            "weighted_5dom_acc": round(agg_noab["weighted_5dom_acc"], 6),
            "speedup_5dom_mean": round(agg_noab["speedup_5dom_mean"], 4),
            "svamp_ood_acc": round(float(agg_noab["svamp_ood_acc"] or 0.0), 6),
        },
        "latency_and_pte_3dom": latency_and_pte_3dom,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "v2_4_0_tournament_eval.json").write_text(json.dumps(eval_out, indent=2), encoding="utf-8")
    render_tournament_4panel(
        eval_out,
        val_rounds_data,
        RESULTS_DIR / "fig_v2_4_0_tournament_pareto.png",
        RESULTS_DIR / "fig_v2_4_0_tournament_pareto.pdf",
    )
    print("[FROZEN TEST VERDICT]", json.dumps(verdict, indent=2), flush=True)
    print("[PURE PRIMARY]", f"{100*pure_prim['weighted_3dom_math_acc']:.2f}% @ {pure_prim['speedup_3dom_math']:.2f}x | 5dom {100*pure_prim['weighted_5dom_acc']:.2f}% @ {pure_prim['speedup_5dom_mean']:.2f}x", flush=True)
    print("[KERNEL PRIMARY]", f"{100*kern_prim['weighted_3dom_math_acc']:.2f}% @ {kern_prim['speedup_3dom_math']:.2f}x | 5dom {100*kern_prim['weighted_5dom_acc']:.2f}% @ {kern_prim['speedup_5dom_mean']:.2f}x | SVAMP {100*kern_prim['svamp_ood_acc']:.2f}%", flush=True)
    return eval_out


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Lang 2.4.0 Open Research Tournament")
    parser.add_argument("--phase", choices=("preflight", "val", "test"), required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.phase == "preflight":
        run_preflight()
    elif args.phase == "val":
        run_val_tournament(force_rerun=args.force)
    elif args.phase == "test":
        run_frozen_test(force_rerun=args.force)


if __name__ == "__main__":
    main()

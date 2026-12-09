"""Sequential 4-Way Evaluation, Val Calibration, Noise Sweep & Causal Audit for AI-Lang 2.3.0-alpha.

Modes compared cleanly without test leakage:
  (A) 1D Full-Trace Repair (v2.2 Sender + Full-Trace Base Gemma ablation)
  (B) 1D Earliest-HYP Truncate (frozen AI-Lang 2.2 baseline)
  (C) 2D LDPC Grid Zero-Shot (Base Qwen 1-shot @GRID2D -> Base Gemma repair)
  (D-Native) 2D LDPC Grid OPLoRA End-to-End (Phase 2A Qwen + Phase 2C HSRM -> Phase 2B Gemma Denoiser)
  (D-Controlled) 2D LDPC Grid Controlled (RL v2.2 Qwen packets lifted -> 2D Syndrome/BP -> Phase 2B Gemma Denoiser + R2 + XOR Delta)

Usage:
    python -u -m v2_3_0_alpha.eval_v2_3 --phase all
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import gc
import json
from pathlib import Path
import time
from typing import Any

from peft import PeftModel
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
from v2_1_interagent.v2_1_1_gate_and_arb import clean_answer_text
from v2_2_ecc_hsrm.data_and_audit import load_svamp_ood_eval
from v2_2_ecc_hsrm.evidentiality_and_ecc import (
    SYS_TRUNC_REPAIR_V22,
    build_full_repair_ablation_prompt,
    resolve_v2_2_decision,
)
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
from v2_hangul.data import CommExample, get_frozen_eval_suites, verify_answer
from v2_hangul.stage3_oplora import folded_oplora_eval
from v2_hangul.stage4_nonforgetting_audit import _load_general_eval_suites
from v2_3_0_alpha.grid import (
    TannerGrid2D,
    parse_grid_2d,
    run_grid_firewall_60,
    serialize_grid_2d,
)
from v2_3_0_alpha.spectral_repair import (
    SYS_GEMMA_R2_GUIDED,
    StopAfterAnsTagProcessor,
    build_r1_masked_prompt_for_record,
    build_r2_guided_prompt,
    build_task1b_4way_grids,
    calibrate_v23_policy_on_val,
    extract_ans_tag_or_fallback,
    lift_v22_record_to_grid2d,
    resolve_v23_item,
)
from v2_3_0_alpha.syndrome import apply_patches_and_propagate, compute_syndrome, parse_patch_response
from v2_3_0_alpha.train_denoising_oplora import (
    CACHE_DIR,
    CKPT_DIR,
    GEMMA_MODEL_ID,
    QWEN_MODEL_ID,
    RESULTS_DIR,
    SYS_GEMMA_DENOISER,
    SYS_GEMMA_RELAY_RECV,
    SYS_QWEN_GRID2D,
    collect_qwen_grid2d_with_hsrm,
    score_hsrm_batch,
)
from v2_3_0_alpha.xor_wire import benchmark_channel_noise_resilience, encode_xor_delta, pack_grid_frame

SYS_QWEN_GRID2D_1SHOT = (
    SYS_QWEN_GRID2D
    + "\n\nExample:\nProblem: 3 boxes with 4 pens each, give away 2. How many left?\n"
    "@GRID2D|R=1|C=2\n"
    "<Z>3*4=12 total pens minus 2 left</Z>\n"
    "v0(0,0)|D|EXPR|3*4|12\n"
    "v1(0,1)|H|SUB|v0,2|10\n"
    "<ANS>10</ANS>"
)

EVAL_DOMAINS_SOLVE = ("gsm8k", "math500", "v1_p3_mix", "task1b_solve", "svamp_ood")
EVAL_DOMAINS_ALL = ("gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay", "svamp_ood")


def _load_eval_datasets() -> tuple[list[CommExample], list[str]]:
    frozen = get_frozen_eval_suites()
    svamp = load_svamp_ood_eval(max_samples=100, seed=42)
    items: list[CommExample] = []
    domains: list[str] = []
    for dom in ("gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay"):
        for ex in frozen[dom]:
            items.append(ex)
            domains.append(dom)
    for ex in svamp:
        items.append(ex)
        domains.append("svamp_ood")
    return items, domains


@torch.no_grad()
def _generate_gemma_batch(
    model: Any,
    tok: Any,
    prompts: list[str],
    max_new_tokens: int,
    batch_size: int = 8,
    stop_on_ans_tag: bool = True,
    vram_limit_gb: float = 10.0,
    tag: str = "gemma",
) -> tuple[list[dict[str, Any]], float]:
    """Run deterministic batch generation with Gemma-4 preserving eos/suppress safeguards."""
    tok.padding_side = "left"
    eos_set = set(get_gemma4_eos_ids(tok))
    eos_list = sorted(eos_set)
    primary_eos = eos_list[0]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    suppress = list(GEMMA4_DIALECT.all_reserved_ids)

    n = len(prompts)
    order = sorted(range(n), key=lambda i: len(prompts[i]))
    results: list[dict[str, Any] | None] = [None] * n
    peak_vram = 0.0
    model.eval()

    for b_start in range(0, len(order), batch_size):
        b_idxs = order[b_start : b_start + batch_size]
        b_prompts = [prompts[i] for i in b_idxs]
        enc = tok(
            b_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=896,
            add_special_tokens=False,
        ).to("cuda")
        prompt_len = int(enc["input_ids"].shape[1])
        procs = LogitsProcessorList([StopAfterAnsTagProcessor(tok, prompt_len, primary_eos)]) if stop_on_ans_tag else None

        _reset_stale_rope_deltas(model)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=eos_list,
            suppress_tokens=suppress,
            logits_processor=procs,
            use_cache=True,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        batch_ms = (time.perf_counter() - t0) * 1000.0

        seqs: list[list[int]] = []
        lens: list[int] = []
        for bi in range(len(b_idxs)):
            seq: list[int] = []
            for tid in out[bi, prompt_len:].tolist():
                if tid in eos_set or tid == pad_id:
                    break
                seq.append(int(tid))
            seqs.append(seq)
            lens.append(max(1, len(seq)))
        sum_l = max(1, sum(lens))

        for bi, orig_i in enumerate(b_idxs):
            raw_txt = tok.decode(seqs[bi], skip_special_tokens=True).strip()
            results[orig_i] = {
                "raw": raw_txt,
                "ms": float(batch_ms * (lens[bi] / sum_l)),
                "tokens": int(len(seqs[bi])),
            }

        vram = check_vram_guard(vram_limit_gb, context=f"{tag}_{b_start}")
        peak_vram = max(peak_vram, vram)
        if ((b_start // batch_size) % 6 == 0) or (b_start + len(b_idxs) >= len(order)):
            print(f"[{tag}] {min(n, b_start + len(b_idxs))}/{n} vram={vram:.2f}GB", flush=True)

    return [r for r in results if r is not None], float(peak_vram)


@torch.no_grad()
def _eval_gemma_native_mc(model: Any, tok: Any, suites: dict[str, list[dict[str, Any]]], batch_size: int = 8) -> dict[str, Any]:
    """Evaluate Gemma-4 on MMLU 200 & ARC-Challenge 200 using native Gemma chat formatting."""
    from v2_hangul.stage4_nonforgetting_audit import _extract_mc_letter

    tok.padding_side = "left"
    eos_set = set(get_gemma4_eos_ids(tok))
    eos_list = sorted(eos_set)
    primary_eos = eos_list[0]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    suppress = list(GEMMA4_DIALECT.all_reserved_ids)
    sys_mc = "Answer with a single capital letter (A, B, C, or D) only."

    out_stats: dict[str, Any] = {}
    for dom in ("mmlu", "arc_challenge"):
        items = suites[dom]
        prompts = [format_gemma4_chat(tok, sys_mc, it["prompt"]) for it in items]
        ok = 0
        stray_z = 0
        for s in range(0, len(items), batch_size):
            bp = prompts[s : s + batch_size]
            bi_items = items[s : s + batch_size]
            enc = tok(bp, return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False).to("cuda")
            plen = int(enc["input_ids"].shape[1])
            _reset_stale_rope_deltas(model)
            gen = model.generate(
                **enc,
                max_new_tokens=12,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_list,
                suppress_tokens=suppress,
                use_cache=True,
            )
            for j, it in enumerate(bi_items):
                seq = [int(t) for t in gen[j, plen:].tolist() if int(t) not in eos_set and int(t) != pad_id]
                stray_z += sum(1 for t in seq if t in suppress)
                txt = tok.decode(seq, skip_special_tokens=True).strip()
                pred = _extract_mc_letter(txt)
                if pred == str(it["gold"]).strip().upper():
                    ok += 1
        out_stats[dom] = {"correct": ok, "total": len(items), "accuracy": float(ok / len(items)), "stray_z": stray_z}
    return out_stats


def phase_4a_qwen_zs(vram_limit_gb: float = 10.0) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / "modeC_qwen_zs.json"
    if out_path.exists():
        print(f"[Phase 4A] Using cached {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    items, domains = _load_eval_datasets()
    sel = [(ex, d) for ex, d in zip(items, domains) if d in ("gsm8k", "math500", "v1_p3_mix", "svamp_ood")]
    sel_ex = [x[0] for x in sel]
    sel_dom = [x[1] for x in sel]

    print("[Phase 4A] Loading Base Qwen/Qwen3.5-4B for Mode (C) Zero-Shot 2D Grid...", flush=True)
    model, tok = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    res = collect_qwen_grid2d_with_hsrm(
        model, tok, sel_ex, sel_dom, sys_msg=SYS_QWEN_GRID2D_1SHOT, batch_size=8, vram_limit_gb=vram_limit_gb, tag="modeC_zs"
    )
    payload = {"records": res["records"], "peak_vram_gb": float(res["peak_vram_gb"])}
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase 4A] Saved {out_path} (VRAM {payload['peak_vram_gb']:.2f} GB)", flush=True)
    del model, tok
    gc.collect()
    clear_cuda_cache()
    return payload


def phase_4b_qwen_native(vram_limit_gb: float = 10.0) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / "modeD_native_qwen.json"
    if out_path.exists():
        print(f"[Phase 4B] Using cached {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    items, domains = _load_eval_datasets()
    # For Task 1B Relay, Qwen Sender receives sender_input ONLY (strict asymmetric privacy)
    sender_items = [
        replace(ex, receiver_query=ex.sender_input) if dom == "task1b_relay" else ex
        for ex, dom in zip(items, domains)
    ]

    adapter_dir = CKPT_DIR / "qwen_grid2d_oplora" / "policy"
    if not adapter_dir.exists():
        adapter_dir = CKPT_DIR / "qwen_grid2d_oplora"

    print(f"[Phase 4B] Loading Qwen + {adapter_dir} + 2D HSRM...", flush=True)
    base_model, tok = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir), adapter_name="policy")
    vram_load = check_vram_guard(vram_limit_gb, context="phase4b_loaded")

    with folded_oplora_eval(model, "policy"):
        res = collect_qwen_grid2d_with_hsrm(
            model, tok, sender_items, domains, sys_msg=SYS_QWEN_GRID2D, batch_size=8, vram_limit_gb=vram_limit_gb, tag="modeD_nat_qw"
        )
    del model, base_model, tok
    gc.collect()
    clear_cuda_cache()

    probs = score_hsrm_batch(CKPT_DIR / "hsrm_grid2d_v23.pt", res["states"], res["scalars"], device="cuda")
    for rec, ex, dom, p in zip(res["records"], items, domains, probs):
        rec["hsrm_prob"] = float(p)
        if dom == "task1b_relay":
            rec["receiver_query"] = ex.receiver_query
            rec["sender_input"] = ex.sender_input

    payload = {"records": res["records"], "peak_vram_gb": float(max(vram_load, res["peak_vram_gb"]))}
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase 4B] Saved {out_path} (VRAM {payload['peak_vram_gb']:.2f} GB)", flush=True)
    clear_cuda_cache()
    return payload


def phase_4c_gemma_base(vram_limit_gb: float = 10.0) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / "phase4c_gemma_base.json"
    if out_path.exists():
        print(f"[Phase 4C] Using cached {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    v22_val = json.loads(Path("v2_2_ecc_hsrm/cache/val_qwen_ecc.json").read_text(encoding="utf-8"))["val_records"]
    v23_val = json.loads((CACHE_DIR / "qwen_v23_val_rollouts.json").read_text(encoding="utf-8"))["records"]
    v22_test = json.loads(Path("v2_2_ecc_hsrm/cache/test_gemma_v22.json").read_text(encoding="utf-8"))["records"]
    v22_q_test = json.loads(Path("v2_2_ecc_hsrm/cache/test_qwen_v22.json").read_text(encoding="utf-8"))
    modeC_recs = json.loads((CACHE_DIR / "modeC_qwen_zs.json").read_text(encoding="utf-8"))["records"]
    modeD_nat_recs = json.loads((CACHE_DIR / "modeD_native_qwen.json").read_text(encoding="utf-8"))["records"]

    # 1. Mode (A) Full-Trace Repair prompts for all non-relay v2.2 escalated items
    from v2_1_interagent.protocol import AILangPacketV21

    esc_set = set(int(i) for i in v22_q_test.get("esc_indices", []))
    modeA_idxs: list[int] = []
    modeA_prompts: list[str] = []

    # 2. Mode (C) Zero-Shot 2D Repair prompts
    modeC_idxs: list[int] = []
    modeC_prompts: list[str] = []

    # 3. Mode (D) Round-2 Guided prompts (precomputed for Val & Test candidates)
    r2_keys: list[tuple[str, int]] = []
    r2_prompts: list[str] = []

    print("[Phase 4C] Loading Base google/gemma-4-E4B-it (4-bit + CPU-PLE)...", flush=True)
    model, tok = load_gemma4_text_4bit(model_id=GEMMA_MODEL_ID, gradient_checkpointing=False, offload_ple_to_cpu=True)
    vram_load = check_vram_guard(vram_limit_gb, context="phase4c_loaded")

    for i, rec in enumerate(v22_test):
        if rec["domain"] == "task1b_relay":
            continue
        if (i in esc_set or rec.get("gemma_trunc_raw")) and "gemma_full_rep_ans" not in rec:
            pkt = AILangPacketV21.from_dict(rec["packet"])
            up = build_full_repair_ablation_prompt(rec["query"], pkt, qwen_ans=str(rec.get("qwen_ans", "")))
            modeA_idxs.append(i)
            modeA_prompts.append(format_gemma4_chat(tok, SYS_TRUNC_REPAIR_V22, up))

    for i, rec in enumerate(modeC_recs):
        g0, parse_errs = parse_grid_2d(rec["qwen_raw"])
        syn0 = compute_syndrome(g0, query=rec["query"], task_type=rec["task_type"]) if g0 is not None else None
        if g0 is None or syn0 is None or (not syn0.is_zero_syndrome):
            up, _ = build_r1_masked_prompt_for_record(rec["query"], rec["task_type"], g0, syn0, hsrm_prob=0.5)
            modeC_idxs.append(i)
            modeC_prompts.append(format_gemma4_chat(tok, SYS_GEMMA_DENOISER, up))

    def _collect_r2_cands(split_tag: str, recs: list[dict[str, Any]], is_lifted: bool) -> None:
        for i, rec in enumerate(recs):
            if rec.get("domain") == "task1b_relay":
                continue
            if is_lifted:
                g0, s0 = lift_v22_record_to_grid2d(rec)
            else:
                g0, _ = parse_grid_2d(rec["qwen_raw"])
                s0 = compute_syndrome(g0, query=rec["query"], task_type=rec["task_type"]) if g0 is not None else None
            p_h = float(rec.get("hsrm_prob", 0.5))
            # Collect Round-2 candidates whenever 2D syndrome != 0, parse fail, or p_hsrm < 0.88
            if g0 is None or s0 is None or (not s0.is_zero_syndrome) or p_h < 0.88:
                up = build_r2_guided_prompt(rec["query"], g0, s0)
                r2_keys.append((split_tag, i))
                r2_prompts.append(format_gemma4_chat(tok, SYS_GEMMA_R2_GUIDED, up))

    _collect_r2_cands("val_ctrl", v22_val, True)
    _collect_r2_cands("val_nat", v23_val, False)
    _collect_r2_cands("test_ctrl", v22_test, True)
    _collect_r2_cands("test_nat", modeD_nat_recs, False)

    print(
        f"[Phase 4C] Batches queued: ModeA={len(modeA_prompts)}, ModeC={len(modeC_prompts)}, ModeD-R2={len(r2_prompts)}",
        flush=True,
    )
    mA_outs, vA = _generate_gemma_batch(model, tok, modeA_prompts, max_new_tokens=384, batch_size=8, stop_on_ans_tag=False, tag="modeA_full") if modeA_prompts else ([], 0.0)
    mC_outs, vC = _generate_gemma_batch(model, tok, modeC_prompts, max_new_tokens=256, batch_size=8, stop_on_ans_tag=True, tag="modeC_rep") if modeC_prompts else ([], 0.0)
    r2_outs, vR2 = _generate_gemma_batch(model, tok, r2_prompts, max_new_tokens=448, batch_size=8, stop_on_ans_tag=True, tag="modeD_r2") if r2_prompts else ([], 0.0)

    suites, _ = _load_general_eval_suites(seed=42)
    base_nonforg = _eval_gemma_native_mc(model, tok, suites, batch_size=8)
    vNF = check_vram_guard(vram_limit_gb, context="gemma_base_nf")

    modeA_map: dict[str, dict[str, Any]] = {}
    for idx, o in zip(modeA_idxs, mA_outs):
        ans, comp = extract_ans_tag_or_fallback(o["raw"])
        modeA_map[str(idx)] = {"ans": ans, "complete": comp, "raw": o["raw"], "ms": o["ms"], "tokens": o["tokens"]}

    modeC_map: dict[str, dict[str, Any]] = {}
    for idx, o in zip(modeC_idxs, mC_outs):
        patches, ans_p, comp_p = parse_patch_response(o["raw"])
        ans_fb, comp_fb = extract_ans_tag_or_fallback(o["raw"])
        modeC_map[str(idx)] = {
            "patches": patches,
            "ans": clean_answer_text(ans_p) or ans_fb,
            "complete": bool(comp_p or comp_fb),
            "raw": o["raw"],
            "ms": o["ms"],
            "tokens": o["tokens"],
        }

    r2_map: dict[str, dict[str, dict[str, Any]]] = {"val_ctrl": {}, "val_nat": {}, "test_ctrl": {}, "test_nat": {}}
    for (stag, idx), o in zip(r2_keys, r2_outs):
        ans, comp = extract_ans_tag_or_fallback(o["raw"])
        r2_map[stag][str(idx)] = {"ans": ans, "complete": comp, "raw": o["raw"], "ms": o["ms"], "tokens": o["tokens"]}

    payload = {
        "modeA_full": modeA_map,
        "modeC_repair": modeC_map,
        "modeD_r2": r2_map,
        "gemma_base_native_mc": base_nonforg,
        "peak_vram_gb": float(max(vram_load, vA, vC, vR2, vNF)),
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase 4C] Saved {out_path} (VRAM {payload['peak_vram_gb']:.2f} GB)", flush=True)

    del model, tok
    gc.collect()
    clear_cuda_cache()
    return payload


def phase_4d_gemma_oplora(vram_limit_gb: float = 10.0) -> dict[str, Any]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CACHE_DIR / "phase4d_gemma_oplora.json"
    if out_path.exists():
        print(f"[Phase 4D] Using cached {out_path}", flush=True)
        return json.loads(out_path.read_text(encoding="utf-8"))

    v22_val = json.loads(Path("v2_2_ecc_hsrm/cache/val_qwen_ecc.json").read_text(encoding="utf-8"))["val_records"]
    v23_val = json.loads((CACHE_DIR / "qwen_v23_val_rollouts.json").read_text(encoding="utf-8"))["records"]
    v22_test = json.loads(Path("v2_2_ecc_hsrm/cache/test_gemma_v22.json").read_text(encoding="utf-8"))["records"]
    modeD_nat_recs = json.loads((CACHE_DIR / "modeD_native_qwen.json").read_text(encoding="utf-8"))["records"]
    p4c = json.loads((CACHE_DIR / "phase4c_gemma_base.json").read_text(encoding="utf-8"))

    ckpt_dir = CKPT_DIR / "gemma_denoiser_oplora"
    adapter_dir = ckpt_dir / "policy" if (ckpt_dir / "policy").exists() else ckpt_dir

    print(f"[Phase 4D] Loading Gemma-4 + {adapter_dir}...", flush=True)
    base_model, tok = load_gemma4_text_4bit(model_id=GEMMA_MODEL_ID, gradient_checkpointing=False, offload_ple_to_cpu=True)
    model = PeftModel.from_pretrained(base_model, str(adapter_dir), adapter_name="policy")
    vram_load = check_vram_guard(vram_limit_gb, context="phase4d_loaded")

    r1_keys: list[tuple[str, int]] = []
    r1_prompts: list[str] = []

    def _queue_r1(stag: str, recs: list[dict[str, Any]], is_lifted: bool) -> None:
        for i, rec in enumerate(recs):
            if rec.get("domain") == "task1b_relay":
                continue
            if is_lifted:
                g0, s0 = lift_v22_record_to_grid2d(rec)
            else:
                g0, _ = parse_grid_2d(rec["qwen_raw"])
                s0 = compute_syndrome(g0, query=rec["query"], task_type=rec["task_type"]) if g0 is not None else None
            p_h = float(rec.get("hsrm_prob", 0.5))
            # Queue all items not guaranteed >0.96 clean Fast-Path
            if g0 is None or s0 is None or (not s0.is_zero_syndrome) or p_h < 0.96 or (not bool(rec.get("det_parity_ok", True))):
                up, _ = build_r1_masked_prompt_for_record(rec["query"], rec["task_type"], g0, s0, hsrm_prob=p_h, max_exceptions=2)
                r1_keys.append((stag, i))
                r1_prompts.append(format_gemma4_chat(tok, SYS_GEMMA_DENOISER, up))

    _queue_r1("val_ctrl", v22_val, True)
    _queue_r1("val_nat", v23_val, False)
    _queue_r1("test_ctrl", v22_test, True)
    _queue_r1("test_nat", modeD_nat_recs, False)

    # Task 1B Relay 120 4-way Causal Audit on Native Qwen 2D Grids
    relay_recs = [r for r in modeD_nat_recs if r["domain"] == "task1b_relay"]
    relay_grids: list[TannerGrid2D | None] = [parse_grid_2d(r["qwen_raw"])[0] for r in relay_recs]
    four_way = build_task1b_4way_grids(relay_grids, seed=20263)

    # Also evaluate Normal Task 1B Relay for lifted v2.2 packets for Controlled parity
    v22_relay_recs = [r for r in v22_test if r["domain"] == "task1b_relay"]
    v22_relay_grids = [lift_v22_record_to_grid2d(r)[0] for r in v22_relay_recs]
    ctrl_relay_prompts = [
        format_gemma4_chat(
            tok,
            SYS_GEMMA_RELAY_RECV,
            f"Grid Packet:\n{serialize_grid_2d(g) if g is not None else '@GRID2D|R=1|C=1'}\n\nQuery:\n{r['query']}",
        )
        for r, g in zip(v22_relay_recs, v22_relay_grids)
    ]

    with folded_oplora_eval(model, "policy"):
        print(f"[Phase 4D] Running Masked-Grid Denoiser R1 on {len(r1_prompts)} candidate grids...", flush=True)
        r1_outs, vR1 = _generate_gemma_batch(model, tok, r1_prompts, max_new_tokens=192, batch_size=8, stop_on_ans_tag=True, tag="modeD_r1")

        causal_results: dict[str, Any] = {}
        vCA = 0.0
        for cond in ("normal", "scramble", "zero", "random"):
            c_prompts = [
                format_gemma4_chat(
                    tok,
                    SYS_GEMMA_RELAY_RECV,
                    f"Grid Packet:\n{gtxt}\n\nQuery:\n{r['receiver_query']}",
                )
                for r, gtxt in zip(relay_recs, four_way[cond])
            ]
            c_outs, vC = _generate_gemma_batch(
                model, tok, c_prompts, max_new_tokens=24, batch_size=12, stop_on_ans_tag=True, tag=f"t1b_{cond}"
            )
            vCA = max(vCA, vC)
            ok = 0
            ms_sum = 0.0
            for r, o in zip(relay_recs, c_outs):
                ans, _ = extract_ans_tag_or_fallback(o["raw"])
                if ans and verify_answer(ans, r["gold"], "task1b_relay"):
                    ok += 1
                ms_sum += o["ms"]
            causal_results[cond] = {
                "accuracy": float(ok / max(1, len(relay_recs))),
                "correct": int(ok),
                "total": len(relay_recs),
                "avg_ms": float(ms_sum / max(1, len(relay_recs))),
            }

        ctrl_rel_outs, vCR = _generate_gemma_batch(
            model, tok, ctrl_relay_prompts, max_new_tokens=24, batch_size=12, stop_on_ans_tag=True, tag="ctrl_t1b"
        )
        ctrl_rel_ok = 0
        for r, o in zip(v22_relay_recs, ctrl_rel_outs):
            ans, _ = extract_ans_tag_or_fallback(o["raw"])
            if ans and verify_answer(ans, r["gold"], "task1b_relay"):
                ctrl_rel_ok += 1

        suites, _ = _load_general_eval_suites(seed=42)
        oplora_native_mc = _eval_gemma_native_mc(model, tok, suites, batch_size=8)
        vNF = check_vram_guard(vram_limit_gb, context="gemma_oplora_nf")

    r1_map: dict[str, dict[str, dict[str, Any]]] = {"val_ctrl": {}, "val_nat": {}, "test_ctrl": {}, "test_nat": {}}
    for (stag, idx), o in zip(r1_keys, r1_outs):
        r1_map[stag][str(idx)] = {"raw": o["raw"], "ms": o["ms"], "tokens": o["tokens"]}

    # Update phase2b_gemma_denoiser_oplora.json with apples-to-apples native Gemma-template Zero-Forgetting
    p2b_path = RESULTS_DIR / "phase2b_gemma_denoiser_oplora.json"
    if p2b_path.exists():
        p2b = json.loads(p2b_path.read_text(encoding="utf-8"))
        base_mc = p4c["gemma_base_native_mc"]
        p2b["native_template_nonforgetting"] = {
            "base": base_mc,
            "oplora": oplora_native_mc,
            "deltas": {
                k: float(oplora_native_mc[k]["accuracy"]) - float(base_mc[k]["accuracy"])
                for k in ("mmlu", "arc_challenge")
            },
        }
        p2b_path.write_text(json.dumps(p2b, indent=2, ensure_ascii=False), encoding="utf-8")

    payload = {
        "modeD_r1": r1_map,
        "task1b_relay_causal_audit_native": causal_results,
        "task1b_relay_ctrl": {
            "accuracy": float(ctrl_rel_ok / max(1, len(v22_relay_recs))),
            "correct": int(ctrl_rel_ok),
            "total": len(v22_relay_recs),
        },
        "gemma_oplora_native_mc": oplora_native_mc,
        "peak_vram_gb": float(max(vram_load, vR1, vCA, vCR, vNF)),
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Phase 4D] Saved {out_path} (VRAM {payload['peak_vram_gb']:.2f} GB, Relay 4-way={ {k: v['accuracy'] for k, v in causal_results.items()} })",
        flush=True,
    )

    del model, base_model, tok
    gc.collect()
    clear_cuda_cache()
    return payload


def phase_4e_aggregate() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    p2a = json.loads((RESULTS_DIR / "phase2a_qwen_grid2d_oplora.json").read_text(encoding="utf-8"))
    p2b = json.loads((RESULTS_DIR / "phase2b_gemma_denoiser_oplora.json").read_text(encoding="utf-8"))
    p2c = json.loads((RESULTS_DIR / "phase2c_grid2d_hsrm.json").read_text(encoding="utf-8"))

    v22_summary = json.loads(Path("results/v2_2_ecc_hsrm/v2_2_ecc_hsrm.json").read_text(encoding="utf-8"))
    textmas = json.loads(Path("results/v2_1_interagent/stageA_textmas_baselines.json").read_text(encoding="utf-8"))
    v22_val = json.loads(Path("v2_2_ecc_hsrm/cache/val_qwen_ecc.json").read_text(encoding="utf-8"))["val_records"]
    v23_val = json.loads((CACHE_DIR / "qwen_v23_val_rollouts.json").read_text(encoding="utf-8"))["records"]
    v22_test = json.loads(Path("v2_2_ecc_hsrm/cache/test_gemma_v22.json").read_text(encoding="utf-8"))["records"]
    modeC_recs = json.loads((CACHE_DIR / "modeC_qwen_zs.json").read_text(encoding="utf-8"))["records"]
    modeD_nat_recs = json.loads((CACHE_DIR / "modeD_native_qwen.json").read_text(encoding="utf-8"))["records"]
    p4c = json.loads((CACHE_DIR / "phase4c_gemma_base.json").read_text(encoding="utf-8"))
    p4d = json.loads((CACHE_DIR / "phase4d_gemma_oplora.json").read_text(encoding="utf-8"))

    # 1. Calibrate strictly on Disjoint Val N=190 (both Controlled & Native)
    val_ctrl_gs = [lift_v22_record_to_grid2d(r) for r in v22_val]
    val_ctrl_r1 = {int(k): v for k, v in p4d["modeD_r1"]["val_ctrl"].items()}
    val_ctrl_r2 = {int(k): v for k, v in p4c["modeD_r2"]["val_ctrl"].items()}
    cal_ctrl = calibrate_v23_policy_on_val(v22_val, val_ctrl_gs, val_ctrl_r1, val_ctrl_r2)

    val_nat_gs = [
        (g, compute_syndrome(g, query=r["query"], task_type=r["task_type"]) if g is not None else None)
        for r in v23_val
        for g in [parse_grid_2d(r["qwen_raw"])[0]]
    ]
    val_nat_r1 = {int(k): v for k, v in p4d["modeD_r1"]["val_nat"].items()}
    val_nat_r2 = {int(k): v for k, v in p4c["modeD_r2"]["val_nat"].items()}
    cal_nat = calibrate_v23_policy_on_val(v23_val, val_nat_gs, val_nat_r1, val_nat_r2)

    # 2. Evaluate Mode (A) 1D Full-Trace & Mode (B) v2.2 on Test
    locked_v22 = v22_summary["locked_calibration_used"]["domain_thresholds"]
    modeA_by_dom: dict[str, list[dict[str, Any]]] = {d: [] for d in EVAL_DOMAINS_SOLVE}
    for i, rec in enumerate(v22_test):
        dom = rec["domain"]
        if dom not in modeA_by_dom:
            continue
        r_copy = dict(rec)
        mA_extra = p4c["modeA_full"].get(str(i))
        if mA_extra:
            r_copy["gemma_full_rep_ans"] = mA_extra["ans"]
            r_copy["gemma_full_rep_complete"] = mA_extra["complete"]
            r_copy["gemma_full_rep_ms"] = mA_extra["ms"]
        else:
            r_copy["gemma_full_rep_ans"] = rec.get("gemma_trunc_ans", "")
            r_copy["gemma_full_rep_complete"] = rec.get("gemma_trunc_complete", True)
        th = locked_v22["vr"] if dom == "v1_p3_mix" else locked_v22.get(dom, {"tau_low": 0.75, "tau_high": 0.78})
        decA = resolve_v2_2_decision(r_copy, th["tau_low"], th["tau_high"], use_chk_bwd=True, use_truncate_repair=False)
        ansA = clean_answer_text(decA["final_ans"])
        modeA_by_dom[dom].append(
            {
                "correct": bool(ansA and verify_answer(ansA, rec["gold"], rec["task_type"])),
                "incomplete": bool(decA["route"] == "repair_incomplete_fallback_qwen"),
            }
        )

    # 3. Evaluate Mode (C) Zero-Shot 2D Grid
    modeC_by_dom: dict[str, list[dict[str, Any]]] = {d: [] for d in ("gsm8k", "math500", "v1_p3_mix", "svamp_ood")}
    for i, rec in enumerate(modeC_recs):
        dom = rec["domain"]
        g0, _ = parse_grid_2d(rec["qwen_raw"])
        rep = p4c["modeC_repair"].get(str(i))
        if rep is None:
            ans = clean_answer_text(rec["qwen_ans"])
            comp = True
        elif g0 is not None and rep["patches"]:
            g1 = apply_patches_and_propagate(g0, rep["patches"], ans_override=(rep["ans"] or None))
            ans = clean_answer_text(rep["ans"]) or clean_answer_text(g1.answer)
            comp = bool(rep["complete"] and ans)
        else:
            ans = clean_answer_text(rep["ans"]) or clean_answer_text(rec["qwen_ans"])
            comp = bool(rep["complete"] and ans)
        modeC_by_dom[dom].append(
            {
                "parsed": bool(rec["grid_parsed"]),
                "correct": bool(ans and verify_answer(ans, rec["gold"], rec["task_type"])),
                "incomplete": not comp,
                "e2e_ms": float(rec["qwen_ms"]) + (float(rep["ms"]) if rep else 0.0),
            }
        )

    # 4. Evaluate Mode (D-Controlled) & Mode (D-Native)
    def _eval_modeD(
        recs: list[dict[str, Any]],
        r1_dict: dict[str, Any],
        r2_dict: dict[str, Any],
        cal_cfg: dict[str, Any],
        is_lifted: bool,
    ) -> tuple[dict[str, list[dict[str, Any]]], list[TannerGrid2D], list[str], dict[str, Any] | None]:
        by_dom: dict[str, list[dict[str, Any]]] = {d: [] for d in EVAL_DOMAINS_SOLVE}
        clean_grids_noise: list[TannerGrid2D] = []
        txt_packets_noise: list[str] = []
        sample_dump: dict[str, Any] | None = None
        max_r = int(cal_cfg["max_rounds"])

        for i, rec in enumerate(recs):
            dom = rec["domain"]
            if dom not in by_dom:
                continue
            if is_lifted:
                g0, s0 = lift_v22_record_to_grid2d(rec)
            else:
                g0, _ = parse_grid_2d(rec["qwen_raw"])
                s0 = compute_syndrome(g0, query=rec["query"], task_type=rec["task_type"]) if g0 is not None else None
            cal_key = "vr" if dom == "v1_p3_mix" else ("gsm8k" if dom == "svamp_ood" else dom)
            dth = cal_cfg["domain_thresholds"].get(cal_key, {"tau_fast": 0.72, "tau_r2": 0.78})
            out = resolve_v23_item(
                rec,
                g0,
                s0,
                r1_dict.get(str(i)),
                r2_dict.get(str(i)),
                tau_fast=float(dth["tau_fast"]),
                tau_r2=float(dth["tau_r2"]),
                max_rounds=max_r,
            )
            out["grid_parsed"] = bool(g0 is not None)
            out["chk_const_fail"] = int(s0.check_construction_failed if s0 is not None else 1)
            by_dom[dom].append(out)

            if dom in ("gsm8k", "math500", "v1_p3_mix") and g0 is not None and len(clean_grids_noise) < 120:
                clean_grids_noise.append(g0)
                txt_packets_noise.append(serialize_grid_2d(g0))

            if (
                sample_dump is None
                and dom == "gsm8k"
                and g0 is not None
                and s0 is not None
                and (not s0.is_zero_syndrome)
                and out["correct"]
                and out["rounds_used"] >= 1
            ):
                r1_raw = str((r1_dict.get(str(i)) or {}).get("raw", ""))
                patches, r1_ans_p, _ = parse_patch_response(r1_raw)
                g1 = apply_patches_and_propagate(g0, patches, ans_override=(r1_ans_p or None))
                up_mask, exc_ids = build_r1_masked_prompt_for_record(
                    rec["query"], rec["task_type"], g0, s0, hsrm_prob=rec.get("hsrm_prob", 0.5)
                )
                sample_dump = {
                    "example_id": rec["example_id"],
                    "domain": dom,
                    "query": rec["query"],
                    "gold": rec["gold"],
                    "initial_grid_text": serialize_grid_2d(g0),
                    "initial_syndrome_nonzero": s0.s_nonzero_count,
                    "violated_checks": s0.violated_checks,
                    "localized_exception_ids": exc_ids,
                    "masked_prompt_to_gemma": up_mask,
                    "gemma_patch_response": r1_raw,
                    "repaired_grid_text": serialize_grid_2d(g1),
                    "final_ans": out["final_ans"],
                    "frame_bytes": out["frame_bytes"],
                    "xor_delta_bytes": out["xor_delta_bytes"],
                    "route": out["route"],
                }
        return by_dom, clean_grids_noise, txt_packets_noise, sample_dump

    d_ctrl_by_dom, ctrl_grids, ctrl_txts, sample_ctrl = _eval_modeD(
        v22_test, p4d["modeD_r1"]["test_ctrl"], p4c["modeD_r2"]["test_ctrl"], cal_ctrl, is_lifted=True
    )
    d_nat_by_dom, nat_grids, nat_txts, sample_nat = _eval_modeD(
        modeD_nat_recs, p4d["modeD_r1"]["test_nat"], p4c["modeD_r2"]["test_nat"], cal_nat, is_lifted=False
    )

    def _summarize_dom(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        return {
            "n": n,
            "acc": float(sum(1 for r in rows if r["correct"]) / max(1, n)),
            "correct": int(sum(1 for r in rows if r["correct"])),
            "incomplete_count": int(sum(1 for r in rows if r.get("incomplete", r.get("repair_incomplete", False)))),
            "r2_incomplete_count": int(sum(1 for r in rows if r.get("r2_incomplete", False))),
            "incomplete_rate": float(sum(1 for r in rows if r.get("incomplete", r.get("repair_incomplete", False))) / max(1, n)),
            "fast_path_rate": float(sum(1 for r in rows if r.get("route") == "fast_path_2d") / max(1, n)),
            "avg_e2e_ms": float(sum(float(r.get("e2e_ms", 0.0)) for r in rows) / max(1, n)),
            "avg_frame_bytes": float(sum(float(r.get("frame_bytes", 0)) for r in rows) / max(1, n)),
            "avg_xor_delta_bytes": float(sum(float(r.get("xor_delta_bytes", 0)) for r in rows) / max(1, n)),
            "chk_const_fail_items": int(sum(1 for r in rows if r.get("chk_const_fail", 0) > 0)),
        }

    # Build weighted 3-domain summaries (`gsm8k 100 + math500 100 + v1_p3_mix 60 = 260`)
    def _w3(acc_map: dict[str, float]) -> float:
        return (100.0 * acc_map["gsm8k"] + 100.0 * acc_map["math500"] + 60.0 * acc_map["v1_p3_mix"]) / 260.0

    mA_sum = {d: _summarize_dom(modeA_by_dom[d]) for d in EVAL_DOMAINS_SOLVE}
    mC_sum = {d: _summarize_dom(modeC_by_dom[d]) for d in ("gsm8k", "math500", "v1_p3_mix", "svamp_ood")}
    mDc_sum = {d: _summarize_dom(d_ctrl_by_dom[d]) for d in EVAL_DOMAINS_SOLVE}
    mDn_sum = {d: _summarize_dom(d_nat_by_dom[d]) for d in EVAL_DOMAINS_SOLVE}

    # Mode (B) v2.2 reference metrics from frozen v2.2 JSON & test_gemma_v22
    mB_sum = {}
    for d in EVAL_DOMAINS_SOLVE:
        vd = v22_summary["domains"][d]
        inc_cnt = int(vd.get("routes", {}).get("repair_incomplete_fallback_qwen", 0))
        mB_sum[d] = {
            "n": int(vd["n"]),
            "acc": float(vd["v2_2_acc"]),
            "incomplete_count": inc_cnt,
            "incomplete_rate": float(inc_cnt / max(1, vd["n"])),
            "avg_e2e_ms": float(vd["v2_2_e2e_ms"]),
            "avg_packed_bytes": float(vd["v2_2_packed_bytes"]),
        }

    # Channel Corruption Sweep (0%..20%) on ACTUAL generated 2D grids
    noise_ctrl = benchmark_channel_noise_resilience(ctrl_grids[:100], ctrl_txts[:100], rates=(0.0, 0.05, 0.10, 0.15, 0.20), seed=20263)
    noise_nat = benchmark_channel_noise_resilience(nat_grids[:100], nat_txts[:100], rates=(0.0, 0.05, 0.10, 0.15, 0.20), seed=20264)

    # Wire Compression vs TextMAS across GSM8K, MATH-500, v1_p3_mix
    # Use TextMAS avg UTF-8 bytes directly from stageA_textmas_baselines or compute speedup/byte ratio
    tm_doms = textmas.get("domains", {})
    wire_cmp: dict[str, Any] = {}
    for d in ("gsm8k", "math500", "v1_p3_mix"):
        tm_bytes = float(tm_doms[d].get("wire_utf8_bytes", tm_doms[d].get("avg_bytes", 0.0))) if d in tm_doms else 0.0
        if tm_bytes <= 0.0 and d in v22_summary["domains"]:
            tm_bytes = float(v22_summary["domains"][d]["v2_2_packed_bytes"]) * float(v22_summary["domains"][d]["wire_byte_cut_vs_textmas"])
        v22_b = float(v22_summary["domains"][d]["v2_2_packed_bytes"])
        ctrl_delta_b = mDc_sum[d]["avg_xor_delta_bytes"]
        ctrl_frame_b = mDc_sum[d]["avg_frame_bytes"]
        nat_delta_b = mDn_sum[d]["avg_xor_delta_bytes"]
        nat_frame_b = mDn_sum[d]["avg_frame_bytes"]
        wire_cmp[d] = {
            "textmas_bytes": tm_bytes,
            "v22_1d_packed_bytes": v22_b,
            "v23_ctrl_frame_bytes": ctrl_frame_b,
            "v23_ctrl_xor_delta_bytes": ctrl_delta_b,
            "v23_nat_frame_bytes": nat_frame_b,
            "v23_nat_xor_delta_bytes": nat_delta_b,
            "ctrl_delta_cut_vs_textmas": float(tm_bytes / max(0.01, ctrl_delta_b)),
        }

    # Global 3-domain wire byte averages
    avg_tm_3d = (100 * wire_cmp["gsm8k"]["textmas_bytes"] + 100 * wire_cmp["math500"]["textmas_bytes"] + 60 * wire_cmp["v1_p3_mix"]["textmas_bytes"]) / 260.0
    avg_v22_3d = (100 * wire_cmp["gsm8k"]["v22_1d_packed_bytes"] + 100 * wire_cmp["math500"]["v22_1d_packed_bytes"] + 60 * wire_cmp["v1_p3_mix"]["v22_1d_packed_bytes"]) / 260.0
    avg_ctrl_delta_3d = (100 * wire_cmp["gsm8k"]["v23_ctrl_xor_delta_bytes"] + 100 * wire_cmp["math500"]["v23_ctrl_xor_delta_bytes"] + 60 * wire_cmp["v1_p3_mix"]["v23_ctrl_xor_delta_bytes"]) / 260.0
    avg_ctrl_frame_3d = (100 * wire_cmp["gsm8k"]["v23_ctrl_frame_bytes"] + 100 * wire_cmp["math500"]["v23_ctrl_frame_bytes"] + 60 * wire_cmp["v1_p3_mix"]["v23_ctrl_frame_bytes"]) / 260.0

    firewall = run_grid_firewall_60()
    chosen_sample = sample_nat or sample_ctrl or {}
    (RESULTS_DIR / "sample_2d_tanner_packet.json").write_text(
        json.dumps(chosen_sample, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    peak_vram_all = max(
        float(p2a["peak_vram_gb"]),
        float(p2b["peak_vram_gb"]),
        float(p2c["peak_vram_gb"]),
        float(json.loads((CACHE_DIR / "modeC_qwen_zs.json").read_text(encoding="utf-8"))["peak_vram_gb"]),
        float(json.loads((CACHE_DIR / "modeD_native_qwen.json").read_text(encoding="utf-8"))["peak_vram_gb"]),
        float(p4c["peak_vram_gb"]),
        float(p4d["peak_vram_gb"]),
    )

    summary = {
        "title": "AI-Lang 2.3.0-alpha: LDPC-Spectral 2D Grid, Masked-Grid Denoising OPLoRA & XOR Delta Wire",
        "peak_vram_all_phases_gb": peak_vram_all,
        "vram_le_10gb": bool(peak_vram_all <= 10.0),
        "zero_leakage_audit": p2a["corpus_audit"],
        "calibrations_disjoint_val190": {
            "modeD_controlled": cal_ctrl,
            "modeD_native": cal_nat,
        },
        "weighted_3domain_acc": {
            "modeA_full_trace": _w3({d: mA_sum[d]["acc"] for d in ("gsm8k", "math500", "v1_p3_mix")}),
            "modeB_v22_truncate": float(v22_summary["macro_math_summary"]["v2_2_macro_acc"]),
            "modeC_2d_zeroshot": _w3({d: mC_sum[d]["acc"] for d in ("gsm8k", "math500", "v1_p3_mix")}),
            "modeD_native_oplora": _w3({d: mDn_sum[d]["acc"] for d in ("gsm8k", "math500", "v1_p3_mix")}),
            "modeD_controlled_oplora": _w3({d: mDc_sum[d]["acc"] for d in ("gsm8k", "math500", "v1_p3_mix")}),
            "textmas_reference": float(v22_summary["macro_math_summary"]["textmas_macro_acc"]),
        },
        "modes_per_domain": {
            "modeA_full_trace": mA_sum,
            "modeB_v22_truncate": mB_sum,
            "modeC_2d_zeroshot": mC_sum,
            "modeD_native_oplora": mDn_sum,
            "modeD_controlled_oplora": mDc_sum,
        },
        "repair_incomplete_comparison": {
            d: {
                "modeA_count": mA_sum[d]["incomplete_count"],
                "modeB_v22_count": mB_sum[d]["incomplete_count"],
                "modeD_ctrl_count": mDc_sum[d]["incomplete_count"],
                "modeD_nat_count": mDn_sum[d]["incomplete_count"],
            }
            for d in ("gsm8k", "math500", "v1_p3_mix", "svamp_ood")
        },
        "task1b_relay_120": {
            "modeD_native_causal_audit": p4d["task1b_relay_causal_audit_native"],
            "modeD_controlled_stub_note": "Frozen test_gemma_v22.json stored pre-refresh relay stubs without full ledgers; native 2D audit measures end-to-end 120/120 relay directly.",
            "v22_causal_audit_ref": v22_summary["causal_audit_task1b_relay"],
        },
        "wire_compression_3domain": {
            "per_domain": wire_cmp,
            "weighted_avg_textmas_bytes": avg_tm_3d,
            "weighted_avg_v22_1d_bytes": avg_v22_3d,
            "weighted_avg_v23_ctrl_frame_bytes": avg_ctrl_frame_3d,
            "weighted_avg_v23_ctrl_xor_delta_bytes": avg_ctrl_delta_3d,
            "v23_ctrl_xor_cut_vs_textmas": float(avg_tm_3d / max(0.01, avg_ctrl_delta_3d)),
            "v23_ctrl_xor_cut_vs_v22_1d": float(avg_v22_3d / max(0.01, avg_ctrl_delta_3d)),
        },
        "channel_noise_resilience": {
            "controlled_real_grids": noise_ctrl,
            "native_real_grids": noise_nat,
        },
        "firewall_60": firewall,
        "training_audits": {
            "phase2a_qwen": {
                "max_rho_k": p2a["oplora_final_audit"]["max_rho_k"],
                "deltas_vs_base": p2a["deltas_vs_base"],
                "peak_vram_gb": p2a["peak_vram_gb"],
            },
            "phase2b_gemma": {
                "max_rho_k": p2b["oplora_final_audit"]["max_rho_k"],
                "native_nonforgetting": p2b.get("native_template_nonforgetting", {}),
                "peak_vram_gb": p2b["peak_vram_gb"],
            },
            "phase2c_hsrm": p2c,
        },
    }
    eval_path = RESULTS_DIR / "v2_3_0_alpha_eval.json"
    eval_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase 4E] Saved {eval_path}", flush=True)
    print(json.dumps(summary["weighted_3domain_acc"], indent=2))
    return summary


def refresh_math_r2_576(vram_limit_gb: float = 10.0) -> dict[str, Any]:
    """Equal-budget (576 tokens, matching v2.2) refresh for MATH-500 R2 items that hit 448-token cap."""
    p4c_path = CACHE_DIR / "phase4c_gemma_base.json"
    p4c = json.loads(p4c_path.read_text(encoding="utf-8"))
    splits = {
        "val_ctrl": (json.loads(Path("v2_2_ecc_hsrm/cache/val_qwen_ecc.json").read_text(encoding="utf-8"))["val_records"], True),
        "val_nat": (json.loads((CACHE_DIR / "qwen_v23_val_rollouts.json").read_text(encoding="utf-8"))["records"], False),
        "test_ctrl": (json.loads(Path("v2_2_ecc_hsrm/cache/test_gemma_v22.json").read_text(encoding="utf-8"))["records"], True),
        "test_nat": (json.loads((CACHE_DIR / "modeD_native_qwen.json").read_text(encoding="utf-8"))["records"], False),
    }

    print("[Refresh MATH-500 R2 @ 576 tok] Loading Base Gemma-4...", flush=True)
    model, tok = load_gemma4_text_4bit(model_id=GEMMA_MODEL_ID, gradient_checkpointing=False, offload_ple_to_cpu=True)
    vram_load = check_vram_guard(vram_limit_gb, context="refresh_r2_loaded")

    keys: list[tuple[str, int]] = []
    prompts: list[str] = []
    for stag, (recs, is_lifted) in splits.items():
        r2_s = p4c["modeD_r2"][stag]
        for i, rec in enumerate(recs):
            if rec.get("domain") != "math500":
                continue
            prev = r2_s.get(str(i))
            if prev is not None and bool(prev.get("complete", False)):
                continue
            # Queue all incomplete MATH-500 items + any missing ctrl MATH-500 items with non-zero syndrome or p<0.88
            if is_lifted:
                g0, s0 = lift_v22_record_to_grid2d(rec)
            else:
                g0, _ = parse_grid_2d(rec["qwen_raw"])
                s0 = compute_syndrome(g0, query=rec["query"], task_type=rec["task_type"]) if g0 is not None else None
            p_h = float(rec.get("hsrm_prob", 0.5))
            if prev is not None or g0 is None or s0 is None or (not s0.is_zero_syndrome) or p_h < 0.88:
                up = build_r2_guided_prompt(rec["query"], g0, s0)
                keys.append((stag, i))
                prompts.append(format_gemma4_chat(tok, SYS_GEMMA_R2_GUIDED, up))

    print(f"[Refresh MATH-500 R2] Re-running {len(prompts)} incomplete/new items at max_new_tokens=576...", flush=True)
    outs, vR = _generate_gemma_batch(model, tok, prompts, max_new_tokens=576, batch_size=8, stop_on_ans_tag=True, tag="r2_576") if prompts else ([], 0.0)
    for (stag, idx), o in zip(keys, outs):
        ans, comp = extract_ans_tag_or_fallback(o["raw"])
        p4c["modeD_r2"][stag][str(idx)] = {"ans": ans, "complete": comp, "raw": o["raw"], "ms": o["ms"], "tokens": o["tokens"]}
    p4c["peak_vram_gb"] = float(max(p4c["peak_vram_gb"], vram_load, vR))
    p4c_path.write_text(json.dumps(p4c, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Refresh MATH-500 R2] Updated {p4c_path} (VRAM {p4c['peak_vram_gb']:.2f} GB)", flush=True)

    del model, tok
    gc.collect()
    clear_cuda_cache()
    return p4c


def main() -> None:
    parser = argparse.ArgumentParser(description="AI-Lang 2.3.0-alpha 4-Way Sequential Evaluation")
    parser.add_argument("--phase", choices=("4a", "4b", "4c", "4d", "4e", "refresh_math_r2", "all"), default="all")
    parser.add_argument("--vram-limit-gb", type=float, default=10.0)
    args = parser.parse_args()

    seed_everything(20263)
    if args.phase in ("4a", "all"):
        phase_4a_qwen_zs(vram_limit_gb=args.vram_limit_gb)
    if args.phase in ("4b", "all"):
        phase_4b_qwen_native(vram_limit_gb=args.vram_limit_gb)
    if args.phase in ("4c", "all"):
        phase_4c_gemma_base(vram_limit_gb=args.vram_limit_gb)
    if args.phase == "refresh_math_r2":
        refresh_math_r2_576(vram_limit_gb=args.vram_limit_gb)
    if args.phase in ("4d", "all"):
        phase_4d_gemma_oplora(vram_limit_gb=args.vram_limit_gb)
    if args.phase in ("4e", "refresh_math_r2", "all"):
        phase_4e_aggregate()


if __name__ == "__main__":
    main()

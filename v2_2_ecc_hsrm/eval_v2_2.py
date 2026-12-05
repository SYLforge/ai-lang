"""Sequential 4-bit NF4 evaluation pipeline for AI-Lang 2.2 (Val ECC/Gemma -> Calibrate -> Test -> Aggregate)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import time
from dataclasses import asdict

import numpy as np
import torch
from transformers import LogitsProcessorList

from ai_lang.eval.tasks import CommExample
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_1_interagent.gemma_overlay import format_gemma4_chat, get_gemma4_eos_ids
from v2_1_interagent.protocol import (
    AILangPacketV21,
    DiscretePacketFirewall,
    GEMMA4_DIALECT,
    build_injection_benchmark,
    intervene_packets,
    packet_bit_and_byte_stats,
)
from v2_1_interagent.v2_1_1_eval import (
    _load_frozen_gemma_v211,
    _run_gemma_relay_prefix,
    _run_gemma_stage2_subset,
    _run_gemma_stage3b_diff_arb_subset,
)
from v2_1_interagent.v2_1_1_gate_and_arb import (
    StopAfterAnswerProcessor,
    clean_answer_text,
    compute_agent_confidence,
    verify_packet_sympy_chained,
)
from v2_2_ecc_hsrm.data_and_audit import build_all_forbidden_eval_hashes, load_svamp_ood_eval
from v2_2_ecc_hsrm.evidentiality_and_ecc import (
    EvidentialityResult,
    SYS_CHK_BWD_V22,
    SYS_TRUNC_REPAIR_V22,
    TaggedStep,
    build_chk_bwd_prompt,
    build_full_repair_ablation_prompt,
    build_truncate_repair_prompt,
    calibrate_v2_2_policy,
    parse_chk_bwd_syndrome,
    resolve_v2_2_decision,
    tag_packet_evidentiality,
)
from v2_2_ecc_hsrm.hsrm import load_hsrm_ensemble, score_hsrm_ensemble
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids, run_qwen_rollouts_with_hsrm
from v2_hangul.data import _extract_balanced_boxed, get_frozen_eval_suites, verify_answer
from v2_hangul.infer import AILangReasoner


CACHE_DIR = Path("v2_2_ecc_hsrm/cache")
CKPT_DIR = Path("v2_2_ecc_hsrm/checkpoints")
RESULTS_DIR = Path("results/v2_2_ecc_hsrm")
V211_RESULT_PATH = Path("results/v2_1_interagent/v2_1_1_selective_collab.json")
GEMMA_CKPT_DIR = Path("v2_1_interagent/checkpoints/Gemma4_E4B_AILang_v2_1")
GEMMA_SVD_CACHE = Path("v2_1_interagent/cache/gemma4_oplora_uv_k16.pt")


def _extract_answer_from_repair(raw_txt: str) -> tuple[str, bool]:
    txt = (raw_txt or "").strip()
    m = re.findall(r"(?:Final Answer|Answer)\s*[:：]\s*([^\n]+)", txt, flags=re.IGNORECASE)
    if m:
        val = clean_answer_text(m[-1])
        if val:
            return val, True
    boxed = _extract_balanced_boxed(txt)
    if boxed:
        val = clean_answer_text(boxed)
        if val:
            return val, True
    return "", False


def _lookup_domain_thresholds(locked_map: dict[str, dict[str, float]], dom: str) -> tuple[float, float]:
    alias = "vr" if dom == "v1_p3_mix" else ("gsm8k" if dom == "svamp_ood" else dom)
    th = locked_map.get(alias, locked_map.get("gsm8k", {"tau_low": 0.40, "tau_high": 0.78}))
    return float(th["tau_low"]), float(th["tau_high"])


def _evid_from_record(rec: dict[str, Any]) -> EvidentialityResult:
    ed = rec["evidentiality"]
    steps = [
        TaggedStep(
            index=int(st["index"]),
            raw_payload=str(st["raw_payload"]),
            tag=st["tag"],
            sympy_status=str(st["sympy_status"]),
            reason=str(st["reason"]),
        )
        for st in ed["tagged_steps"]
    ]
    return EvidentialityResult(
        tagged_steps=steps,
        earliest_hyp_idx=ed["earliest_hyp_idx"],
        truncate_keep_len=int(ed["truncate_keep_len"]),
        n_giv=int(ed["n_giv"]),
        n_der=int(ed["n_der"]),
        n_hyp=int(ed["n_hyp"]),
        sympy_ok=int(ed["sympy_ok"]),
        sympy_fail=int(ed["sympy_fail"]),
        answer_consistency=float(ed["answer_consistency"]),
        is_pure_state_trace=bool(rec.get("is_pure_state_trace", False)),
    )


def run_qwen_chk_bwd_subset(
    reasoner: AILangReasoner,
    records: list[dict[str, Any]],
    indices: list[int],
    batch_size: int = 8,
    max_new_tokens: int = 40,
    vram_limit_gb: float = 10.0,
) -> tuple[dict[int, dict[str, Any]], float]:
    """Run compact ECC backward-substitution parity check (<CHK_BWD>) on selected indices."""
    if not indices:
        return {}, 0.0

    tok = reasoner.tokenizer
    tok.padding_side = "left"
    eos_ids = get_qwen_eos_ids(tok)
    primary_eos = int(tok.eos_token_id if tok.eos_token_id is not None else next(iter(eos_ids)))
    eos_list = sorted(eos_ids)
    suppress = list(range(reasoner.start_id, reasoner.end_id))

    prompts_map = {}
    for idx in indices:
        rec = records[idx]
        pkt = AILangPacketV21.from_dict(rec["packet"])
        user_txt = build_chk_bwd_prompt(rec["query"], rec["qwen_ans"], pkt)
        prompts_map[idx] = reasoner._format_chat(user_txt, SYS_CHK_BWD_V22)

    order = sorted(indices, key=lambda idx: len(prompts_map[idx]))
    out_map: dict[int, dict[str, Any]] = {}
    peak_vram = 0.0

    reasoner.model.eval()
    with reasoner.model.disable_adapter():
        for start in range(0, len(order), batch_size):
            b_idxs = order[start : start + batch_size]
            b_prompts = [prompts_map[i] for i in b_idxs]
            enc = tok(b_prompts, return_tensors="pt", padding=True).to("cuda")
            prompt_len = int(enc["input_ids"].shape[1])

            _reset_stale_rope_deltas(reasoner.model)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = reasoner.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=reasoner.pad_id,
                    eos_token_id=eos_list,
                    suppress_tokens=suppress,
                    use_cache=True,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            batch_ms = (time.perf_counter() - t0) * 1000.0

            seqs = []
            lens = []
            for bi in range(len(b_idxs)):
                seq = []
                for tid in out[bi, prompt_len:].tolist():
                    seq.append(int(tid))
                    if tid in eos_ids:
                        break
                seqs.append(seq)
                lens.append(max(1, len(seq)))
            sum_l = max(1, sum(lens))

            for bi, orig_idx in enumerate(b_idxs):
                txt = tok.decode(seqs[bi], skip_special_tokens=True).strip()
                syn, reason = parse_chk_bwd_syndrome(txt)
                out_map[orig_idx] = {
                    "chk_bwd_syndrome": int(syn),
                    "chk_bwd_reason": reason,
                    "chk_bwd_raw": txt,
                    "chk_bwd_ms": float(batch_ms * (lens[bi] / sum_l)),
                    "chk_bwd_tokens": int(len(seqs[bi])),
                }
            peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"chk_bwd_{start}"))

    return out_map, float(peak_vram)


def run_gemma_repair_subset(
    model: Any,
    tok: Any,
    records: list[dict[str, Any]],
    indices: list[int],
    mode: str = "truncate",
    batch_size: int = 8,
    max_new_tokens: int = 160,
    vram_limit_gb: float = 10.0,
) -> tuple[dict[int, dict[str, Any]], float]:
    """Run Gemma-4 Base (disable_adapter) surgical Truncate-and-Repair or Full-Trace Repair ablation."""
    if not indices:
        return {}, 0.0

    tok.padding_side = "left"
    eos_ids = set(get_gemma4_eos_ids(tok))
    eos_list = sorted(eos_ids)
    primary_eos = eos_list[0]
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else primary_eos)
    suppress = list(GEMMA4_DIALECT.all_reserved_ids)

    prompts_map: dict[int, str] = {}
    for idx in indices:
        rec = records[idx]
        if mode == "truncate":
            evid = _evid_from_record(rec)
            user_txt = build_truncate_repair_prompt(
                rec["query"],
                evid,
                qwen_ans=rec["qwen_ans"],
                syndrome_reason=str(rec.get("chk_bwd_reason", "")),
            )
        elif mode == "full_trace":
            pkt = AILangPacketV21.from_dict(rec["packet"])
            user_txt = build_full_repair_ablation_prompt(rec["query"], pkt, qwen_ans=rec["qwen_ans"])
        else:
            raise ValueError(f"Unsupported repair mode: {mode}")
        prompts_map[idx] = format_gemma4_chat(tok, SYS_TRUNC_REPAIR_V22, user_txt)

    non_math_order = sorted((i for i in indices if records[i]["domain"] != "math500"), key=lambda idx: len(prompts_map[idx]))
    math_order = sorted((i for i in indices if records[i]["domain"] == "math500"), key=lambda idx: len(prompts_map[idx]))
    batches: list[tuple[list[int], int]] = []
    for start in range(0, len(non_math_order), batch_size):
        batches.append((non_math_order[start : start + batch_size], max(256, max_new_tokens)))
    for start in range(0, len(math_order), batch_size):
        batches.append((math_order[start : start + batch_size], 576))

    out_map: dict[int, dict[str, Any]] = {}
    peak_vram = 0.0
    done = 0

    model.eval()
    with model.disable_adapter():
        for b_idx, (b_idxs, batch_max_new) in enumerate(batches):
            b_prompts = [prompts_map[i] for i in b_idxs]
            enc = tok(
                b_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=768,
                add_special_tokens=False,
            ).to("cuda")
            prompt_len = int(enc["input_ids"].shape[1])
            stop_proc = StopAfterAnswerProcessor(tok, prompt_len, primary_eos)

            _reset_stale_rope_deltas(model)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = model.generate(
                    **enc,
                    max_new_tokens=batch_max_new,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_list,
                    suppress_tokens=suppress,
                    logits_processor=LogitsProcessorList([stop_proc]),
                    use_cache=True,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            batch_ms = (time.perf_counter() - t0) * 1000.0

            seqs = []
            lens = []
            for bi in range(len(b_idxs)):
                seq = []
                for tid in out[bi, prompt_len:].tolist():
                    if tid in eos_ids or tid == pad_id:
                        break
                    seq.append(int(tid))
                seqs.append(seq)
                lens.append(max(1, len(seq)))
            sum_l = max(1, sum(lens))

            for bi, orig_idx in enumerate(b_idxs):
                raw_txt = tok.decode(seqs[bi], skip_special_tokens=True).strip()
                ans_clean, is_complete = _extract_answer_from_repair(raw_txt)
                out_map[orig_idx] = {
                    "ans": ans_clean,
                    "complete": bool(is_complete),
                    "raw": raw_txt,
                    "ms": float(batch_ms * (lens[bi] / sum_l)),
                    "tokens": int(len(seqs[bi])),
                }
            done += len(b_idxs)
            vram_now = check_vram_guard(vram_limit_gb, context=f"gemma_rep_{mode}_{b_idx}")
            peak_vram = max(peak_vram, vram_now)
            if (b_idx % 4 == 0) or (done >= len(indices)):
                print(f"[gemma_rep:{mode}] {done}/{len(indices)} vram={vram_now:.2f}GB", flush=True)

    return out_map, float(peak_vram)


def _to_v211_q_items(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for rec in records:
        pkt = AILangPacketV21.from_dict(rec["packet"])
        sym = verify_packet_sympy_chained(pkt, rec["qwen_ans"])
        items.append(
            {
                "example_id": rec["example_id"],
                "receiver_query": rec["query"],
                "answer": rec["gold"],
                "task_type": rec["task_type"],
                "ans": rec["qwen_ans"],
                "ok": bool(rec["qwen_correct"]),
                "packet": rec["packet"],
                "sym": sym,
                "z_tokens": int(rec["z_tokens"]),
                "total_gen_tokens": int(rec["total_gen_tokens"]),
                "wire_bytes": int(rec["wire_bytes"]),
                "wire_tokens": int(rec["wire_tokens"]),
                "qwen_ms": float(rec["qwen_ms"]),
            }
        )
    return items


def _run_gemma_s2_grouped(
    model: Any,
    tok: Any,
    records: list[dict[str, Any]],
    indices: list[int],
    batch_size: int = 8,
    vram_limit_gb: float = 10.0,
) -> tuple[dict[int, dict[str, Any]], float]:
    """Run Stage 2 independent Gemma <Z> grouped by domain for budget accuracy."""
    if not indices:
        return {}, 0.0
    q_items = _to_v211_q_items(records)
    by_dom: dict[str, list[int]] = {}
    for idx in indices:
        by_dom.setdefault(str(records[idx]["domain"]), []).append(idx)

    g_all: dict[int, dict[str, Any]] = {}
    peak_vram = 0.0
    for dom, dom_idxs in by_dom.items():
        s2_dom = "v1_p3_mix" if dom == "vr" else ("gsm8k" if dom == "svamp_ood" else dom)
        g_map, wall_ms = _run_gemma_stage2_subset(model, tok, s2_dom, q_items, dom_idxs, batch_size=batch_size)
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"gemma_s2_{dom}"))
        sum_toks = max(1, sum(int(g_map[i].get("total_tokens", 1)) for i in g_map))
        for i, gr in g_map.items():
            pkt = AILangPacketV21.from_dict(gr["packet"])
            sym = verify_packet_sympy_chained(pkt, gr["ans"])
            g_sym_fail = int(sym.get("sympy_fail", 0))
            gr_tok = max(1, int(gr.get("total_tokens", 1)))
            g_all[i] = {
                "gemma_s2_ans": clean_answer_text(str(gr["ans"])),
                "gemma_s2_raw": str(gr["ans"]),
                "gemma_s2_ok": bool(gr["ok"]),
                "gemma_s2_sympy_fail": g_sym_fail,
                "gemma_s2_ms": float(wall_ms * (gr_tok / sum_toks)),
                "gemma_s2_wire_tokens": int(gr.get("z_tokens", 0)),
                "gemma_s2_packed_bytes": int(gr.get("wire_bytes", 0)),
                "gemma_s2_total_tokens": gr_tok,
                "gemma_s2_packet": gr["packet"],
                "gemma_s2_sym": sym,
            }
    return g_all, float(peak_vram)


def phase_val_ecc(batch_size: int = 8, vram_limit_gb: float = 10.0) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rollouts = torch.load(CACHE_DIR / "hsrm_rollouts.pt", map_location="cpu", weights_only=False)
    val_records = rollouts["val_records"]
    val_states = rollouts["val_states"]
    val_scalars = rollouts["val_scalars"]

    probes, _ = load_hsrm_ensemble(str(CKPT_DIR / "hsrm_probe.pt"), device="cuda")
    hsrm_probs = score_hsrm_ensemble(probes, val_states, val_scalars, device="cuda")
    for rec, p in zip(val_records, hsrm_probs):
        rec["hsrm_prob"] = float(p)
        rec["sympy_fail"] = int(rec["evidentiality"]["sympy_fail"])

    reasoner = AILangReasoner.from_pretrained("release/hf_adapter", load_in_4bit=True, device="cuda")
    vram_q = check_vram_guard(vram_limit_gb, context="val_ecc_qwen")
    chk_map, vram_chk = run_qwen_chk_bwd_subset(
        reasoner,
        val_records,
        list(range(len(val_records))),
        batch_size=batch_size,
        vram_limit_gb=vram_limit_gb,
    )
    del reasoner
    clear_cuda_cache()

    for idx, ch in chk_map.items():
        val_records[idx].update(ch)

    out_path = CACHE_DIR / "val_qwen_ecc.json"
    out_path.write_text(
        json.dumps(
            {
                "val_records": val_records,
                "peak_vram_gb": float(max(vram_q, vram_chk)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Phase 2A val_ecc] Saved {out_path} ({len(val_records)} val items)", flush=True)


def _refresh_record_evidentiality(rec: dict[str, Any]) -> None:
    pkt = AILangPacketV21.from_dict(rec["packet"])
    evid = tag_packet_evidentiality(pkt, rec["query"], ans_str=rec["qwen_ans"])
    rec["is_pure_state_trace"] = bool(evid.is_pure_state_trace)
    rec["sympy_fail"] = int(evid.sympy_fail)
    rec["evidentiality"] = {
        "earliest_hyp_idx": evid.earliest_hyp_idx,
        "truncate_keep_len": evid.truncate_keep_len,
        "n_giv": evid.n_giv,
        "n_der": evid.n_der,
        "n_hyp": evid.n_hyp,
        "sympy_ok": evid.sympy_ok,
        "sympy_fail": evid.sympy_fail,
        "answer_consistency": evid.answer_consistency,
        "tagged_steps": [asdict(st) for st in evid.tagged_steps],
    }


def phase_val_gemma(batch_size: int = 8, vram_limit_gb: float = 10.0) -> None:
    prev_val_path = CACHE_DIR / "val_gemma_all.json"
    data = json.loads((CACHE_DIR / "val_qwen_ecc.json").read_text(encoding="utf-8"))
    val_records = data["val_records"]

    # Refresh Evidentiality + re-score HSRM probabilities using updated hsrm_rollouts.pt & hsrm_probe.pt
    roll = torch.load(CACHE_DIR / "hsrm_rollouts.pt", map_location="cpu", weights_only=False)
    probes, _ = load_hsrm_ensemble(str(CKPT_DIR / "hsrm_probe.pt"), device="cuda")
    hsrm_probs = score_hsrm_ensemble(probes, roll["val_states"], roll["val_scalars"], device="cuda")
    for cur, prob in zip(val_records, hsrm_probs):
        cur["hsrm_prob"] = float(prob)
        _refresh_record_evidentiality(cur)

    model, tok = _load_frozen_gemma_v211(GEMMA_CKPT_DIR, GEMMA_SVD_CACHE, offload_ple_to_cpu=False)
    vram_g = check_vram_guard(vram_limit_gb, context="val_gemma_load")

    # Reuse Stage 2 outputs if already computed in val_gemma_all.json
    if prev_val_path.exists():
        prev_recs = json.loads(prev_val_path.read_text(encoding="utf-8")).get("val_records", [])
        if len(prev_recs) == len(val_records) and all("gemma_s2_ans" in pr for pr in prev_recs):
            for cur, pr in zip(val_records, prev_recs):
                for k in (
                    "gemma_s2_ans", "gemma_s2_raw", "gemma_s2_ok", "gemma_s2_sympy_fail",
                    "gemma_s2_ms", "gemma_s2_wire_tokens", "gemma_s2_packed_bytes",
                    "gemma_s2_total_tokens", "gemma_s2_packet", "gemma_s2_sym",
                ):
                    cur[k] = pr[k]
            vram_s2 = vram_g
            print("[Phase 2B val_gemma] Reused existing Stage 2 outputs across 190 Val items.", flush=True)
        else:
            s2_map, vram_s2 = _run_gemma_s2_grouped(model, tok, val_records, list(range(len(val_records))), batch_size=batch_size, vram_limit_gb=vram_limit_gb)
            for idx, gr in s2_map.items():
                val_records[idx].update(gr)
    else:
        s2_map, vram_s2 = _run_gemma_s2_grouped(model, tok, val_records, list(range(len(val_records))), batch_size=batch_size, vram_limit_gb=vram_limit_gb)
        for idx, gr in s2_map.items():
            val_records[idx].update(gr)

    # Run BOTH Evidentiality Truncate-and-Repair and Full-Trace Repair on non-pure-state Val items (<0.90; skip 100%-acc task1b >=0.70)
    rep_idxs = [
        i
        for i, r in enumerate(val_records)
        if not bool(r.get("is_pure_state_trace", False))
        and float(r["hsrm_prob"]) < 0.90
        and (r["domain"] != "task1b_solve" or float(r["hsrm_prob"]) < 0.70)
    ]
    trunc_map, vram_tr = run_gemma_repair_subset(
        model, tok, val_records, rep_idxs, mode="truncate", batch_size=batch_size, vram_limit_gb=vram_limit_gb
    )
    full_map, vram_fl = run_gemma_repair_subset(
        model, tok, val_records, rep_idxs, mode="full_trace", batch_size=batch_size, vram_limit_gb=vram_limit_gb
    )

    del model
    clear_cuda_cache()

    trunc_complete_cnt = 0
    for idx in rep_idxs:
        val_records[idx]["gemma_trunc_ans"] = trunc_map[idx]["ans"]
        val_records[idx]["gemma_trunc_complete"] = bool(trunc_map[idx]["complete"])
        val_records[idx]["gemma_trunc_raw"] = trunc_map[idx]["raw"]
        val_records[idx]["gemma_trunc_ms"] = trunc_map[idx]["ms"]
        val_records[idx]["gemma_trunc_tokens"] = trunc_map[idx]["tokens"]
        val_records[idx]["gemma_full_rep_ans"] = full_map[idx]["ans"]
        val_records[idx]["gemma_full_rep_complete"] = bool(full_map[idx]["complete"])
        val_records[idx]["gemma_full_rep_raw"] = full_map[idx]["raw"]
        val_records[idx]["gemma_full_rep_ms"] = full_map[idx]["ms"]
        val_records[idx]["gemma_full_rep_tokens"] = full_map[idx]["tokens"]
        if trunc_map[idx]["complete"]:
            trunc_complete_cnt += 1

    prev_val_path.write_text(
        json.dumps(
            {
                "val_records": val_records,
                "disagree_count": len(rep_idxs),
                "trunc_complete_rate": float(trunc_complete_cnt / max(1, len(rep_idxs))),
                "peak_vram_gb": float(max(data["peak_vram_gb"], vram_g, vram_s2, vram_tr, vram_fl)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[Phase 2B val_gemma] Saved {prev_val_path} (repaired={len(rep_idxs)}, "
        f"complete={trunc_complete_cnt}/{len(rep_idxs)}={trunc_complete_cnt/max(1,len(rep_idxs))*100:.1f}%)",
        flush=True,
    )


def phase_calibrate() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    v211 = json.loads(V211_RESULT_PATH.read_text(encoding="utf-8"))
    tm = v211["vs_textmas_summary"]
    tm_latency_map = {
        "gsm8k": float(tm["gsm8k"]["textmas_e2e_ms"]),
        "math500": float(tm["math500"]["textmas_e2e_ms"]),
        "vr": float(tm["v1_p3_mix"]["textmas_e2e_ms"]),
        "task1b_solve": float(tm["task1b_solve"]["textmas_e2e_ms"]),
    }

    vg = json.loads((CACHE_DIR / "val_gemma_all.json").read_text(encoding="utf-8"))
    val_records = vg["val_records"]
    for rec in val_records:
        rec["textmas_ms"] = tm_latency_map.get(str(rec["domain"]), 2800.0)

    cal = calibrate_v2_2_policy(val_records, target_speedup=2.60)
    cal["disagree_count"] = vg["disagree_count"]
    cal["trunc_complete_rate"] = vg.get("trunc_complete_rate", 1.0)
    cal["val_count"] = len(val_records)
    cal["peak_vram_gb"] = vg["peak_vram_gb"]

    out_path = RESULTS_DIR / "v2_2_val_calibration.json"
    out_path.write_text(json.dumps(cal, indent=2), encoding="utf-8")
    bp = cal["best_policy"]
    abl = cal["val_ablation_evidentiality_vs_full"]
    print(
        f"[Phase 2C Calibrate] thresholds={cal['locked_domain_thresholds']} | "
        f"Val Macro={bp['macro_math_acc']*100:.1f}%, Task1B={bp['task1b_acc']*100:.1f}%, "
        f"Speedup={bp['speedup_vs_textmas']:.2f}x | Evid vs Full delta={abl['macro_gain_evid_vs_full_pp']:+.2f}pp",
        flush=True,
    )
    return cal


def phase_test_qwen(batch_size: int = 8, vram_limit_gb: float = 10.0) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cal = json.loads((RESULTS_DIR / "v2_2_val_calibration.json").read_text(encoding="utf-8"))
    locked_map = cal["locked_domain_thresholds"]

    v211 = json.loads(V211_RESULT_PATH.read_text(encoding="utf-8"))
    tau_211_gsm = float(v211["locked_calibration"]["locked_domain_tau_conf"]["gsm8k"])

    hsrm_rep = json.loads((RESULTS_DIR / "hsrm_training_report.json").read_text(encoding="utf-8"))
    assert hsrm_rep["audit"]["train_eval_overlaps"] == 0
    assert hsrm_rep["audit"]["val_test_overlaps"] == 0

    frozen = get_frozen_eval_suites()
    svamp = load_svamp_ood_eval(max_samples=100, seed=42)
    suite_map: dict[str, list[CommExample]] = {
        "gsm8k": frozen["gsm8k"],
        "math500": frozen["math500"],
        "v1_p3_mix": frozen["v1_p3_mix"],
        "task1b_solve": frozen["task1b_solve"],
        "task1b_relay": frozen["task1b_relay"],
        "svamp_ood": svamp,
    }

    # Double-check zero overlap with Disjoint Val
    forb = build_all_forbidden_eval_hashes(val_seed=20261, svamp_seed=42)
    assert forb["counts"]["val_test_overlaps"] == 0

    all_examples: list[CommExample] = []
    all_doms: list[str] = []
    for dom in ("gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay", "svamp_ood"):
        for ex in suite_map[dom]:
            all_examples.append(ex)
            all_doms.append(dom)

    reasoner = AILangReasoner.from_pretrained("release/hf_adapter", load_in_4bit=True, device="cuda")
    vram_load = check_vram_guard(vram_limit_gb, context="test_qwen_load")
    roll = run_qwen_rollouts_with_hsrm(
        reasoner,
        all_examples,
        all_doms,
        batch_size=batch_size,
        vram_limit_gb=vram_limit_gb,
        tag="test_qwen",
        checkpoint_path=CACHE_DIR / "partial_test_qwen.pt",
    )

    records = roll["records"]
    for i, rec in enumerate(records):
        _refresh_record_evidentiality(rec)
        ev = rec["evidentiality"]
        n_st = len(AILangPacketV21.from_dict(rec["packet"]).reg_payloads())
        tot_sym = max(1, int(ev["sympy_ok"]) + int(ev["sympy_fail"]))
        roll["scalars"][i, 15] = float(ev["sympy_ok"] / tot_sym) if (ev["sympy_ok"] + ev["sympy_fail"]) > 0 else 0.0
        roll["scalars"][i, 16] = float(ev["sympy_fail"] / tot_sym) if (ev["sympy_ok"] + ev["sympy_fail"]) > 0 else 0.0
        roll["scalars"][i, 17] = float(ev["answer_consistency"])
        roll["scalars"][i, 22] = float(ev["n_hyp"] / max(1, n_st)) if n_st > 0 else 1.0

    probes, _ = load_hsrm_ensemble(str(CKPT_DIR / "hsrm_probe.pt"), device="cuda")
    hsrm_probs = score_hsrm_ensemble(probes, roll["states"], roll["scalars"], device="cuda")

    for i, (rec, prob) in enumerate(zip(records, hsrm_probs)):
        rec["hsrm_prob"] = float(prob)
        rec["sympy_fail"] = int(rec["evidentiality"]["sympy_fail"])
        if rec["domain"] == "svamp_ood":
            pkt = AILangPacketV21.from_dict(rec["packet"])
            sym = verify_packet_sympy_chained(pkt, rec["qwen_ans"])
            ans_lp = float(roll["scalars"][i, 0].item())
            z_lp = float(roll["scalars"][i, 7].item())
            zt = int(rec["z_tokens"])
            at = int(rec["ans_tokens"])
            p_ans = float(math.exp(max(-20.0, min(0.0, ans_lp))))
            p_mean = float(math.exp(max(-20.0, min(0.0, (zt * z_lp + at * ans_lp) / max(1, zt + at)))))
            conf_211 = compute_agent_confidence(
                sym=sym,
                p_mean=p_mean,
                p_ans=p_ans,
                valid_delims=bool(pkt.has_valid_delimiters),
                truncated=(not bool(rec["qwen_ans"])),
                z_tokens=zt,
                budget=160,
            )
            rec["v211_conf"] = float(conf_211)
            rec["v211_fast_path"] = bool(conf_211 >= tau_211_gsm)
            rec["v211_sym"] = sym

    # Zone 2: run <CHK_BWD> ONLY on uncertainty band [tau_low, tau_high) with det_ok
    chk_indices = []
    for i, r in enumerate(records):
        if r["domain"] == "task1b_relay":
            continue
        t_low, t_high = _lookup_domain_thresholds(locked_map, r["domain"])
        if r["det_parity_ok"] and (t_low <= r["hsrm_prob"] < t_high):
            chk_indices.append(i)

    chk_map, vram_chk = run_qwen_chk_bwd_subset(
        reasoner, records, chk_indices, batch_size=batch_size, vram_limit_gb=vram_limit_gb
    )
    for idx, ch in chk_map.items():
        records[idx].update(ch)

    del reasoner
    clear_cuda_cache()

    esc_indices = []
    for i, r in enumerate(records):
        if r["domain"] == "task1b_relay":
            continue
        t_low, t_high = _lookup_domain_thresholds(locked_map, r["domain"])
        dec = resolve_v2_2_decision(r, tau_low=t_low, tau_high=t_high)
        if not dec["qwen_only_done"]:
            esc_indices.append(i)

    peak_vram = max(vram_load, roll["peak_vram_gb"], vram_chk)
    out_path = CACHE_DIR / "test_qwen_v22.json"
    out_path.write_text(
        json.dumps(
            {
                "records": records,
                "chk_indices": chk_indices,
                "esc_indices": esc_indices,
                "peak_vram_gb": float(peak_vram),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[Phase 3A test_qwen] Saved {out_path} | total={len(records)}, "
        f"chk_bwd={len(chk_indices)}, escalate_to_gemma={len(esc_indices)}, peak_vram={peak_vram:.2f}GB",
        flush=True,
    )


def phase_test_gemma(batch_size: int = 8, vram_limit_gb: float = 10.0) -> None:
    tq = json.loads((CACHE_DIR / "test_qwen_v22.json").read_text(encoding="utf-8"))
    records = tq["records"]
    esc_set = set(tq["esc_indices"])

    svamp_all_idxs = [i for i, r in enumerate(records) if r["domain"] == "svamp_ood"]
    pure_state_esc = [i for i in esc_set if bool(records[i].get("is_pure_state_trace", False))]
    s2_target_idxs = sorted(set(pure_state_esc) | set(svamp_all_idxs))
    trunc_idxs = sorted(i for i in esc_set if not bool(records[i].get("is_pure_state_trace", False)))

    model, tok = _load_frozen_gemma_v211(GEMMA_CKPT_DIR, GEMMA_SVD_CACHE, offload_ple_to_cpu=False)
    vram_load = check_vram_guard(vram_limit_gb, context="test_gemma_load")

    prev_tg_path = CACHE_DIR / "test_gemma_v22.json"
    prev_tg = json.loads(prev_tg_path.read_text(encoding="utf-8")) if prev_tg_path.exists() else None
    prev_audit = prev_tg.get("causal_audit_task1b_relay", {}) if prev_tg else {}

    # 1. Task 1B Relay + 4-way causal audit (reuse if already valid clean >= 0.99 and same IDs)
    relay_idxs = [i for i, r in enumerate(records) if r["domain"] == "task1b_relay"]
    if prev_tg and float(prev_audit.get("clean", 0.0)) >= 0.99 and len(prev_tg.get("records", [])) == len(records):
        causal_audit = prev_audit
        for idx in relay_idxs:
            pr = prev_tg["records"][idx]
            records[idx]["gemma_relay_ok"] = pr["gemma_relay_ok"]
            records[idx]["gemma_relay_tokens"] = pr["gemma_relay_tokens"]
            records[idx]["gemma_relay_ms"] = pr["gemma_relay_ms"]
        vram_rel = vram_load
        print(f"[Phase 3B test_gemma] Reused Task 1B Relay + Causal Audit (clean={causal_audit['clean']*100:.1f}%).", flush=True)
    else:
        relay_items = [
            {"receiver_query": records[i]["query"], "answer": records[i]["gold"], "task_type": records[i]["task_type"]}
            for i in relay_idxs
        ]
        relay_pkts = [AILangPacketV21.from_dict(records[i]["packet"]) for i in relay_idxs]
        clean_ok, clean_ms, clean_toks = _run_gemma_relay_prefix(
            model, tok, relay_items, relay_pkts, max_new=20, batch_size=batch_size, suppress_z=False
        )
        causal_audit = {"clean": float(sum(clean_ok) / max(1, len(clean_ok)))}
        for iv_mode in ("ablation", "cross_swap", "perm_shuffle", "noise"):
            iv_pkts = intervene_packets(relay_pkts, iv_mode, seed=42)
            iv_ok, _, _ = _run_gemma_relay_prefix(
                model, tok, relay_items, iv_pkts, max_new=20, batch_size=batch_size, suppress_z=(iv_mode == "ablation")
            )
            causal_audit[iv_mode] = float(sum(iv_ok) / max(1, len(iv_ok)))
        vram_rel = check_vram_guard(vram_limit_gb, context="test_gemma_relay")

        sum_rtok = max(1, sum(clean_toks))
        for pos, idx in enumerate(relay_idxs):
            records[idx]["gemma_relay_ok"] = bool(clean_ok[pos])
            records[idx]["gemma_relay_tokens"] = int(clean_toks[pos])
            records[idx]["gemma_relay_ms"] = float(clean_ms * (clean_toks[pos] / sum_rtok))

    # 2. Stage 2 independent <Z> on pure-state escalations + all SVAMP OOD (reuse cached SVAMP/state if present)
    missing_s2 = []
    for idx in s2_target_idxs:
        if prev_tg and len(prev_tg.get("records", [])) == len(records) and "gemma_s2_ans" in prev_tg["records"][idx]:
            pr = prev_tg["records"][idx]
            for k in (
                "gemma_s2_ans", "gemma_s2_raw", "gemma_s2_ok", "gemma_s2_sympy_fail",
                "gemma_s2_ms", "gemma_s2_wire_tokens", "gemma_s2_packed_bytes",
                "gemma_s2_total_tokens", "gemma_s2_packet", "gemma_s2_sym",
            ):
                records[idx][k] = pr[k]
        else:
            missing_s2.append(idx)
    if missing_s2:
        s2_map, vram_s2 = _run_gemma_s2_grouped(
            model, tok, records, missing_s2, batch_size=batch_size, vram_limit_gb=vram_limit_gb
        )
        for idx, gr in s2_map.items():
            records[idx].update(gr)
    else:
        vram_s2 = vram_load

    # 3. 2.1.1 Stage 3b Diff-Arb on SVAMP OOD disagreements (reuse cached if present)
    if prev_tg and len(prev_tg.get("records", [])) == len(records) and any("v211_arb_ok" in prev_tg["records"][i] for i in svamp_all_idxs):
        for idx in svamp_all_idxs:
            for k in ("v211_arb_ans", "v211_arb_ok", "v211_arb_ms"):
                if k in prev_tg["records"][idx]:
                    records[idx][k] = prev_tg["records"][idx][k]
    else:
        svamp_q_items = _to_v211_q_items([records[i] for i in svamp_all_idxs])
        svamp_g_map = {
            pos: {
                "ans": records[idx]["gemma_s2_ans"],
                "ok": records[idx]["gemma_s2_ok"],
                "packet": records[idx]["gemma_s2_packet"],
                "sym": records[idx]["gemma_s2_sym"],
                "total_tokens": records[idx]["gemma_s2_total_tokens"],
                "z_tokens": records[idx]["gemma_s2_wire_tokens"],
                "wire_bytes": records[idx]["gemma_s2_packed_bytes"],
            }
            for pos, idx in enumerate(svamp_all_idxs)
        }
        svamp_disagree_pos = [
            pos
            for pos, idx in enumerate(svamp_all_idxs)
            if not records[idx]["v211_fast_path"]
            and not verify_answer(records[idx]["qwen_ans"], records[idx]["gemma_s2_ans"], "svamp_ood")
            and not (
                bool(records[idx].get("is_pure_state_trace", False))
                and bool(svamp_q_items[pos]["sym"].get("is_pure_state_trace", False))
            )
        ]
        svamp_arb_map, svamp_arb_wall_ms = _run_gemma_stage3b_diff_arb_subset(
            model, tok, "gsm8k", svamp_q_items, svamp_g_map, svamp_disagree_pos, batch_size=batch_size
        )
        sum_arb_toks = max(1, sum(int(svamp_arb_map[p].get("arb_tokens", 1)) for p in svamp_arb_map))
        for pos, ar in svamp_arb_map.items():
            idx = svamp_all_idxs[pos]
            atok = max(1, int(ar.get("arb_tokens", 1)))
            records[idx]["v211_arb_ans"] = str(ar.get("arb_ans", ""))
            records[idx]["v211_arb_ok"] = bool(ar.get("arb_ok", False))
            records[idx]["v211_arb_ms"] = float(svamp_arb_wall_ms * (atok / sum_arb_toks))

    # 4. Stage 3 Evidentiality Exact Truncate-and-Repair directly on escalated non-pure-state items
    trunc_map, vram_tr = run_gemma_repair_subset(
        model, tok, records, trunc_idxs, mode="truncate", batch_size=batch_size, vram_limit_gb=vram_limit_gb
    )
    for idx, tr in trunc_map.items():
        records[idx]["gemma_trunc_ans"] = tr["ans"]
        records[idx]["gemma_trunc_complete"] = bool(tr["complete"])
        records[idx]["gemma_trunc_raw"] = tr["raw"]
        records[idx]["gemma_trunc_ms"] = tr["ms"]
        records[idx]["gemma_trunc_tokens"] = tr["tokens"]

    del model
    clear_cuda_cache()

    peak_vram = max(float(tq["peak_vram_gb"]), vram_load, vram_rel, vram_s2, vram_tr)
    out_path = CACHE_DIR / "test_gemma_v22.json"
    out_path.write_text(
        json.dumps(
            {
                "records": records,
                "causal_audit_task1b_relay": causal_audit,
                "trunc_repair_count": len(trunc_idxs),
                "peak_vram_gb": float(peak_vram),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[Phase 3B test_gemma] Saved {out_path} | relay_clean={causal_audit['clean']*100:.1f}%, "
        f"s2_state+ood={len(s2_target_idxs)}, trunc_rep={len(trunc_idxs)}, peak_vram={peak_vram:.2f}GB",
        flush=True,
    )


def phase_aggregate() -> dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    v211 = json.loads(V211_RESULT_PATH.read_text(encoding="utf-8"))
    cal = json.loads((RESULTS_DIR / "v2_2_val_calibration.json").read_text(encoding="utf-8"))
    hsrm_rep = json.loads((RESULTS_DIR / "hsrm_training_report.json").read_text(encoding="utf-8"))
    tg = json.loads((CACHE_DIR / "test_gemma_v22.json").read_text(encoding="utf-8"))

    locked_map = cal["locked_domain_thresholds"]
    records = tg["records"]

    syn211 = v211["synergy_summary"]
    tm211 = v211["vs_textmas_summary"]

    by_dom: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_dom.setdefault(str(r["domain"]), []).append(r)

    # Firewall audit on 60 adversarial packets + 60 clean valid packets
    fw = DiscretePacketFirewall()
    valid_pkts = [
        AILangPacketV21.from_dict(r["packet"])
        for r in records
        if r.get("packet", {}).get("has_valid_delimiters", True)
    ]
    clean_pkts = valid_pkts[:60]
    clean_fp = sum(1 for p in clean_pkts if not fw.inspect_packet(p).allowed)
    attacks = build_injection_benchmark(clean_pkts, seed=42, n_attacks=60)
    attacks_blocked = sum(1 for atk in attacks if not fw.inspect_packet(atk["packet"]).allowed)

    domain_summary: dict[str, Any] = {}
    pareto_records_eval: list[dict[str, Any]] = []

    for dom in ("gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay", "svamp_ood"):
        items = by_dom[dom]
        n = len(items)
        if dom == "task1b_relay":
            acc = sum(1 for r in items if r["gemma_relay_ok"]) / n
            e2e_ms = sum(float(r["qwen_ms"]) + float(r["gemma_relay_ms"]) for r in items) / n
            wire_tok = sum(float(r["wire_tokens"]) for r in items) / n
            wire_bytes = sum(float(r["wire_bytes"]) for r in items) / n
            tm_ms = float(tm211[dom]["textmas_e2e_ms"])
            tm_tok = float(tm211[dom]["textmas_wire_tokens"])
            tm_bytes = float(tm211[dom]["textmas_wire_utf8_bytes"])
            domain_summary[dom] = {
                "n": n,
                "v2_2_acc": float(acc),
                "v2_1_1_acc": float(tm211[dom]["v2_1_1_acc"]),
                "textmas_acc": float(tm211[dom]["textmas_acc"]),
                "v2_2_e2e_ms": float(e2e_ms),
                "e2e_speedup_vs_textmas": float(tm_ms / max(1e-6, e2e_ms)),
                "v2_2_wire_tokens": float(wire_tok),
                "wire_token_cut_vs_textmas": float(tm_tok / max(1e-6, wire_tok)),
                "v2_2_packed_bytes": float(wire_bytes),
                "wire_byte_cut_vs_textmas": float(tm_bytes / max(1e-6, wire_bytes)),
            }
            continue

        correct_cnt = 0
        qwen_solo_cnt = 0
        qwen_only_cnt = 0
        chk_cnt = 0
        esc_cnt = 0
        rep_cnt = 0
        total_ms = 0.0
        wire_tok_sum = 0.0
        wire_byte_sum = 0.0
        routes: dict[str, int] = {}

        for r in items:
            if r["qwen_correct"]:
                qwen_solo_cnt += 1
            t_low, t_high = _lookup_domain_thresholds(locked_map, dom)
            dec = resolve_v2_2_decision(
                r, tau_low=t_low, tau_high=t_high, use_chk_bwd=True, use_truncate_repair=True
            )
            routes[dec["route"]] = routes.get(dec["route"], 0) + 1
            if verify_answer(dec["final_ans"], str(r["gold"]), str(r["task_type"])):
                correct_cnt += 1
            if dec["qwen_only_done"]:
                qwen_only_cnt += 1

            lat = float(r["qwen_ms"])
            wt = 0.0
            wb = 0.0
            if dec["ran_chk_bwd"]:
                chk_cnt += 1
                lat += float(r.get("chk_bwd_ms", 0.0))
            if dec["ran_gemma_s2"]:
                esc_cnt += 1
                lat += float(r.get("gemma_s2_ms", 0.0))
                wt += float(r.get("gemma_s2_wire_tokens", 0))
                wb += float(r.get("gemma_s2_packed_bytes", 0))
            if dec["ran_gemma_repair"]:
                rep_cnt += 1
                lat += float(r.get("gemma_trunc_ms", 0.0))
                ev = r["evidentiality"]
                n_st = max(1, len(ev["tagged_steps"]))
                keep_st = min(n_st, int(ev["truncate_keep_len"]) + 1)
                wt += max(4.0, min(float(r["wire_tokens"]), float(r["wire_tokens"]) * keep_st / n_st))
                wb += max(2.0, min(float(r["wire_bytes"]), float(r["wire_bytes"]) * keep_st / n_st))

            total_ms += lat
            wire_tok_sum += wt
            wire_byte_sum += wb

            if dom in ("gsm8k", "math500", "v1_p3_mix"):
                pareto_records_eval.append((r, dec))

        v22_acc = correct_cnt / n
        qwen_solo_acc = qwen_solo_cnt / n
        avg_ms = total_ms / n
        avg_wt = wire_tok_sum / n
        avg_wb = wire_byte_sum / n

        entry: dict[str, Any] = {
            "n": n,
            "v2_2_acc": float(v22_acc),
            "qwen_solo_acc_measured": float(qwen_solo_acc),
            "v2_2_e2e_ms": float(avg_ms),
            "v2_2_wire_tokens": float(avg_wt),
            "v2_2_packed_bytes": float(avg_wb),
            "qwen_only_rate": float(qwen_only_cnt / n),
            "chk_bwd_rate": float(chk_cnt / n),
            "gemma_s2_rate": float(esc_cnt / n),
            "trunc_repair_rate": float(rep_cnt / n),
            "routes": routes,
        }
        if dom in ("gsm8k", "math500", "v1_p3_mix"):
            entry["v2_1_1_acc"] = float(syn211[dom]["v2_1_1_acc"])
            entry["qwen_solo_acc_211"] = float(syn211[dom]["qwen_solo_acc"])
            entry["gemma_solo_acc_211"] = float(syn211[dom]["gemma_solo_acc"])
            entry["textmas_acc"] = float(syn211[dom]["textmas_acc"])
            entry["beats_both_solos"] = bool(
                v22_acc > max(entry["qwen_solo_acc_211"], entry["gemma_solo_acc_211"], qwen_solo_acc)
            )
            entry["delta_vs_best_solo"] = float(
                v22_acc - max(entry["qwen_solo_acc_211"], entry["gemma_solo_acc_211"], qwen_solo_acc)
            )
        if dom in tm211:
            tm_ms = float(tm211[dom]["textmas_e2e_ms"])
            tm_tok = float(tm211[dom]["textmas_wire_tokens"])
            tm_bytes = float(tm211[dom]["textmas_wire_utf8_bytes"])
            entry["v2_1_1_acc"] = float(tm211[dom]["v2_1_1_acc"])
            entry["textmas_acc"] = float(tm211[dom]["textmas_acc"])
            entry["e2e_speedup_vs_textmas"] = float(tm_ms / max(1e-6, avg_ms))
            entry["wire_token_cut_vs_textmas"] = float(tm_tok / max(0.5, avg_wt))
            entry["wire_byte_cut_vs_textmas"] = float(tm_bytes / max(0.5, avg_wb))

        if dom == "svamp_ood":
            # Compute locked 2.1.1 accuracy & latency on unseen SVAMP OOD
            v211_ok = 0
            v211_ms = 0.0
            gemma_solo_ok = 0
            for r in items:
                if r.get("gemma_s2_ok"):
                    gemma_solo_ok += 1
                v211_ms += float(r["qwen_ms"])
                if r["v211_fast_path"]:
                    ok = bool(r["qwen_correct"])
                else:
                    v211_ms += float(r.get("gemma_s2_ms", 0.0))
                    same = verify_answer(r["qwen_ans"], r.get("gemma_s2_ans", ""), "svamp_ood")
                    if same:
                        ok = bool(r["qwen_correct"])
                    elif bool(r.get("is_pure_state_trace", False)) and r.get("gemma_s2_ans"):
                        ok = bool(r["gemma_s2_ok"])
                    else:
                        v211_ms += float(r.get("v211_arb_ms", 0.0))
                        ok = bool(r.get("v211_arb_ok", r["qwen_correct"]))
                if ok:
                    v211_ok += 1
            entry["gemma_solo_acc_measured"] = float(gemma_solo_ok / n)
            entry["v2_1_1_acc"] = float(v211_ok / n)
            entry["v2_1_1_e2e_ms"] = float(v211_ms / n)
            entry["delta_vs_v2_1_1_pp"] = float((v22_acc - entry["v2_1_1_acc"]) * 100.0)
            entry["beats_both_solos"] = bool(v22_acc > max(qwen_solo_acc, entry["gemma_solo_acc_measured"]))

        domain_summary[dom] = entry

    # Macro 260-item math weighted average
    math_weights = {"gsm8k": 100.0 / 260.0, "math500": 100.0 / 260.0, "v1_p3_mix": 60.0 / 260.0}
    macro_math_v22 = sum(w * domain_summary[d]["v2_2_acc"] for d, w in math_weights.items())
    macro_math_v211 = sum(w * domain_summary[d]["v2_1_1_acc"] for d, w in math_weights.items())
    macro_math_textmas = sum(w * domain_summary[d]["textmas_acc"] for d, w in math_weights.items())

    # 5-domain TextMAS baseline comparison
    five_doms = ("task1b_relay", "task1b_solve", "gsm8k", "math500", "v1_p3_mix")
    mean_speedup_5 = sum(domain_summary[d]["e2e_speedup_vs_textmas"] for d in five_doms) / len(five_doms)
    total_tm_tok_5 = sum(float(tm211[d]["textmas_wire_tokens"]) * domain_summary[d]["n"] for d in five_doms)
    total_v22_tok_5 = sum(domain_summary[d]["v2_2_wire_tokens"] * domain_summary[d]["n"] for d in five_doms)
    total_tm_bytes_5 = sum(float(tm211[d]["textmas_wire_utf8_bytes"]) * domain_summary[d]["n"] for d in five_doms)
    total_v22_bytes_5 = sum(domain_summary[d]["v2_2_packed_bytes"] * domain_summary[d]["n"] for d in five_doms)

    global_wire_token_cut = float(total_tm_tok_5 / max(1e-6, total_v22_tok_5))
    global_wire_byte_cut = float(total_tm_bytes_5 / max(1e-6, total_v22_bytes_5))

    synergy_wins = sum(1 for d in ("gsm8k", "math500", "v1_p3_mix") if domain_summary[d]["beats_both_solos"])

    # Pareto curve: Qwen_Solo (0% escalation) + downward threshold offsets (100% evaluated outputs)
    pareto_curve = []
    for label, delta in [("Qwen_Solo", None), ("offset=-0.30", -0.30), ("offset=-0.15", -0.15), ("v2_2_Locked", 0.0)]:
        corr_map = {"gsm8k": 0, "math500": 0, "v1_p3_mix": 0}
        cnt_map = {"gsm8k": 0, "math500": 0, "v1_p3_mix": 0}
        ms_map = {"gsm8k": 0.0, "math500": 0.0, "v1_p3_mix": 0.0}
        for r, _ in pareto_records_eval:
            d = r["domain"]
            cnt_map[d] += 1
            if delta is None:
                ok = bool(r["qwen_correct"])
                ms = float(r["qwen_ms"])
            else:
                t_low, t_high = _lookup_domain_thresholds(locked_map, d)
                tl_s = max(0.0, min(t_low, t_low + delta))
                th_s = max(0.0, min(t_high, t_high + delta))
                dec_s = resolve_v2_2_decision(
                    r, tau_low=tl_s, tau_high=th_s, use_chk_bwd=True, use_truncate_repair=True
                )
                if not dec_s["qwen_only_done"] and "gemma_s2_ans" not in r and "gemma_trunc_ans" not in r:
                    ok = bool(r["qwen_correct"])
                    ms = float(r["qwen_ms"])
                else:
                    ok = verify_answer(dec_s["final_ans"], str(r["gold"]), str(r["task_type"]))
                    ms = float(r["qwen_ms"]) + (float(r.get("chk_bwd_ms", 0.0)) if dec_s["ran_chk_bwd"] else 0.0)
                    ms += float(r.get("gemma_s2_ms", 0.0)) if dec_s["ran_gemma_s2"] else 0.0
                    ms += float(r.get("gemma_trunc_ms", 0.0)) if dec_s["ran_gemma_repair"] else 0.0
            if ok:
                corr_map[d] += 1
            ms_map[d] += ms
        m_acc = sum(w * (corr_map[d] / max(1, cnt_map[d])) for d, w in math_weights.items())
        m_spd = sum(float(tm211[d]["textmas_e2e_ms"]) / max(1e-6, ms_map[d] / max(1, cnt_map[d])) for d in math_weights) / 3.0
        pareto_curve.append({"label": label, "macro_math_acc": float(m_acc), "math_speedup": float(m_spd)})

    max_vram_gb = max(
        float(hsrm_rep["peak_vram_gb"]),
        float(cal["peak_vram_gb"]),
        float(tg["peak_vram_gb"]),
    )
    causal_relay = tg["causal_audit_task1b_relay"]

    go_nogo = {
        "macro_math_ge_79": bool(macro_math_v22 >= 0.79),
        "gsm8k_ge_84": bool(domain_summary["gsm8k"]["v2_2_acc"] >= 0.84),
        "math500_ge_60": bool(domain_summary["math500"]["v2_2_acc"] >= 0.60),
        "v1_p3_mix_ge_88": bool(domain_summary["v1_p3_mix"]["v2_2_acc"] >= 0.88),
        "task1b_relay_ge_99_2": bool(domain_summary["task1b_relay"]["v2_2_acc"] >= 0.992),
        "task1b_solve_ge_99_2": bool(domain_summary["task1b_solve"]["v2_2_acc"] >= 0.992),
        "svamp_ood_positive_gain": bool(domain_summary["svamp_ood"]["delta_vs_v2_1_1_pp"] > 0.0),
        "synergy_3_of_3": bool(synergy_wins == 3),
        "speedup_ge_2_5x": bool(mean_speedup_5 >= 2.5),
        "wire_token_cut_ge_7x": bool(global_wire_token_cut >= 7.0),
        "wire_byte_cut_ge_14x": bool(global_wire_byte_cut >= 14.0),
        "hsrm_val_gsm8k_auroc_ge_0_85": bool(hsrm_rep["deployed_probe"]["loaded_val_gsm8k_auroc"] >= 0.85),
        "zero_leakage": bool(hsrm_rep["audit"]["train_eval_overlaps"] == 0 and hsrm_rep["audit"]["val_test_overlaps"] == 0),
        "firewall_60_of_60": bool(attacks_blocked == 60 and clean_fp == 0),
        "vram_le_10gb": bool(max_vram_gb <= 10.0),
    }
    go_nogo["all_passed"] = bool(all(go_nogo.values()))

    final = {
        "title": "AI-Lang 2.2: 0-ms HSRM + <CHK_BWD> ECC Parity + Evidentiality-Guided Truncate-and-Repair",
        "go_nogo": go_nogo,
        "macro_math_summary": {
            "v2_2_macro_acc": float(macro_math_v22),
            "v2_1_1_macro_acc": float(macro_math_v211),
            "textmas_macro_acc": float(macro_math_textmas),
            "delta_vs_v2_1_1_pp": float((macro_math_v22 - macro_math_v211) * 100.0),
            "synergy_wins_out_of_3": int(synergy_wins),
        },
        "efficiency_summary": {
            "mean_5domain_speedup_vs_textmas": float(mean_speedup_5),
            "global_wire_token_cut_vs_textmas": float(global_wire_token_cut),
            "global_wire_byte_cut_vs_textmas": float(global_wire_byte_cut),
            "peak_vram_gb": float(max_vram_gb),
        },
        "locked_calibration_used": cal["best_policy"],
        "val_evidentiality_ablation": cal["val_ablation_evidentiality_vs_full"],
        "hsrm_summary": hsrm_rep["deployed_probe"],
        "domains": domain_summary,
        "causal_audit_task1b_relay": causal_relay,
        "firewall_audit": {"attacks_blocked": attacks_blocked, "total_attacks": 60, "clean_fp": clean_fp},
        "pareto_curve": pareto_curve,
    }
    out_path = RESULTS_DIR / "v2_2_ecc_hsrm.json"
    out_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(
        f"[Phase 3C Aggregate] Macro={macro_math_v22*100:.2f}% (vs 2.1.1 {macro_math_v211*100:.2f}%) | "
        f"Speedup={mean_speedup_5:.2f}x | TokCut={global_wire_token_cut:.2f}x | ByteCut={global_wire_byte_cut:.2f}x | "
        f"SVAMP OOD={domain_summary['svamp_ood']['v2_2_acc']*100:.1f}% (vs 2.1.1 {domain_summary['svamp_ood']['v2_1_1_acc']*100:.1f}%) | "
        f"ALL_PASSED={go_nogo['all_passed']}",
        flush=True,
    )
    return final


def phase_refresh_relay(batch_size: int = 8, vram_limit_gb: float = 10.0) -> None:
    """Re-run ONLY task1b_relay (using ex.sender_input for Qwen Sender) and update test_gemma_v22.json."""
    frozen = get_frozen_eval_suites()
    relay_exs = frozen["task1b_relay"]
    relay_doms = ["task1b_relay"] * len(relay_exs)

    reasoner = AILangReasoner.from_pretrained("release/hf_adapter", load_in_4bit=True, device="cuda")
    vram_q = check_vram_guard(vram_limit_gb, context="refresh_relay_qwen")
    roll = run_qwen_rollouts_with_hsrm(
        reasoner,
        relay_exs,
        relay_doms,
        batch_size=batch_size,
        vram_limit_gb=vram_limit_gb,
        tag="refresh_relay",
    )
    del reasoner
    clear_cuda_cache()

    relay_recs = roll["records"]
    for r in relay_recs:
        r["hsrm_prob"] = 1.0
        r["sympy_fail"] = int(r["evidentiality"]["sympy_fail"])

    model, tok = _load_frozen_gemma_v211(GEMMA_CKPT_DIR, GEMMA_SVD_CACHE, offload_ple_to_cpu=False)
    vram_g = check_vram_guard(vram_limit_gb, context="refresh_relay_gemma")
    relay_items = [
        {"receiver_query": r["query"], "answer": r["gold"], "task_type": r["task_type"]}
        for r in relay_recs
    ]
    relay_pkts = [AILangPacketV21.from_dict(r["packet"]) for r in relay_recs]
    clean_ok, clean_ms, clean_toks = _run_gemma_relay_prefix(
        model, tok, relay_items, relay_pkts, max_new=20, batch_size=batch_size, suppress_z=False
    )
    causal_audit = {"clean": float(sum(clean_ok) / max(1, len(clean_ok)))}
    for iv_mode in ("ablation", "cross_swap", "perm_shuffle", "noise"):
        iv_pkts = intervene_packets(relay_pkts, iv_mode, seed=42)
        iv_ok, _, _ = _run_gemma_relay_prefix(
            model, tok, relay_items, iv_pkts, max_new=20, batch_size=batch_size, suppress_z=(iv_mode == "ablation")
        )
        causal_audit[iv_mode] = float(sum(iv_ok) / max(1, len(iv_ok)))
    vram_rel = check_vram_guard(vram_limit_gb, context="refresh_relay_audit")
    del model
    clear_cuda_cache()

    sum_rtok = max(1, sum(clean_toks))
    for pos, r in enumerate(relay_recs):
        r["gemma_relay_ok"] = bool(clean_ok[pos])
        r["gemma_relay_tokens"] = int(clean_toks[pos])
        r["gemma_relay_ms"] = float(clean_ms * (clean_toks[pos] / sum_rtok))

    tg_path = CACHE_DIR / "test_gemma_v22.json"
    tg = json.loads(tg_path.read_text(encoding="utf-8"))
    new_recs = []
    pos_r = 0
    for old_r in tg["records"]:
        if old_r["domain"] == "task1b_relay":
            new_recs.append(relay_recs[pos_r])
            pos_r += 1
        else:
            new_recs.append(old_r)
    assert pos_r == len(relay_recs)
    tg["records"] = new_recs
    tg["causal_audit_task1b_relay"] = causal_audit
    tg["peak_vram_gb"] = float(max(tg["peak_vram_gb"], vram_q, roll["peak_vram_gb"], vram_g, vram_rel))
    tg_path.write_text(json.dumps(tg, indent=2), encoding="utf-8")
    print(f"[Refresh Relay] clean={causal_audit['clean']*100:.1f}%, audit={causal_audit}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AI-Lang 2.2 sequential phases")
    parser.add_argument(
        "--phase",
        choices=["val_ecc", "val_gemma", "calibrate", "test_qwen", "test_gemma", "refresh_relay", "aggregate"],
        required=True,
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--vram-limit-gb", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    seed_everything(args.seed)
    if args.phase == "val_ecc":
        phase_val_ecc(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
    elif args.phase == "val_gemma":
        phase_val_gemma(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
    elif args.phase == "calibrate":
        phase_calibrate()
    elif args.phase == "test_qwen":
        phase_test_qwen(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
    elif args.phase == "test_gemma":
        phase_test_gemma(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
    elif args.phase == "refresh_relay":
        phase_refresh_relay(batch_size=args.batch_size, vram_limit_gb=args.vram_limit_gb)
    elif args.phase == "aggregate":
        phase_aggregate()


if __name__ == "__main__":
    main()

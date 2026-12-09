"""Step 4: Fair 1-Shot Frozen Test (N=500), Direct SVAMP TextMAS (100), Role-Swap (120), & Virgin ZebraLogic (80)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch

from ai_lang.models import load_causal_lm
from ai_lang.models.backbone import _reset_stale_rope_deltas
from ai_lang.training import check_vram_guard, clear_cuda_cache, seed_everything
from v2_1_interagent.gemma_overlay import GEMMA4_MODEL_ID, format_gemma4_chat, get_gemma4_eos_ids, load_gemma4_text_4bit
from v2_1_interagent.stageA_textmas import (
    _SYS_GEMMA_RELAY_RECV,
    _SYS_GEMMA_VERIFY,
    _SYS_QWEN_SOLVE,
    _format_qwen_chat,
)
from v2_2_ecc_hsrm.data_and_audit import load_svamp_ood_eval
from v2_2_ecc_hsrm.train_hsrm import get_qwen_eos_ids
from v2_4_0_declarative.calibrate_router import _mcnemar_exact
from v2_4_0_declarative.declarative_format import (
    SYS_DECL_SOLVE,
    run_declarative_firewall_60,
    verify_zero_digits_v240,
)
from v2_4_0_declarative.eval_declarative import _load_frozen_reference_baselines
from v2_4_0_declarative.parse_masprism import benchmark_decl_parse_b1, run_declarative_parse_masprism_batch
from v2_4_0_declarative.router import audit_zero_domain_rules_v240
from v2_4_0_declarative.train_declarative_oplora import HSRM_CKPT_PATH, QWEN_MODEL_ID
from v2_4_0_tournament.ai_kernel import verify_kernel_zero_digits
from v2_4_0_tournament.pte_and_policies import PTEBenchmarkProfile
from v2_3_0_beta.anchors import run_beta_firewall_60
from v2_4_0_final.bayes_router import BayesVoIParams, evaluate_bayes_policy
from v2_4_0_final.calibrate_final import (
    CACHE_DIR,
    CONTAM_PATH,
    LOCKED_CONFIG_PATH,
    PREGEN_GATE_PATH,
    compute_final_summary_metrics,
    score_pregen_gate_records,
)
from v2_4_0_final.merge_oplora import (
    GEMMA_MERGED_DIR,
    PARITY_AUDIT_PATH,
    QWEN_MERGED_DIR,
    _assert_no_expandable_segments,
    _cleanup_cuda,
    _eval_preflight_6,
    load_merged_qwen,
)
from v2_4_0_final.plotting import render_final_pareto_4panel
from v2_4_0_final.tiered_inference import (
    benchmark_b1_base_gemma_textmas,
    benchmark_b1_base_qwen,
    benchmark_b1_merged_gemma,
    benchmark_b1_merged_qwen,
    extract_prompt_hidden_states_prefill,
    run_ai_kernel_3tier,
    run_gemma_repair_3tier,
    run_qwen_3tier_with_hsrm,
    run_task1b_relay_bidirectional,
)
from v2_4_0_final.zebralogic_eval import load_virgin_zebralogic_80, verify_zebralogic_answer
from v2_hangul.data import CommExample, get_frozen_eval_suites, verify_answer


ROOT_DIR = Path(__file__).resolve().parent
EVAL_OUT_PATH = ROOT_DIR / "v2_4_0_final_eval.json"
ZEBRALOGIC_OUT_PATH = ROOT_DIR / "virgin_zebralogic_eval.json"
FIG_PNG = ROOT_DIR / "fig_v2_4_0_final_pareto.png"
FIG_PDF = ROOT_DIR / "fig_v2_4_0_final_pareto.pdf"

TEXTMAS_DRAFTS_CACHE = Path("v2_1_interagent/cache/stageA_qwen_text_drafts.json")
TEXTMAS_500_PER_ITEM_CACHE = CACHE_DIR / "textmas_test_500_per_item.json"
TEXTMAS_SVAMP_CACHE = CACHE_DIR / "textmas_svamp_100.json"


def _paired_bootstrap_diff_ci(
    sys_ok: Sequence[bool],
    ref_ok: Sequence[bool],
    strata: Sequence[str],
    n_resamples: int = 1000,
    seed: int = 20264,
) -> dict[str, Any]:
    """1,000-resample Stratified Bootstrap 95% CI on `(sys_acc - ref_acc)` percentage points."""
    rng = np.random.default_rng(seed)
    by_s: dict[str, list[int]] = {}
    for idx, st in enumerate(strata):
        by_s.setdefault(str(st), []).append(idx)
    diffs: list[float] = []
    for _ in range(n_resamples):
        picks: list[int] = []
        for idxs in by_s.values():
            picks.extend(int(p) for p in rng.choice(idxs, size=len(idxs), replace=True))
        d_pp = (sum(1 for i in picks if sys_ok[i]) - sum(1 for i in picks if ref_ok[i])) / float(max(1, len(picks))) * 100.0
        diffs.append(d_pp)
    mean_diff = (sum(1 for x in sys_ok if x) - sum(1 for x in ref_ok if x)) / float(max(1, len(sys_ok))) * 100.0
    return {
        "diff_pp": round(mean_diff, 3),
        "ci95_pp": [round(float(np.percentile(diffs, 2.5)), 3), round(float(np.percentile(diffs, 97.5)), 3)],
        "mcnemar": _mcnemar_exact(ref_ok, sys_ok),
    }


@torch.no_grad()
def get_or_run_frozen_textmas_500_per_item() -> dict[str, Any]:
    """Materialize per-item Frozen Test (N=500) TextMAS NL correctness cleanly from frozen Qwen drafts."""
    if TEXTMAS_500_PER_ITEM_CACHE.exists():
        return json.loads(TEXTMAS_500_PER_ITEM_CACHE.read_text(encoding="utf-8"))

    _cleanup_cuda()
    drafts = json.loads(TEXTMAS_DRAFTS_CACHE.read_text(encoding="utf-8"))
    model, tok = load_gemma4_text_4bit(model_id=GEMMA4_MODEL_ID, gradient_checkpointing=False, offload_ple_to_cpu=True)
    model.eval()
    eos_ids = get_gemma4_eos_ids(tok)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    per_item: dict[str, dict[str, Any]] = {}
    dom_accs: dict[str, float] = {}
    for dom in ("task1b_relay", "task1b_solve", "gsm8k", "math500", "v1_p3_mix"):
        dom_data = drafts["domains"][dom]
        items = dom_data["items"]
        max_new = 64 if dom == "task1b_relay" else (384 if dom == "math500" else 256)
        sys_txt = _SYS_GEMMA_RELAY_RECV if dom == "task1b_relay" else _SYS_GEMMA_VERIFY
        ok_cnt = 0
        for st in range(0, len(items), 8):
            batch = items[st : st + 8]
            chats = []
            for it in batch:
                if dom == "task1b_relay":
                    u = f"[Agent 1 Message]\n{it['sender_text']}\n\n{it['receiver_query']}"
                else:
                    u = f"Problem:\n{it['receiver_query']}\n\n[Agent 1 Solution Draft]\n{it['sender_text']}\n\nVerify every step, fix any error, and give the final answer."
                chats.append(format_gemma4_chat(tok, sys_txt, u))
            enc = tok(chats, return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False).to("cuda")
            plen = int(enc["input_ids"].shape[1])
            _reset_stale_rope_deltas(model)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.0, pad_token_id=pad_id, eos_token_id=eos_ids)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0 / float(len(batch))
            for bi, it in enumerate(batch):
                oids = []
                for tid in gen[bi, plen:].tolist():
                    if tid in eos_ids or tid == pad_id:
                        break
                    oids.append(int(tid))
                pred_txt = tok.decode(oids, skip_special_tokens=True).strip()
                ok = bool(verify_answer(pred_txt, it["answer"], it["task_type"]))
                ok_cnt += int(ok)
                per_item[f"{dom}::{it['example_id']}"] = {
                    "domain": dom,
                    "example_id": str(it["example_id"]),
                    "correct": ok,
                    "e2e_ms": float(it["sender_ms"]) + dt_ms,
                }
            del enc, gen
            clear_cuda_cache()
        dom_accs[dom] = round(ok_cnt / float(len(items)), 4)

    del model
    _cleanup_cuda()
    out = {"domain_accs": dom_accs, "per_item": per_item}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    TEXTMAS_500_PER_ITEM_CACHE.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


@torch.no_grad()
def run_direct_textmas_solve_suite(
    items: Sequence[dict[str, Any]],
    verify_fn: Any,
    batch_size: int = 8,
    max_new_send: int = 384,
    max_new_recv: int = 256,
    vram_limit_gb: float = 10.0,
    tag: str = "tm_direct",
) -> dict[str, Any]:
    """Run direct Base Qwen NF4 -> Base Gemma NF4 TextMAS NL on any standalone solve suite (SVAMP or ZebraLogic)."""
    _cleanup_cuda()
    # Sender
    m_q, tok_q = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    m_q.eval()
    tok_q.padding_side = "left"
    eos_q = sorted(get_qwen_eos_ids(tok_q))
    eos_q_set = set(eos_q)
    pad_q = int(tok_q.pad_token_id if tok_q.pad_token_id is not None else eos_q[0])

    s_prompts = [_format_qwen_chat(tok_q, _SYS_QWEN_SOLVE, str(it["query"])) for it in items]
    drafts: list[str] = []
    s_ms: list[float] = []
    s_bytes: list[int] = []
    peak_vram = 0.0
    for st in range(0, len(items), batch_size):
        bp = s_prompts[st : st + batch_size]
        enc = tok_q(bp, return_tensors="pt", padding=True, truncation=True, max_length=1024, add_special_tokens=False).to("cuda")
        plen = int(enc["input_ids"].shape[1])
        _reset_stale_rope_deltas(m_q)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen = m_q.generate(**enc, max_new_tokens=max_new_send, do_sample=False, repetition_penalty=1.0, pad_token_id=pad_q, eos_token_id=eos_q, use_cache=True)
        torch.cuda.synchronize()
        b_ms = (time.perf_counter() - t0) * 1000.0
        seqs = [[int(t) for t in gen[bi, plen:].tolist() if int(t) not in eos_q_set and int(t) != pad_q] for bi in range(len(bp))]
        sum_l = max(1, sum(max(1, len(s)) for s in seqs))
        for seq in seqs:
            txt = tok_q.decode(seq, skip_special_tokens=True).strip()
            drafts.append(txt)
            s_bytes.append(len(txt.encode("utf-8")))
            s_ms.append(float(b_ms * (max(1, len(seq)) / float(sum_l))))
        del enc, gen
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_send_{st}"))
    del m_q
    _cleanup_cuda()

    # Receiver
    m_g, tok_g = load_gemma4_text_4bit(model_id=GEMMA4_MODEL_ID, gradient_checkpointing=False, offload_ple_to_cpu=False)
    m_g.eval()
    tok_g.padding_side = "left"
    eos_g = get_gemma4_eos_ids(tok_g)
    eos_g_set = set(eos_g)
    pad_g = int(tok_g.pad_token_id if tok_g.pad_token_id is not None else eos_g[0])

    r_prompts = [
        format_gemma4_chat(
            tok_g,
            _SYS_GEMMA_VERIFY,
            f"Problem:\n{it['query']}\n\n[Agent 1 Solution Draft]\n{dr}\n\nVerify every step, fix any error, and give the final answer.",
        )
        for it, dr in zip(items, drafts)
    ]
    rows_out: list[dict[str, Any]] = []
    for st in range(0, len(items), batch_size):
        bp = r_prompts[st : st + batch_size]
        b_items = items[st : st + batch_size]
        b_sms = s_ms[st : st + batch_size]
        b_sbytes = s_bytes[st : st + batch_size]
        enc = tok_g(bp, return_tensors="pt", padding=True, truncation=True, max_length=1280, add_special_tokens=False).to("cuda")
        plen = int(enc["input_ids"].shape[1])
        _reset_stale_rope_deltas(m_g)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        gen = m_g.generate(**enc, max_new_tokens=max_new_recv, do_sample=False, repetition_penalty=1.0, pad_token_id=pad_g, eos_token_id=eos_g, use_cache=True)
        torch.cuda.synchronize()
        b_ms = (time.perf_counter() - t0) * 1000.0
        seqs = [[int(t) for t in gen[bi, plen:].tolist() if int(t) not in eos_g_set and int(t) != pad_g] for bi in range(len(bp))]
        sum_l = max(1, sum(max(1, len(s)) for s in seqs))
        for it, seq, sms, sb in zip(b_items, seqs, b_sms, b_sbytes):
            pred_txt = tok_g.decode(seq, skip_special_tokens=True).strip()
            rms = float(b_ms * (max(1, len(seq)) / float(sum_l)))
            rows_out.append(
                {
                    "example_id": str(it["example_id"]),
                    "correct": bool(verify_fn(pred_txt, it)),
                    "sender_ms": float(sms),
                    "receiver_ms": float(rms),
                    "e2e_ms": float(sms + rms),
                    "wire_bytes": int(sb),
                    "pred_text": pred_txt,
                }
            )
        del enc, gen
        clear_cuda_cache()
        peak_vram = max(peak_vram, check_vram_guard(vram_limit_gb, context=f"{tag}_recv_{st}"))
    del m_g
    _cleanup_cuda()

    n = max(1, len(rows_out))
    return {
        "n": len(rows_out),
        "acc": round(sum(1 for r in rows_out if r["correct"]) / float(n), 4),
        "avg_e2e_ms": round(sum(r["e2e_ms"] for r in rows_out) / float(n), 2),
        "total_wall_ms": round(sum(r["e2e_ms"] for r in rows_out), 2),
        "avg_wire_bytes": round(sum(r["wire_bytes"] for r in rows_out) / float(n), 1),
        "peak_vram_gb": round(peak_vram, 4),
        "items": rows_out,
    }


@torch.no_grad()
def run_virgin_zebralogic_eval(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run Virgin 1-Shot ZebraLogic (N=80) comparison: TextMAS NL vs Locked AI-Lang (ZERO tuning)."""
    zl_items = load_virgin_zebralogic_80(n_samples=80, seed=20264)
    qwen_4bit = str(cfg["qwen_dtype_mode"]) == "nf4"
    pure_prm = BayesVoIParams(**{k: v for k, v in cfg["tracks"]["pure"].items() if k in BayesVoIParams.__dataclass_fields__})
    kern_prm = BayesVoIParams(**{k: v for k, v in cfg["tracks"]["kernel"].items() if k in BayesVoIParams.__dataclass_fields__})

    def _verify_zl(pred_txt: str, it: dict[str, Any]) -> bool:
        from v2_4_0_declarative.declarative_format import parse_declarative_trace

        tr = parse_declarative_trace(pred_txt)
        cand = tr.answer if tr.answer else pred_txt
        return verify_zebralogic_answer(cand, it)

    # 1. Direct TextMAS NL on ZebraLogic (80)
    tm_res = run_direct_textmas_solve_suite(
        zl_items, verify_fn=_verify_zl, batch_size=8, max_new_send=512, max_new_recv=384, vram_limit_gb=10.0, tag="zl_tm"
    )

    # 2. Locked AI-Lang 3-Tier pipeline on ZebraLogic (80)
    zl_exs = [
        CommExample(
            example_id=str(it["example_id"]),
            task_type="vr",
            lang="en",
            sender_input=str(it["query"]),
            receiver_query=str(it["query"]),
            answer=str(it["answer"]),
            rationale="",
        )
        for it in zl_items
    ]
    zl_groups = ["zebralogic"] * len(zl_exs)

    m_qm, tok_qm = load_merged_qwen(load_in_4bit=qwen_4bit)
    q_col = run_qwen_3tier_with_hsrm(m_qm, tok_qm, zl_exs, zl_groups, hsrm_ckpt_path=str(HSRM_CKPT_PATH), batch_size=8, tag="zl_q3t")
    zl_recs = q_col["records"]
    pg_prompts = [_format_qwen_chat(tok_qm, SYS_DECL_SOLVE, ex.receiver_query) for ex in zl_exs]
    h_pg, pg_ms, pg_plens, pg_vram = extract_prompt_hidden_states_prefill(m_qm, tok_qm, pg_prompts, zl_groups, batch_size=8, tag="zl_pg")
    score_pregen_gate_records(PREGEN_GATE_PATH, h_pg, pg_plens, zl_recs, pregen_ms_list=pg_ms)
    del m_qm
    _cleanup_cuda()

    m_qb, tok_qb = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    ak_rows, ak_vram = run_ai_kernel_3tier(m_qb, tok_qb, zl_recs, batch_size=8, tag="zl_kern")
    for rec, akr in zip(zl_recs, ak_rows):
        rec.update(akr)
    del m_qb
    _cleanup_cuda()

    if bool(cfg.get("use_ft_gemma_parse", True)):
        m_gm, tok_gm = load_gemma4_text_4bit(model_id=str(GEMMA_MERGED_DIR), gradient_checkpointing=False, offload_ple_to_cpu=False)
        p_rows, fp_vram = run_declarative_parse_masprism_batch(m_gm, tok_gm, zl_recs, batch_size=8, vram_limit_gb=10.0, tag="zl_parse")
    else:
        base_g_tmp, tok_gb_tmp = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=False)
        p_rows, fp_vram = run_declarative_parse_masprism_batch(base_g_tmp, tok_gb_tmp, zl_recs, batch_size=8, vram_limit_gb=10.0, tag="zl_parse")
        del base_g_tmp
        _cleanup_cuda()
        m_gm, tok_gm = load_gemma4_text_4bit(model_id=str(GEMMA_MERGED_DIR), gradient_checkpointing=False, offload_ple_to_cpu=False)
    for rec, pr in zip(zl_recs, p_rows):
        rec["parse_p_valid"] = float(pr["p_prefill_valid"])
        rec["parse_prefill_ms"] = float(pr["prefill_ms"])
        rec["parse_prefill_tokens"] = int(pr["prefill_tokens"])
        rec["steps"] = pr["steps"]
        rec["prefix_keep_len"] = int(pr["prefix_keep_len"])
        rec["backtraced"] = bool(pr["backtraced"])
    r_rows, rep_vram = run_gemma_repair_3tier(m_gm, tok_gm, zl_recs, batch_size=6, vram_limit_gb=10.0, tag="zl_rep")
    for rec, rr in zip(zl_recs, r_rows):
        rec.update(rr)
    del m_gm
    _cleanup_cuda()

    def _eval_zl_track(prm: BayesVoIParams, mode: str) -> dict[str, Any]:
        outs = evaluate_bayes_policy(zl_recs, params=prm, mode=mode, pte_prof=PTEBenchmarkProfile())
        ok_flags: list[bool] = []
        tot_ms = 0.0
        for o, raw_it in zip(outs, zl_items):
            is_ok = verify_zebralogic_answer(str(o["final_ans"]), raw_it)
            o["correct"] = is_ok
            ok_flags.append(is_ok)
            tot_ms += float(o["e2e_ms"])
        tm_flags = [bool(r["correct"]) for r in tm_res["items"]]
        stats = _paired_bootstrap_diff_ci(ok_flags, tm_flags, ["zl"] * len(ok_flags), seed=20264)
        return {
            "acc": round(sum(1 for x in ok_flags if x) / float(len(ok_flags)), 4),
            "correct": sum(1 for x in ok_flags if x),
            "n": len(ok_flags),
            "avg_e2e_ms": round(tot_ms / float(len(ok_flags)), 2),
            "total_wall_ms": round(tot_ms, 2),
            "total_wall_ratio_vs_textmas": round(float(tm_res["total_wall_ms"] / max(1.0, tot_ms)), 4),
            "vs_textmas_stats": stats,
        }

    zl_out = {
        "benchmark": "WildEval/ZebraLogic (mc_mode, N=80 virgin 1-shot, seed=20264)",
        "zero_tuning_on_zebralogic": True,
        "peak_vram_gb": round(max(float(tm_res["peak_vram_gb"]), float(q_col["peak_vram_gb"]), pg_vram, ak_vram, fp_vram, rep_vram), 4),
        "textmas_nl": {k: v for k, v in tm_res.items() if k != "items"},
        "ai_lang_pure": _eval_zl_track(pure_prm, "pure"),
        "ai_lang_kernel": _eval_zl_track(kern_prm, "kernel"),
    }
    ZEBRALOGIC_OUT_PATH.write_text(json.dumps(zl_out, indent=2), encoding="utf-8")
    return zl_out


def run_final_oneshot_eval() -> dict[str, Any]:
    """Execute STRICTLY ONE Frozen Test (N=500) + SVAMP Direct + Role-Swap (120) + Virgin ZebraLogic (80)."""
    _assert_no_expandable_segments()
    _cleanup_cuda()
    seed_everything(20264)

    cfg = json.loads(LOCKED_CONFIG_PATH.read_text(encoding="utf-8"))
    exp_sha = hashlib.sha256(json.dumps(cfg["tracks"], sort_keys=True).encode("utf-8")).hexdigest()
    assert exp_sha == cfg["locked_config_sha256"], "locked_config.json SHA-256 mismatch!"
    qwen_4bit = str(cfg["qwen_dtype_mode"]) == "nf4"

    # 1. Ground-Truth TextMAS NL (Frozen Test 500 + Direct SVAMP 100)
    tm_500 = get_or_run_frozen_textmas_500_per_item()
    svamp_exs = load_svamp_ood_eval(max_samples=100, seed=42)
    if TEXTMAS_SVAMP_CACHE.exists():
        tm_svamp = json.loads(TEXTMAS_SVAMP_CACHE.read_text(encoding="utf-8"))
    else:
        svamp_dicts = [{"example_id": ex.example_id, "query": ex.receiver_query, "answer": ex.answer, "task_type": ex.task_type} for ex in svamp_exs]
        tm_svamp = run_direct_textmas_solve_suite(
            svamp_dicts,
            verify_fn=lambda pred, it: bool(verify_answer(pred, it["answer"], it["task_type"])),
            batch_size=8,
            max_new_send=384,
            max_new_recv=256,
            vram_limit_gb=10.0,
            tag="svamp_tm",
        )
        TEXTMAS_SVAMP_CACHE.write_text(json.dumps(tm_svamp, indent=2), encoding="utf-8")

    # 2. Load Frozen Test (N=500) + SVAMP OOD (N=100)
    frozen = get_frozen_eval_suites()
    solve_exs: list[CommExample] = []
    solve_doms: list[str] = []
    for dom in ("gsm8k", "math500", "v1_p3_mix", "task1b_solve"):
        for ex in frozen[dom]:
            solve_exs.append(ex)
            solve_doms.append(dom)
    for ex in svamp_exs:
        solve_exs.append(ex)
        solve_doms.append("svamp_ood")
    relay_exs = list(frozen["task1b_relay"])

    # Stage 1: Merged Qwen 3-Tier + HSRM + Pre-Gen Prefill + B=1 Merged Qwen
    m_qm, tok_qm = load_merged_qwen(load_in_4bit=qwen_4bit)
    pf_q = _eval_preflight_6(m_qm, tok_qm, is_gemma=False, tag="test_q_pf6")
    assert pf_q["corrupt"] == 0, f"Test Pre-Flight 6 failed on Merged Qwen: {pf_q}"

    q_col = run_qwen_3tier_with_hsrm(m_qm, tok_qm, solve_exs, solve_doms, hsrm_ckpt_path=str(HSRM_CKPT_PATH), batch_size=8, tag="test_q3t")
    test_records = q_col["records"]
    pg_prompts = [_format_qwen_chat(tok_qm, SYS_DECL_SOLVE, ex.receiver_query) for ex in solve_exs]
    h_pg, pg_ms, pg_plens, pg_vram = extract_prompt_hidden_states_prefill(m_qm, tok_qm, pg_prompts, solve_doms, batch_size=8, tag="test_pg")
    score_pregen_gate_records(PREGEN_GATE_PATH, h_pg, pg_plens, test_records, pregen_ms_list=pg_ms)
    b1_sample = [test_records[0], test_records[100]] + test_records[1:5] + test_records[101:104] + test_records[200:203]
    b1_qm = benchmark_b1_merged_qwen(m_qm, tok_qm, b1_sample)
    del m_qm
    _cleanup_cuda()

    # Stage 1B: Base Qwen NF4 AI-Kernel 3-Tier + B=1 Base Qwen
    m_qb, tok_qb = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    ak_rows, ak_vram = run_ai_kernel_3tier(m_qb, tok_qb, test_records, batch_size=8, tag="test_kern3t")
    for rec, akr in zip(test_records, ak_rows):
        rec.update(akr)
    b1_qb = benchmark_b1_base_qwen(m_qb, tok_qb, b1_sample, sys_tm_send=_SYS_QWEN_SOLVE)
    del m_qb
    _cleanup_cuda()

    # Stage 2: Merged Gemma GPU-PLE PARSE + 3-Tier Repair + B=1 Merged Gemma
    if bool(cfg.get("use_ft_gemma_parse", True)):
        m_gm, tok_gm = load_gemma4_text_4bit(model_id=str(GEMMA_MERGED_DIR), gradient_checkpointing=False, offload_ple_to_cpu=False)
        pf_g = _eval_preflight_6(m_gm, tok_gm, is_gemma=True, tag="test_g_pf6")
        assert pf_g["corrupt"] == 0, f"Test Pre-Flight 6 failed on Merged Gemma: {pf_g}"
        parse_rows, parse_vram = run_declarative_parse_masprism_batch(m_gm, tok_gm, test_records, batch_size=8, vram_limit_gb=10.0, tag="test_parse")
        b1_parse_test = benchmark_decl_parse_b1(m_gm, tok_gm, test_records, n_iters=12)
    else:
        base_g_tmp, tok_gb_tmp = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=False)
        parse_rows, parse_vram = run_declarative_parse_masprism_batch(base_g_tmp, tok_gb_tmp, test_records, batch_size=8, vram_limit_gb=10.0, tag="test_parse")
        b1_parse_test = benchmark_decl_parse_b1(base_g_tmp, tok_gb_tmp, test_records, n_iters=12)
        del base_g_tmp
        _cleanup_cuda()
        m_gm, tok_gm = load_gemma4_text_4bit(model_id=str(GEMMA_MERGED_DIR), gradient_checkpointing=False, offload_ple_to_cpu=False)
        pf_g = _eval_preflight_6(m_gm, tok_gm, is_gemma=True, tag="test_g_pf6")
        assert pf_g["corrupt"] == 0, f"Test Pre-Flight 6 failed on Merged Gemma: {pf_g}"

    for rec, pr in zip(test_records, parse_rows):
        rec["parse_p_valid"] = float(pr["p_prefill_valid"])
        rec["parse_prefill_ms"] = float(pr["prefill_ms"])
        rec["parse_prefill_tokens"] = int(pr["prefill_tokens"])
        rec["steps"] = pr["steps"]
        rec["prefix_keep_len"] = int(pr["prefix_keep_len"])
        rec["backtraced"] = bool(pr["backtraced"])

    rep_rows, rep_vram = run_gemma_repair_3tier(m_gm, tok_gm, test_records, batch_size=6, vram_limit_gb=10.0, tag="test_gemma_rep3t")
    for rec, rr in zip(test_records, rep_rows):
        rec.update(rr)
    b1_gm = benchmark_b1_merged_gemma(m_gm, tok_gm, b1_sample)
    del m_gm
    _cleanup_cuda()

    # B=1 Base Gemma TextMAS Receiver
    m_gb, tok_gb = load_gemma4_text_4bit(model_id=GEMMA4_MODEL_ID, gradient_checkpointing=False, offload_ple_to_cpu=False)
    b1_gb = benchmark_b1_base_gemma_textmas(m_gb, tok_gb, b1_sample, b1_qb["textmas_drafts_for_gemma"], sys_tm_recv=_SYS_GEMMA_VERIFY)
    del m_gb
    _cleanup_cuda()

    # Task1B-Relay Standard (Qwen->Gemma) AND Role-Swap (Gemma->Qwen)
    relay_std, rel_vram1 = run_task1b_relay_bidirectional(relay_exs, str(QWEN_MERGED_DIR), qwen_4bit, str(GEMMA_MERGED_DIR), swap_roles=False)
    relay_swap, rel_vram2 = run_task1b_relay_bidirectional(relay_exs, str(QWEN_MERGED_DIR), qwen_4bit, str(GEMMA_MERGED_DIR), swap_roles=True)

    # Apply ONLY the single Val-locked Bayes VoI configs (0 post-hoc tuning!)
    pte_prof = PTEBenchmarkProfile()
    pure_prm = BayesVoIParams(**{k: v for k, v in cfg["tracks"]["pure"].items() if k in BayesVoIParams.__dataclass_fields__})
    kern_prm = BayesVoIParams(**{k: v for k, v in cfg["tracks"]["kernel"].items() if k in BayesVoIParams.__dataclass_fields__})

    pure_outs = evaluate_bayes_policy(test_records, params=pure_prm, mode="pure", pte_prof=pte_prof)
    kern_outs = evaluate_bayes_policy(test_records, params=kern_prm, mode="kernel", pte_prof=pte_prof)
    qwen_solo_outs = evaluate_bayes_policy(test_records, params=BayesVoIParams(lambda_cost=1e6), mode="pure", pte_prof=pte_prof)

    svamp_tm_ms = float(tm_svamp["avg_e2e_ms"])
    pure_summ = compute_final_summary_metrics(pure_outs, relay_records=relay_std, svamp_textmas_ref_ms=svamp_tm_ms)
    kern_summ = compute_final_summary_metrics(kern_outs, relay_records=relay_std, svamp_textmas_ref_ms=svamp_tm_ms)
    qsolo_summ = compute_final_summary_metrics(qwen_solo_outs, relay_records=relay_std, svamp_textmas_ref_ms=svamp_tm_ms)

    # Paired McNemar + 1,000-resample Bootstrap 95% CI vs TextMAS NL & Qwen Solo
    tm_by_key = tm_500["per_item"]
    sv_tm_by_id = {str(r["example_id"]): bool(r["correct"]) for r in tm_svamp["items"]}

    def _stats_bundle(outs: list[dict[str, Any]], label_key: str) -> dict[str, Any]:
        # 3-Dom Math (N=260)
        m3_idx = [i for i, o in enumerate(outs) if o["domain"] in ("gsm8k", "math500", "v1_p3_mix")]
        sys3 = [bool(outs[i]["correct"]) for i in m3_idx]
        q3 = [bool(test_records[i]["qwen_ok"]) for i in m3_idx]
        tm3 = [bool(tm_by_key[f"{outs[i]['domain']}::{outs[i]['example_id']}"]["correct"]) for i in m3_idx]
        st3 = [str(outs[i]["domain"]) for i in m3_idx]

        # 5-Dom (N=500 = 380 solve + 120 relay)
        m5_idx = [i for i, o in enumerate(outs) if o["domain"] != "svamp_ood"]
        sys5 = [bool(outs[i]["correct"]) for i in m5_idx] + [bool(r["correct"]) for r in relay_std]
        q5 = [bool(test_records[i]["qwen_ok"]) for i in m5_idx] + [bool(r["correct"]) for r in relay_std]
        tm5 = [bool(tm_by_key[f"{outs[i]['domain']}::{outs[i]['example_id']}"]["correct"]) for i in m5_idx] + [
            bool(tm_by_key[f"task1b_relay::{r['example_id']}"]["correct"]) for r in relay_std
        ]
        st5 = [str(outs[i]["domain"]) for i in m5_idx] + ["task1b_relay"] * len(relay_std)

        # SVAMP (N=100)
        sv_idx = [i for i, o in enumerate(outs) if o["domain"] == "svamp_ood"]
        sys_sv = [bool(outs[i]["correct"]) for i in sv_idx]
        q_sv = [bool(test_records[i]["qwen_ok"]) for i in sv_idx]
        tm_sv = [sv_tm_by_id[str(outs[i]["example_id"])] for i in sv_idx]
        st_sv = ["svamp_ood"] * len(sv_idx)

        return {
            "3dom_vs_textmas": _paired_bootstrap_diff_ci(sys3, tm3, st3),
            "3dom_vs_qwen_solo": _paired_bootstrap_diff_ci(sys3, q3, st3),
            "5dom_vs_textmas": _paired_bootstrap_diff_ci(sys5, tm5, st5),
            "svamp_vs_textmas": _paired_bootstrap_diff_ci(sys_sv, tm_sv, st_sv),
            "svamp_vs_qwen_solo": _paired_bootstrap_diff_ci(sys_sv, q_sv, st_sv),
        }

    stats_pure = _stats_bundle(pure_outs, "pure")
    stats_kern = _stats_bundle(kern_outs, "kernel")

    # Role-Swap summary
    swap_acc = sum(1 for r in relay_swap if r["correct"]) / float(max(1, len(relay_swap)))
    swap_ms = sum(float(r["e2e_ms"]) for r in relay_swap) / float(max(1, len(relay_swap)))
    std_ms = sum(float(r["e2e_ms"]) for r in relay_std) / float(max(1, len(relay_std)))

    # Virgin 1-Shot ZebraLogic (80)
    zl_eval = run_virgin_zebralogic_eval(cfg)

    peak_inf_vram = round(
        max(
            float(pf_q["peak_vram_gb"]),
            float(pf_g["peak_vram_gb"]),
            float(q_col["peak_vram_gb"]),
            pg_vram,
            ak_vram,
            parse_vram,
            rep_vram,
            rel_vram1,
            rel_vram2,
            float(zl_eval["peak_vram_gb"]),
        ),
        4,
    )

    parity = json.loads(PARITY_AUDIT_PATH.read_text(encoding="utf-8"))
    contam = json.loads(CONTAM_PATH.read_text(encoding="utf-8"))
    refs = _load_frozen_reference_baselines()
    textmas_3dom = float(refs["textmas_nl"]["weighted_3dom_math_acc"])

    val_diag = cfg["calibration_diagnostics"]
    val_oof_pure = float(val_diag["pure"]["oof_summary"]["weighted_3dom_math_acc"])
    k_diag_key = "kernel_with_pregen_gate" if cfg.get("use_pregen_gate", False) else "kernel_no_pregen_gate"
    val_oof_kern = float(val_diag[k_diag_key]["oof_summary"]["weighted_3dom_math_acc"])
    gap_pure_pp = round(abs(val_oof_pure - pure_summ["weighted_3dom_math_acc"]) * 100.0, 3)
    gap_kern_pp = round(abs(val_oof_kern - kern_summ["weighted_3dom_math_acc"]) * 100.0, 3)

    ast_audit = audit_zero_domain_rules_v240([ROOT_DIR / "bayes_router.py", ROOT_DIR / "tiered_inference.py"])
    zd_decl = verify_zero_digits_v240()
    zd_kern = verify_kernel_zero_digits()
    fw_decl = run_declarative_firewall_60()
    fw_beta = run_beta_firewall_60()

    def _check_gate(summ: dict[str, Any], gap_pp: float) -> dict[str, bool]:
        return {
            "c1_acc_3dom_ge_84_and_gt_textmas": bool(summ["weighted_3dom_math_acc"] >= 0.84 and summ["weighted_3dom_math_acc"] > textmas_3dom),
            "c2_acc_5dom_ge_91": bool(summ["weighted_5dom_acc"] >= 0.91),
            "c3_speed_3dom_ge_2_05x_and_5dom_ge_2_90x": bool(summ["speedup_3dom_math"] >= 2.05 and summ["speedup_5dom_mean"] >= 2.90),
            "c4_svamp_ood_ge_89": bool((summ["svamp_ood_acc"] or 0.0) >= 0.89),
            "c5_nonforgetting_oplora_and_val_test_gap": bool(
                parity["qwen"]["nonforgetting_ok"]
                and parity["gemma"]["nonforgetting_ok"]
                and parity["qwen"]["merge_meta"]["max_rho_k"] <= 1e-12
                and parity["gemma"]["merge_meta"]["max_rho_k"] <= 1e-12
                and gap_pp <= 3.0
            ),
            "c6_vram_contam_firewall_hygiene": bool(
                peak_inf_vram <= 10.0
                and contam["test_overlaps"] == 0
                and contam["zebralogic_overlaps"] == 0
                and fw_decl["valid"]
                and fw_beta["blocked"] == 60
                and ast_audit["clean"]
                and zd_decl["clean"]
                and zd_kern["clean"]
            ),
        }

    gate_pure = _check_gate(pure_summ, gap_pure_pp)
    gate_kern = _check_gate(kern_summ, gap_kern_pp)
    promoted = all(gate_pure.values()) or all(gate_kern.values())
    verdict_str = "v2.4.0" if promoted else "v2.3.4"

    b1_audit = {
        **b1_qm,
        "hsrm_cuda_graph_b1_ms": cfg.get("hsrm_b1_bench_val"),
        "ai_kernel_b1_median_ms": b1_qb["ai_kernel_b1_median_ms"],
        "parse_prefill_b1_median_ms": b1_parse_test["prefill_b1_median_ms"],
        "gemma_repair_b1_median_ms": b1_gm["gemma_repair_b1_median_ms"],
        "textmas_sender_b1_median_ms": b1_qb["textmas_sender_b1_median_ms"],
        "textmas_receiver_b1_median_ms": b1_gb["textmas_receiver_b1_median_ms"],
        "textmas_e2e_b1_sum_ms": round(float(b1_qb["textmas_sender_b1_median_ms"] + b1_gb["textmas_receiver_b1_median_ms"]), 2),
    }

    # Sweep curves purely for Pareto chart
    def _sweep(mode_s: str) -> list[dict[str, Any]]:
        base_est = {k: v for k, v in cfg["tracks"]["kernel" if mode_s == "kernel" else "pure"].items() if k in BayesVoIParams.__dataclass_fields__ and k != "lambda_cost"}
        pts = []
        for lam in (0.005, 0.02, 0.05, 0.12, 0.25, 0.50, 100.0):
            prm = BayesVoIParams(lambda_cost=lam, **base_est)
            outs_s = evaluate_bayes_policy(test_records, params=prm, mode=mode_s, pte_prof=pte_prof)
            sm_s = compute_final_summary_metrics(outs_s, relay_records=relay_std, svamp_textmas_ref_ms=svamp_tm_ms)
            pts.append(
                {
                    "name": f"{mode_s}_lam={lam}",
                    "weighted_3dom_math_acc": sm_s["weighted_3dom_math_acc"],
                    "speedup_3dom_math": sm_s["speedup_3dom_math"],
                    "weighted_5dom_acc": sm_s["weighted_5dom_acc"],
                    "speedup_5dom_mean": sm_s["speedup_5dom_mean"],
                    "svamp_ood_acc": sm_s["svamp_ood_acc"],
                }
            )
        return pts

    payload = {
        "verdict": {
            "verdict": verdict_str,
            "strict_promotion_passed": promoted,
            "pure_promoted": all(gate_pure.values()),
            "kernel_promoted": all(gate_kern.values()),
            "checks_pure": gate_pure,
            "checks_kernel": gate_kern,
        },
        "locked_config_sha256": cfg["locked_config_sha256"],
        "qwen_dtype_mode": cfg["qwen_dtype_mode"],
        "use_pregen_gate": bool(cfg["use_pregen_gate"]),
        "peak_vram_inference_gb": peak_inf_vram,
        "b1_single_request_audit": b1_audit,
        "qwen_merged_solo": qsolo_summ,
        "ai_lang_final_pure": pure_summ,
        "ai_lang_final_kernel": kern_summ,
        "significance_vs_baselines": {"pure": stats_pure, "kernel": stats_kern},
        "textmas_svamp_direct": {k: v for k, v in tm_svamp.items() if k != "items"},
        "task1b_relay_comparison": {
            "qwen_to_gemma": {"n": len(relay_std), "acc": round(sum(1 for r in relay_std if r["correct"]) / float(len(relay_std)), 4), "avg_e2e_ms": round(std_ms, 2)},
            "gemma_to_qwen_role_swap": {
                "n": len(relay_swap),
                "acc": round(swap_acc, 4),
                "avg_e2e_ms": round(swap_ms, 2),
                "avg_wire_bytes": round(sum(r["wire_bytes"] for r in relay_swap) / float(max(1, len(relay_swap))), 1),
                "speedup_vs_textmas": round(1073.87 / max(1.0, swap_ms), 4),
            },
        },
        "virgin_zebralogic": zl_eval,
        "pure_sweep_curve": _sweep("pure"),
        "kernel_sweep_curve": _sweep("kernel"),
        "frozen_references": refs,
        "generalization_audit": {
            "pure": {"val_oof_3dom_acc": val_oof_pure, "test_3dom_acc": pure_summ["weighted_3dom_math_acc"], "gap_pp": gap_pure_pp},
            "kernel": {"val_oof_3dom_acc": val_oof_kern, "test_3dom_acc": kern_summ["weighted_3dom_math_acc"], "gap_pp": gap_kern_pp},
        },
        "audits": {
            "zero_domain_rules_ast": ast_audit,
            "zero_digit_declarative": zd_decl,
            "zero_digit_kernel": zd_kern,
            "firewall_60_declarative": fw_decl,
            "firewall_60_beta": fw_beta,
            "contamination": contam,
        },
    }
    EVAL_OUT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    render_final_pareto_4panel(payload, out_png=FIG_PNG, out_pdf=FIG_PDF)
    print(
        f"[Phase 4 DONE] Verdict={verdict_str} | Pure={pure_summ['weighted_3dom_math_acc']*100:.2f}%@{pure_summ['speedup_3dom_math']:.2f}x | "
        f"+Kernel={kern_summ['weighted_3dom_math_acc']*100:.2f}%@{kern_summ['speedup_3dom_math']:.2f}x | VRAM={peak_inf_vram:.2f}GB",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    run_final_oneshot_eval()

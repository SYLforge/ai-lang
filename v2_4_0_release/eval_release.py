"""Fair Strictly 1-Shot Release Evaluation: Frozen Test (500), SVAMP OOD (100), Role-Swap (120), ZebraLogic (80) & Mechanism Audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from ai_lang.models import load_causal_lm
from ai_lang.training import check_vram_guard, seed_everything
from v2_1_interagent.gemma_overlay import GEMMA4_MODEL_ID, load_gemma4_text_4bit
from v2_1_interagent.stageA_textmas import _SYS_GEMMA_VERIFY, _SYS_QWEN_SOLVE
from v2_2_ecc_hsrm.data_and_audit import load_svamp_ood_eval
from v2_3_0_beta.anchors import run_beta_firewall_60
from v2_4_0_declarative.calibrate_router import _mcnemar_exact
from v2_4_0_declarative.declarative_format import run_declarative_firewall_60, verify_zero_digits_v240
from v2_4_0_declarative.eval_declarative import _load_frozen_reference_baselines
from v2_4_0_declarative.parse_masprism import benchmark_decl_parse_b1, run_declarative_parse_masprism_batch
from v2_4_0_declarative.router import audit_zero_domain_rules_v240
from v2_4_0_declarative.train_declarative_oplora import QWEN_MODEL_ID
from v2_4_0_final.calibrate_final import compute_final_summary_metrics
from v2_4_0_final.eval_final import TEXTMAS_500_PER_ITEM_CACHE, TEXTMAS_SVAMP_CACHE, get_or_run_frozen_textmas_500_per_item, run_direct_textmas_solve_suite
from v2_4_0_final.merge_oplora import GEMMA_MERGED_DIR, _assert_no_expandable_segments, _cleanup_cuda
from v2_4_0_final.tiered_inference import benchmark_b1_base_gemma_textmas, benchmark_b1_base_qwen
from v2_4_0_final.zebralogic_eval import load_virgin_zebralogic_80, verify_zebralogic_answer
from v2_4_0_release.build_corpus_release import CONTAM_PATH
from v2_4_0_release.calibrate_release import LOCKED_CONFIG_PATH
from v2_4_0_release.plotting_release import render_release_pareto_4panel
from v2_4_0_release.release_inference import (
    benchmark_b1_release_gemma,
    benchmark_b1_release_kernel,
    benchmark_b1_release_qwen,
    load_qwen_bf16_text_only,
    run_ai_kernel_3tier_bf16,
    run_gemma_repair_3tier_release,
    run_qwen_3tier_with_hsrm_release,
    run_relay_bidirectional_release,
)
from v2_4_0_release.train_and_merge_qwen_bf16 import HSRM_CKPT_PATH, PARITY_AUDIT_PATH, QWEN_MERGED_DIR, _eval_preflight_6_qwen
from v2_4_0_release.voi_router import VoIReleaseParams, evaluate_voi_release
from v2_4_0_tournament.ai_kernel import verify_kernel_zero_digits
from v2_4_0_tournament.pte_and_policies import PTEBenchmarkProfile
from v2_hangul.data import CommExample, get_frozen_eval_suites, verify_answer


ROOT_DIR = Path(__file__).resolve().parent
EVAL_OUT_PATH = ROOT_DIR / "v2_4_0_release_eval.json"
ZEBRALOGIC_OUT_PATH = ROOT_DIR / "virgin_zebralogic_eval.json"
FIG_PNG = ROOT_DIR / "fig_v2_4_0_release_pareto.png"
FIG_PDF = ROOT_DIR / "fig_v2_4_0_release_pareto.pdf"


def _paired_bootstrap_diff_ci(
    sys_ok: Sequence[bool],
    ref_ok: Sequence[bool],
    strata: Sequence[str],
    n_resamples: int = 1000,
    seed: int = 20264,
) -> dict[str, Any]:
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


def _mechanism_breakdown(
    recs: Sequence[dict[str, Any]],
    outs: Sequence[dict[str, Any]],
    tm_by_key: dict[str, Any],
    relay_std: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Quantify why AI-Lang beats verbose NL debate (cutoffs, routes, wins/losses, relay recovery)."""
    route_counts: dict[str, int] = {}
    route_correct: dict[str, int] = {}
    wins_over_tm = 0
    losses_vs_tm = 0
    cutoffs_recovered = 0
    total_q_cutoffs = 0

    for rec, out in zip(recs, outs):
        if out["domain"] == "svamp_ood":
            continue
        rt = str(out["route"])
        route_counts[rt] = route_counts.get(rt, 0) + 1
        route_correct[rt] = route_correct.get(rt, 0) + int(bool(out["correct"]))
        tm_ok = bool(tm_by_key[f"{out['domain']}::{out['example_id']}"]["correct"])
        if out["correct"] and not tm_ok:
            wins_over_tm += 1
        elif tm_ok and not out["correct"]:
            losses_vs_tm += 1
        if int(rec.get("total_gen_tokens", 0)) >= 510:
            total_q_cutoffs += 1
            if out["correct"]:
                cutoffs_recovered += 1

    relay_wins = sum(
        1 for r in relay_std if bool(r["correct"]) and not bool(tm_by_key[f"task1b_relay::{r['example_id']}"]["correct"])
    )
    relay_losses = sum(
        1 for r in relay_std if (not bool(r["correct"])) and bool(tm_by_key[f"task1b_relay::{r['example_id']}"]["correct"])
    )
    return {
        "solve_380_wins_over_textmas": wins_over_tm,
        "solve_380_losses_vs_textmas": losses_vs_tm,
        "relay_120_wins_over_textmas": relay_wins,
        "relay_120_losses_vs_textmas": relay_losses,
        "qwen_stage1_512_cutoffs": total_q_cutoffs,
        "cutoffs_recovered_by_kernel_or_repair": cutoffs_recovered,
        "route_breakdown": {
            rt: {"count": route_counts[rt], "acc": round(route_correct[rt] / float(max(1, route_counts[rt])), 4)}
            for rt in sorted(route_counts.keys())
        },
    }


@torch.no_grad()
def run_virgin_zebralogic_release(cfg: dict[str, Any]) -> dict[str, Any]:
    zl_items = load_virgin_zebralogic_80(n_samples=80, seed=20264)
    # Reuse cached TextMAS ZebraLogic 80 if available from identical v2_4_0_final run (0 peeking, same seed=20264)
    final_zl_path = Path("v2_4_0_final/virgin_zebralogic_eval.json")
    tm_cache_zl = Path("v2_4_0_release/cache/textmas_zebralogic_80.json")
    if tm_cache_zl.exists():
        tm_res = json.loads(tm_cache_zl.read_text(encoding="utf-8"))
    else:
        def _verify_zl(pred_txt: str, it: dict[str, Any]) -> bool:
            from v2_4_0_declarative.declarative_format import parse_declarative_trace

            tr = parse_declarative_trace(pred_txt)
            cand = tr.answer if tr.answer else pred_txt
            return verify_zebralogic_answer(cand, it)

        tm_res = run_direct_textmas_solve_suite(
            zl_items, verify_fn=_verify_zl, batch_size=8, max_new_send=512, max_new_recv=384, vram_limit_gb=10.0, tag="rel_zl_tm"
        )
        tm_cache_zl.parent.mkdir(parents=True, exist_ok=True)
        tm_cache_zl.write_text(json.dumps(tm_res, indent=2), encoding="utf-8")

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
    zl_groups = ["zl"] * len(zl_exs)

    m_qm, tok_qm = load_qwen_bf16_text_only(str(QWEN_MERGED_DIR), gradient_checkpointing=False)
    q_col = run_qwen_3tier_with_hsrm_release(m_qm, tok_qm, zl_exs, zl_groups, hsrm_ckpt_path=str(HSRM_CKPT_PATH), batch_size=6, tag="rel_zl_q3t")
    zl_recs = q_col["records"]
    del m_qm
    _cleanup_cuda()

    m_qb, tok_qb = load_qwen_bf16_text_only(QWEN_MODEL_ID, gradient_checkpointing=False)
    ak_rows, ak_vram = run_ai_kernel_3tier_bf16(m_qb, tok_qb, zl_recs, batch_size=6, tag="rel_zl_kern")
    for rec, akr in zip(zl_recs, ak_rows):
        rec.update(akr)
    del m_qb
    _cleanup_cuda()

    m_gm, tok_gm = load_gemma4_text_4bit(model_id=str(GEMMA_MERGED_DIR), gradient_checkpointing=False, offload_ple_to_cpu=False)
    p_rows, fp_vram = run_declarative_parse_masprism_batch(m_gm, tok_gm, zl_recs, batch_size=6, vram_limit_gb=10.0, tag="rel_zl_parse")
    for rec, pr in zip(zl_recs, p_rows):
        rec["parse_p_valid"] = float(pr["p_prefill_valid"])
        rec["parse_prefill_ms"] = float(pr["prefill_ms"])
        rec["parse_prefill_tokens"] = int(pr["prefill_tokens"])
        rec["steps"] = pr["steps"]
        rec["prefix_keep_len"] = int(pr["prefix_keep_len"])
        rec["backtraced"] = bool(pr["backtraced"])
    r_rows, rep_vram = run_gemma_repair_3tier_release(m_gm, tok_gm, zl_recs, batch_size=6, tag="rel_zl_rep")
    for rec, rr in zip(zl_recs, r_rows):
        rec.update(rr)
    del m_gm
    _cleanup_cuda()

    pure_prm = VoIReleaseParams(**{k: v for k, v in cfg["tracks"]["pure"].items() if k in VoIReleaseParams.__dataclass_fields__})
    kern_prm = VoIReleaseParams(**{k: v for k, v in cfg["tracks"]["kernel"].items() if k in VoIReleaseParams.__dataclass_fields__})

    def _eval_zl(prm: VoIReleaseParams, mode: str) -> dict[str, Any]:
        outs = evaluate_voi_release(zl_recs, params=prm, mode=mode, pte_prof=PTEBenchmarkProfile())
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
        "peak_vram_gb": round(max(float(tm_res["peak_vram_gb"]), float(q_col["peak_vram_gb"]), ak_vram, fp_vram, rep_vram), 4),
        "textmas_nl": {k: v for k, v in tm_res.items() if k != "items"},
        "ai_lang_pure": _eval_zl(pure_prm, "pure"),
        "ai_lang_kernel": _eval_zl(kern_prm, "kernel"),
    }
    ZEBRALOGIC_OUT_PATH.write_text(json.dumps(zl_out, indent=2), encoding="utf-8")
    return zl_out


def run_release_oneshot_eval() -> dict[str, Any]:
    _assert_no_expandable_segments()
    _cleanup_cuda()
    seed_everything(20264)

    cfg = json.loads(LOCKED_CONFIG_PATH.read_text(encoding="utf-8"))
    exp_sha = hashlib.sha256(json.dumps(cfg["tracks"], sort_keys=True).encode("utf-8")).hexdigest()
    assert exp_sha == cfg["locked_config_sha256"], "locked_config.json SHA-256 mismatch!"
    assert bool(cfg.get("readiness_gate_passed", False)), f"Readiness Gate NOT passed yet! Checks={cfg.get('readiness_checks')}"

    # 1. TextMAS NL references (reuse identical per-item caches if present)
    tm_500 = get_or_run_frozen_textmas_500_per_item()
    svamp_exs = load_svamp_ood_eval(max_samples=100, seed=42)
    assert TEXTMAS_SVAMP_CACHE.exists()
    tm_svamp = json.loads(TEXTMAS_SVAMP_CACHE.read_text(encoding="utf-8"))

    # 2. Frozen Test (500) + SVAMP OOD (100)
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

    # Stage 1: Merged Qwen BF16 3-Tier + HSRM + B=1 Qwen BF16
    m_qm, tok_qm = load_qwen_bf16_text_only(str(QWEN_MERGED_DIR), gradient_checkpointing=False)
    pf_q = _eval_preflight_6_qwen(m_qm, tok_qm, tag="rel_test_pf6")
    q_col = run_qwen_3tier_with_hsrm_release(m_qm, tok_qm, solve_exs, solve_doms, hsrm_ckpt_path=str(HSRM_CKPT_PATH), batch_size=8, tag="rel_test_q3t")
    test_records = q_col["records"]
    b1_sample = [test_records[0], test_records[100]] + test_records[1:5] + test_records[101:104] + test_records[200:203]
    b1_qm = benchmark_b1_release_qwen(m_qm, tok_qm, b1_sample)
    del m_qm
    _cleanup_cuda()

    # Stage 1B: Base Qwen BF16 AI-Kernel 3-Tier + B=1 Kernel BF16
    m_qb_bf16, tok_qb_bf16 = load_qwen_bf16_text_only(QWEN_MODEL_ID, gradient_checkpointing=False)
    ak_rows, ak_vram = run_ai_kernel_3tier_bf16(m_qb_bf16, tok_qb_bf16, test_records, batch_size=8, tag="rel_test_kern3t")
    for rec, akr in zip(test_records, ak_rows):
        rec.update(akr)
    b1_k = benchmark_b1_release_kernel(m_qb_bf16, tok_qb_bf16, b1_sample)
    del m_qb_bf16
    _cleanup_cuda()

    # B=1 TextMAS NL Base Qwen NF4
    m_qb_nf4, tok_qb_nf4 = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    b1_tm_q = benchmark_b1_base_qwen(m_qb_nf4, tok_qb_nf4, b1_sample, sys_tm_send=_SYS_QWEN_SOLVE)
    del m_qb_nf4
    _cleanup_cuda()

    # Stage 2: Merged Gemma GPU-PLE PARSE & 512-tok Repair + B=1 Gemma
    m_gm, tok_gm = load_gemma4_text_4bit(model_id=str(GEMMA_MERGED_DIR), gradient_checkpointing=False, offload_ple_to_cpu=False)
    parse_rows, parse_vram = run_declarative_parse_masprism_batch(m_gm, tok_gm, test_records, batch_size=8, vram_limit_gb=10.0, tag="rel_test_parse")
    for rec, pr in zip(test_records, parse_rows):
        rec["parse_p_valid"] = float(pr["p_prefill_valid"])
        rec["parse_prefill_ms"] = float(pr["prefill_ms"])
        rec["parse_prefill_tokens"] = int(pr["prefill_tokens"])
        rec["steps"] = pr["steps"]
        rec["prefix_keep_len"] = int(pr["prefix_keep_len"])
        rec["backtraced"] = bool(pr["backtraced"])
    rep_rows, rep_vram = run_gemma_repair_3tier_release(m_gm, tok_gm, test_records, batch_size=6, tag="rel_test_rep")
    for rec, rr in zip(test_records, rep_rows):
        rec.update(rr)
    b1_g = benchmark_b1_release_gemma(m_gm, tok_gm, b1_sample)
    del m_gm
    _cleanup_cuda()

    # B=1 Base Gemma TextMAS Receiver
    m_gb, tok_gb = load_gemma4_text_4bit(model_id=GEMMA4_MODEL_ID, gradient_checkpointing=False, offload_ple_to_cpu=False)
    b1_tm_g = benchmark_b1_base_gemma_textmas(m_gb, tok_gb, b1_sample, b1_tm_q["textmas_drafts_for_gemma"], sys_tm_recv=_SYS_GEMMA_VERIFY)
    del m_gb
    _cleanup_cuda()

    # Relay Standard (Qwen BF16 -> Gemma) + Role-Swap (Gemma -> Qwen BF16)
    relay_std, rel_vram1 = run_relay_bidirectional_release(relay_exs, str(QWEN_MERGED_DIR), str(GEMMA_MERGED_DIR), swap_roles=False)
    relay_swap, rel_vram2 = run_relay_bidirectional_release(relay_exs, str(QWEN_MERGED_DIR), str(GEMMA_MERGED_DIR), swap_roles=True)

    # Apply ONLY Val-locked 1-DOF VoI configs (0 post-hoc tuning!)
    pte_prof = PTEBenchmarkProfile()
    pure_prm = VoIReleaseParams(**{k: v for k, v in cfg["tracks"]["pure"].items() if k in VoIReleaseParams.__dataclass_fields__})
    kern_prm = VoIReleaseParams(**{k: v for k, v in cfg["tracks"]["kernel"].items() if k in VoIReleaseParams.__dataclass_fields__})

    pure_outs = evaluate_voi_release(test_records, params=pure_prm, mode="pure", pte_prof=pte_prof)
    kern_outs = evaluate_voi_release(test_records, params=kern_prm, mode="kernel", pte_prof=pte_prof)
    qsolo_outs = evaluate_voi_release(test_records, params=VoIReleaseParams(lambda_cost=1e6), mode="pure", pte_prof=pte_prof)

    svamp_tm_ms = float(tm_svamp["avg_e2e_ms"])
    pure_summ = compute_final_summary_metrics(pure_outs, relay_records=relay_std, svamp_textmas_ref_ms=svamp_tm_ms)
    kern_summ = compute_final_summary_metrics(kern_outs, relay_records=relay_std, svamp_textmas_ref_ms=svamp_tm_ms)
    qsolo_summ = compute_final_summary_metrics(qsolo_outs, relay_records=relay_std, svamp_textmas_ref_ms=svamp_tm_ms)

    tm_by_key = tm_500["per_item"]
    sv_tm_by_id = {str(r["example_id"]): bool(r["correct"]) for r in tm_svamp["items"]}

    def _stats_bundle(outs: list[dict[str, Any]]) -> dict[str, Any]:
        m3_idx = [i for i, o in enumerate(outs) if o["domain"] in ("gsm8k", "math500", "v1_p3_mix")]
        sys3 = [bool(outs[i]["correct"]) for i in m3_idx]
        q3 = [bool(test_records[i]["qwen_ok"]) for i in m3_idx]
        tm3 = [bool(tm_by_key[f"{outs[i]['domain']}::{outs[i]['example_id']}"]["correct"]) for i in m3_idx]
        st3 = [str(outs[i]["domain"]) for i in m3_idx]

        m5_idx = [i for i, o in enumerate(outs) if o["domain"] != "svamp_ood"]
        sys5 = [bool(outs[i]["correct"]) for i in m5_idx] + [bool(r["correct"]) for r in relay_std]
        tm5 = [bool(tm_by_key[f"{outs[i]['domain']}::{outs[i]['example_id']}"]["correct"]) for i in m5_idx] + [
            bool(tm_by_key[f"task1b_relay::{r['example_id']}"]["correct"]) for r in relay_std
        ]
        st5 = [str(outs[i]["domain"]) for i in m5_idx] + ["task1b_relay"] * len(relay_std)

        sv_idx = [i for i, o in enumerate(outs) if o["domain"] == "svamp_ood"]
        sys_sv = [bool(outs[i]["correct"]) for i in sv_idx]
        tm_sv = [sv_tm_by_id[str(outs[i]["example_id"])] for i in sv_idx]
        return {
            "3dom_vs_textmas": _paired_bootstrap_diff_ci(sys3, tm3, st3),
            "3dom_vs_qwen_solo": _paired_bootstrap_diff_ci(sys3, q3, st3),
            "5dom_vs_textmas": _paired_bootstrap_diff_ci(sys5, tm5, st5),
            "svamp_vs_textmas": _paired_bootstrap_diff_ci(sys_sv, tm_sv, ["svamp_ood"] * len(sv_idx)),
        }

    stats_pure = _stats_bundle(pure_outs)
    stats_kern = _stats_bundle(kern_outs)

    zl_eval = run_virgin_zebralogic_release(cfg)
    peak_inf_vram = round(
        max(
            float(pf_q["peak_vram_gb"]),
            float(q_col["peak_vram_gb"]),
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
    val_oof_kern = float(val_diag["kernel"]["oof_summary"]["weighted_3dom_math_acc"])
    gap_pure_pp = round(abs(val_oof_pure - pure_summ["weighted_3dom_math_acc"]) * 100.0, 3)
    gap_kern_pp = round(abs(val_oof_kern - kern_summ["weighted_3dom_math_acc"]) * 100.0, 3)

    ast_audit = audit_zero_domain_rules_v240([ROOT_DIR / "voi_router.py", ROOT_DIR / "release_inference.py"])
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
                and parity["gemma_reused_from_v240_final"]["nonforgetting_ok"]
                and parity["qwen"]["merge_meta"]["max_rho_k"] <= 1e-12
                and parity["gemma_reused_from_v240_final"]["merge_meta"]["max_rho_k"] <= 1e-12
                and gap_pp <= 3.0
            ),
            "c6_vram_contam_firewall_hygiene": bool(
                peak_inf_vram <= 10.0
                and contam["zero_contamination"]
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
    verdict_str = "v2.4.0" if promoted else "v2.3.5"

    def _sweep(mode_s: str) -> list[dict[str, Any]]:
        base_est = {k: v for k, v in cfg["tracks"][mode_s].items() if k in VoIReleaseParams.__dataclass_fields__ and k != "lambda_cost"}
        pts = []
        for lam in (0.01, 0.03, 0.07, 0.14, 0.25, 0.50, 100.0):
            prm = VoIReleaseParams(lambda_cost=lam, **base_est)
            outs_s = evaluate_voi_release(test_records, params=prm, mode=mode_s, pte_prof=pte_prof)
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

    swap_acc = sum(1 for r in relay_swap if r["correct"]) / float(max(1, len(relay_swap)))
    swap_ms = sum(float(r["e2e_ms"]) for r in relay_swap) / float(max(1, len(relay_swap)))
    std_ms = sum(float(r["e2e_ms"]) for r in relay_std) / float(max(1, len(relay_std)))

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
        "peak_vram_inference_gb": peak_inf_vram,
        "b1_single_request_audit": {
            **b1_qm,
            **b1_k,
            **b1_g,
            "hsrm_cuda_graph_b1_ms": cfg.get("hsrm_b1_bench_val"),
            "textmas_sender_b1_median_ms": b1_tm_q["textmas_sender_b1_median_ms"],
            "textmas_receiver_b1_median_ms": b1_tm_g["textmas_receiver_b1_median_ms"],
            "textmas_e2e_b1_sum_ms": round(float(b1_tm_q["textmas_sender_b1_median_ms"] + b1_tm_g["textmas_receiver_b1_median_ms"]), 2),
        },
        "qwen_merged_solo": qsolo_summ,
        "ai_lang_release_pure": pure_summ,
        "ai_lang_release_kernel": kern_summ,
        "significance_vs_baselines": {"pure": stats_pure, "kernel": stats_kern},
        "mechanism_error_analysis": {
            "pure": _mechanism_breakdown(test_records, pure_outs, tm_by_key, relay_std),
            "kernel": _mechanism_breakdown(test_records, kern_outs, tm_by_key, relay_std),
        },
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
    render_release_pareto_4panel(payload, out_png=FIG_PNG, out_pdf=FIG_PDF)
    print(
        f"[Phase 4 DONE] Verdict={verdict_str} | Pure={pure_summ['weighted_3dom_math_acc']*100:.2f}%@{pure_summ['speedup_3dom_math']:.2f}x | "
        f"+Kernel={kern_summ['weighted_3dom_math_acc']*100:.2f}%@{kern_summ['speedup_3dom_math']:.2f}x | VRAM={peak_inf_vram:.2f}GB",
        flush=True,
    )
    return payload


if __name__ == "__main__":
    run_release_oneshot_eval()

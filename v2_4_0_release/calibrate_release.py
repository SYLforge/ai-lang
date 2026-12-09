"""Disjoint Val (N=190 + Relay 30) 3-Tier Telemetry Collector, 1-DOF VoI OOF Calibration & High-Margin Readiness Gate."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from v2_1_interagent.gemma_overlay import load_gemma4_text_4bit
from v2_4_0_declarative.build_corpus import _dict_to_example, _read_jsonl
from v2_4_0_declarative.calibrate_router import TEXTMAS_REF_MS, _make_stratified_folds, _mcnemar_exact
from v2_4_0_declarative.parse_masprism import benchmark_decl_parse_b1, run_declarative_parse_masprism_batch
from v2_4_0_declarative.train_declarative_oplora import QWEN_MODEL_ID, load_val_190
from v2_4_0_final.calibrate_final import compute_final_summary_metrics
from v2_4_0_final.merge_oplora import GEMMA_MERGED_DIR, _assert_no_expandable_segments, _cleanup_cuda
from v2_4_0_release.build_corpus_release import DATA_DIR
from v2_4_0_release.release_inference import (
    load_qwen_bf16_text_only,
    run_ai_kernel_3tier_bf16,
    run_gemma_repair_3tier_release,
    run_qwen_3tier_with_hsrm_release,
    run_relay_bidirectional_release,
)
from v2_4_0_release.train_and_merge_qwen_bf16 import HSRM_CKPT_PATH, PARITY_AUDIT_PATH, QWEN_MERGED_DIR
from v2_4_0_release.voi_router import VoIReleaseParams, evaluate_voi_release, fit_fold_voi_release_estimators
from v2_4_0_tournament.pte_and_policies import PTEBenchmarkProfile
from v2_2_ecc_hsrm.hsrm import compute_roc_auc


ROOT_DIR = Path(__file__).resolve().parent
CACHE_DIR = ROOT_DIR / "cache"
VAL_CACHE_PATH = CACHE_DIR / "val_release_cache.json"
LOCKED_CONFIG_PATH = ROOT_DIR / "locked_config.json"


def collect_val_release_cache() -> dict[str, Any]:
    """Collect Disjoint Val (N=190 solve + N=30 relay) 3-tier telemetry on BF16 Merged Qwen + Gemma."""
    _assert_no_expandable_segments()
    _cleanup_cuda()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    assert HSRM_CKPT_PATH.exists(), "Run train_and_merge_qwen_bf16 --stage all first!"

    val_items, val_doms, _ = load_val_190()
    solve_pairs = [(ex, d) for ex, d in zip(val_items, val_doms) if d != "task1b_relay"]
    sv_exs = [x[0] for x in solve_pairs]
    sv_doms = [x[1] for x in solve_pairs]

    # 1. BF16 Merged Qwen 3-Tier + HSRM
    m_qm, tok_qm = load_qwen_bf16_text_only(str(QWEN_MERGED_DIR), gradient_checkpointing=False)
    q_col = run_qwen_3tier_with_hsrm_release(
        m_qm, tok_qm, sv_exs, sv_doms, hsrm_ckpt_path=str(HSRM_CKPT_PATH), batch_size=8, tag="rel_val_q3t"
    )
    val_records = q_col["records"]
    del m_qm
    _cleanup_cuda()

    # 2. BF16 Base Qwen AI-Kernel 3-Tier
    m_qb, tok_qb = load_qwen_bf16_text_only(QWEN_MODEL_ID, gradient_checkpointing=False)
    ak_rows, ak_vram = run_ai_kernel_3tier_bf16(m_qb, tok_qb, val_records, batch_size=8, tag="rel_val_kern")
    for rec, akr in zip(val_records, ak_rows):
        rec.update(akr)
    del m_qb
    _cleanup_cuda()

    # 3. Merged Gemma GPU-PLE PARSE & 512-tok Repair 3-Tier (skip base PARSE unless needed)
    m_gm, tok_gm = load_gemma4_text_4bit(model_id=str(GEMMA_MERGED_DIR), gradient_checkpointing=False, offload_ple_to_cpu=False)
    ft_parse, fp_vram = run_declarative_parse_masprism_batch(m_gm, tok_gm, val_records, batch_size=8, tag="rel_val_parse")
    ft_parse_auroc = compute_roc_auc(
        np.array([1 if r["qwen_ok"] else 0 for r in val_records]),
        np.array([p["p_prefill_valid"] for p in ft_parse]),
    )
    b1_parse_bench = benchmark_decl_parse_b1(m_gm, tok_gm, val_records, n_iters=12)

    for rec, pr in zip(val_records, ft_parse):
        rec["parse_p_valid"] = float(pr["p_prefill_valid"])
        rec["parse_prefill_ms"] = float(pr["prefill_ms"])
        rec["parse_prefill_tokens"] = int(pr["prefill_tokens"])
        rec["steps"] = pr["steps"]
        rec["prefix_keep_len"] = int(pr["prefix_keep_len"])
        rec["backtraced"] = bool(pr["backtraced"])

    rep_rows, rep_vram = run_gemma_repair_3tier_release(m_gm, tok_gm, val_records, batch_size=6, tag="rel_val_gem3t")
    for rec, rr in zip(val_records, rep_rows):
        rec.update(rr)
    del m_gm
    _cleanup_cuda()

    # 4. Disjoint Val Task1B-Relay (N=30)
    val_rel_exs = [_dict_to_example(r) for r in _read_jsonl(DATA_DIR / "val_task1b_relay_30.jsonl")]
    val_rel_recs, rel_vram = run_relay_bidirectional_release(
        val_rel_exs, qwen_bf16_dir=str(QWEN_MERGED_DIR), gemma_dir=str(GEMMA_MERGED_DIR), swap_roles=False
    )

    bundle = {
        "val_solve_records": val_records,
        "val_relay_records": val_rel_recs,
        "qwen_suite_wall_ms": q_col["suite_wall_ms"],
        "hsrm_b1_bench": q_col["hsrm_b1_bench"],
        "merged_ft_gemma_parse_auroc": round(float(ft_parse_auroc), 4),
        "b1_parse_bench": b1_parse_bench,
        "peak_vram_gb": round(max(float(q_col["peak_vram_gb"]), ak_vram, fp_vram, rep_vram, rel_vram), 4),
    }
    VAL_CACHE_PATH.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def calibrate_release_and_lock() -> dict[str, Any]:
    """Stratified 5-Fold OOF calibration for 1-DOF VoI-per-ms router + Readiness Gate check + SHA-256 lock."""
    bundle = json.loads(VAL_CACHE_PATH.read_text(encoding="utf-8"))
    val_records: list[dict[str, Any]] = bundle["val_solve_records"]
    val_rel_recs: list[dict[str, Any]] = bundle["val_relay_records"]
    fold_ids = _make_stratified_folds(val_records, n_folds=5, seed=20261)
    lam_grid = [round(float(x), 5) for x in np.geomspace(0.01, 0.80, 25)]
    pte_prof = PTEBenchmarkProfile()

    def _compute_5dom_projected(sm: dict[str, Any]) -> tuple[float, float]:
        d = sm["domains"]
        rel_n = max(1, len(val_rel_recs))
        rel_acc = sum(1 for r in val_rel_recs if r["correct"]) / float(rel_n)
        rel_ms = sum(float(r["e2e_ms"]) for r in val_rel_recs) / float(rel_n)
        rel_spd = float(TEXTMAS_REF_MS["task1b_relay"]) / max(1e-3, rel_ms)
        # Test-weight proportions (100:100:60:120:120 = 500)
        w5 = (
            d["gsm8k"]["acc"] * 100.0
            + d["math500"]["acc"] * 100.0
            + d["vr"]["acc"] * 60.0
            + d["task1b_solve"]["acc"] * 120.0
            + rel_acc * 120.0
        ) / 500.0
        spd5 = (d["gsm8k"]["speedup"] + d["math500"]["speedup"] + d["vr"]["speedup"] + d["task1b_solve"]["speedup"] + rel_spd) / 5.0
        return round(float(w5), 6), round(float(spd5), 4)

    def _run_cv(track_mode: str) -> dict[str, Any]:
        oof_outcomes: list[dict[str, Any]] = [None] * len(val_records)  # type: ignore
        fold_optima: list[dict[str, Any]] = []
        fold_ests: list[dict[str, float]] = []

        for f in range(5):
            tr_recs = [r for i, r in enumerate(val_records) if fold_ids[i] != f]
            va_pairs = [(i, r) for i, r in enumerate(val_records) if fold_ids[i] == f]
            va_recs = [r for _, r in va_pairs]

            est = fit_fold_voi_release_estimators(tr_recs)
            fold_ests.append(est)
            best_lam = lam_grid[12]
            best_key = (-1.0, -1.0, -1.0)
            for req_spd3 in (2.25, 2.15, 2.05, 0.0):
                found = False
                for lam in lam_grid:
                    prm = VoIReleaseParams(lambda_cost=lam, **est)
                    outs = evaluate_voi_release(tr_recs, params=prm, mode=track_mode, pte_prof=pte_prof)
                    sm = compute_final_summary_metrics(outs, relay_records=val_rel_recs)
                    if sm["speedup_3dom_math"] >= req_spd3 and sm["speedup_5dom_mean"] >= 3.00:
                        found = True
                        w5_proj, _ = _compute_5dom_projected(sm)
                        key = (round(sm["weighted_3dom_math_acc"] + 0.5 * w5_proj, 6), sm["speedup_3dom_math"], sm["total_wall_ratio_3dom"])
                        if key > best_key:
                            best_key = key
                            best_lam = lam
                if found:
                    break

            fold_optima.append({"fold": f, "lambda_cost": best_lam, "train_score": best_key[0]})
            va_prm = VoIReleaseParams(lambda_cost=best_lam, **est)
            va_outs = evaluate_voi_release(va_recs, params=va_prm, mode=track_mode, pte_prof=pte_prof)
            for (orig_i, _), out in zip(va_pairs, va_outs):
                oof_outcomes[orig_i] = out

        med_lam = round(float(np.median([x["lambda_cost"] for x in fold_optima])), 5)
        avg_est = {k: round(float(np.mean([e[k] for e in fold_ests])), 6) for k in fold_ests[0]}
        locked_prm = VoIReleaseParams(lambda_cost=med_lam, **avg_est)
        locked_val_outs = evaluate_voi_release(val_records, params=locked_prm, mode=track_mode, pte_prof=pte_prof)

        oof_summ = compute_final_summary_metrics(oof_outcomes, relay_records=val_rel_recs)
        locked_summ = compute_final_summary_metrics(locked_val_outs, relay_records=val_rel_recs)
        oof_5w, oof_spd5 = _compute_5dom_projected(oof_summ)
        locked_5w, locked_spd5 = _compute_5dom_projected(locked_summ)

        rng_bs = np.random.default_rng(20261)
        by_dom_idx: dict[str, list[int]] = {}
        for i, o in enumerate(oof_outcomes):
            by_dom_idx.setdefault(str(o["domain"]), []).append(i)
        bs_3acc, bs_3spd = [], []
        for _ in range(1000):
            sampled = []
            for idxs in by_dom_idx.values():
                for p in rng_bs.choice(idxs, size=len(idxs), replace=True):
                    sampled.append(oof_outcomes[int(p)])
            ms = compute_final_summary_metrics(sampled)
            bs_3acc.append(ms["weighted_3dom_math_acc"])
            bs_3spd.append(ms["speedup_3dom_math"])

        math_mask = [i for i, r in enumerate(val_records) if r["domain"] != "task1b_solve"]
        mcnemar_q = _mcnemar_exact(
            [bool(val_records[i]["qwen_ok"]) for i in math_mask],
            [bool(oof_outcomes[i]["correct"]) for i in math_mask],
        )

        return {
            "locked_params": asdict(locked_prm),
            "mode": track_mode,
            "dof": 1,
            "fold_optima": fold_optima,
            "oof_summary": oof_summ,
            "oof_5dom_test_weighted_acc": oof_5w,
            "oof_5dom_speedup": oof_spd5,
            "locked_val_summary": locked_summ,
            "locked_5dom_test_weighted_acc": locked_5w,
            "bootstrap_95ci": {
                "oof_3dom_acc": [round(float(np.percentile(bs_3acc, 2.5)), 4), round(float(np.percentile(bs_3acc, 97.5)), 4)],
                "oof_3dom_speedup": [round(float(np.percentile(bs_3spd, 2.5)), 4), round(float(np.percentile(bs_3spd, 97.5)), 4)],
            },
            "mcnemar_oof_vs_qwen_solo_3dom": mcnemar_q,
        }

    pure_cv = _run_cv("pure")
    kern_cv = _run_cv("kernel")

    parity = json.loads(PARITY_AUDIT_PATH.read_text(encoding="utf-8"))
    q_par = parity["qwen"]
    g_par = parity["gemma_reused_from_v240_final"]
    ko = kern_cv["oof_summary"]
    readiness_checks = {
        "oof_3dom_acc_ge_86_5": bool(ko["weighted_3dom_math_acc"] >= 0.865),
        "oof_5dom_acc_ge_92_5": bool(kern_cv["oof_5dom_test_weighted_acc"] >= 0.925),
        "oof_3dom_speedup_ge_2_15": bool(ko["speedup_3dom_math"] >= 2.15),
        "oof_5dom_speedup_ge_3_00": bool(ko["speedup_5dom_mean"] >= 3.00),
        "nonforgetting_ok": bool(q_par["nonforgetting_ok"] and g_par["nonforgetting_ok"]),
        "oplora_max_rho_k_le_1e12": bool(q_par["merge_meta"]["max_rho_k"] <= 1e-12 and g_par["merge_meta"]["max_rho_k"] <= 1e-12),
        "peak_vram_le_10_0": bool(bundle["peak_vram_gb"] <= 10.0 and q_par["vram_ok"] and g_par["vram_ok"]),
    }
    readiness_ok = all(readiness_checks.values())

    cfg_payload = {
        "version": "2.4.0-release",
        "dof_cap": 1,
        "qwen_dtype_mode": "bfloat16",
        "use_ft_gemma_parse": True,
        "merged_ft_gemma_parse_auroc": bundle["merged_ft_gemma_parse_auroc"],
        "b1_parse_bench_val": bundle["b1_parse_bench"],
        "hsrm_b1_bench_val": bundle["hsrm_b1_bench"],
        "tracks": {
            "pure": {"mode": "pure", "dof": 1, **pure_cv["locked_params"]},
            "kernel": {"mode": "kernel", "dof": 1, **kern_cv["locked_params"]},
        },
        "calibration_diagnostics": {
            "pure": pure_cv,
            "kernel": kern_cv,
        },
        "val_peak_vram_gb": bundle["peak_vram_gb"],
        "readiness_checks": readiness_checks,
        "readiness_gate_passed": readiness_ok,
    }
    canon_bytes = json.dumps(cfg_payload["tracks"], sort_keys=True).encode("utf-8")
    cfg_payload["locked_config_sha256"] = hashlib.sha256(canon_bytes).hexdigest()
    LOCKED_CONFIG_PATH.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")

    print(f"[Phase 3 LOCKED] sha256={cfg_payload['locked_config_sha256']} readiness_gate_passed={readiness_ok}", flush=True)
    for lbl, diag in (("pure", pure_cv), ("kernel", kern_cv)):
        oof_s = diag["oof_summary"]
        print(
            f"  Track {lbl:6s}: OOF 3-dom={oof_s['weighted_3dom_math_acc']*100:.2f}% @ {oof_s['speedup_3dom_math']:.2f}x (wall {oof_s['total_wall_ratio_3dom']:.2f}x) | "
            f"5-dom(TestWt)={diag['oof_5dom_test_weighted_acc']*100:.2f}% @ {oof_s['speedup_5dom_mean']:.2f}x | lam={diag['locked_params']['lambda_cost']}",
            flush=True,
        )
    print("  Readiness checks:", json.dumps(readiness_checks), flush=True)
    return cfg_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Release Disjoint Val Telemetry & 1-DOF VoI Calibration")
    parser.add_argument("--stage", choices=("val", "calibrate", "all"), default="all")
    args = parser.parse_args()

    if args.stage in ("val", "all"):
        collect_val_release_cache()
    if args.stage in ("calibrate", "all"):
        calibrate_release_and_lock()


if __name__ == "__main__":
    main()

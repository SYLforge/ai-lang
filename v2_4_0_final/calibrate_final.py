"""Step 3: Zero-Leakage Contamination Audit, Pool B Pre-Gen Gate, Val 3-Tier Collection & 1-DOF Bayes VoI OOF Calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import torch

from ai_lang.models import load_causal_lm
from v2_1_interagent.gemma_overlay import load_gemma4_text_4bit
from v2_2_ecc_hsrm.data_and_audit import build_all_forbidden_eval_hashes
from v2_hangul.data import _normalize_problem_for_dedup as _norm_text, _problem_sha256 as _sha256_text
from v2_2_ecc_hsrm.hsrm import compute_roc_auc
from v2_4_0_declarative.build_corpus import DATA_DIR, _dict_to_example, _read_jsonl
from v2_4_0_declarative.calibrate_router import TEXTMAS_REF_MS, _make_stratified_folds, _mcnemar_exact
from v2_4_0_declarative.declarative_format import SYS_DECL_SOLVE
from v2_4_0_declarative.parse_masprism import benchmark_decl_parse_b1, run_declarative_parse_masprism_batch
from v2_4_0_declarative.train_declarative_oplora import HSRM_CKPT_PATH, QWEN_MODEL_ID, load_val_190
from v2_4_0_tournament.pte_and_policies import PTEBenchmarkProfile
from v2_4_0_final.bayes_router import (
    BayesVoIParams,
    PreGenPrefillGate,
    evaluate_bayes_policy,
    fit_fold_voi_estimators,
    fit_pregen_gate_on_pool_b,
)
from v2_4_0_final.merge_oplora import (
    GEMMA_MERGED_DIR,
    PARITY_AUDIT_PATH,
    QWEN_MERGED_DIR,
    _assert_no_expandable_segments,
    _cleanup_cuda,
    load_merged_qwen,
)
from v2_4_0_final.tiered_inference import (
    extract_prompt_hidden_states_prefill,
    run_ai_kernel_3tier,
    run_gemma_repair_3tier,
    run_qwen_3tier_with_hsrm,
)
from v2_4_0_final.zebralogic_eval import load_virgin_zebralogic_80
from v2_1_interagent.stageA_textmas import _format_qwen_chat


ROOT_DIR = Path(__file__).resolve().parent
CKPT_DIR = ROOT_DIR / "checkpoints"
CACHE_DIR = ROOT_DIR / "cache"
PREGEN_GATE_PATH = CKPT_DIR / "pregen_gate.pt"
POOL_B_CACHE_PATH = CACHE_DIR / "pool_b_final_cache.pt"
VAL_CACHE_PATH = CACHE_DIR / "val_final_cache.json"
CONTAM_PATH = ROOT_DIR / "contamination_audit.json"
LOCKED_CONFIG_PATH = ROOT_DIR / "locked_config.json"


def _load_chosen_qwen_4bit() -> bool:
    assert PARITY_AUDIT_PATH.exists(), "Run v2_4_0_final.merge_oplora --stage all first!"
    audit = json.loads(PARITY_AUDIT_PATH.read_text(encoding="utf-8"))
    return str(audit["qwen"]["chosen_dtype_mode"]) == "nf4"


def run_contamination_audit_final() -> dict[str, Any]:
    """Verify ZERO overlaps across all training pools, Disjoint Val, Frozen Test, SVAMP, General, and ZebraLogic (80)."""
    forb = build_all_forbidden_eval_hashes(val_seed=20261, svamp_seed=42)
    f_shas = set(forb["all_shas"])
    f_norms = set(forb["all_norms"])
    f_prefixes = set(forb["all_prefixes"])

    zl_items = load_virgin_zebralogic_80(n_samples=80, seed=20264)
    zl_shas: set[str] = set()
    zl_norms: set[str] = set()
    for z in zl_items:
        for txt in (z["puzzle"], z["query"]):
            nt = _norm_text(txt)
            zl_shas.add(_sha256_text(txt))
            zl_shas.add(_sha256_text(nt))
            zl_norms.add(nt)

    pool_files = [
        "qwen_declarative_train.jsonl",
        "gemma_declarative_train.jsonl",
        "hsrm_holdout_pool.jsonl",
        "replay_shared_450.jsonl",
    ]
    file_checks: dict[str, Any] = {}
    tot_test_ov = 0
    tot_zl_ov = 0
    for fn in pool_files:
        rows = _read_jsonl(DATA_DIR / fn)
        ov_eval = 0
        ov_zl = 0
        for r in rows:
            for key in ("receiver_query", "sender_input", "user_msg", "dedup_text"):
                val = str(r.get(key, "") or "").strip()
                if not val:
                    continue
                nt = _norm_text(val)
                if (_sha256_text(val) in f_shas) or (_sha256_text(nt) in f_shas) or (nt in f_norms) or (nt[:80] in f_prefixes):
                    ov_eval += 1
                    break
                if (_sha256_text(val) in zl_shas) or (nt in zl_norms):
                    ov_zl += 1
                    break
        tot_test_ov += ov_eval
        tot_zl_ov += ov_zl
        file_checks[fn] = {"rows": len(rows), "eval_overlaps": ov_eval, "zebralogic_overlaps": ov_zl}

    # Check Disjoint Val vs ZebraLogic as well
    val_items, _, _ = load_val_190()
    val_zl_ov = 0
    for ex in val_items:
        nt = _norm_text(ex.receiver_query)
        if (_sha256_text(ex.receiver_query) in zl_shas) or (nt in zl_norms):
            val_zl_ov += 1

    base_contam = json.loads(Path("v2_4_0_declarative/contamination_audit.json").read_text(encoding="utf-8"))
    out = {
        "zero_contamination": bool(tot_test_ov == 0 and tot_zl_ov == 0 and val_zl_ov == 0 and base_contam["val_test_overlaps"] == 0),
        "test_overlaps": tot_test_ov,
        "val_test_overlaps": int(base_contam["val_test_overlaps"]),
        "svamp_vs_val_overlaps": int(base_contam["svamp_vs_val_overlaps"]),
        "zebralogic_overlaps": tot_zl_ov + val_zl_ov,
        "strict_isolation_cross_model_outputs": int(base_contam["strict_isolation_cross_model_outputs"]),
        "zebralogic_count": len(zl_items),
        "files": file_checks,
    }
    CONTAM_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    assert out["test_overlaps"] == 0 and out["zebralogic_overlaps"] == 0, f"Leakage detected: {out}"
    return out


def compute_final_summary_metrics(
    outcomes: Sequence[dict[str, Any]],
    relay_records: Sequence[dict[str, Any]] | None = None,
    svamp_textmas_ref_ms: float | None = None,
) -> dict[str, Any]:
    """Compute Domain-Mean Speedups AND exact Total Wall-Clock Ratios (`ΣT_base / ΣT_sys`)."""
    ref_map = dict(TEXTMAS_REF_MS)
    if svamp_textmas_ref_ms is not None and svamp_textmas_ref_ms > 0.0:
        ref_map["svamp_ood"] = float(svamp_textmas_ref_ms)

    by_dom: dict[str, list[dict[str, Any]]] = {}
    for o in outcomes:
        by_dom.setdefault(str(o["domain"]), []).append(o)

    dom_stats: dict[str, Any] = {}
    for dom, lst in by_dom.items():
        n = len(lst)
        acc = float(sum(1 for x in lst if x["correct"]) / max(1, n))
        avg_ms = float(sum(float(x["e2e_ms"]) for x in lst) / max(1, n))
        ref_ms = float(ref_map.get(dom, 2942.56))
        spd = ref_ms / max(1e-3, avg_ms)
        dom_stats[dom] = {
            "n": n,
            "acc": acc,
            "e2e_ms": avg_ms,
            "total_sys_ms": float(sum(float(x["e2e_ms"]) for x in lst)),
            "total_base_ms": float(ref_ms * n),
            "speedup": spd,
            "avg_pte": float(sum(float(x.get("pte", 0.0)) for x in lst) / max(1, n)),
            "avg_wire_bytes": float(sum(float(x.get("wire_bytes", 0.0)) for x in lst) / max(1, n)),
        }

    if relay_records:
        rn = len(relay_records)
        r_acc = float(sum(1 for x in relay_records if x["correct"]) / max(1, rn))
        r_ms = float(sum(float(x["e2e_ms"]) for x in relay_records) / max(1, rn))
        r_ref = float(ref_map["task1b_relay"])
        dom_stats["task1b_relay"] = {
            "n": rn,
            "acc": r_acc,
            "e2e_ms": r_ms,
            "total_sys_ms": float(sum(float(x["e2e_ms"]) for x in relay_records)),
            "total_base_ms": float(r_ref * rn),
            "speedup": float(r_ref / max(1e-3, r_ms)),
            "avg_wire_bytes": float(sum(float(x.get("wire_bytes", 0.0)) for x in relay_records) / max(1, rn)),
        }

    math_3 = [o for o in outcomes if o["domain"] not in ("task1b_solve", "task1b_relay", "svamp_ood")]
    math_3_doms = [d for d in dom_stats if d not in ("task1b_solve", "task1b_relay", "svamp_ood")]
    w3_acc = float(sum(1 for x in math_3 if x["correct"]) / max(1, len(math_3)))
    if math_3_doms:
        spd_3_mean = float(sum(dom_stats[d]["speedup"] for d in math_3_doms) / max(1, len(math_3_doms)))
        tot_base_3 = sum(dom_stats[d]["total_base_ms"] for d in math_3_doms)
        tot_sys_3 = sum(dom_stats[d]["total_sys_ms"] for d in math_3_doms)
        wall_ratio_3 = float(tot_base_3 / max(1e-3, tot_sys_3))
    else:
        spd_3_mean, wall_ratio_3 = 1.0, 1.0

    all_5 = [o for o in outcomes if o["domain"] != "svamp_ood"] + list(relay_records or [])
    dom5_keys = [d for d in dom_stats if d != "svamp_ood"]
    w5_acc = float(sum(1 for x in all_5 if x["correct"]) / max(1, len(all_5)))
    if dom5_keys:
        spd_5_mean = float(sum(dom_stats[d]["speedup"] for d in dom5_keys) / max(1, len(dom5_keys)))
        tot_base_5 = sum(dom_stats[d]["total_base_ms"] for d in dom5_keys)
        tot_sys_5 = sum(dom_stats[d]["total_sys_ms"] for d in dom5_keys)
        wall_ratio_5 = float(tot_base_5 / max(1e-3, tot_sys_5))
    else:
        spd_5_mean, wall_ratio_5 = 1.0, 1.0

    svamp_acc = float(dom_stats["svamp_ood"]["acc"]) if "svamp_ood" in dom_stats else None
    svamp_spd = float(dom_stats["svamp_ood"]["speedup"]) if "svamp_ood" in dom_stats else None

    return {
        "weighted_3dom_math_acc": round(w3_acc, 6),
        "speedup_3dom_math": round(spd_3_mean, 4),
        "total_wall_ratio_3dom": round(wall_ratio_3, 4),
        "weighted_5dom_acc": round(w5_acc, 6),
        "speedup_5dom_mean": round(spd_5_mean, 4),
        "total_wall_ratio_5dom": round(wall_ratio_5, 4),
        "svamp_ood_acc": round(svamp_acc, 6) if svamp_acc is not None else None,
        "svamp_ood_speedup": round(svamp_spd, 4) if svamp_spd is not None else None,
        "domains": dom_stats,
    }


def score_pregen_gate_records(
    gate_path: Path,
    h_prompt: torch.Tensor,
    prompt_lens: Sequence[int],
    records: list[dict[str, Any]],
    pregen_ms_list: Sequence[float] | None = None,
) -> None:
    """Attach zero-leakage Pre-Gen Prefill Gate predictions `pg_p_decl/pg_p_kern/pg_t_*` to records."""
    ckpt = torch.load(gate_path, map_location="cpu", weights_only=True)
    gate = PreGenPrefillGate(hidden_dim=int(ckpt["hidden_dim"]), num_layers=int(ckpt["num_layers"]))
    gate.load_state_dict(ckpt["state_dict"])
    gate.eval()
    with torch.no_grad():
        plen_t = torch.tensor(list(prompt_lens), dtype=torch.float32)
        p_d, p_k, t_d, t_k = gate(h_prompt.float(), plen_t)
    for idx, rec in enumerate(records):
        rec["pg_p_decl"] = float(p_d[idx].item())
        rec["pg_p_kern"] = float(p_k[idx].item())
        rec["pg_t_decl_ms"] = float(t_d[idx].item())
        rec["pg_t_kern_ms"] = float(t_k[idx].item())
        if pregen_ms_list is not None:
            rec["pregen_prefill_ms"] = float(pregen_ms_list[idx])


def fit_pool_b_pregen_gate() -> dict[str, Any]:
    """Run Merged Qwen 3-Tier + Base AI-Kernel 3-Tier on Disjoint Pool B (`N=600`) to train `pregen_gate.pt`."""
    _assert_no_expandable_segments()
    _cleanup_cuda()
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    qwen_4bit = _load_chosen_qwen_4bit()

    pool_b = [_dict_to_example(r) for r in _read_jsonl(DATA_DIR / "hsrm_holdout_pool.jsonl")]
    pool_b_doms = ["vr" if ex.task_type == "vr" else ("math500" if ex.task_type == "math_train" else ex.task_type) for ex in pool_b]

    m_qm, tok_qm = load_merged_qwen(load_in_4bit=qwen_4bit)
    q_col = run_qwen_3tier_with_hsrm(
        m_qm, tok_qm, pool_b, pool_b_doms, hsrm_ckpt_path=str(HSRM_CKPT_PATH), batch_size=8, tag="pool_b_q3t"
    )
    del m_qm
    _cleanup_cuda()

    m_qb, tok_qb = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    ak_rows, ak_vram = run_ai_kernel_3tier(m_qb, tok_qb, q_col["records"], batch_size=8, tag="pool_b_kern")
    del m_qb
    _cleanup_cuda()

    from v2_hangul.data import verify_answer

    y_decl = q_col["labels"].float()
    y_kern = torch.tensor(
        [1.0 if (kr["kernel_ans"] and verify_answer(kr["kernel_ans"], rec["gold"], rec["task_type"])) else 0.0 for kr, rec in zip(ak_rows, q_col["records"])],
        dtype=torch.float32,
    )
    t_decl = torch.tensor([float(rec["qwen_ms"]) for rec in q_col["records"]], dtype=torch.float32)
    t_kern = torch.tensor([float(kr["kernel_ms"]) for kr in ak_rows], dtype=torch.float32)
    plen = torch.tensor([int(rec["qwen_prompt_len"]) for rec in q_col["records"]], dtype=torch.float32)

    gate = fit_pregen_gate_on_pool_b(q_col["h_prompt"], plen, y_decl, y_kern, t_decl, t_kern, seed=202649)
    torch.save(
        {
            "state_dict": gate.state_dict(),
            "hidden_dim": int(q_col["h_prompt"].shape[-1]),
            "num_layers": int(q_col["h_prompt"].shape[1]),
            "pool_b_n": len(pool_b),
            "pool_b_decl_acc": round(float(y_decl.mean().item()), 4),
            "pool_b_kern_acc": round(float(y_kern.mean().item()), 4),
            "peak_vram_gb": max(float(q_col["peak_vram_gb"]), float(ak_vram)),
        },
        PREGEN_GATE_PATH,
    )
    print(
        f"[Pool B Pre-Gen Gate DONE] N={len(pool_b)} decl_acc={float(y_decl.mean()):.3f} kern_acc={float(y_kern.mean()):.3f}",
        flush=True,
    )
    return {"pool_b_decl_acc": float(y_decl.mean()), "pool_b_kern_acc": float(y_kern.mean()), "peak_vram_gb": max(float(q_col["peak_vram_gb"]), float(ak_vram))}


def collect_val_final_cache() -> dict[str, Any]:
    """Collect full Disjoint Val (N=190) 3-Tier telemetry using Merged Qwen, Base AI-Kernel, and Merged Gemma."""
    _assert_no_expandable_segments()
    _cleanup_cuda()
    assert PREGEN_GATE_PATH.exists(), "Run --stage pool-b first!"
    qwen_4bit = _load_chosen_qwen_4bit()

    val_items, val_doms, _ = load_val_190()
    solve_pairs = [(ex, d) for ex, d in zip(val_items, val_doms) if d != "task1b_relay"]
    sv_exs = [x[0] for x in solve_pairs]
    sv_doms = [x[1] for x in solve_pairs]

    # 1. Merged Qwen 3-Tier + HSRM + Pre-Gen Prefill Gate latency
    m_qm, tok_qm = load_merged_qwen(load_in_4bit=qwen_4bit)
    q_col = run_qwen_3tier_with_hsrm(
        m_qm, tok_qm, sv_exs, sv_doms, hsrm_ckpt_path=str(HSRM_CKPT_PATH), batch_size=8, tag="val_qwen_3t"
    )
    val_records = q_col["records"]

    pg_prompts = [_format_qwen_chat(tok_qm, SYS_DECL_SOLVE, ex.receiver_query) for ex in sv_exs]
    h_pg, pg_ms, pg_plens, pg_vram = extract_prompt_hidden_states_prefill(
        m_qm, tok_qm, pg_prompts, sv_doms, batch_size=8, tag="val_pregen_pf"
    )
    score_pregen_gate_records(PREGEN_GATE_PATH, h_pg, pg_plens, val_records, pregen_ms_list=pg_ms)
    del m_qm
    _cleanup_cuda()

    # 2. Base Qwen AI-Kernel 3-Tier
    m_qb, tok_qb = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    ak_rows, ak_vram = run_ai_kernel_3tier(m_qb, tok_qb, val_records, batch_size=8, tag="val_kern_3t")
    for rec, akr in zip(val_records, ak_rows):
        rec.update(akr)
    del m_qb
    _cleanup_cuda()

    # 3. PARSE AUROC check (Base vs Merged Gemma GPU-PLE) + Merged Gemma 3-Tier MASPrism Repair
    base_g, tok_gb = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=False)
    base_parse, bp_vram = run_declarative_parse_masprism_batch(base_g, tok_gb, val_records, batch_size=8, tag="val_base_parse")
    base_parse_auroc = compute_roc_auc(np.array([1 if r["qwen_ok"] else 0 for r in val_records]), np.array([p["p_prefill_valid"] for p in base_parse]))
    del base_g
    _cleanup_cuda()

    m_gm, tok_gm = load_gemma4_text_4bit(model_id=str(GEMMA_MERGED_DIR), gradient_checkpointing=False, offload_ple_to_cpu=False)
    ft_parse, fp_vram = run_declarative_parse_masprism_batch(m_gm, tok_gm, val_records, batch_size=8, tag="val_merged_parse")
    ft_parse_auroc = compute_roc_auc(np.array([1 if r["qwen_ok"] else 0 for r in val_records]), np.array([p["p_prefill_valid"] for p in ft_parse]))
    b1_parse_bench = benchmark_decl_parse_b1(m_gm, tok_gm, val_records, n_iters=12)

    use_ft_parse = bool(ft_parse_auroc >= base_parse_auroc)
    chosen_parse = ft_parse if use_ft_parse else base_parse
    for rec, pr in zip(val_records, chosen_parse):
        rec["parse_p_valid"] = float(pr["p_prefill_valid"])
        rec["parse_prefill_ms"] = float(pr["prefill_ms"])
        rec["parse_prefill_tokens"] = int(pr["prefill_tokens"])
        rec["steps"] = pr["steps"]
        rec["prefix_keep_len"] = int(pr["prefix_keep_len"])
        rec["backtraced"] = bool(pr["backtraced"])

    rep_rows, rep_vram = run_gemma_repair_3tier(m_gm, tok_gm, val_records, batch_size=6, tag="val_gemma_rep3t")
    for rec, rr in zip(val_records, rep_rows):
        rec.update(rr)
    del m_gm
    _cleanup_cuda()

    bundle = {
        "val_solve_records": val_records,
        "qwen_suite_wall_ms": q_col["suite_wall_ms"],
        "hsrm_b1_bench": q_col["hsrm_b1_bench"],
        "parse_auroc_comparison": {
            "base_gemma_parse_auroc": round(float(base_parse_auroc), 4),
            "merged_ft_gemma_parse_auroc": round(float(ft_parse_auroc), 4),
            "use_ft_gemma_parse": use_ft_parse,
        },
        "b1_parse_bench": b1_parse_bench,
        "peak_vram_gb": round(max(float(q_col["peak_vram_gb"]), pg_vram, ak_vram, bp_vram, fp_vram, rep_vram), 4),
    }
    VAL_CACHE_PATH.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    return bundle


def calibrate_bayes_oof_and_lock() -> dict[str, Any]:
    """5-Fold OOF calibration for 1-DOF `lambda_cost` (+ optional Pre-Gen Gate), Bootstrap 95% CI, and SHA-256 lock."""
    bundle = json.loads(VAL_CACHE_PATH.read_text(encoding="utf-8"))
    val_records: list[dict[str, Any]] = bundle["val_solve_records"]
    fold_ids = _make_stratified_folds(val_records, n_folds=5, seed=20261)
    lam_grid = [round(float(x), 5) for x in np.geomspace(0.005, 0.50, 25)]
    pte_prof = PTEBenchmarkProfile()

    def _run_cv(track_mode: str, use_pregen: bool) -> dict[str, Any]:
        oof_outcomes: list[dict[str, Any]] = [None] * len(val_records)  # type: ignore
        fold_optima: list[dict[str, Any]] = []
        fold_ests: list[dict[str, float]] = []

        for f in range(5):
            tr_recs = [r for i, r in enumerate(val_records) if fold_ids[i] != f]
            va_pairs = [(i, r) for i, r in enumerate(val_records) if fold_ids[i] == f]
            va_recs = [r for _, r in va_pairs]

            est = fit_fold_voi_estimators(tr_recs)
            fold_ests.append(est)
            best_lam = lam_grid[12]
            best_key = (-1.0, -1.0, -1.0)
            for req_spd3 in (2.15, 2.05, 1.85, 0.0):
                found = False
                for lam in lam_grid:
                    prm = BayesVoIParams(lambda_cost=lam, use_pregen_gate=use_pregen, **est)
                    outs = evaluate_bayes_policy(tr_recs, params=prm, mode=track_mode, pte_prof=pte_prof)
                    sm = compute_final_summary_metrics(outs)
                    if sm["speedup_3dom_math"] >= req_spd3:
                        found = True
                        key = (sm["weighted_3dom_math_acc"], sm["speedup_3dom_math"], sm["total_wall_ratio_3dom"])
                        if key > best_key:
                            best_key = key
                            best_lam = lam
                if found:
                    break

            fold_optima.append({"fold": f, "lambda_cost": best_lam, "train_3dom_acc": best_key[0]})
            va_prm = BayesVoIParams(lambda_cost=best_lam, use_pregen_gate=use_pregen, **est)
            va_outs = evaluate_bayes_policy(va_recs, params=va_prm, mode=track_mode, pte_prof=pte_prof)
            for (orig_i, _), out in zip(va_pairs, va_outs):
                oof_outcomes[orig_i] = out

        med_lam = round(float(np.median([x["lambda_cost"] for x in fold_optima])), 5)
        avg_est = {k: round(float(np.mean([e[k] for e in fold_ests])), 6) for k in fold_ests[0]}
        locked_prm = BayesVoIParams(lambda_cost=med_lam, use_pregen_gate=use_pregen, **avg_est)
        locked_val_outs = evaluate_bayes_policy(val_records, params=locked_prm, mode=track_mode, pte_prof=pte_prof)

        oof_summ = compute_final_summary_metrics(oof_outcomes)
        locked_summ = compute_final_summary_metrics(locked_val_outs)

        rng_bs = np.random.default_rng(20261)
        by_dom_idx: dict[str, list[int]] = {}
        for i, o in enumerate(oof_outcomes):
            by_dom_idx.setdefault(str(o["domain"]), []).append(i)
        bs_3acc, bs_3spd, bs_3wall = [], [], []
        for _ in range(1000):
            sampled = []
            for idxs in by_dom_idx.values():
                for p in rng_bs.choice(idxs, size=len(idxs), replace=True):
                    sampled.append(oof_outcomes[int(p)])
            ms = compute_final_summary_metrics(sampled)
            bs_3acc.append(ms["weighted_3dom_math_acc"])
            bs_3spd.append(ms["speedup_3dom_math"])
            bs_3wall.append(ms["total_wall_ratio_3dom"])

        math_mask = [i for i, r in enumerate(val_records) if r["domain"] != "task1b_solve"]
        mcnemar_q = _mcnemar_exact(
            [bool(val_records[i]["qwen_ok"]) for i in math_mask],
            [bool(oof_outcomes[i]["correct"]) for i in math_mask],
        )

        from dataclasses import asdict

        return {
            "locked_params": asdict(locked_prm),
            "mode": track_mode,
            "dof": 1,
            "fold_optima": fold_optima,
            "oof_summary": oof_summ,
            "locked_val_summary": locked_summ,
            "bootstrap_95ci": {
                "oof_3dom_acc": [round(float(np.percentile(bs_3acc, 2.5)), 4), round(float(np.percentile(bs_3acc, 97.5)), 4)],
                "oof_3dom_speedup": [round(float(np.percentile(bs_3spd, 2.5)), 4), round(float(np.percentile(bs_3spd, 97.5)), 4)],
                "oof_3dom_wall_ratio": [round(float(np.percentile(bs_3wall, 2.5)), 4), round(float(np.percentile(bs_3wall, 97.5)), 4)],
            },
            "mcnemar_oof_vs_qwen_solo_3dom": mcnemar_q,
        }

    pure_cv = _run_cv("pure", use_pregen=False)
    kern_no_pg = _run_cv("kernel", use_pregen=False)
    kern_with_pg = _run_cv("kernel", use_pregen=True)

    # Strict Keep Rule: enable Pre-Gen Prefill Gate ONLY IF 5-Fold OOF strictly beats BOTH accuracy and speed
    keep_pregen = bool(
        kern_with_pg["oof_summary"]["weighted_3dom_math_acc"] > kern_no_pg["oof_summary"]["weighted_3dom_math_acc"]
        and kern_with_pg["oof_summary"]["speedup_3dom_math"] > kern_no_pg["oof_summary"]["speedup_3dom_math"]
        and kern_with_pg["oof_summary"]["total_wall_ratio_3dom"] > kern_no_pg["oof_summary"]["total_wall_ratio_3dom"]
    )
    chosen_kernel = kern_with_pg if keep_pregen else kern_no_pg

    qwen_4bit = _load_chosen_qwen_4bit()
    cfg_payload = {
        "version": "2.4.0-final",
        "dof_cap": 1,
        "qwen_dtype_mode": "nf4" if qwen_4bit else "bf16",
        "use_ft_gemma_parse": bool(bundle["parse_auroc_comparison"]["use_ft_gemma_parse"]),
        "use_pregen_gate": keep_pregen,
        "parse_auroc_comparison": bundle["parse_auroc_comparison"],
        "b1_parse_bench_val": bundle["b1_parse_bench"],
        "hsrm_b1_bench_val": bundle["hsrm_b1_bench"],
        "tracks": {
            "pure": {"mode": "pure", "dof": 1, **pure_cv["locked_params"]},
            "kernel": {"mode": "kernel", "dof": 1, **chosen_kernel["locked_params"]},
        },
        "calibration_diagnostics": {
            "pure": pure_cv,
            "kernel_no_pregen_gate": kern_no_pg,
            "kernel_with_pregen_gate": kern_with_pg,
            "pregen_gate_strictly_better_oof": keep_pregen,
        },
        "val_peak_vram_gb": bundle["peak_vram_gb"],
    }
    canon_bytes = json.dumps(cfg_payload["tracks"], sort_keys=True).encode("utf-8")
    cfg_payload["locked_config_sha256"] = hashlib.sha256(canon_bytes).hexdigest()

    LOCKED_CONFIG_PATH.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
    print(f"[Phase 3 LOCKED] sha256={cfg_payload['locked_config_sha256']} use_pregen_gate={keep_pregen}", flush=True)
    for lbl, diag in (("pure", pure_cv), ("kernel", chosen_kernel)):
        oof_s = diag["oof_summary"]
        print(
            f"  Track {lbl:6s}: OOF 3-dom={oof_s['weighted_3dom_math_acc']*100:.2f}% @ {oof_s['speedup_3dom_math']:.2f}x (wall {oof_s['total_wall_ratio_3dom']:.2f}x) | lambda={diag['locked_params']['lambda_cost']}",
            flush=True,
        )
    return cfg_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="v2_4_0_final Contamination Audit, Pool B PreGen Gate & Bayes VoI Calibration")
    parser.add_argument("--stage", choices=("contam", "pool-b", "val", "calibrate", "all"), default="all")
    args = parser.parse_args()

    if args.stage in ("contam", "all"):
        print(json.dumps(run_contamination_audit_final(), indent=2), flush=True)
    if args.stage in ("pool-b", "all"):
        fit_pool_b_pregen_gate()
    if args.stage in ("val", "all"):
        collect_val_final_cache()
    if args.stage in ("calibrate", "all"):
        calibrate_bayes_oof_and_lock()


if __name__ == "__main__":
    main()

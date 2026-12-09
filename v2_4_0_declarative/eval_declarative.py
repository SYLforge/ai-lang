"""Phase 4: STRICTLY 1-Shot Frozen Test (N=500) + Unseen SVAMP OOD (N=100) Evaluation & Honest Adjudication."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from peft import PeftModel
import torch

from ai_lang.models import load_causal_lm
from v2_1_interagent.gemma_overlay import load_gemma4_text_4bit
from v2_2_ecc_hsrm.data_and_audit import load_svamp_ood_eval
from v2_2_ecc_hsrm.hsrm import BatchedHSRMEnsemble, load_hsrm_ensemble
from v2_3_0_beta.anchors import run_beta_firewall_60
from v2_4_0_tournament.ai_kernel import verify_kernel_zero_digits
from v2_4_0_tournament.pte_and_policies import PTEBenchmarkProfile
from v2_4_0_declarative.calibrate_router import (
    LOCKED_CONFIG_PATH,
    compute_summary_metrics,
    run_ai_kernel_batch,
    run_gemma_masprism_repair_batch,
    run_task1b_relay_pair,
)
from v2_4_0_declarative.declarative_format import run_declarative_firewall_60, verify_zero_digits_v240
from v2_4_0_declarative.parse_masprism import benchmark_decl_parse_b1, run_declarative_parse_masprism_batch
from v2_4_0_declarative.plotting import render_declarative_pareto_4panel
from v2_4_0_declarative.router import audit_zero_domain_rules_v240, evaluate_policy_records
from v2_4_0_declarative.train_declarative_oplora import (
    CACHE_DIR,
    GEMMA_CKPT_DIR,
    GEMMA_SVD_CACHE,
    HSRM_CKPT_PATH,
    QWEN_CKPT_DIR,
    QWEN_MODEL_ID,
    QWEN_SVD_CACHE,
    RESULTS_DIR,
    _assert_no_expandable_segments,
    _cleanup_cuda,
    collect_qwen_declarative_with_hsrm,
    load_oplora_adapter,
    run_preflight_6,
)
from v2_hangul.data import CommExample, get_frozen_eval_suites


ROOT_DIR = Path(__file__).resolve().parent
EVAL_OUT_PATH = ROOT_DIR / "v2_4_0_declarative_eval.json"
CONTAM_PATH = ROOT_DIR / "contamination_audit.json"
FIG_PNG = ROOT_DIR / "fig_v2_4_0_declarative_pareto.png"
FIG_PDF = ROOT_DIR / "fig_v2_4_0_declarative_pareto.pdf"

TOURN_EVAL_REF = Path("v2_4_0_tournament/results/v2_4_0_tournament_eval.json")
BETA_EVAL_REF = Path("v2_3_0_beta/results/v2_3_0_beta_eval.json")


def _load_frozen_test_and_svamp() -> tuple[list[CommExample], list[str], list[CommExample]]:
    frozen = get_frozen_eval_suites()
    svamp = load_svamp_ood_eval(max_samples=100, seed=42)
    solve_exs: list[CommExample] = []
    solve_doms: list[str] = []
    for dom in ("gsm8k", "math500", "v1_p3_mix", "task1b_solve"):
        for ex in frozen[dom]:
            solve_exs.append(ex)
            solve_doms.append(dom)
    for ex in svamp:
        solve_exs.append(ex)
        solve_doms.append("svamp_ood")
    relay_exs = list(frozen["task1b_relay"])
    return solve_exs, solve_doms, relay_exs


def _load_frozen_reference_baselines() -> dict[str, Any]:
    tourn = json.loads(TOURN_EVAL_REF.read_text(encoding="utf-8"))

    baselines = tourn["baselines"]
    v22_doms = baselines["ai_lang_2_2_domains"]
    v232_prim = tourn["ai_lang_kernel_primary"]

    def _dom_acc_map(doms_dict: dict[str, Any]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k in ("gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay", "svamp_ood"):
            if k in doms_dict:
                v = doms_dict[k]
                out[k] = float(v["acc"] if "acc" in v else v["accuracy"])
        return out

    return {
        "textmas_nl": baselines["textmas_nl"],
        "tool_only_standard_tir": {
            "weighted_3dom_math_acc": tourn["tool_only_standard_tir"]["weighted_3dom_math_acc"],
            "speedup_3dom_math": tourn["tool_only_standard_tir"]["speedup_3dom_math"],
            "weighted_5dom_acc": tourn["tool_only_standard_tir"]["weighted_5dom_acc"],
            "speedup_5dom_mean": tourn["tool_only_standard_tir"]["speedup_5dom_mean"],
            "svamp_ood_acc": tourn["tool_only_standard_tir"]["svamp_ood_acc"],
        },
        "ai_lang_2_2_curve": baselines["ai_lang_2_2_curve"],
        "ai_lang_2_3_0_beta_curve": baselines["ai_lang_2_3_0_beta_curve"],
        "ai_lang_2_3_2_primary": {
            "weighted_3dom_math_acc": v232_prim["weighted_3dom_math_acc"],
            "speedup_3dom_math": v232_prim["speedup_3dom_math"],
            "weighted_5dom_acc": v232_prim["weighted_5dom_acc"],
            "speedup_5dom_mean": v232_prim["speedup_5dom_mean"],
            "svamp_ood_acc": v232_prim["svamp_ood_acc"],
        },
        "textmas_domains": {k: float(v["textmas_acc"]) for k, v in v22_doms.items() if "textmas_acc" in v},
        "v22_domains": {k: float(v["v2_2_acc"]) for k, v in v22_doms.items() if "v2_2_acc" in v},
        "v232_domains": _dom_acc_map(v232_prim["domains"]),
    }


def _extract_pareto_frontier_pts(
    records: list[dict[str, Any]],
    relay_records: list[dict[str, Any]],
    mode: str,
    pte_prof: PTEBenchmarkProfile,
) -> list[dict[str, Any]]:
    """Evaluate fixed grid purely for plotting Pareto trajectory (never used for test selection!)."""
    pts: list[dict[str, Any]] = []
    for tf, tp in (
        (0.0, 0.0),
        (0.45, 0.85),
        (0.55, 0.70),
        (0.65, 0.65),
        (0.75, 0.60),
        (0.85, 0.55),
        (0.95, 0.85),
        (1.01, 1.01),
    ):
        outs = evaluate_policy_records(records, tau_fast=tf, tau_parse=tp, mode=mode, pte_prof=pte_prof)
        sm = compute_summary_metrics(outs, relay_records=relay_records)
        pts.append(
            {
                "name": f"{mode}_tf={tf:.2f}_tp={tp:.2f}",
                "weighted_3dom_math_acc": sm["weighted_3dom_math_acc"],
                "speedup_3dom_math": sm["speedup_3dom_math"],
                "weighted_5dom_acc": sm["weighted_5dom_acc"],
                "speedup_5dom_mean": sm["speedup_5dom_mean"],
                "svamp_ood_acc": sm["svamp_ood_acc"],
            }
        )
    return pts


def run_locked_oneshot_eval() -> dict[str, Any]:
    """Execute STRICTLY ONE Frozen Test (N=500) + SVAMP OOD (N=100) evaluation from locked_config.json."""
    _assert_no_expandable_segments()
    _cleanup_cuda()

    # Verify locked_config SHA-256
    cfg = json.loads(LOCKED_CONFIG_PATH.read_text(encoding="utf-8"))
    expected_sha = hashlib.sha256(json.dumps(cfg["tracks"], sort_keys=True).encode("utf-8")).hexdigest()
    assert expected_sha == cfg["locked_config_sha256"], "locked_config.json SHA-256 mismatch!"

    # Mandatory pre-flight check before full evaluation
    preflight = run_preflight_6()
    solve_exs, solve_doms, relay_exs = _load_frozen_test_and_svamp()

    # Stage 1: Qwen Declarative OPLoRA + Fresh 0-ms HSRM
    base_q, tok_q = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    model_q = load_oplora_adapter(base_q, QWEN_CKPT_DIR, QWEN_SVD_CACHE, fold_for_eval=True)
    q_col = collect_qwen_declarative_with_hsrm(model_q, tok_q, solve_exs, solve_doms, batch_size=8, max_new_tokens=512, vram_limit_gb=10.0, tag="test_qwen")

    probes, _ = load_hsrm_ensemble(str(HSRM_CKPT_PATH), device="cuda")
    ens = BatchedHSRMEnsemble.from_probes(probes).to("cuda")
    with torch.no_grad():
        probs_h = ens(q_col["states"].to("cuda"), q_col["scalars"].to("cuda")).detach().cpu().tolist()
    test_records = q_col["records"]
    for rec, hp in zip(test_records, probs_h):
        rec["hsrm_prob"] = float(hp)
    del model_q, base_q, ens, probes
    _cleanup_cuda()

    # Stage 1B: AI-Kernel execution (Base Qwen3.5-4B)
    base_qk, tok_qk = load_causal_lm(QWEN_MODEL_ID, dtype=torch.bfloat16, load_in_4bit=True, gradient_checkpointing=False)
    ak_rows, ak_vram = run_ai_kernel_batch(base_qk, tok_qk, test_records, batch_size=8, max_new_tokens=384, vram_limit_gb=10.0, tag="test_kernel")
    for rec, akr in zip(test_records, ak_rows):
        rec.update(akr)
    del base_qk
    _cleanup_cuda()

    # Stage 2: Gemma Declarative GPU-PLE PARSE + MASPrism Repair (+ Task1B-Relay Live)
    base_g, tok_g = load_gemma4_text_4bit(gradient_checkpointing=False, offload_ple_to_cpu=False)
    model_g = load_oplora_adapter(base_g, GEMMA_CKPT_DIR, GEMMA_SVD_CACHE, fold_for_eval=True)

    if bool(cfg.get("use_ft_gemma_parse", True)):
        parse_rows, parse_vram = run_declarative_parse_masprism_batch(model_g, tok_g, test_records, batch_size=8, vram_limit_gb=10.0, tag="test_parse")
        b1_parse_test = benchmark_decl_parse_b1(model_g, tok_g, test_records, n_iters=12)
    else:
        with model_g.disable_adapter():
            parse_rows, parse_vram = run_declarative_parse_masprism_batch(model_g, tok_g, test_records, batch_size=8, vram_limit_gb=10.0, tag="test_parse")
            b1_parse_test = benchmark_decl_parse_b1(model_g, tok_g, test_records, n_iters=12)

    for rec, pr in zip(test_records, parse_rows):
        rec["parse_p_valid"] = float(pr["p_prefill_valid"])
        rec["parse_prefill_ms"] = float(pr["prefill_ms"])
        rec["parse_prefill_tokens"] = int(pr["prefill_tokens"])
        rec["steps"] = pr["steps"]
        rec["prefix_keep_len"] = int(pr["prefix_keep_len"])
        rec["backtraced"] = bool(pr["backtraced"])

    rep_rows, rep_vram = run_gemma_masprism_repair_batch(model_g, tok_g, test_records, batch_size=6, max_new_tokens=448, vram_limit_gb=10.0, tag="test_gemma_repair")
    for rec, rr in zip(test_records, rep_rows):
        rec.update(rr)

    del model_g, base_g
    _cleanup_cuda()

    relay_test, rel_vram = run_task1b_relay_pair(relay_exs, QWEN_CKPT_DIR, GEMMA_CKPT_DIR, vram_limit_gb=10.0)
    peak_inf_vram = round(max(q_col["peak_vram_gb"], ak_vram, parse_vram, rep_vram, rel_vram, preflight["models"]["qwen"]["peak_vram_gb"], preflight["models"]["gemma"]["peak_vram_gb"]), 4)

    # Apply ONLY the single Val-locked `(tau_fast, tau_parse)` for each track (0 post-hoc tuning!)
    pte_prof = PTEBenchmarkProfile()
    p_cfg = cfg["tracks"]["pure"]
    k_cfg = cfg["tracks"]["kernel"]

    pure_outs = evaluate_policy_records(test_records, tau_fast=p_cfg["tau_fast"], tau_parse=p_cfg["tau_parse"], mode="pure", pte_prof=pte_prof)
    kern_outs = evaluate_policy_records(test_records, tau_fast=k_cfg["tau_fast"], tau_parse=k_cfg["tau_parse"], mode="kernel", pte_prof=pte_prof)

    pure_summ = compute_summary_metrics(pure_outs, relay_records=relay_test)
    kern_summ = compute_summary_metrics(kern_outs, relay_records=relay_test)

    qwen_solo_summ = compute_summary_metrics(
        evaluate_policy_records(test_records, tau_fast=0.0, tau_parse=0.0, mode="pure", pte_prof=pte_prof),
        relay_records=relay_test,
    )

    # Audits
    p2a = json.loads((RESULTS_DIR / "phase2a_qwen_oplora.json").read_text(encoding="utf-8"))
    p2b = json.loads((RESULTS_DIR / "phase2b_gemma_oplora.json").read_text(encoding="utf-8"))
    contam = json.loads(CONTAM_PATH.read_text(encoding="utf-8"))

    ast_audit = audit_zero_domain_rules_v240([ROOT_DIR / "router.py", ROOT_DIR / "parse_masprism.py", ROOT_DIR / "declarative_format.py"])
    zero_digit_decl = verify_zero_digits_v240()
    zero_digit_kern = verify_kernel_zero_digits()
    fw_decl = run_declarative_firewall_60()
    fw_beta = run_beta_firewall_60()

    # Generalization gap (Val OOF 3-dom vs Frozen Test 3-dom)
    val_oof_pure = float(cfg["calibration_diagnostics"]["pure"]["oof_summary"]["weighted_3dom_math_acc"])
    val_oof_kern = float(cfg["calibration_diagnostics"]["kernel"]["oof_summary"]["weighted_3dom_math_acc"])
    gap_pure_pp = round(abs(val_oof_pure - pure_summ["weighted_3dom_math_acc"]) * 100.0, 3)
    gap_kern_pp = round(abs(val_oof_kern - kern_summ["weighted_3dom_math_acc"]) * 100.0, 3)

    nonforgetting = {
        "qwen": {
            "base_macro": p2a["base_ref"]["macro_avg_acc"],
            "oplora_macro": p2a["general_eval"]["macro_avg_acc"],
            "macro_drop_pp": p2a["macro_drop_pp"],
            "max_rho_k": p2a["oplora_final_audit"]["max_rho_k"],
        },
        "gemma": {
            "base_macro": p2b["base_ref"]["macro_avg_acc"],
            "oplora_macro": p2b["general_eval"]["macro_avg_acc"],
            "macro_drop_pp": p2b["macro_drop_pp"],
            "max_rho_k": p2b["oplora_final_audit"]["max_rho_k"],
        },
    }

    # Automated 6-Criterion Strict Promotion Gate
    refs = _load_frozen_reference_baselines()
    textmas_3dom = float(refs["textmas_nl"]["weighted_3dom_math_acc"])

    def _check_gate(summ: dict[str, Any], gap_pp: float) -> dict[str, bool]:
        return {
            "c1_acc_3dom_ge_84_and_gt_textmas": bool(summ["weighted_3dom_math_acc"] >= 0.84 and summ["weighted_3dom_math_acc"] > textmas_3dom),
            "c2_acc_5dom_ge_91": bool(summ["weighted_5dom_acc"] >= 0.91),
            "c3_speed_3dom_ge_2_05x_and_5dom_ge_2_90x": bool(summ["speedup_3dom_math"] >= 2.05 and summ["speedup_5dom_mean"] >= 2.90),
            "c4_svamp_ood_ge_89": bool((summ["svamp_ood_acc"] or 0.0) >= 0.89),
            "c5_nonforgetting_oplora_and_val_test_gap": bool(
                p2a["macro_drop_pp"] <= 1.5
                and p2b["macro_drop_pp"] <= 1.5
                and p2a["oplora_final_audit"]["max_rho_k"] <= 1e-12
                and p2b["oplora_final_audit"]["max_rho_k"] <= 1e-12
                and gap_pp <= 3.0
            ),
            "c6_vram_contam_firewall_hygiene": bool(
                peak_inf_vram <= 10.0
                and contam["test_overlaps"] == 0
                and contam["strict_isolation_cross_model_outputs"] == 0
                and fw_decl["valid"]
                and fw_beta["blocked"] == 60
                and ast_audit["clean"]
                and zero_digit_decl["clean"]
                and zero_digit_kern["clean"]
            ),
        }

    gate_pure = _check_gate(pure_summ, gap_pure_pp)
    gate_kern = _check_gate(kern_summ, gap_kern_pp)
    promoted = all(gate_kern.values()) or all(gate_pure.values())
    verdict_str = "v2.4.0" if promoted else "v2.3.3"

    out_payload = {
        "verdict": {
            "verdict": verdict_str,
            "strict_promotion_passed": promoted,
            "pure_promoted": all(gate_pure.values()),
            "kernel_promoted": all(gate_kern.values()),
            "checks_pure": gate_pure,
            "checks_kernel": gate_kern,
        },
        "locked_config_sha256": cfg["locked_config_sha256"],
        "locked_tracks": cfg["tracks"],
        "peak_vram_inference_gb": peak_inf_vram,
        "b1_parse_bench_test": b1_parse_test,
        "qwen_declarative_solo": qwen_solo_summ,
        "ai_lang_2_4_0_pure": pure_summ,
        "ai_lang_2_4_0_kernel": kern_summ,
        "pure_sweep_curve": _extract_pareto_frontier_pts(test_records, relay_test, "pure", pte_prof),
        "kernel_sweep_curve": _extract_pareto_frontier_pts(test_records, relay_test, "kernel", pte_prof),
        "frozen_references": refs,
        "nonforgetting": nonforgetting,
        "generalization_audit": {
            "pure": {"val_oof_3dom_acc": val_oof_pure, "test_3dom_acc": pure_summ["weighted_3dom_math_acc"], "gap_pp": gap_pure_pp},
            "kernel": {"val_oof_3dom_acc": val_oof_kern, "test_3dom_acc": kern_summ["weighted_3dom_math_acc"], "gap_pp": gap_kern_pp},
        },
        "audits": {
            "zero_digit_declarative": zero_digit_decl,
            "zero_digit_kernel": zero_digit_kern,
            "zero_domain_rules_ast": ast_audit,
            "firewall_60_declarative": fw_decl,
            "firewall_60_beta": fw_beta,
            "contamination_summary": {
                "test_overlaps": contam["test_overlaps"],
                "val_test_overlaps": contam["val_test_overlaps"],
                "svamp_vs_val_overlaps": contam["svamp_vs_val_overlaps"],
                "strict_isolation_cross_model_outputs": contam["strict_isolation_cross_model_outputs"],
            },
        },
    }

    (CACHE_DIR / "test_full_cache.json").write_text(json.dumps({"solve": test_records, "relay": relay_test}, indent=2), encoding="utf-8")
    EVAL_OUT_PATH.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    render_declarative_pareto_4panel(out_payload, out_png=FIG_PNG, out_pdf=FIG_PDF)
    print(f"[Phase 4 DONE] Verdict={verdict_str} | Pure={pure_summ['weighted_3dom_math_acc']*100:.2f}%@{pure_summ['speedup_3dom_math']:.2f}x | +Kernel={kern_summ['weighted_3dom_math_acc']*100:.2f}%@{kern_summ['speedup_3dom_math']:.2f}x | PeakVRAM={peak_inf_vram:.2f}GB", flush=True)
    return out_payload


if __name__ == "__main__":
    run_locked_oneshot_eval()

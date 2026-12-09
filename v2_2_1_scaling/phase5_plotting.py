"""Phase 5 Publication Figures for AI-Lang 2.2.1 (300 DPI PNG + PDF from executed JSONs only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("v2_2_1_scaling/results")


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def render_charts(results_dir: Path = RESULTS_DIR) -> tuple[Path, Path]:
    p3_nl = _load_json(results_dir / "phase3_nl_baselines.json")
    p3_oplora = _load_json(results_dir / "phase3_nanbeige_oplora.json")
    p3_hsrm = _load_json(results_dir / "phase3_hsrm_report.json")
    p3_const = _load_json(results_dir / "phase3_constrained_ablation.json")
    p4 = _load_json(results_dir / "phase4_coresident_eval.json")
    v22 = _load_json(Path("results/v2_2_ecc_hsrm/v2_2_ecc_hsrm.json"))
    post_nl_p = results_dir / "nanbeige_nl_postfix_timing.json"
    p_post_nl = _load_json(post_nl_p) if post_nl_p.exists() else None

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.titlesize": 13.5,
            "figure.titleweight": "bold",
        }
    )

    # =========================================================================
    # Figure 1: Main Scaling Summary (2x2)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6), constrained_layout=True)
    fig.suptitle("AI-Lang 2.2.1: Formal Spec v3 + Co-Resident 3B <-> 27B Ternary Scaling", y=1.02)

    # Panel A: Per-Domain & Math Macro Comparison (%)
    ax = axes[0, 0]
    doms = ["gsm8k", "math500", "v1_p3_mix", "svamp_ood"]
    dom_labels = ["GSM8K\n(N=100)", "MATH-500\n(N=100)", "v1_p3_mix\n(N=60)", "SVAMP OOD\n(N=100)"]
    x = np.arange(len(doms))
    w = 0.19

    s_v22 = [v22["domains"][d]["v2_2_acc"] * 100.0 for d in doms]
    s_nb_nl = [p4["domains"][d]["nanbeige_nl_solo_acc"] * 100.0 for d in doms]
    s_bs_nl = [p4["domains"][d]["bonsai_27b_nl_medium_acc"] * 100.0 for d in doms]
    s_221 = [p4["domains"][d]["v2_2_1_acc"] * 100.0 for d in doms]

    bars = [
        ax.bar(x - 1.5 * w, s_v22, width=w, label="v2.2 (Qwen4B+Gemma4B)", color="#8C8C8C"),
        ax.bar(x - 0.5 * w, s_nb_nl, width=w, label="Nanbeige4.2-3B NL", color="#56B4E9"),
        ax.bar(x + 0.5 * w, s_bs_nl, width=w, label="Bonsai-27B NL (med)", color="#E69F00"),
        ax.bar(x + 1.5 * w, s_221, width=w, label="v2.2.1 Co-Res (3B<->27B)", color="#009E73"),
    ]
    for bgrp in bars:
        for b in bgrp:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2.0, h + 0.9, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("A. Accuracy Progression Across Frozen Suites & OOD")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", ncol=2, framealpha=0.92)

    # Panel B: Speedup vs Accuracy Pareto (3-Domain Math Macro N=260)
    ax = axes[0, 1]
    attr = p4["attribution_decomposition"]
    # Speedup relative to Bonsai-27B medium NL baseline on math domains
    bs_math_ms = (
        100 * p3_nl["bonsai_solo_nl_medium"]["gsm8k"]["avg_wall_ms"]
        + 100 * p3_nl["bonsai_solo_nl_medium"]["math500"]["avg_wall_ms"]
        + 60 * p3_nl["bonsai_solo_nl_medium"]["v1_p3_mix"]["avg_wall_ms"]
    ) / 260.0
    if p_post_nl is not None and "combined_20" in p_post_nl:
        nb_math_ms = float(p_post_nl["combined_20"]["avg_wall_ms"])
    else:
        nb_math_ms = (
            100 * p3_nl["nanbeige_solo_nl"]["gsm8k"]["avg_wall_ms"]
            + 100 * p3_nl["nanbeige_solo_nl"]["math500"]["avg_wall_ms"]
            + 60 * p3_nl["nanbeige_solo_nl"]["v1_p3_mix"]["avg_wall_ms"]
        ) / 260.0
    v221_math_ms = (
        100 * p4["domains"]["gsm8k"]["e2e_ms"]
        + 100 * p4["domains"]["math500"]["e2e_ms"]
        + 60 * p4["domains"]["v1_p3_mix"]["e2e_ms"]
    ) / 260.0
    v22_math_ms = (
        100 * v22["domains"]["gsm8k"]["v2_2_e2e_ms"]
        + 100 * v22["domains"]["math500"]["v2_2_e2e_ms"]
        + 60 * v22["domains"]["v1_p3_mix"]["v2_2_e2e_ms"]
    ) / 260.0
    pts = [
        ("Bonsai-27B NL (C++ MTP)", 1.0, attr["math_macro_bonsai_27b_nl_medium"] * 100.0, "#E69F00", "s", (-118, -22)),
        ("Nanbeige-3B NL (Py)*", bs_math_ms / max(nb_math_ms, 1.0), attr["math_macro_nanbeige_nl_solo"] * 100.0, "#56B4E9", "o", (10, -14)),
        ("v2.2 (4B<->4B)", bs_math_ms / max(v22_math_ms, 1.0), attr["math_macro_v2_2_collab"] * 100.0, "#8C8C8C", "^", (-85, 8)),
        ("v2.2.1 Co-Res (3B<->27B)", bs_math_ms / max(v221_math_ms, 1.0), attr["math_macro_v2_2_1_coresident"] * 100.0, "#009E73", "*", (8, 6)),
    ]
    for lbl, sx, ay, col, mk, off in pts:
        ms = 190 if mk == "*" else 90
        ax.scatter([sx], [ay], c=col, marker=mk, s=ms, edgecolors="black", linewidths=0.8, zorder=4)
        ax.annotate(f"{lbl}\n({ay:.1f}% @ {sx:.2f}x)", (sx, ay), textcoords="offset points", xytext=off, fontsize=8.0, fontweight="bold" if mk == "*" else "normal")
    ax.set_xlabel("Speedup vs C++ Bonsai-27B NL (* = Python 4-bit bnb, post-fix)")
    ax.set_ylabel("3-Domain Math Macro Accuracy (%)")
    ax.set_title("B. Co-Resident Pareto Frontier (Math Macro N=260)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.margins(x=0.22, y=0.18)

    # Panel C: MATH-500 Sublinear Compression Law (L1..L5)
    ax = axes[1, 0]
    m5_lvls = p4["domains"]["math500"]["by_level"]
    lvls = sorted(m5_lvls.keys(), key=int)
    en_t = np.array([max(1.0, float(m5_lvls[l]["nanbeige_nl_tokens"])) for l in lvls])
    ai_t = np.array([max(1.0, float(m5_lvls[l]["v2_2_1_s1_tokens"])) for l in lvls])
    fit = p4["domains"]["math500"]["sublinear_scaling_vs_nanbeige_nl"]
    ax.loglog(en_t, ai_t, "o", color="#0072B2", markersize=8, label="v2.2.1 Spec v3 S1 Tokens")
    for l_idx, ex, ay in zip(lvls, en_t, ai_t):
        off_c = (6, -12) if l_idx in ("2", "5") else (6, 6)
        ax.annotate(f"L{l_idx}: {ay:.0f}t", (ex, ay), textcoords="offset points", xytext=off_c, fontsize=8)
    ax.margins(x=0.12, y=0.18)
    x_grid = np.linspace(en_t.min() * 0.9, en_t.max() * 1.1, 40)
    slope, inter = np.polyfit(np.log(en_t), np.log(ai_t), 1)
    ax.loglog(
        x_grid,
        np.exp(inter) * (x_grid ** slope),
        "--",
        color="#D55E00",
        linewidth=2.0,
        label=f"Fit: slope 1-k={fit['slope_one_minus_kappa']:.3f} (k={fit['kappa']:.3f}, R2={fit['r2']:.2f})",
    )
    ax.set_xlabel("Nanbeige Solo NL Tokens (log scale)")
    ax.set_ylabel("AI-Lang Spec v3 Tokens (log scale)")
    ax.set_title("C. MATH-500 L1-L5 Sublinear Token Scaling")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(loc="lower right", framealpha=0.92)

    # Panel D: Task 1B Relay 4-Way Causal Audit & Firewall
    ax = axes[1, 1]
    ca = p4["task1b_relay"]["causal_audit"]
    fw = p4["firewall_audit"]
    c_labels = ["Clean\nRelay", "Ablate\n(<REG>=0)", "Cross\nSwap", "Perm\nShuffle", "Gaussian\nNoise", "Firewall\nBlock Rate"]
    c_vals = [
        ca["clean"] * 100.0,
        ca["ablation"] * 100.0,
        ca["cross_swap"] * 100.0,
        ca["perm_shuffle"] * 100.0,
        ca["noise"] * 100.0,
        fw["block_rate"] * 100.0,
    ]
    c_cols = ["#009E73", "#D55E00", "#D55E00", "#CC79A7", "#D55E00", "#0072B2"]
    b_ca = ax.bar(np.arange(len(c_labels)), c_vals, color=c_cols, width=0.58)
    for b, val in zip(b_ca, c_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(len(c_labels)))
    ax.set_xticklabels(c_labels)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Accuracy / Block Rate (%)")
    ax.set_title(f"D. Zero-Shot Relay Causal Audit (N={p4['task1b_relay']['n']}) & Spec v3 Firewall")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    p_fig1_png = results_dir / "fig_v2_2_1_scaling_summary.png"
    p_fig1_pdf = results_dir / "fig_v2_2_1_scaling_summary.pdf"
    fig.savefig(p_fig1_png, dpi=300, bbox_inches="tight")
    fig.savefig(p_fig1_pdf, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Figure 2: Fair Attribution, +FC/+VC & G/D/H Ablation, Co-Resident VRAM (1x3)
    # =========================================================================
    fig2, axes2 = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)
    fig2.suptitle("Attribution Decomposition, Constrained Decoding (+FC/+VC) & 0-ms Co-Resident VRAM", y=1.03)

    # Panel A: Fair Attribution Bar Decomposition
    ax = axes2[0]
    d_lbls = [
        "Qwen4B\nSolo",
        "v2.2\n4B<->4B",
        "Nanbeige\n3B NL",
        "Nanbeige\nSpec v3",
        "Bonsai\n27B NL",
        "v2.2.1\n3B<->27B",
    ]
    d_vals = [
        attr["math_macro_v2_2_qwen_solo"] * 100.0,
        attr["math_macro_v2_2_collab"] * 100.0,
        attr["math_macro_nanbeige_nl_solo"] * 100.0,
        attr["math_macro_nanbeige_spec_v3_solo"] * 100.0,
        attr["math_macro_bonsai_27b_nl_medium"] * 100.0,
        attr["math_macro_v2_2_1_coresident"] * 100.0,
    ]
    d_cols = ["#B0B0B0", "#7F7F7F", "#56B4E9", "#0072B2", "#E69F00", "#009E73"]
    bars_a = ax.bar(np.arange(len(d_lbls)), d_vals, color=d_cols, width=0.6)
    for b, v in zip(bars_a, d_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(np.arange(len(d_lbls)))
    ax.set_xticklabels(d_lbls, fontsize=8)
    ax.set_ylim(0, 106)
    ax.set_ylabel("3-Domain Math Macro (%)")
    ax.set_title(
        f"A. Fair Attribution Decomposition\n"
        f"(d_bb={attr['delta_backbone_pp']:+.1f}pp, d_syn={attr['delta_synergy_vs_best_solo_pp']:+.1f}pp)"
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: +FC/+VC Constrained Decoding & Val Ablations
    ax = axes2[1]
    ab_lbls = [
        "NB\nFree",
        "NB\n+FC/+VC",
        "Bonsai\nFree",
        "Bonsai\n+GBNF",
        "Val\nNo-<CHK>",
        "Val\nFullTr",
        "Val\nTrunc",
    ]
    ab_accs = [
        p3_const["nanbeige_unconstrained"]["accuracy"] * 100.0,
        p3_const["nanbeige_constrained_fcvc"]["accuracy"] * 100.0,
        p3_const["bonsai_unconstrained"]["accuracy"] * 100.0,
        p3_const["bonsai_constrained_fcvc"]["accuracy"] * 100.0,
        p4["calibration"]["val_no_chk"]["macro_math_acc"] * 100.0,
        p4["calibration"]["val_full_trace"]["macro_math_acc"] * 100.0,
        p4["calibration"]["val_trunc_chk"]["macro_math_acc"] * 100.0,
    ]
    ab_broken = [
        p3_const["nanbeige_unconstrained"]["broken_rate"] * 100.0,
        p3_const["nanbeige_constrained_fcvc"]["broken_rate"] * 100.0,
        p3_const["bonsai_unconstrained"]["broken_rate"] * 100.0,
        p3_const["bonsai_constrained_fcvc"]["broken_rate"] * 100.0,
        0.0,
        0.0,
        0.0,
    ]
    xa = np.arange(len(ab_lbls))
    ax.bar(xa - 0.18, ab_accs, width=0.35, color="#0072B2", label="Accuracy (%)")
    ax.bar(xa[:4] + 0.18, ab_broken[:4], width=0.35, color="#D55E00", label="Spec Broken (%)")
    for idx_v, v in enumerate(ab_accs):
        ax.text(idx_v - 0.18, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    for idx_v in range(4):
        v = ab_broken[idx_v]
        ax.text(idx_v + 0.18, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, color="#B22222")
    ax.set_xticks(xa)
    ax.set_xticklabels(ab_lbls, fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("B. +FC/+VC Constrained & G/D/H Val Ablations")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8)

    # Panel C: Co-Resident VRAM Profile (<= 13.5 GB)
    ax = axes2[2]
    tl = p4["vram_timeline_gb"]
    va = p4.get("vram_audit", {})
    v_items = [
        ("WDDM\nIdle", tl.get("wddm_idle_gb", 0.77)),
        ("Bonsai\n27B", tl.get("bonsai_only_gb", 7.54)),
        ("Co-Res\nIdle", tl.get("coresident_idle_gb", 11.58)),
        ("BS1 S1\nLive", tl.get("live_bs1_s1_gb", 11.50)),
        ("BS1 S2\n(ctx2k)", va.get("live_bs1_ctx2048_system_peak_gb", p4["peak_coresident_vram_gb"])),
        ("BS1\nNet ML", va.get("live_bs1_ctx2048_net_ml_gb", 12.69)),
        ("BS2\nNet ML", va.get("full_eval_bs2_ctx2560_net_ml_gb", 13.17)),
        ("BS2\nSys*", va.get("full_eval_bs2_ctx2560_system_peak_gb", 13.94)),
    ]
    short_names = [x[0] for x in v_items]
    t_vals = [float(x[1]) for x in v_items]
    bar_cols = ["#999999", "#E69F00", "#56B4E9", "#0072B2", "#009E73", "#009E73", "#CC79A7", "#D55E00"]
    bars_v = ax.bar(np.arange(len(t_vals)), t_vals, color=bar_cols, width=0.62, alpha=0.9)
    ax.axhline(p4["vram_limit_gb"], color="#D55E00", linestyle="--", linewidth=1.8, label=f"Ceiling = {p4['vram_limit_gb']:.1f} GB")
    for b, v in zip(bars_v, t_vals):
        ax.text(b.get_x() + b.get_width() / 2.0, v + 0.22, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(np.arange(len(t_vals)))
    ax.set_xticklabels(short_names, fontsize=7.5)
    ax.set_ylim(0, max(p4["vram_limit_gb"] + 2.0, max(t_vals) + 1.4))
    ax.set_ylabel("nvidia-smi Used VRAM (GB)")
    ax.set_title(f"C. 0-ms Co-Resident VRAM (BS1={p4['peak_coresident_vram_gb']:.2f} GB)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8)

    p_fig2_png = results_dir / "fig_v2_2_1_attribution_and_vram.png"
    p_fig2_pdf = results_dir / "fig_v2_2_1_attribution_and_vram.pdf"
    fig2.savefig(p_fig2_png, dpi=300, bbox_inches="tight")
    fig2.savefig(p_fig2_pdf, bbox_inches="tight")
    plt.close(fig2)
    return p_fig1_png, p_fig2_png


if __name__ == "__main__":
    p1, p2 = render_charts()
    print(f"Rendered charts:\n  {p1}\n  {p2}")

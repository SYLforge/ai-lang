"""4-Panel Strict Pareto Dominance Visualization for AI-Lang 2.4.0 / 2.3.1."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def render_pareto_dominance_figure(
    eval_json_path: str | Path = "v2_4_pareto/results/v2_4_pareto_eval.json",
    out_png: str | Path = "v2_4_pareto/results/fig_v2_4_pareto_dominance.png",
    out_pdf: str | Path = "v2_4_pareto/results/fig_v2_4_pareto_dominance.pdf",
) -> None:
    """Render 4-panel Pareto sweep, Iso-Latency/Iso-Accuracy arrows, domain deltas, and latency decomposition."""
    data: dict[str, Any] = json.loads(Path(eval_json_path).read_text(encoding="utf-8"))

    tm = data["baselines"]["textmas_nl"]
    v22_curve = data["baselines"]["ai_lang_2_2_curve"]
    v23_curve = data["baselines"]["ai_lang_2_3_0_beta_curve"]
    v22_ref = data["baselines"]["ai_lang_2_2_locked"]
    v23_ref = data["baselines"]["ai_lang_2_3_0_beta_locked"]
    cand_curve = data["candidate_curve"]
    primary = data["primary_system"]
    iso_pt = data["iso_latency_point"]
    iso = data["iso_metrics"]
    verdict = data["verdict"]
    abl = data["ablations"]
    lat = data["latency_decomposition_3dom_ms"]

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.8), dpi=300)
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # ------------------------------------------------------------------
    # Panel A: 3-Domain Weighted Math Full Pareto Curves
    # ------------------------------------------------------------------
    v22_x3 = [c["speedup_3dom_math"] for c in v22_curve]
    v22_y3 = [c["weighted_3dom_math_acc"] * 100.0 for c in v22_curve]
    v23_x3 = [c["speedup_3dom_math"] for c in v23_curve]
    v23_y3 = [c["weighted_3dom_math_acc"] * 100.0 for c in v23_curve]
    cd_x3 = [c["speedup_3dom_math"] for c in cand_curve]
    cd_y3 = [c["weighted_3dom_math_acc"] * 100.0 for c in cand_curve]

    v22_rx3 = float(v22_ref["speedup_3dom_math"])
    v22_ry3 = float(v22_ref["weighted_3dom_math_acc"]) * 100.0
    v23_rx3 = float(v23_ref["speedup_3dom_math"])
    v23_ry3 = float(v23_ref["weighted_3dom_math_acc"]) * 100.0
    p_x3 = float(primary["speedup_3dom_math"])
    p_y3 = float(primary["weighted_3dom_math_acc"]) * 100.0

    # Strict Pareto Dominance Zone upper-right of v2.2_Locked
    dom_x_max = max(max(cd_x3), max(v22_x3), v22_rx3) + 0.35
    dom_y_max = max(max(cd_y3), tm["weighted_3dom_math_acc"] * 100.0) + 3.5
    rect_a = patches.Rectangle(
        (v22_rx3, v22_ry3),
        dom_x_max - v22_rx3,
        dom_y_max - v22_ry3,
        facecolor="#2ca02c",
        alpha=0.10,
        edgecolor="#2ca02c",
        linestyle=":",
        linewidth=1.2,
        zorder=1,
    )
    ax_a.add_patch(rect_a)
    ax_a.text(
        v22_rx3 + 0.06,
        dom_y_max - 1.3,
        "Strict Pareto Dominance Zone vs v2.2",
        color="#1b6b1b",
        fontsize=8.2,
        fontweight="bold",
    )

    ax_a.plot(v22_x3, v22_y3, "o--", color="#4c78a8", linewidth=1.8, markersize=5, label="AI-Lang 2.2 Sweep", zorder=3)
    ax_a.plot(v23_x3, v23_y3, "s--", color="#f58518", linewidth=1.8, markersize=5, label="AI-Lang 2.3.0-beta Sweep", zorder=3)
    ax_a.plot(cd_x3, cd_y3, "D-", color="#1b9e77", linewidth=2.4, markersize=6, label=f"{verdict['verdict']} (PARSE+MASPrism+CoDE-Stop)", zorder=5)

    ax_a.scatter([1.0], [tm["weighted_3dom_math_acc"] * 100.0], marker="*", s=210, color="#d62728", zorder=6, label="TextMAS NL (83.85% @ 1.00x)")
    ax_a.scatter([v22_rx3], [v22_ry3], marker="o", s=110, edgecolor="black", facecolor="#4c78a8", zorder=6)
    ax_a.scatter([v23_rx3], [v23_ry3], marker="s", s=105, edgecolor="black", facecolor="#f58518", zorder=6)
    ax_a.scatter([p_x3], [p_y3], marker="D", s=125, edgecolor="black", facecolor="#1b9e77", zorder=7)

    # Vertical Iso-Latency Arrow @ v2.2 speedup
    iso3 = iso["iso_latency_vs_v22_3dom"]
    if iso3.get("cand_interp_acc") is not None:
        cy3 = float(iso3["cand_interp_acc"]) * 100.0
        dpp3 = float(iso3["delta_pp"])
        ax_a.annotate(
            "",
            xy=(v22_rx3, cy3),
            xytext=(v22_rx3, v22_ry3),
            arrowprops=dict(arrowstyle="<->", color="#1f77b4", lw=1.8),
            zorder=8,
        )
        ax_a.text(
            v22_rx3 + 0.08,
            0.5 * (v22_ry3 + cy3) - 0.85,
            f"Iso-Latency\n{dpp3:+.2f}%p",
            color="#1f77b4",
            fontsize=8.0,
            fontweight="bold",
        )

    # Horizontal Iso-Accuracy Arrow @ v2.3.0-beta accuracy
    iso_acc3 = iso["iso_accuracy_vs_v23_3dom"]
    if iso_acc3.get("cand_interp_speedup") is not None:
        cx3 = float(iso_acc3["cand_interp_speedup"])
        dx3 = float(iso_acc3["delta_x"])
        ax_a.annotate(
            "",
            xy=(cx3, v23_ry3),
            xytext=(v23_rx3, v23_ry3),
            arrowprops=dict(arrowstyle="<->", color="#b24700", lw=1.8),
            zorder=8,
        )
        ax_a.text(
            0.5 * (v23_rx3 + cx3) - 0.14,
            v23_ry3 + 0.55,
            f"Iso-Acc {dx3:+.2f}x",
            color="#b24700",
            fontsize=8.0,
            fontweight="bold",
        )

    ax_a.annotate(
        f"Primary ({p_y3:.2f}% @ {p_x3:.2f}x)",
        xy=(p_x3, p_y3),
        xytext=(1.04, 72.6),
        fontsize=8.1,
        fontweight="bold",
        color="#0f5c45",
        arrowprops=dict(arrowstyle="->", color="#0f5c45", lw=1.0),
    )
    ax_a.annotate(
        f"v2.2 ({v22_ry3:.2f}% @ {v22_rx3:.2f}x)",
        xy=(v22_rx3, v22_ry3),
        xytext=(2.18, 78.6),
        fontsize=8.0,
        color="#2f4f75",
        arrowprops=dict(arrowstyle="->", color="#2f4f75", lw=0.9),
    )
    ax_a.annotate(
        f"v2.3.0-beta ({v23_ry3:.2f}% @ {v23_rx3:.2f}x)",
        xy=(v23_rx3, v23_ry3),
        xytext=(1.04, 79.0),
        fontsize=8.0,
        color="#9c4e00",
        arrowprops=dict(arrowstyle="->", color="#9c4e00", lw=0.9),
    )

    ax_a.set_title("A. 3-Domain Weighted Math Pareto Curves (N=260)")
    ax_a.set_xlabel("3-Domain Mean Speedup vs TextMAS NL (x)")
    ax_a.set_ylabel("3-Domain Weighted Math Accuracy (%)")
    ax_a.set_xlim(min(min(cd_x3), min(v23_x3), 0.78), dom_x_max)
    ax_a.set_ylim(min(min(cd_y3), min(v22_y3)) - 2.5, dom_y_max)
    ax_a.grid(True, linestyle="--", alpha=0.35)
    ax_a.legend(loc="lower left", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel B: 5-Domain Overall Full Pareto Curves
    # ------------------------------------------------------------------
    v22_x5 = [c["speedup_5dom_mean"] for c in v22_curve]
    v22_y5 = [c["weighted_5dom_acc"] * 100.0 for c in v22_curve]
    v23_x5 = [c["speedup_5dom_mean"] for c in v23_curve]
    v23_y5 = [c["weighted_5dom_acc"] * 100.0 for c in v23_curve]
    cd_x5 = [c["speedup_5dom_mean"] for c in cand_curve]
    cd_y5 = [c["weighted_5dom_acc"] * 100.0 for c in cand_curve]

    v22_rx5 = float(v22_ref["speedup_5dom_mean"])
    v22_ry5 = float(v22_ref["weighted_5dom_acc"]) * 100.0
    v23_rx5 = float(v23_ref["speedup_5dom_mean"])
    v23_ry5 = float(v23_ref["weighted_5dom_acc"]) * 100.0
    p_x5 = float(primary["speedup_5dom_mean"])
    p_y5 = float(primary["weighted_5dom_acc"]) * 100.0

    dom5_x_max = max(max(cd_x5), max(v22_x5), v22_rx5) + 0.25
    dom5_y_max = max(max(cd_y5), v23_ry5) + 1.8
    rect_b = patches.Rectangle(
        (v22_rx5, v22_ry5),
        dom5_x_max - v22_rx5,
        dom5_y_max - v22_ry5,
        facecolor="#2ca02c",
        alpha=0.10,
        edgecolor="#2ca02c",
        linestyle=":",
        linewidth=1.2,
        zorder=1,
    )
    ax_b.add_patch(rect_b)
    ax_b.text(
        v22_rx5 + 0.04,
        dom5_y_max - 0.75,
        "Strict Pareto Zone vs v2.2",
        color="#1b6b1b",
        fontsize=8.2,
        fontweight="bold",
    )

    ax_b.plot(v22_x5, v22_y5, "o--", color="#4c78a8", linewidth=1.8, markersize=5, label="AI-Lang 2.2 Sweep", zorder=3)
    ax_b.plot(v23_x5, v23_y5, "s--", color="#f58518", linewidth=1.8, markersize=5, label="AI-Lang 2.3.0-beta Sweep", zorder=3)
    ax_b.plot(cd_x5, cd_y5, "D-", color="#1b9e77", linewidth=2.4, markersize=6, label=f"{verdict['verdict']} Sweep", zorder=5)

    ax_b.scatter([1.0], [tm["weighted_5dom_acc"] * 100.0], marker="*", s=210, color="#d62728", zorder=6, label="TextMAS NL (84.40% @ 1.00x)")
    ax_b.scatter([v22_rx5], [v22_ry5], marker="o", s=110, edgecolor="black", facecolor="#4c78a8", zorder=6)
    ax_b.scatter([v23_rx5], [v23_ry5], marker="s", s=105, edgecolor="black", facecolor="#f58518", zorder=6)
    ax_b.scatter([p_x5], [p_y5], marker="D", s=125, edgecolor="black", facecolor="#1b9e77", zorder=7)

    iso5 = iso["iso_latency_vs_v22_5dom"]
    if iso5.get("cand_interp_acc") is not None:
        cy5 = float(iso5["cand_interp_acc"]) * 100.0
        dpp5 = float(iso5["delta_pp"])
        ax_b.annotate("", xy=(v22_rx5, cy5), xytext=(v22_rx5, v22_ry5), arrowprops=dict(arrowstyle="<->", color="#1f77b4", lw=1.8), zorder=8)
        ax_b.text(v22_rx5 + 0.10, 0.5 * (v22_ry5 + cy5) - 0.25, f"Iso-Latency\n{dpp5:+.2f}%p", color="#1f77b4", fontsize=8.0, fontweight="bold")

    ax_b.annotate(
        f"Primary ({p_y5:.2f}% @ {p_x5:.2f}x)",
        xy=(p_x5, p_y5),
        xytext=(1.35, 86.3),
        fontsize=8.1,
        fontweight="bold",
        color="#0f5c45",
        arrowprops=dict(arrowstyle="->", color="#0f5c45", lw=1.0),
    )
    ax_b.annotate(
        f"v2.3.0-beta ({v23_ry5:.2f}% @ {v23_rx5:.2f}x)",
        xy=(v23_rx5, v23_ry5),
        xytext=(1.25, 89.8),
        fontsize=8.0,
        color="#9c4e00",
        arrowprops=dict(arrowstyle="->", color="#9c4e00", lw=0.9),
    )
    ax_b.annotate(
        f"v2.2 ({v22_ry5:.2f}% @ {v22_rx5:.2f}x)",
        xy=(v22_rx5, v22_ry5),
        xytext=(1.70, 84.4),
        fontsize=8.0,
        color="#2f4f75",
        arrowprops=dict(arrowstyle="->", color="#2f4f75", lw=0.9),
    )

    ax_b.set_title("B. 5-Domain Weighted Overall Pareto Curves (N=500)")
    ax_b.set_xlabel("5-Domain Mean Speedup vs TextMAS NL (x)")
    ax_b.set_ylabel("5-Domain Weighted Accuracy (%)")
    ax_b.set_xlim(0.85, dom5_x_max)
    ax_b.set_ylim(min(tm["weighted_5dom_acc"] * 100.0, min(v22_y5)) - 1.2, dom5_y_max)
    ax_b.grid(True, linestyle="--", alpha=0.35)
    ax_b.legend(loc="lower right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: 6-Domain Accuracy (%) + Speedup Comparison
    # ------------------------------------------------------------------
    dom_order = ("gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay", "svamp_ood")
    dom_labels = ("GSM8K", "MATH-500", "v1_p3_mix", "T1B Solve", "T1B Relay", "SVAMP OOD")
    v22_json = json.loads(Path("results/v2_2_ecc_hsrm/v2_2_ecc_hsrm.json").read_text(encoding="utf-8"))
    v22_d = v22_json["domains"]
    v23_d = v23_ref["domains"]
    pr_d = primary["domains"]

    acc_22 = [float(v22_d[d]["v2_2_acc"]) * 100.0 for d in dom_order]
    acc_23 = [float(v23_d[d]["acc"]) * 100.0 for d in dom_order]
    acc_24 = [float(pr_d[d]["acc"]) * 100.0 for d in dom_order]
    sp_24 = [float(pr_d[d]["speedup"]) for d in dom_order]

    x_idx = np.arange(len(dom_order))
    w = 0.25
    ax_c.bar(x_idx - w, acc_22, width=w, color="#4c78a8", label="AI-Lang 2.2")
    ax_c.bar(x_idx, acc_23, width=w, color="#f58518", label="AI-Lang 2.3.0-beta")
    bars_24 = ax_c.bar(x_idx + w, acc_24, width=w, color="#1b9e77", label=f"{verdict['verdict']} Primary")

    for i, b in enumerate(bars_24):
        h = b.get_height()
        ax_c.text(
            b.get_x() + b.get_width() / 2.0,
            h + 1.0,
            f"{h:.1f}%\n({sp_24[i]:.2f}x)",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#0f5c45",
        )

    ax_c.set_title("C. Per-Domain Accuracy & Speedup vs TextMAS NL (6 Suites)")
    ax_c.set_xticks(x_idx)
    ax_c.set_xticklabels(dom_labels)
    ax_c.set_ylabel("Accuracy (%)")
    ax_c.set_ylim(50.0, 114.0)
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: 3-Domain Latency Decomposition & CoDE-Stop Ablation Savings
    # ------------------------------------------------------------------
    v22_3dom_ms = lat["textmas_3dom_weighted_ms"] / max(1e-6, float(v22_ref["speedup_3dom_math"]))
    v23_3dom_ms = lat["textmas_3dom_weighted_ms"] / max(1e-6, float(v23_ref["speedup_3dom_math"]))
    bar_names = ["TextMAS NL", "AI-Lang 2.3.0-beta", "No CoDE-Stop\n(Ablation B)", f"{verdict['verdict']}\nPrimary", "AI-Lang 2.2"]
    qwen_comp = [0.0, 0.0, lat["qwen_rl_ms"], lat["qwen_rl_ms"], 0.0]
    pf_comp = [0.0, 0.0, lat["parse_prefill_ms"], lat["parse_prefill_ms"], 0.0]
    rep_noc = max(0.0, lat["nocodestop_total_ms"] - lat["qwen_rl_ms"] - lat["parse_prefill_ms"])
    rep_full = lat["repair_plus_rescue_ms"]
    other_comp = [lat["textmas_3dom_weighted_ms"], v23_3dom_ms, 0.0, 0.0, v22_3dom_ms]
    rep_comp = [0.0, 0.0, rep_noc, rep_full, 0.0]

    xd = np.arange(len(bar_names))
    bw = 0.52
    ax_d.bar(xd, other_comp, width=bw, color=["#d62728", "#f58518", "#999999", "#999999", "#4c78a8"], label="Baseline / Debate Total")
    ax_d.bar(xd, qwen_comp, width=bw, color="#4c78a8", label="Chisel 1: Qwen-RL + 0-ms HSRM")
    ax_d.bar(xd, pf_comp, width=bw, bottom=qwen_comp, color="#72b7b2", label="PARSE 1-pass Prefill + MASPrism")
    bot_rep = [q + p for q, p in zip(qwen_comp, pf_comp)]
    ax_d.bar(xd, rep_comp, width=bw, bottom=bot_rep, color="#1b9e77", label="CoDE-Stop Repair + Rescue")

    totals = [o + q + p + r for o, q, p, r in zip(other_comp, qwen_comp, pf_comp, rep_comp)]
    for i, tot in enumerate(totals):
        ax_d.text(i, tot + 70.0, f"{tot:.0f} ms", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    # Annotate CoDE-Stop token & latency reduction badge cleanly in Panel D
    ab_b = abl["ablation_b_no_codestop"]
    ab_a = abl["ablation_a_prefill_only"]
    b1_ms = float(data["prefill_b1_benchmark"]["prefill_b1_median_ms"])
    cublas_us = float(data["cublas_benchmarks"]["fused_hsrm_anchor_cublas_b1_us"])
    badge = (
        f"PARSE B=1 Prefill: {b1_ms:.1f} ms\n"
        f"CUDA-Graph cuBLAS Wire: {cublas_us:.1f} us\n"
        f"CoDE-Stop Token Cut: -{ab_b['codestop_token_cut_pct']:.1f}%\n"
        f"MASPrism Diff Acc: {ab_a['backtraced_diff_masprism_acc']*100:.1f}% vs {ab_a['backtraced_diff_prefill_only_acc']*100:.1f}%"
    )
    ax_d.text(
        0.97,
        0.95,
        badge,
        transform=ax_d.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f7faf8", edgecolor="#1b9e77", alpha=0.95),
    )

    ax_d.set_title("D. 3-Domain Weighted Latency Breakdown & Ablation Gains")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(bar_names)
    ax_d.set_ylabel("Mean End-to-End Latency (ms)")
    ax_d.set_ylim(0.0, max(totals) * 1.18)
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax_d.legend(loc="upper center", bbox_to_anchor=(0.36, 0.98), frameon=True, framealpha=0.92, fontsize=7.6)

    fig.suptitle(
        f"AI-Lang {verdict['verdict']} Strict Pareto Study — PARSE Prefill + MASPrism Root-Cause Backtracing + CoDE-Stop",
        fontsize=12.2,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.965))
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)

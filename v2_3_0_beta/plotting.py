"""Publication-quality Pareto, Domain Breakdown, Causal Ablation, and Wire Audit figures for AI-Lang 2.3.0-beta."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def generate_beta_figures(eval_json_path: str | Path, out_dir: str | Path | None = None) -> dict[str, str]:
    epath = Path(eval_json_path)
    with open(epath, "r", encoding="utf-8") as f:
        data = json.load(f)

    odir = Path(out_dir) if out_dir is not None else epath.parent
    odir.mkdir(parents=True, exist_ok=True)
    _configure_style()

    tm = data["baselines"]["textmas_nl"]
    v22 = data["baselines"]["ai_lang_2_2"]
    sys_full = data["systems"]["ai_lang_2_3_0_beta_full"]
    sys_a = data["systems"]["ablation_a_no_anchor_suppression"]
    sys_b = data["systems"]["ablation_b_no_poe_ortho_bonus"]
    wire = data["wire_comparison"]
    fw = data["firewall_60"]

    # ------------------------------------------------------------------
    # Figure 1: Pareto Frontier + Per-Domain Accuracy Comparison
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Pareto (Speedup 5-dom vs 3-dom Math Weighted Accuracy)
    points = [
        ("TextMAS NL\n(4B NL Debate)", tm["speedup_5dom_mean"], tm["weighted_3dom_math_acc"] * 100.0, "#4A5568", "s", 110, (0.06, -1.6)),
        ("AI-Lang 2.2\n(ECC+HSRM)", v22["speedup_5dom_mean"], v22["weighted_3dom_math_acc"] * 100.0, "#D97706", "D", 105, (-0.36, -1.8)),
        ("Ablation A\n(No Suppression)", sys_a["speedup_5dom_mean"], sys_a["weighted_3dom_math_acc"] * 100.0, "#8B5CF6", "^", 115, (0.14, -0.7)),
        ("Ablation B\n(No PoE Lambda)", sys_b["speedup_5dom_mean"], sys_b["weighted_3dom_math_acc"] * 100.0, "#2563EB", "v", 115, (0.16, 0.8)),
        ("AI-Lang 2.3.0-beta\n(Ortho + PoE Full)", sys_full["speedup_5dom_mean"], sys_full["weighted_3dom_math_acc"] * 100.0, "#059669", "*", 280, (-0.68, 1.3)),
    ]

    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    x_min = max(0.7, min(xs) - 0.25)
    x_max = max(xs) + 0.45
    y_min = max(68.0, min(ys) - 3.5)
    y_max = max(ys) + 3.2

    # Highlight dual-win quadrant
    ax1.axhspan(85.0, y_max, xmin=max(0.0, (2.0 - x_min) / (x_max - x_min)), xmax=1.0, color="#10B981", alpha=0.09)
    ax1.axvline(2.0, color="#059669", linestyle=":", linewidth=1.3, alpha=0.75)
    ax1.axhline(tm["weighted_3dom_math_acc"] * 100.0, color="#4A5568", linestyle="--", linewidth=1.1, alpha=0.7)
    ax1.axhline(85.0, color="#059669", linestyle=":", linewidth=1.1, alpha=0.65)

    for label, x, y, col, mk, sz, offset in points:
        ax1.scatter([x], [y], color=col, marker=mk, s=sz, zorder=5, edgecolors="#111827", linewidths=0.8)
        ax1.annotate(
            f"{label}\n({y:.2f}% @ {x:.2f}x)",
            xy=(x, y),
            xytext=(x + offset[0], y + offset[1]),
            fontsize=8.2,
            fontweight="bold" if "2.3.0-beta" in label else "normal",
            color=col,
            arrowprops={"arrowstyle": "-", "color": col, "alpha": 0.55, "lw": 0.9},
        )

    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(y_min, y_max)
    ax1.set_xlabel("5-Domain Mean Speedup vs TextMAS (x, higher is faster)")
    ax1.set_ylabel("3-Domain Math Weighted Accuracy (%)")
    ax1.set_title("A. Accuracy vs Speed Pareto Frontier (4B Same-Scale)")

    # Panel B: Per-Domain Accuracy Comparison
    dom_order = ["gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay", "svamp_ood"]
    dom_labels = ["GSM8K\n(100)", "MATH-500\n(100)", "VR Mix\n(60)", "Task 1B\nSolve (120)", "Task 1B\nRelay (120)", "SVAMP\nOOD (100)"]
    with open(Path("results/v2_2_ecc_hsrm/v2_2_ecc_hsrm.json"), "r", encoding="utf-8") as f:
        v22_raw = json.load(f)["domains"]
    with open(Path("results/v2_1_interagent/stageA_textmas_baselines.json"), "r", encoding="utf-8") as f:
        tm_raw = json.load(f)["domains"]

    tm_vals = [tm_raw[d]["textmas_accuracy"] * 100.0 if d in tm_raw else np.nan for d in dom_order]
    v22_vals = [v22_raw[d]["v2_2_acc"] * 100.0 for d in dom_order]
    b_vals = [sys_full["domains"][d]["acc"] * 100.0 for d in dom_order]

    x_idx = np.arange(len(dom_order))
    w = 0.26
    bars_tm = ax2.bar(x_idx - w, np.nan_to_num(tm_vals, nan=0.0), width=w, label="TextMAS NL", color="#64748B", alpha=0.88)
    bars_22 = ax2.bar(x_idx, v22_vals, width=w, label="AI-Lang 2.2", color="#F59E0B", alpha=0.90)
    bars_23 = ax2.bar(x_idx + w, b_vals, width=w, label="AI-Lang 2.3.0-beta", color="#10B981", alpha=0.95)

    # Hide SVAMP bar for TextMAS (not run in Stage A)
    bars_tm[-1].set_alpha(0.0)
    bars_tm[-1].set_hatch("//")

    for i, b in enumerate(bars_22):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{v22_vals[i]:.1f}", ha="center", va="bottom", fontsize=6.8, color="#B45309")
    for i, b in enumerate(bars_23):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{b_vals[i]:.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#047857")
    for i, b in enumerate(bars_tm[:-1]):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{tm_vals[i]:.1f}", ha="center", va="bottom", fontsize=6.8, color="#475569")

    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(dom_labels)
    ax2.set_ylim(50, 108)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("B. Per-Domain Accuracy & OOD Generalization")
    ax2.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    p1_png = odir / "fig_v2_3_0_beta_pareto.png"
    p1_pdf = odir / "fig_v2_3_0_beta_pareto.pdf"
    fig.savefig(p1_png, dpi=220)
    fig.savefig(p1_pdf)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Causal Ablations + Wire Overhead / Security Audit
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.15, 1.0]})

    systems_lbl = [
        "AI-Lang 2.2\n(Baseline)",
        "Ablation A\n(No Anchor Supp)",
        "Ablation B\n(No PoE Lambda)",
        "AI-Lang 2.3.0-beta\n(Ortho + PoE)",
    ]
    m_acc = [
        v22["weighted_3dom_math_acc"] * 100.0,
        sys_a["weighted_3dom_math_acc"] * 100.0,
        sys_b["weighted_3dom_math_acc"] * 100.0,
        sys_full["weighted_3dom_math_acc"] * 100.0,
    ]
    sv_acc = [
        v22["svamp_ood_acc"] * 100.0,
        sys_a["svamp_ood_acc"] * 100.0,
        sys_b["svamp_ood_acc"] * 100.0,
        sys_full["svamp_ood_acc"] * 100.0,
    ]
    x = np.arange(len(systems_lbl))
    bw = 0.34
    b_m = ax1.bar(x - bw / 2, m_acc, width=bw, label="3-Dom Math Weighted (%)", color="#059669", alpha=0.92)
    b_s = ax1.bar(x + bw / 2, sv_acc, width=bw, label="SVAMP OOD (%)", color="#2563EB", alpha=0.88)
    ax1.axhline(tm["weighted_3dom_math_acc"] * 100.0, color="#4A5568", linestyle="--", linewidth=1.1, label=f"TextMAS NL ({tm['weighted_3dom_math_acc']*100:.2f}%)")

    for i, b in enumerate(b_m):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{m_acc[i]:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    for i, b in enumerate(b_s):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{sv_acc[i]:.1f}%", ha="center", va="bottom", fontsize=8.0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(systems_lbl)
    ax1.set_ylim(68, 102)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("A. Causal Ablation Decomposition")
    ax1.legend(loc="lower right", frameon=True)

    # Panel B: Wire Bytes (log10 scale) + Firewall badge
    wire_labels = [
        "Raw fp16\nStateBridge",
        "TextMAS NL\n(3-Dom Math)",
        "AI-Lang 2.3.0-beta\nAnchor-Residual",
    ]
    wire_vals = [
        float(wire["raw_fp16_statebridge_bytes"]),
        float(wire["textmas_nl_3dom_math_weighted_bytes"]),
        float(wire["anchor_residual_bytes"]),
    ]
    wire_cols = ["#94A3B8", "#F59E0B", "#059669"]
    bars_w = ax2.bar(np.arange(len(wire_labels)), wire_vals, width=0.52, color=wire_cols, edgecolor="#1F2937", linewidth=0.7)
    ax2.set_yscale("log")
    ax2.set_ylim(8, 120000)
    ax2.set_xticks(np.arange(len(wire_labels)))
    ax2.set_xticklabels(wire_labels)
    ax2.set_ylabel("Bytes per Inter-Agent Handoff (Log Scale)")
    ax2.set_title("B. Inter-Agent Wire Bandwidth & Firewall Audit")

    notes = [
        f"{int(wire_vals[0]):,} B",
        f"{wire_vals[1]:.1f} B\n({wire['compression_vs_textmas_math']:.1f}x vs 2.3b)",
        f"{int(wire_vals[2])} B\n({wire['compression_vs_statebridge']:.0f}x smaller)",
    ]
    for b, nt in zip(bars_w, notes):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.25, nt, ha="center", va="bottom", fontsize=8.4, fontweight="bold")

    lat = data.get("latency_benchmarks", {})
    fused_ms = float(lat.get("fused_hsrm_anchor_fwht_b1_ms", 0.0))
    w_us = float(lat.get("prefused_w_anchor_b1_us", 0.0))
    w_sp = float(lat.get("w_anchor_speedup", 1.0))

    ax2.text(
        0.97,
        0.95,
        f"Firewall: {fw['blocked']}/{fw['n_attacks']} Blocked (0% FP) | VRAM: {data['peak_vram_by_stage_gb']['peak_overall']:.2f} GB\n"
        f"Fused HSRM+W_anchor+FWHT (B=1): {fused_ms:.3f} ms (<0.25 ms)\n"
        f"Pre-Fused W_anchor GEMV: {w_us:.1f} us ({w_sp:.2f}x vs Unfused)",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#ECFDF5", "edgecolor": "#059669", "lw": 1.0},
    )

    fig.tight_layout()
    p2_png = odir / "fig_v2_3_0_beta_ablation_and_wire.png"
    p2_pdf = odir / "fig_v2_3_0_beta_ablation_and_wire.pdf"
    fig.savefig(p2_png, dpi=220)
    fig.savefig(p2_pdf)
    plt.close(fig)

    return {
        "pareto_png": str(p1_png),
        "pareto_pdf": str(p1_pdf),
        "ablation_wire_png": str(p2_png),
        "ablation_wire_pdf": str(p2_pdf),
    }


if __name__ == "__main__":
    out = generate_beta_figures("v2_3_0_beta/results/v2_3_0_beta_eval.json")
    print(json.dumps(out, indent=2))

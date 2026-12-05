"""Publication-grade figure renderer for AI-Lang 2.0 ("AI의 한글") strictly from JSON logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.0,
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def _render_stage2_5_breakthrough(
    s0: dict[str, Any],
    s2: dict[str, Any],
    s25: dict[str, Any],
    a1: dict[str, Any] | None,
    fair: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """Render 4-panel Stage 2.5 breakthrough figure cleanly from verified JSON logs."""
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.8))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    q4 = s0.get("Qwen/Qwen3.5-4B", {})
    g4 = s0.get("google/gemma-4-E4B-it", {}).get("EN-CoT", {})

    # Panel A: Accuracy vs Wall-Clock Latency Pareto (GSM8K & MATH-500)
    ax_a.axvspan(0, 806.0, color="#e6f4ea", alpha=0.55, zorder=0, label=">=1.8x Faster Zone (<=806ms)")
    pareto_pts = []
    if g4:
        pareto_pts.append(("Gemma-4-E4B", g4.get("gsm8k", {}), g4.get("math500", {}), "#d95f02"))
    if "Text-CoT LoRA" in q4:
        pareto_pts.append(("Text-CoT LoRA", q4["Text-CoT LoRA"].get("gsm8k", {}), q4["Text-CoT LoRA"].get("math500", {}), "#1b9e77"))
    if "PaT" in q4:
        pareto_pts.append(("PaT (K=12)", q4["PaT"].get("gsm8k", {}), q4["PaT"].get("math500", {}), "#6c757d"))
    pareto_pts.append(("AI-Lang S2", s2["domains_t4"].get("gsm8k", {}), s2["domains_t4"].get("math500", {}), "#7570b3"))
    pareto_pts.append(("AI-Lang S2.5", s25["domains_t4"].get("gsm8k", {}), s25["domains_t4"].get("math500", {}), "#1f78b4"))

    for lbl, gd, md, col in pareto_pts:
        is_s25 = lbl == "AI-Lang S2.5"
        if gd:
            ax_a.scatter(
                [gd["wall_clock_ms"]],
                [gd["accuracy"] * 100.0],
                color=col,
                marker="*" if is_s25 else "o",
                s=190 if is_s25 else 85,
                edgecolors="black" if is_s25 else "none",
                linewidths=0.7,
                zorder=6 if is_s25 else 4,
            )
            ox, oy = (8, -4) if not is_s25 else (8, 2)
            if lbl == "Gemma-4-E4B":
                ox, oy = (-62, -13)
            elif lbl == "Text-CoT LoRA":
                ox, oy = (-55, 7)
            ax_a.annotate(f"{lbl}\n(GSM8K)", (gd["wall_clock_ms"], gd["accuracy"] * 100.0), textcoords="offset points", xytext=(ox, oy), fontsize=7.2, fontweight="bold" if is_s25 else "normal")
        if md:
            ax_a.scatter(
                [md["wall_clock_ms"]],
                [md["accuracy"] * 100.0],
                color=col,
                marker="D" if is_s25 else "s",
                s=105 if is_s25 else 65,
                edgecolors="black" if is_s25 else "none",
                linewidths=0.7,
                alpha=0.92,
                zorder=6 if is_s25 else 4,
            )
            ox_m, oy_m = (7, -3)
            if lbl == "Gemma-4-E4B":
                ox_m, oy_m = (-64, 6)
            elif lbl == "Text-CoT LoRA":
                ox_m, oy_m = (-58, 7)
            elif lbl == "AI-Lang S2":
                ox_m, oy_m = (7, -10)
            ax_a.annotate(f"{lbl}\n(MATH)", (md["wall_clock_ms"], md["accuracy"] * 100.0), textcoords="offset points", xytext=(ox_m, oy_m), fontsize=7.0, fontweight="bold" if is_s25 else "normal")

    ax_a.set_xlabel("Wall-Clock Inference Latency (ms, lower is better)")
    ax_a.set_ylabel("Accuracy (%)")
    ax_a.set_xlim(0, 2750)
    ax_a.set_ylim(5, 102)
    ax_a.set_title("A. Accuracy-Latency Pareto (Circles=GSM8K, Squares=MATH-500)")
    ax_a.legend(loc="upper right", frameon=True, fontsize=7.5)

    # Panel B: Adaptive KL Halting Effective Recurrent Depth (avg_t_eff)
    h_doms = ["task1b_solve", "gsm8k", "math500", "v1_p3_mix"]
    h_lbls = ["Task 1B\n(Easy)", "GSM8K\n(Hard)", "MATH-500\n(Hard)", "v1 P3 Mix\n(Hard)"]
    xb = np.arange(len(h_doms))
    ax_b.axhspan(1.0, 2.2, color="#e6f4ea", alpha=0.6, label="Easy Target (<=2.2)")
    ax_b.axhspan(2.8, 3.8, color="#e8f0fe", alpha=0.7, label="Hard Target (2.8-3.8)")
    s25_teff = [s25["domains_t4"].get(d, {}).get("avg_t_eff", 0.0) for d in h_doms]
    wb = 0.34
    if a1 is not None:
        a1_teff = [a1["domains_t4"].get(d, {}).get("avg_t_eff", 0.0) for d in h_doms]
        ax_b.bar(xb - wb / 2, a1_teff, width=wb, color="#a6bddb", label="Stage 2.5 Attempt 1")
        bars_b = ax_b.bar(xb + wb / 2, s25_teff, width=wb, color="#1f78b4", edgecolor="black", linewidth=0.6, label="Stage 2.5 Attempt 2")
        for xi, val in zip(xb + wb / 2, s25_teff):
            ax_b.annotate(f"{val:.2f}", (xi, val + 0.07), ha="center", fontsize=8.0, fontweight="bold")
    else:
        bars_b = ax_b.bar(xb, s25_teff, width=0.45, color="#1f78b4", edgecolor="black", linewidth=0.6, label="Stage 2.5 avg_t_eff")
        for xi, val in zip(xb, s25_teff):
            ax_b.annotate(f"{val:.2f}", (xi, val + 0.07), ha="center", fontsize=8.2, fontweight="bold")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(h_lbls, fontsize=8.2)
    ax_b.set_ylim(0, 4.35)
    ax_b.set_ylabel("Mean Effective Recurrent Steps (avg_t_eff)")
    ax_b.set_title("B. Difficulty-Differentiated KL Adaptive Halting")
    ax_b.legend(loc="lower right", frameon=True, fontsize=7.4)

    # Panel C: Item D KO-CoT vs EN-CoT Fairness Control (320 vs 1024 tok)
    f_doms = ["gsm8k", "math500", "v1_p3_mix"]
    f_lbls = ["GSM8K", "MATH-500", "v1 P3 Mix"]
    xc = np.arange(len(f_doms))
    wc = 0.19
    if fair is not None and "strategies" in fair:
        f_st = fair["strategies"]
        series = [
            ("EN-CoT (320)", [q4.get("EN-CoT", {}).get(d, {}).get("accuracy", 0.0) * 100.0 for d in f_doms], "#fdae6b"),
            ("KO-CoT (320)", [q4.get("KO-CoT", {}).get(d, {}).get("accuracy", 0.0) * 100.0 for d in f_doms], "#f768a1"),
            ("EN-CoT (1024)", [f_st.get("EN-CoT", {}).get(d, {}).get("accuracy", 0.0) * 100.0 for d in f_doms], "#d95f02"),
            ("KO-CoT (1024)", [f_st.get("KO-CoT", {}).get(d, {}).get("accuracy", 0.0) * 100.0 for d in f_doms], "#ae017e"),
        ]
        for idx, (lbl, vals, col) in enumerate(series):
            offs = (idx - 1.5) * wc
            ax_c.bar(xc + offs, vals, width=wc, color=col, label=lbl)
            if idx >= 2:
                st_key = "EN-CoT" if idx == 2 else "KO-CoT"
                for xi, d, v in zip(xc + offs, f_doms, vals):
                    tk = f_st.get(st_key, {}).get(d, {}).get("tokens_per_sample", 0.0)
                    ax_c.annotate(f"{tk:.0f}t", (xi, v + 1.5), ha="center", fontsize=6.6, rotation=0)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(f_lbls)
    ax_c.set_ylim(0, 108)
    ax_c.set_ylabel("Accuracy (%)")
    ax_c.set_title("C. KO-CoT vs EN-CoT Token Truncation Fairness (4B)")
    ax_c.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.2)

    # Panel D: Stage 2 -> Attempt 1 -> Attempt 2 Progression
    p_doms = ["task1b_solve", "gsm8k", "math500", "v1_p3_mix"]
    p_lbls = ["Task 1B Solve", "GSM8K", "MATH-500", "v1 P3 Mix"]
    xd = np.arange(len(p_doms))
    wd = 0.24
    s2_v = [s2["domains_t4"].get(d, {}).get("accuracy", 0.0) * 100.0 for d in p_doms]
    s25_v = [s25["domains_t4"].get(d, {}).get("accuracy", 0.0) * 100.0 for d in p_doms]
    if a1 is not None:
        a1_v = [a1["domains_t4"].get(d, {}).get("accuracy", 0.0) * 100.0 for d in p_doms]
        ax_d.bar(xd - wd, s2_v, width=wd, color="#9e9ac8", label="Stage 2 (GRPO)")
        ax_d.bar(xd, a1_v, width=wd, color="#6baed6", label="Stage 2.5 Attempt 1")
        ax_d.bar(xd + wd, s25_v, width=wd, color="#08519c", edgecolor="black", linewidth=0.6, label="Stage 2.5 Attempt 2")
        for xi, v in zip(xd + wd, s25_v):
            ax_d.annotate(f"{v:.1f}%", (xi, v + 1.6), ha="center", fontsize=7.6, fontweight="bold")
    else:
        ax_d.bar(xd - wd / 2, s2_v, width=wd, color="#9e9ac8", label="Stage 2 (GRPO)")
        ax_d.bar(xd + wd / 2, s25_v, width=wd, color="#08519c", edgecolor="black", linewidth=0.6, label="Stage 2.5")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(p_lbls)
    ax_d.set_ylim(0, 112)
    ax_d.set_ylabel("Accuracy (%)")
    ax_d.set_title("D. AI-Lang 2.0 Accuracy Progression Across Upgrades")
    ax_d.legend(loc="upper right", frameon=True, fontsize=7.4)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_5_stage2_5_breakthrough.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig_v2_5_stage2_5_breakthrough.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_all(
    stage0_path: Path,
    stage1_path: Path,
    stage2_path: Path,
    out_dir: Path,
    stage2_5_path: Path | None = None,
    attempt1_path: Path | None = None,
    fairness_path: Path | None = None,
    stage3_path: Path | None = None,
    stage4_path: Path | None = None,
    nonforgetting_path: Path | None = None,
) -> None:
    _apply_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(stage0_path, "r", encoding="utf-8") as f:
        s0 = json.load(f)["models"]
    with open(stage1_path, "r", encoding="utf-8") as f:
        s1 = json.load(f)["runs"]
    with open(stage2_path, "r", encoding="utf-8") as f:
        s2 = json.load(f)

    s25: dict[str, Any] | None = None
    if stage2_5_path is not None and stage2_5_path.exists():
        with open(stage2_5_path, "r", encoding="utf-8") as f:
            s25 = json.load(f)
    a1: dict[str, Any] | None = None
    if attempt1_path is not None and attempt1_path.exists():
        with open(attempt1_path, "r", encoding="utf-8") as f:
            a1 = json.load(f)
    fair: dict[str, Any] | None = None
    if fairness_path is not None and fairness_path.exists():
        with open(fairness_path, "r", encoding="utf-8") as f:
            fair = json.load(f)

    s_best = s25 if s25 is not None else s2
    best_lbl = "AI-Lang 2.0 (S2.5)" if s25 is not None else "AI-Lang 2.0 (GRPO)"

    # --- Fig 1: Domain-by-Domain Language Efficiency Concept Map (4B) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    q4 = s0.get("Qwen/Qwen3.5-4B", {})
    strats = ["EN-CoT", "KO-CoT", "Chain-of-Draft", "Sketch-of-Thought", "PaT", "Text-CoT LoRA"]
    cols = ["#d95f02", "#e7298a", "#a6761d", "#7570b3", "#6c757d", "#1b9e77"]
    doms = ["task1b_solve", "gsm8k", "math500"]
    dom_lbls = ["Task 1B Solve", "GSM8K", "MATH-500"]

    x = np.arange(len(doms))
    n_bars = len(strats) + (2 if s25 is not None else 1)
    w = 0.80 / float(n_bars)
    for idx, (st, col) in enumerate(zip(strats, cols)):
        if st not in q4:
            continue
        accs = [q4[st].get(d, {}).get("accuracy", 0.0) * 100.0 for d in doms]
        ax1.bar(x + (idx - (n_bars - 1) / 2.0) * w, accs, width=w, label=st, color=col, alpha=0.9)
    s2_accs = [s2["domains_t4"].get(d, {}).get("accuracy", 0.0) * 100.0 for d in doms]
    s2_idx = len(strats)
    ax1.bar(
        x + (s2_idx - (n_bars - 1) / 2.0) * w,
        s2_accs,
        width=w,
        label="AI-Lang 2.0 (S2)",
        color="#6baed6",
    )
    if s25 is not None:
        s25_accs = [s25["domains_t4"].get(d, {}).get("accuracy", 0.0) * 100.0 for d in doms]
        ax1.bar(
            x + (s2_idx + 1 - (n_bars - 1) / 2.0) * w,
            s25_accs,
            width=w,
            label="AI-Lang 2.0 (S2.5)",
            color="#08519c",
            edgecolor="black",
            linewidth=0.6,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(dom_lbls)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("Qwen3.5-4B Domain Accuracy by Language Substrate")
    ax1.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.2)

    # Right: Retry-Adjusted Tokens vs Accuracy on GSM8K (4B)
    _ann_offsets = {
        "EN-CoT": (-16, 6),
        "KO-CoT": (6, -11),
        "Text-CoT LoRA": (-34, 7),
        "Sketch-of-Thought": (6, 4),
        "Chain-of-Draft": (6, 4),
        "PaT": (6, 4),
    }
    for st, col in zip(strats, cols):
        if st in q4 and "gsm8k" in q4[st]:
            rt = q4[st]["gsm8k"]["retry_adjusted_tokens"]
            ac = q4[st]["gsm8k"]["accuracy"] * 100.0
            ax2.scatter([rt], [ac], color=col, s=85, label=st, zorder=5)
            ox, oy = _ann_offsets.get(st, (5, 3))
            ax2.annotate(st, (rt, ac), textcoords="offset points", xytext=(ox, oy), fontsize=7.4)
    if "gsm8k" in s2["domains_t4"]:
        g2 = s2["domains_t4"]["gsm8k"]
        ax2.scatter([g2["retry_adjusted_tokens"]], [g2["accuracy"] * 100.0], color="#6baed6", marker="^", s=110, label="AI-Lang S2", zorder=6)
        ax2.annotate("AI-Lang S2", (g2["retry_adjusted_tokens"], g2["accuracy"] * 100.0), textcoords="offset points", xytext=(6, -10), fontsize=7.6)
    if s25 is not None and "gsm8k" in s25["domains_t4"]:
        g25 = s25["domains_t4"]["gsm8k"]
        ax_pt = (g25["retry_adjusted_tokens"], g25["accuracy"] * 100.0)
        ax2.scatter([ax_pt[0]], [ax_pt[1]], color="#08519c", marker="*", s=195, edgecolors="black", linewidths=0.6, label="AI-Lang S2.5", zorder=7)
        ax2.annotate("AI-Lang S2.5", ax_pt, textcoords="offset points", xytext=(7, 3), fontsize=8.0, fontweight="bold")
    ax2.set_xscale("log")
    ax2.set_xlabel("Retry-Adjusted Tokens per Correct Answer (avg_tok / acc, log)")
    ax2.set_ylabel("GSM8K Accuracy (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("Compute-Normalized Efficiency Frontier (GSM8K, 4B)")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_1_language_efficiency_map.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig_v2_1_language_efficiency_map.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 2: Stage 1 Dual-Track Task 1B Breakthrough & 4-Way Causal Audit ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    r_names, r_accs, r_toks, r_cols = [], [], [], []
    if "Qwen/Qwen3.5-0.8B" in s0 and "EN-CoT" in s0["Qwen/Qwen3.5-0.8B"]:
        e08 = s0["Qwen/Qwen3.5-0.8B"]["EN-CoT"]["task1b_relay"]
        r_names.append("0.8B EN-CoT\nRelay")
        r_accs.append(e08["accuracy"] * 100.0)
        r_toks.append(e08["tokens_per_sample"])
        r_cols.append("#d95f02")
    for tag, lbl, col in [
        ("Qwen3.5-0.8B_M64", "0.8B Dual-Track\n(M=64)", "#1b9e77"),
        ("Qwen3.5-0.8B_M128", "0.8B Dual-Track\n(M=128)", "#1f78b4"),
        ("Qwen3.5-2B_M128", "2B Dual-Track\n(M=128)", "#08306b"),
    ]:
        if tag in s1 and "task1b_relay" in s1[tag]["domains"]:
            d = s1[tag]["domains"]["task1b_relay"]
            r_names.append(lbl)
            r_accs.append(d["accuracy"] * 100.0)
            r_toks.append(d["tokens_per_sample"])
            r_cols.append(col)

    x1 = np.arange(len(r_names))
    ax1.bar(x1, r_accs, color=r_cols, alpha=0.9)
    for xi, ac, tk in zip(x1, r_accs, r_toks):
        ax1.annotate(f"{ac:.1f}%\n({tk:.1f} tok)", (xi, ac + 2.0), ha="center", fontsize=7.8)
    ax1.axhline(70.0, color="#6c757d", linestyle="--", linewidth=1.2, label="Stage 1 Kill Threshold (70%)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(r_names, fontsize=8.0)
    ax1.set_ylabel("Task 1B Relay Accuracy (%)")
    ax1.set_ylim(0, 112)
    ax1.set_title("Dual-Track Protocol vs. Natural Language Relay (Task 1B)")
    ax1.legend(loc="lower right", frameon=True)

    # Right: 4-way causal audit across Stage 1 & latest 4B Stage (S2.5 if available)
    aud_prefix = "S2.5" if s25 is not None else "S2"
    aud_labels, abl_d, swp_d, shf_d = [], [], [], []
    for tag, lbl in [("Qwen3.5-0.8B_M128", "S1 0.8B\n(T1B)"), ("Qwen3.5-2B_M128", "S1 2B\n(T1B)")]:
        if tag in s1 and "task1b_relay" in s1[tag]["domains"]:
            ca = s1[tag]["domains"]["task1b_relay"]["causal_audit"]
            aud_labels.append(lbl)
            abl_d.append(ca["ablation_drop"] * 100.0)
            swp_d.append(ca["cross_swap_drop"] * 100.0)
            shf_d.append(ca["perm_shuffle_drop"] * 100.0)
    for dom, lbl in [
        ("task1b_solve", f"{aud_prefix} 4B\n(T1B)"),
        ("gsm8k", f"{aud_prefix} 4B\n(GSM8K)"),
        ("math500", f"{aud_prefix} 4B\n(MATH)"),
        ("v1_p3_mix", f"{aud_prefix} 4B\n(P3Mix)"),
    ]:
        if dom in s_best["domains_t4"] and s_best["domains_t4"][dom].get("causal_audit"):
            ca = s_best["domains_t4"][dom]["causal_audit"]
            aud_labels.append(lbl)
            abl_d.append(ca["ablation_drop"] * 100.0)
            swp_d.append(ca["cross_swap_drop"] * 100.0)
            shf_d.append(ca["perm_shuffle_drop"] * 100.0)

    x2 = np.arange(len(aud_labels))
    w2 = 0.25
    ax2.bar(x2 - w2, abl_d, width=w2, label="Ablation Drop (K->0)", color="#e31a1c")
    ax2.bar(x2, swp_d, width=w2, label="Cross-Swap Drop", color="#ff7f00")
    ax2.bar(x2 + w2, shf_d, width=w2, label="Perm-Shuffle Drop", color="#6a3d9a")
    ax2.axhline(0.0, color="black", linewidth=0.8)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(aud_labels, fontsize=7.8)
    ax2.set_ylabel("Accuracy Drop Under Intervention (%p)")
    ax2.set_title("Mandatory 4-Way Causal Audit Drops")
    ax2.legend(loc="best", frameon=True, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_2_dual_track_and_causal.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig_v2_2_dual_track_and_causal.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 3: 4B Recurrent Sweep & Head-to-Head vs Gemma-4-E4B & Text-CoT ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5))
    comp_models = []
    if "google/gemma-4-E4B-it" in s0:
        g4 = s0["google/gemma-4-E4B-it"]["EN-CoT"]
        comp_models.append(("Gemma 4 E4B-it", g4["gsm8k"]["accuracy"] * 100.0, g4["math500"]["accuracy"] * 100.0, g4["v1_p3_mix"]["accuracy"] * 100.0, g4["gsm8k"]["wall_clock_ms"]))
    if "Text-CoT LoRA" in q4:
        tc4 = q4["Text-CoT LoRA"]
        comp_models.append(("Qwen3.5-4B Text-CoT", tc4["gsm8k"]["accuracy"] * 100.0, tc4["math500"]["accuracy"] * 100.0, tc4["v1_p3_mix"]["accuracy"] * 100.0, tc4["gsm8k"]["wall_clock_ms"]))
    if "PaT" in q4:
        pt4 = q4["PaT"]
        comp_models.append(("Qwen3.5-4B PaT", pt4["gsm8k"]["accuracy"] * 100.0, pt4["math500"]["accuracy"] * 100.0, pt4["v1_p3_mix"]["accuracy"] * 100.0, pt4["gsm8k"]["wall_clock_ms"]))
    comp_models.append(("AI-Lang 2.0 (S2)", s2["domains_t4"]["gsm8k"]["accuracy"] * 100.0, s2["domains_t4"]["math500"]["accuracy"] * 100.0, s2["domains_t4"]["v1_p3_mix"]["accuracy"] * 100.0, s2["domains_t4"]["gsm8k"]["wall_clock_ms"]))
    if s25 is not None:
        comp_models.append(("AI-Lang 2.0 (S2.5)", s25["domains_t4"]["gsm8k"]["accuracy"] * 100.0, s25["domains_t4"]["math500"]["accuracy"] * 100.0, s25["domains_t4"]["v1_p3_mix"]["accuracy"] * 100.0, s25["domains_t4"]["gsm8k"]["wall_clock_ms"]))

    xc = np.arange(len(comp_models))
    wc = 0.25
    ax1.bar(xc - wc, [m[1] for m in comp_models], width=wc, label="GSM8K", color="#7570b3")
    ax1.bar(xc, [m[2] for m in comp_models], width=wc, label="MATH-500", color="#d95f02")
    ax1.bar(xc + wc, [m[3] for m in comp_models], width=wc, label="v1 Phase-3 Mix", color="#1f78b4")
    for xi, m in zip(xc, comp_models):
        ax1.annotate(f"{m[4]:.0f}ms", (xi, max(m[1], m[2], m[3]) + 2.0), ha="center", fontsize=7.3)
    ax1.set_xticks(xc)
    ax1.set_xticklabels([m[0] for m in comp_models], rotation=15, ha="right", fontsize=8.0)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 110)
    ax1.set_title("4B Standalone Benchmark (GSM8K Latency Labeled)")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.5)

    # Right: Recurrent Depth T_lat in {1, 2, 4} sweep
    sweep = s_best.get("t_lat_sweep", {})
    ts = [1, 2, 4]
    sweep_series = [
        ("task1b_solve", "Task 1B Solve", "#1b9e77", "o"),
        ("gsm8k", "GSM8K", "#1f78b4", "s"),
        ("math500", "MATH-500", "#d95f02", "D"),
    ]
    for dom, lbl, col, mk in sweep_series:
        if all(dom in sweep.get(f"T{t}", {}) for t in ts):
            vals = [sweep[f"T{t}"][dom]["accuracy"] * 100.0 for t in ts]
            ax2.plot(ts, vals, marker=mk, linewidth=2.2, color=col, label=lbl)
    ax2.set_xticks(ts)
    ax2.set_xlabel("Maximum Recurrent Depth (T_lat)")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title(f"Recurrent Depth Scaling ({best_lbl})")
    ax2.legend(loc="best", frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_3_grpo_and_recurrent.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig_v2_3_grpo_and_recurrent.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 4: Zipf Distribution & Emergent Jamo Codebook Audit ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.3))
    top_counts = s_best["domains_t4"].get("gsm8k", {}).get("top_jamo_counts", [])
    if not top_counts and "task1b_solve" in s_best["domains_t4"]:
        top_counts = s_best["domains_t4"]["task1b_solve"].get("top_jamo_counts", [])
    if top_counts:
        freqs = sorted([c for _, c in top_counts], reverse=True)
        ranks = np.arange(1, len(freqs) + 1, dtype=np.float64)
        ax1.loglog(ranks, freqs, marker="o", linewidth=1.8, color="#1f78b4", label=f"Observed ({best_lbl})")
        alpha_val = s_best["domains_t4"].get("gsm8k", {}).get("geometry_vocab_audit", {}).get("zipf_alpha", 0.0)
        slope, intercept = np.polyfit(np.log(ranks), np.log(np.asarray(freqs, dtype=np.float64)), 1)
        fit_y = np.exp(intercept) * (ranks ** slope)
        ax1.loglog(ranks, fit_y, linestyle="--", color="#e31a1c", label=f"Zipf Fit (alpha={alpha_val:.2f})")
        ax1.legend(loc="best", frameon=True)
    ax1.set_xlabel("Jamo Code Rank (log)")
    ax1.set_ylabel("Emission Frequency (log)")
    ax1.set_title("Emergent AI-Lang Jamo Power-Law (Zipf) Distribution")

    # Right: Utilization & eRank across evaluated AI-Lang 2.0 checkpoints
    g_names, g_utils, g_ranks = [], [], []
    for tag, lbl in [("Qwen3.5-0.8B_M64", "S1 0.8B"), ("Qwen3.5-0.8B_M128", "S1 0.8B\nM128"), ("Qwen3.5-2B_M128", "S1 2B\nM128")]:
        if tag in s1 and "gsm8k" in s1[tag]["domains"]:
            ga = s1[tag]["domains"]["gsm8k"]["geometry_vocab_audit"]
            g_names.append(lbl)
            g_utils.append(ga["codebook_utilization"] * 100.0)
            g_ranks.append(ga["eRank"])
    if "gsm8k" in s2["domains_t4"]:
        ga2 = s2["domains_t4"]["gsm8k"]["geometry_vocab_audit"]
        g_names.append("S2 4B\nGRPO")
        g_utils.append(ga2["codebook_utilization"] * 100.0)
        g_ranks.append(ga2["eRank"])
    if s25 is not None and "gsm8k" in s25["domains_t4"]:
        ga25 = s25["domains_t4"]["gsm8k"]["geometry_vocab_audit"]
        g_names.append("S2.5 4B\nGRPO")
        g_utils.append(ga25["codebook_utilization"] * 100.0)
        g_ranks.append(ga25["eRank"])

    xg = np.arange(len(g_names))
    wg = 0.35
    ax2.bar(xg - wg / 2, g_utils, width=wg, label="Codebook Utilization (%)", color="#1b9e77")
    ax2.bar(xg + wg / 2, g_ranks, width=wg, label="Manifold eRank", color="#7570b3")
    ax2.set_xticks(xg)
    ax2.set_xticklabels(g_names, fontsize=8.0)
    ax2.set_ylim(0, max(16.0, max(g_utils + g_ranks, default=12.0) * 1.25))
    ax2.set_ylabel("Utilization (%) / Effective Rank")
    ax2.set_title("Vocabulary Utilization & Anti-Collapse Geometry")
    ax2.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_4_zipf_and_jamo_grammar.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig_v2_4_zipf_and_jamo_grammar.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Fig 5: Stage 2.5 Breakthrough & Adaptive KL Halting & KO/EN Fairness ---
    if s25 is not None:
        _render_stage2_5_breakthrough(s0, s2, s25, a1, fair, out_dir)

    # --- Fig 6: Stage 3 Single-Pass Math Breakthrough ---
    if stage3_path is not None and stage3_path.exists():
        with open(stage3_path, "r", encoding="utf-8") as f:
            s3 = json.load(f)
        _render_stage3_breakthrough(s0, s2, s25, s3, fair, out_dir)

    # --- Fig 7: Stage 4 Zero-Forgetting, MBPP Generalization & Sublinear Scaling ---
    if stage4_path is not None and stage4_path.exists():
        with open(stage4_path, "r", encoding="utf-8") as f:
            s4 = json.load(f)
        nf = None
        if nonforgetting_path is not None and nonforgetting_path.exists():
            with open(nonforgetting_path, "r", encoding="utf-8") as f:
                nf = json.load(f)
        _render_stage4_general_and_scaling(s0, s4, nf, fair, out_dir)


def _render_stage3_breakthrough(
    s0: dict[str, Any],
    s2: dict[str, Any],
    s25: dict[str, Any] | None,
    s3: dict[str, Any],
    fair: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """Render 4-panel Stage 3 publication chart cleanly from verified JSON logs."""
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 9.0))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    q4 = s0.get("Qwen/Qwen3.5-4B", {})
    g4 = s0.get("google/gemma-4-E4B-it", {}).get("EN-CoT", {})
    s3_d = s3.get("domains_t1", {})

    # Panel A: Single-Pass Pareto (Latency ms vs Accuracy %)
    ax_a.axvspan(0, 806.0, color="#e6f4ea", alpha=0.55, zorder=0, label=">=1.8x Text-CoT Speedup Zone")
    pts = []
    if g4:
        pts.append(("Gemma-4-E4B", g4.get("gsm8k", {}), g4.get("math500", {}), "#d95f02"))
    if "Text-CoT LoRA" in q4:
        pts.append(("Text-CoT LoRA", q4["Text-CoT LoRA"].get("gsm8k", {}), q4["Text-CoT LoRA"].get("math500", {}), "#1b9e77"))
    if fair and "strategies" in fair and "EN-CoT" in fair["strategies"]:
        e10 = fair["strategies"]["EN-CoT"]
        pts.append(("EN-1024", e10.get("gsm8k", {}), e10.get("math500", {}), "#a6761d"))
    if s25 is not None:
        t1_s25 = s25.get("t_lat_sweep", {}).get("T1", {})
        if t1_s25:
            pts.append(("AI-Lang S2.5", t1_s25.get("gsm8k", {}), t1_s25.get("math500", {}), "#6baed6"))
    pts.append(("AI-Lang 3.0 (S3)", s3_d.get("gsm8k", {}), s3_d.get("math500", {}), "#08519c"))

    for lbl, gd, md, col in pts:
        is_s3 = lbl == "AI-Lang 3.0 (S3)"
        if gd:
            ax_a.scatter(
                [gd["wall_clock_ms"]],
                [gd["accuracy"] * 100.0],
                color=col,
                marker="*" if is_s3 else "o",
                s=210 if is_s3 else 85,
                edgecolors="black" if is_s3 else "none",
                linewidths=0.7,
                zorder=6 if is_s3 else 4,
            )
            ox, oy = (8, 2) if is_s3 else (-48, 7)
            if lbl == "EN-1024":
                ox, oy = (-55, -14)
            ax_a.annotate(f"{lbl}\n(GSM8K)", (gd["wall_clock_ms"], gd["accuracy"] * 100.0), textcoords="offset points", xytext=(ox, oy), fontsize=7.0, fontweight="bold" if is_s3 else "normal")
        if md:
            ax_a.scatter(
                [md["wall_clock_ms"]],
                [md["accuracy"] * 100.0],
                color=col,
                marker="D" if is_s3 else "s",
                s=110 if is_s3 else 65,
                edgecolors="black" if is_s3 else "none",
                linewidths=0.7,
                zorder=6 if is_s3 else 4,
            )
            ox_m, oy_m = (8, -4) if is_s3 else (-55, 6)
            if lbl == "EN-1024":
                ox_m, oy_m = (-58, -14)
            ax_a.annotate(f"{lbl}\n(MATH)", (md["wall_clock_ms"], md["accuracy"] * 100.0), textcoords="offset points", xytext=(ox_m, oy_m), fontsize=6.9, fontweight="bold" if is_s3 else "normal")

    ax_a.set_xlabel("Single-Pass Wall-Clock Latency (ms, lower is better)")
    ax_a.set_ylabel("Accuracy (%)")
    ax_a.set_xlim(0, 5200)
    ax_a.set_ylim(10, 104)
    ax_a.set_title("A. Single-Pass Accuracy-Latency Pareto (Stage 3 vs Baselines)")
    ax_a.legend(loc="lower right", frameon=True, fontsize=7.5)

    # Panel B: Ablation Ladder S2 -> S2.5(T1) -> S3A(SFT) -> S3B(OPSD) -> S3C(Final)
    stages = [
        ("Stage 2", s2["domains_t4"]),
        ("S2.5 (T=1)", s25.get("t_lat_sweep", {}).get("T1", {}) if s25 else {}),
        ("S3A SFT", s3.get("sft_before_opsd", {})),
        ("S3B OPSD", s3.get("opsd_summary", {}).get("post_opsd_eval", {})),
        ("S3C Final", s3_d),
    ]
    xb = np.arange(len(stages))
    wb = 0.24
    g_vals = [st[1].get("gsm8k", {}).get("accuracy", 0.0) * 100.0 for st in stages]
    m_vals = [st[1].get("math500", {}).get("accuracy", 0.0) * 100.0 for st in stages]
    p_vals = [st[1].get("v1_p3_mix", {}).get("accuracy", 0.0) * 100.0 for st in stages]
    ax_b.bar(xb - wb, g_vals, width=wb, label="GSM8K", color="#1f78b4")
    ax_b.bar(xb, m_vals, width=wb, label="MATH-500", color="#d95f02")
    ax_b.bar(xb + wb, p_vals, width=wb, label="v1 P3 Mix", color="#1b9e77")
    for xi, gv, mv, pv in zip(xb, g_vals, m_vals, p_vals):
        if gv > 0:
            ax_b.annotate(f"{gv:.1f}", (xi - wb, gv + 1.2), ha="center", fontsize=6.9)
        if mv > 0:
            ax_b.annotate(f"{mv:.1f}", (xi, mv + 1.2), ha="center", fontsize=6.9)
        if pv > 0:
            ax_b.annotate(f"{pv:.1f}", (xi + wb, pv + 1.2), ha="center", fontsize=6.9)
    ax_b.axhline(80.0, color="#1f78b4", linestyle=":", linewidth=1.0, label="Text-CoT GSM8K (80%)")
    ax_b.axhline(52.0, color="#d95f02", linestyle=":", linewidth=1.0, label="Text-CoT MATH (52%)")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([st[0] for st in stages], fontsize=8.0)
    ax_b.set_ylim(0, 108)
    ax_b.set_ylabel("Single-Pass Accuracy (%)")
    ax_b.set_title("B. Stage 3 Phase-by-Phase Progression (SFT -> OPSD -> EP-GRPO)")
    ax_b.legend(loc="upper left", ncol=2, frameon=True, fontsize=7.0)

    # Panel C: Compositional Jamo Utilization & 4-Way Causal Audit
    doms_c = ["task1b_solve", "gsm8k", "math500", "v1_p3_mix"]
    lbls_c = ["Task 1B", "GSM8K", "MATH-500", "v1 P3 Mix"]
    xc = np.arange(len(doms_c))
    wc = 0.20
    atom_u = [s3_d.get(d, {}).get("geometry_vocab_audit", {}).get("codebook_utilization", 0.0) * 100.0 for d in doms_c]
    swp_c = [s3_d.get(d, {}).get("causal_audit", {}).get("cross_swap_drop", 0.0) * 100.0 for d in doms_c]
    shf_c = [s3_d.get(d, {}).get("causal_audit", {}).get("perm_shuffle_drop", 0.0) * 100.0 for d in doms_c]
    pat_c = [s3_d.get(d, {}).get("causal_audit", {}).get("pat_control_gap", 0.0) * 100.0 for d in doms_c]
    ax_c.bar(xc - 1.5 * wc, atom_u, width=wc, label="Atom Util (/24, %)", color="#1b9e77")
    ax_c.bar(xc - 0.5 * wc, swp_c, width=wc, label="Cross-Swap Drop (%p)", color="#ff7f00")
    ax_c.bar(xc + 0.5 * wc, shf_c, width=wc, label="Perm-Shuffle Drop (%p)", color="#6a3d9a")
    ax_c.bar(xc + 1.5 * wc, pat_c, width=wc, label="PaT Control Gap (%p)", color="#1f78b4")
    ax_c.axhline(50.0, color="#1b9e77", linestyle="--", linewidth=1.0, label="Util Target (50%)")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(lbls_c)
    ax_c.set_ylim(0, 112)
    ax_c.set_ylabel("Percentage / Drop (%p)")
    ax_c.set_title("C. Compositional Jamo Utilization & 4-Way Causal Audit")
    ax_c.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.0)

    # Panel D: FPRM Sequence-Level Damping Sweep + OPLoRA Rho_k Box
    f_sweep = s3.get("fprm_sweep", {})
    ks = [0, 1, 2, 4]
    for dom, lbl, col, mk in [
        ("task1b_solve", "Task 1B Solve", "#1b9e77", "o"),
        ("gsm8k", "GSM8K", "#1f78b4", "s"),
        ("math500", "MATH-500", "#d95f02", "D"),
    ]:
        vals = [f_sweep.get(f"k{k}", {}).get(dom, {}).get("accuracy", 0.0) * 100.0 for k in ks]
        ax_d.plot(ks, vals, marker=mk, linewidth=2.2, color=col, label=lbl)
    op_fin = s3.get("oplora_final_audit", {})
    ax_d.text(
        0.04,
        0.12,
        f"OPLoRA Final Interference:\nmax rho_k = {op_fin.get('max_rho_k', 0.0):.2e} (< 1e-5)\nlayers = {int(op_fin.get('layers_checked', 0))}",
        transform=ax_d.transAxes,
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0f4f8", edgecolor="#1f78b4", alpha=0.9),
    )
    ax_d.set_xticks(ks)
    ax_d.set_xlabel("Uniform Sequence-Level FPRM Damping Steps (k_steps)")
    ax_d.set_ylabel("Single-Pass Accuracy (%)")
    ax_d.set_ylim(0, 108)
    ax_d.set_title("D. Uniform FPRM Refinement Sweep & OPLoRA Orthogonality")
    ax_d.legend(loc="lower right", frameon=True, fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_6_stage3_math_breakthrough.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig_v2_6_stage3_math_breakthrough.pdf", bbox_inches="tight")
    plt.close(fig)


def _render_stage4_general_and_scaling(
    s0: dict[str, Any],
    s4: dict[str, Any],
    nf: dict[str, Any] | None,
    fair: dict[str, Any] | None,
    out_dir: Path,
) -> None:
    """Render 4-panel Stage 4 chart (Zero-Forgetting, Pareto+MBPP, Sublinear Scaling, Causal+Shared)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c, ax_d = axes[1, 0], axes[1, 1]

    # Panel A: Zero-Forgetting General Intelligence Audit
    if nf and nf.get("models"):
        models_nf = nf["models"]
        bench_keys = ["mmlu", "arc_challenge", "bbh", "macro_avg_acc"]
        bench_lbls = ["MMLU (200)", "ARC-C (200)", "BBH (150)", "Macro Avg"]
        xa = np.arange(len(bench_keys))
        series = [
            ("Base_Qwen3.5-4B", "Base Qwen3.5-4B", "#6c757d"),
            ("Stage3_3C1_k0_oplora_text_mode", "Stage 3 (OPLoRA Text)", "#9ecae1"),
            ("Stage4_Final_k0_unrestricted", "Stage 4 (Unrestricted)", "#2171b5"),
            ("Stage4_Final_k0_oplora_text_mode", "Stage 4 (OPLoRA Text)", "#08306b"),
        ]
        present = [(k, lbl, col) for k, lbl, col in series if k in models_nf]
        wa = 0.78 / float(max(1, len(present)))
        for idx, (mk, mlbl, col) in enumerate(present):
            mdata = models_nf[mk]
            vals = [
                (float(mdata[bk]) if bk == "macro_avg_acc" else float(mdata.get(bk, {}).get("accuracy", 0.0))) * 100.0
                for bk in bench_keys
            ]
            offs = xa + (idx - (len(present) - 1) / 2.0) * wa
            ax_a.bar(offs, vals, width=wa, label=mlbl, color=col)
            for xo, v in zip(offs, vals):
                ax_a.annotate(f"{v:.1f}", (xo, v + 1.0), ha="center", fontsize=6.4)
        ax_a.set_xticks(xa)
        ax_a.set_xticklabels(bench_lbls, fontsize=8.5)
        ax_a.set_ylim(0, 130)
        ax_a.set_ylabel("Accuracy (%)")
        deltas = nf.get("deltas_vs_base", {})
        s4_u_avg = deltas.get("Stage4_Final_k0_unrestricted", {}).get("macro_avg_delta", 0.0) * 100.0
        s4_t_avg = deltas.get("Stage4_Final_k0_oplora_text_mode", {}).get("macro_avg_delta", 0.0) * 100.0
        op_fin = s4.get("oplora_final_audit", {})
        ax_a.text(
            0.02, 0.86,
            f"OPLoRA max_rho_k = {op_fin.get('max_rho_k', 0.0):.2e}\nS4 Macro vs Base: Unres {s4_u_avg:+.2f}%p | Text {s4_t_avg:+.2f}%p",
            transform=ax_a.transAxes, fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0f4f8", edgecolor="#1f78b4", alpha=0.94),
        )
        ax_a.legend(loc="upper right", frameon=True, fontsize=6.8)
    ax_a.set_title("A. Zero-Forgetting Audit (MMLU / ARC-Challenge / BBH)")

    # Panel B: Accuracy-Latency Pareto across GSM8K, MATH-500, MBPP
    s4_dom = s4.get("domains", {})
    q4 = s0.get("Qwen/Qwen3.5-4B", {})
    ax_b.axvspan(0, 806.0, color="#e6f4ea", alpha=0.5, zorder=0, label="<=806ms Fast Zone")
    pareto_items = []
    if "Text-CoT LoRA" in q4:
        pareto_items.append(("Text-CoT\nGSM8K", q4["Text-CoT LoRA"].get("gsm8k", {}), "#1b9e77", "o", (-46, 7)))
        pareto_items.append(("Text-CoT\nMATH", q4["Text-CoT LoRA"].get("math500", {}), "#1b9e77", "s", (6, 4)))
    if fair and "strategies" in fair and "EN-CoT" in fair["strategies"]:
        e10 = fair["strategies"]["EN-CoT"]
        pareto_items.append(("EN-1024\nGSM8K", e10.get("gsm8k", {}), "#a6761d", "o", (-46, -15)))
        pareto_items.append(("EN-1024\nMATH", e10.get("math500", {}), "#a6761d", "s", (-50, -15)))
    mbpp_d = s4_dom.get("mbpp", {})
    if mbpp_d.get("baseline_en_cot"):
        pareto_items.append(("EN-CoT\nMBPP", mbpp_d["baseline_en_cot"], "#d95f02", "^", (-40, 7)))
    for dkey, dlbl, mk, off in [
        ("gsm8k", "AI-Lang S4\nGSM8K", "*", (8, 3)),
        ("math500", "AI-Lang S4\nMATH", "D", (-64, 10)),
        ("mbpp", "AI-Lang S4\nMBPP", "P", (8, -14)),
    ]:
        if dkey in s4_dom:
            pareto_items.append((dlbl, s4_dom[dkey], "#08519c", mk, off))

    max_x = 1800.0
    for lbl, rec, col, mk, (ox, oy) in pareto_items:
        if not rec or "wall_clock_ms" not in rec:
            continue
        x_v = float(rec["wall_clock_ms"])
        y_v = float(rec["accuracy"]) * 100.0
        max_x = max(max_x, x_v + 400.0)
        is_s4 = lbl.startswith("AI-Lang S4")
        ax_b.scatter(
            [x_v], [y_v], color=col, marker=mk, s=170 if mk == "*" else (115 if is_s4 else 75),
            edgecolors="black" if is_s4 else "none", linewidths=0.7, zorder=6 if is_s4 else 4,
        )
        ax_b.annotate(lbl, (x_v, y_v), textcoords="offset points", xytext=(ox, oy), fontsize=6.9, fontweight="bold" if is_s4 else "normal")
    ax_b.set_xlim(0, max(5200.0, max_x))
    ax_b.set_ylim(25, 104)
    ax_b.set_xlabel("Single-Pass Wall-Clock Latency (ms, lower is better)")
    ax_b.set_ylabel("Accuracy (%)")
    ax_b.legend(loc="lower right", frameon=True, fontsize=7.5)
    ax_b.set_title("B. Multi-Domain Accuracy-Latency Pareto (Math + MBPP Code)")

    # Panel C: MATH-500 Sublinear Token Scaling Law (Levels 1..5)
    sc = s4.get("math500_sublinear_scaling", {})
    en_lvs = sc.get("en1024_levels", {})
    ai_lvs = sc.get("ai_lang_levels", {})
    fit = sc.get("fit", {})
    if en_lvs and ai_lvs:
        lvs = [str(i) for i in range(1, 6) if str(i) in en_lvs and str(i) in ai_lvs]
        xs = np.array([float(en_lvs[lv]["tokens_per_sample"]) for lv in lvs])
        ys = np.array([float(ai_lvs[lv]["tokens_per_sample"]) for lv in lvs])
        ax_c.scatter(xs, ys, s=90, color="#08519c", zorder=5, label="MATH-500 Levels 1..5")
        for lv, xv, yv in zip(lvs, xs, ys):
            ax_c.annotate(f"L{lv} ({int(round(yv))}t)", (xv, yv), textcoords="offset points", xytext=(6, 4), fontsize=7.8)
        if fit and len(xs) >= 2:
            x_grid = np.linspace(max(10.0, xs.min() * 0.85), xs.max() * 1.12, 60)
            y_pred = np.exp(float(fit.get("intercept_c", 0.0))) * (x_grid ** float(fit.get("one_minus_kappa", 1.0)))
            ax_c.plot(x_grid, y_pred, color="#d95f02", linestyle="--", linewidth=2.0, label=f"Fit: L_AI ~ L_EN^{fit.get('one_minus_kappa', 1.0):.3f}")
        ax_c.text(
            0.04, 0.70,
            f"1 - kappa = {fit.get('one_minus_kappa', 0.0):.3f}\nkappa = {fit.get('kappa', 0.0):.3f}\nR^2 = {fit.get('r_squared', 0.0):.3f}",
            transform=ax_c.transAxes, fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff7ec", edgecolor="#d95f02", alpha=0.92),
        )
        ax_c.set_xlabel("Base EN-1024 Mean Tokens (per MATH Level)")
        ax_c.set_ylabel("AI-Lang 4.0 Goldilocks Mean Tokens")
        ax_c.legend(loc="lower right", frameon=True, fontsize=7.5)
    ax_c.set_title("C. MATH-500 Level 1->5 Sublinear Token Scaling Law")

    # Panel D: 4-Way Causal Audit (5 Domains) + Math-Code Shared Primitives
    doms_d = ["task1b_solve", "gsm8k", "math500", "v1_p3_mix", "mbpp"]
    lbls_d = ["Task 1B", "GSM8K", "MATH-500", "v1 P3 Mix", "MBPP"]
    xd = np.arange(len(doms_d))
    wd = 0.23
    swp_d = [s4_dom.get(d, {}).get("causal_audit", {}).get("cross_swap_drop", 0.0) * 100.0 for d in doms_d]
    shf_d = [s4_dom.get(d, {}).get("causal_audit", {}).get("perm_shuffle_drop", 0.0) * 100.0 for d in doms_d]
    util_d = [s4_dom.get(d, {}).get("geometry_vocab_audit", {}).get("codebook_utilization", 0.0) * 100.0 for d in doms_d]
    ax_d.bar(xd - wd, swp_d, width=wd, label="Cross-Swap Drop (%p)", color="#ff7f00")
    ax_d.bar(xd, shf_d, width=wd, label="Perm-Shuffle Drop (%p)", color="#6a3d9a")
    ax_d.bar(xd + wd, util_d, width=wd, label="Atom Util (/24, %)", color="#1b9e77")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(lbls_d, fontsize=8.0)
    ax_d.set_ylim(0, 134)
    ax_d.set_ylabel("Percentage / Drop (%p)")
    sp = s4.get("math_code_shared_primitives", {})
    me = s4.get("macro_evolution", {})
    ax_d.text(
        0.02, 0.84,
        f"Math-Code Shared: {sp.get('shared_count', 0)}/{sp.get('union_count', 0)} "
        f"(Jaccard={sp.get('jaccard_overlap', 0.0):.2f}, cos={sp.get('frequency_cosine_similarity', 0.0):.2f})\n"
        f"Macro Gen0->1 Val: {me.get('val_gen0', {}).get('overall_acc', 0.0)*100:.1f}% -> {me.get('val_gen1', {}).get('overall_acc', 0.0)*100:.1f}% "
        f"(Rollback={me.get('rolled_back', False)})",
        transform=ax_d.transAxes, fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f0f9f4", edgecolor="#1b9e77", alpha=0.94),
    )
    ax_d.legend(loc="upper right", ncol=2, frameon=True, fontsize=6.8)
    ax_d.set_title("D. 5-Domain Causal Audit, Math-Code Sharing & Macro Lineage")

    fig.tight_layout()
    fig.savefig(out_dir / "fig_v2_7_stage4_general_and_scaling.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig_v2_7_stage4_general_and_scaling.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render AI-Lang 2.0 publication figures")
    parser.add_argument("--stage0", type=str, default="results/v2_hangul/stage0_language_map.json")
    parser.add_argument("--stage1", type=str, default="results/v2_hangul/stage1_dual_track.json")
    parser.add_argument("--stage2", type=str, default="results/v2_hangul/stage2_rl_evolved.json")
    parser.add_argument("--stage2-5", type=str, default="results/v2_hangul/stage2_5_rl_evolved.json")
    parser.add_argument("--attempt1", type=str, default="results/v2_hangul/stage2_5_attempt1.json")
    parser.add_argument("--fairness", type=str, default="results/v2_hangul/stage2_5_ko_en_fairness.json")
    parser.add_argument("--stage3", type=str, default="results/v2_hangul/stage3_math_breakthrough.json")
    parser.add_argument("--stage4", type=str, default="results/v2_hangul/stage4_general_and_macro.json")
    parser.add_argument("--nonforgetting", type=str, default="results/v2_hangul/stage4_nonforgetting_audit.json")
    parser.add_argument("--out-dir", type=str, default="results/v2_hangul")
    args = parser.parse_args()
    plot_all(
        Path(args.stage0),
        Path(args.stage1),
        Path(args.stage2),
        Path(args.out_dir),
        stage2_5_path=Path(args.stage2_5),
        attempt1_path=Path(args.attempt1),
        fairness_path=Path(args.fairness),
        stage3_path=Path(args.stage3),
        stage4_path=Path(args.stage4),
        nonforgetting_path=Path(args.nonforgetting),
    )
    print(f"Generated AI-Lang 2.0 figures in {args.out_dir}")


if __name__ == "__main__":
    main()

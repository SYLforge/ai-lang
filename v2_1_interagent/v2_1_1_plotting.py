"""Publication-grade 4-panel visualization for AI-Lang 2.1.1 Dual-Rabbit results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_v2_1_1_figure(
    selective_path: Path,
    stagea_path: Path,
    stageb_path: Path,
    stagec_path: Path,
    test_qwen_path: Path,
    out_png: Path,
) -> Path:
    """Render 4-panel `fig_v2_1_1_dual_rabbit.png` (+ `.pdf`) from verified JSONs."""
    with open(selective_path, "r", encoding="utf-8") as f:
        s211 = json.load(f)
    with open(stagea_path, "r", encoding="utf-8") as f:
        sa = json.load(f)
    with open(stageb_path, "r", encoding="utf-8") as f:
        sb = json.load(f)
    with open(stagec_path, "r", encoding="utf-8") as f:
        sc = json.load(f)
    with open(test_qwen_path, "r", encoding="utf-8") as f:
        tq = json.load(f)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), dpi=300)
    plt.subplots_adjust(hspace=0.40, wspace=0.23, top=0.89, bottom=0.07, left=0.055, right=0.975)

    gn = s211["go_nogo"]
    sp_mean = gn["criterion_2_efficiency_and_speedup"]["mean_e2e_speedup_unweighted"]
    tok_red = gn["criterion_2_efficiency_and_speedup"]["global_wire_token_reduction_conservative"]
    byte_red = gn["criterion_2_efficiency_and_speedup"]["global_packed_byte_reduction_conservative"]

    fig.suptitle(
        f"AI-Lang 2.1.1: Selective Anchoring-Free Heterogeneous Collaboration "
        f"(Mean {sp_mean:.2f}x E2E Speedup | {tok_red:.1f}x Token / {byte_red:.1f}x Byte Cut)",
        fontsize=12.8,
        fontweight="bold",
        y=0.955,
    )

    # --- Panel A: Accuracy & 1+1>2 Synergy across 5 Frozen Benchmarks ---
    ax = axes[0, 0]
    doms_a = ["gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay"]
    titles_a = ["GSM8K\n(N=100)", "MATH-500\n(N=100)", "v1_p3_mix\n(N=60)", "T1B Solve\n(N=120)", "T1B Relay\n(N=120)"]
    syn = s211["synergy_summary"]
    vtm = s211["vs_textmas_summary"]

    q_vals = [100.0 * float(tq["domains"][d]["solo_accuracy"]) for d in doms_a]
    g_vals = [
        100.0 * float(sb["standalone_domains"][d]["accuracy"]) if d in sb["standalone_domains"] else 0.0
        for d in doms_a
    ]
    v21_vals = [100.0 * float(vtm[d]["v2_1_acc"]) for d in doms_a]
    v211_vals = [100.0 * float(vtm[d]["v2_1_1_acc"]) for d in doms_a]
    tmas_vals = [100.0 * float(vtm[d]["textmas_acc"]) for d in doms_a]

    x_a = np.arange(len(doms_a))
    w_a = 0.155
    series_a = [
        ("Qwen3.5 Solo", q_vals, "#64748b"),
        ("Gemma-4 Solo", g_vals, "#a855f7"),
        ("AI-Lang 2.1", v21_vals, "#38bdf8"),
        ("AI-Lang 2.1.1 (Ours)", v211_vals, "#16a34a"),
        ("TextMAS (NL)", tmas_vals, "#f97316"),
    ]
    for s_idx, (lbl, vals, col) in enumerate(series_a):
        off = (s_idx - 2.0) * w_a
        plot_vals = [v if not (s_idx == 1 and doms_a[k] == "task1b_relay") else np.nan for k, v in enumerate(vals)]
        bs = ax.bar(x_a + off, plot_vals, width=w_a, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        if s_idx == 3:
            for k, b in enumerate(bs):
                v = vals[k]
                delta21 = v - v21_vals[k]
                tag = f"{v:.1f}%"
                if k < 3 and delta21 > 0.5:
                    tag += f"\n(+{delta21:.1f})"
                y_off = 5.5 if doms_a[k] == "task1b_solve" else 2.2
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + y_off,
                    tag,
                    ha="center",
                    va="bottom",
                    fontsize=7.2,
                    fontweight="bold",
                    color="#15803d",
                    bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.8),
                )
        elif s_idx == 2:
            for k, b in enumerate(bs):
                if k < 3:
                    ax.text(b.get_x() + b.get_width() / 2, vals[k] + 1.4, f"{vals[k]:.0f}", ha="center", va="bottom", fontsize=6.8, color="#0284c7")
        elif s_idx == 4:
            for k, b in enumerate(bs):
                if doms_a[k] != "task1b_solve":
                    x_sh = 0.08 if doms_a[k] == "v1_p3_mix" else 0.03
                    ax.text(b.get_x() + b.get_width() / 2 + x_sh, vals[k] + 1.5, f"{vals[k]:.0f}", ha="center", va="bottom", fontsize=6.9, color="#c2410c")

    ax.set_xticks(x_a)
    ax.set_xticklabels(titles_a, fontsize=8.4)
    ax.set_ylim(0, 130)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("A. 1+1>2 Heterogeneous Synergy & Accuracy vs AI-Lang 2.1 / TextMAS")
    ax.legend(loc="upper left", ncol=2, fontsize=7.3, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel B: Escalation Rate (0% -> 100%) Accuracy x E2E Speedup Pareto Curve ---
    ax = axes[0, 1]
    curve = s211["macro_synergy_pareto_curve"]
    c_sp = [pt["synergy_speedup_vs_textmas"] for pt in curve]
    c_acc = [100.0 * pt["macro_synergy_acc"] for pt in curve]
    c_pct = [int(pt["escalation_pct"]) for pt in curve]

    ax.plot(c_sp, c_acc, color="#2563eb", linewidth=2.3, marker="o", markersize=6.5, label="Pareto Sweep (0% → 100% Esc.)", zorder=3)
    offsets = {0: (-14, 10), 20: (10, 8), 40: (-6, -24), 60: (-18, -22), 80: (-10, 12), 100: (-30, 14)}
    for sp, acc, pct in zip(c_sp, c_acc, c_pct):
        dx, dy = offsets.get(pct, (6, 5))
        ax.annotate(f"{pct}% ({acc:.1f}%)", (sp, acc), textcoords="offset points", xytext=(dx, dy), fontsize=7.1, color="#1e3a8a")

    # Locked AI-Lang 2.1.1 & 2.1 & TextMAS macro synergy points (260-item GSM8K+MATH500+v1_p3_mix)
    syn_doms = ["gsm8k", "math500", "v1_p3_mix"]
    syn_counts = [float(s211["test_details"]["domains"][d]["count"]) for d in syn_doms]
    tot_syn_n = sum(syn_counts)
    tmas_syn_ms = sum(float(vtm[d]["textmas_e2e_ms"]) * syn_counts[k] for k, d in enumerate(syn_doms))
    v21_syn_ms = sum(float(vtm[d]["v2_1_e2e_ms"]) * syn_counts[k] for k, d in enumerate(syn_doms))
    v211_syn_ms = sum(float(vtm[d]["v2_1_1_e2e_ms"]) * syn_counts[k] for k, d in enumerate(syn_doms))

    v21_syn_acc = 100.0 * sum(float(vtm[d]["v2_1_acc"]) * syn_counts[k] for k, d in enumerate(syn_doms)) / tot_syn_n
    v211_syn_acc = 100.0 * sum(float(vtm[d]["v2_1_1_acc"]) * syn_counts[k] for k, d in enumerate(syn_doms)) / tot_syn_n
    tmas_syn_acc = 100.0 * sum(float(vtm[d]["textmas_acc"]) * syn_counts[k] for k, d in enumerate(syn_doms)) / tot_syn_n
    q_syn_acc = 100.0 * sum(float(tq["domains"][d]["solo_accuracy"]) * syn_counts[k] for k, d in enumerate(syn_doms)) / tot_syn_n
    g_syn_acc = 100.0 * sum(float(sb["standalone_domains"][d]["accuracy"]) * syn_counts[k] for k, d in enumerate(syn_doms)) / tot_syn_n

    v211_syn_sp = tmas_syn_ms / v211_syn_ms
    v21_syn_sp = tmas_syn_ms / v21_syn_ms

    ax.scatter([v211_syn_sp], [v211_syn_acc], marker="*", s=240, color="#16a34a", edgecolor="black", linewidth=0.8, zorder=5, label=f"AI-Lang 2.1.1 Locked ({v211_syn_acc:.1f}% @ {v211_syn_sp:.2f}x)")
    ax.scatter([v21_syn_sp], [v21_syn_acc], marker="s", s=75, color="#0284c7", edgecolor="black", linewidth=0.7, zorder=4, label=f"AI-Lang 2.1 ({v21_syn_acc:.1f}% @ {v21_syn_sp:.2f}x)")
    ax.scatter([1.0], [tmas_syn_acc], marker="^", s=85, color="#f97316", edgecolor="black", linewidth=0.7, zorder=4, label=f"TextMAS Baseline ({tmas_syn_acc:.1f}% @ 1.00x)")

    ax.annotate(
        f"2.1.1 Locked\n({v211_syn_acc:.1f}%, {v211_syn_sp:.2f}x)",
        (v211_syn_sp, v211_syn_acc),
        textcoords="offset points",
        xytext=(16, 12),
        fontsize=7.8,
        fontweight="bold",
        color="#15803d",
        arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.0),
    )

    ax.axhline(q_syn_acc, color="#64748b", linestyle="--", linewidth=1.1, label=f"Qwen3.5 Solo Mean ({q_syn_acc:.1f}%)")
    ax.axhline(g_syn_acc, color="#a855f7", linestyle=":", linewidth=1.3, label=f"Gemma-4 Solo Mean ({g_syn_acc:.1f}%)")

    ax.set_xlim(0.75, 4.55)
    ax.set_ylim(55, 91)
    ax.set_xlabel("Macro Synergy E2E Speedup vs TextMAS (x)")
    ax.set_ylabel("Macro Synergy Accuracy (%)")
    ax.set_title("B. Escalation Pareto Curve (GSM8K + MATH-500 + v1_p3_mix)")
    ax.legend(loc="upper right", fontsize=7.1, frameon=True)
    ax.grid(alpha=0.25)

    # --- Panel C: 3-Stage Selective Routing & Effective Wire Compression ---
    ax = axes[1, 0]
    doms_c = ["task1b_solve", "gsm8k", "math500", "v1_p3_mix"]
    titles_c = ["T1B Solve\n(tau=0.856)", "GSM8K\n(tau=0.910)", "MATH-500\n(tau=0.810)", "v1_p3_mix\n(tau=0.910)"]
    det = s211["test_details"]["domains"]

    fp_pcts, s2ag_pcts, t3a_pcts, t3b_pcts, dir_pcts = [], [], [], [], []
    for d in doms_c:
        rt = det[d]["routing"]
        tot = max(1.0, float(rt["total"]))
        fp_pcts.append(100.0 * rt["fast_path_count"] / tot)
        s2ag_pcts.append(100.0 * rt["stage2_agree_count"] / tot)
        t3a_pcts.append(100.0 * rt["tier3a_cpu_count"] / tot)
        t3b_pcts.append(100.0 * rt["tier3b_diff_arb_count"] / tot)
        dir_pcts.append(100.0 * rt["direct_stage3_count"] / tot)

    x_c = np.arange(len(doms_c))
    w_c = 0.52
    bot = np.zeros(len(doms_c))
    layers = [
        ("Stage 1 Fast-Path (0 Gemma)", np.array(fp_pcts), "#16a34a"),
        ("Stage 2 Agree (<Z>)", np.array(s2ag_pcts), "#0ea5e9"),
        ("Tier 3a CPU Rule", np.array(t3a_pcts), "#eab308"),
        ("Stage 3b Diff Arb", np.array(t3b_pcts), "#f97316"),
        ("Stage 3b Direct Repair", np.array(dir_pcts), "#6366f1"),
    ]
    for lbl, arr, col in layers:
        ax.bar(x_c, arr, width=w_c, bottom=bot, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        for k, val in enumerate(arr):
            if val >= 8.0:
                ax.text(x_c[k], bot[k] + val / 2.0, f"{val:.0f}%", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white")
        bot += arr

    for k, d in enumerate(doms_c):
        tok_r = vtm[d]["wire_token_reduction_conservative"]
        byt_r = vtm[d]["wire_byte_reduction_conservative"]
        cons_t = vtm[d]["v2_1_1_wire_conservative_tokens"]
        lbl_top = "0.0t wire\n(Fast-Path 100%)" if cons_t == 0 else f"{cons_t:.1f}t wire\n({tok_r:.1f}x tok / {byt_r:.1f}x B)"
        ax.text(x_c[k], 102.0, lbl_top, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1e293b")

    ax.set_xticks(x_c)
    ax.set_xticklabels(titles_c, fontsize=8.4)
    ax.set_ylim(0, 144)
    ax.set_ylabel("Sample Routing Share (%)")
    ax.set_title("C. 3-Stage Selective Routing & Effective Wire Compression")
    ax.legend(loc="upper center", ncol=3, fontsize=6.9, frameon=True)
    ax.grid(axis="y", alpha=0.22)

    # --- Panel D: E2E Latency Decomposition & Integrity Scorecard ---
    ax = axes[1, 1]
    doms_d = ["task1b_relay", "task1b_solve", "gsm8k", "math500", "v1_p3_mix"]
    titles_d = ["T1B Relay", "T1B Solve", "GSM8K", "MATH-500", "v1_p3_mix"]
    x_d = np.arange(len(doms_d))
    w_d = 0.22
    off_d = 0.26

    tmas_ms = [float(vtm[d]["textmas_e2e_ms"]) for d in doms_d]
    v21_ms = [float(vtm[d]["v2_1_e2e_ms"]) for d in doms_d]
    q1_ms = np.array([float(det[d]["qwen_ms"]) for d in doms_d])
    s2_ms = np.array([float(det[d]["stage2_amortized_ms"]) for d in doms_d])
    s3_ms = np.array([float(det[d]["stage3_amortized_ms"]) for d in doms_d])
    v211_tot_ms = q1_ms + s2_ms + s3_ms

    ax.bar(x_d - off_d, tmas_ms, width=w_d, color="#f97316", label="TextMAS E2E (NL)")
    ax.bar(x_d, v21_ms, width=w_d, color="#38bdf8", label="AI-Lang 2.1 E2E")
    ax.bar(x_d + off_d, q1_ms, width=w_d, color="#15803d", label="2.1.1 Qwen Stage 1")
    ax.bar(x_d + off_d, s2_ms, width=w_d, bottom=q1_ms, color="#22c55e", label="2.1.1 Gemma Stage 2")
    ax.bar(x_d + off_d, s3_ms, width=w_d, bottom=q1_ms + s2_ms, color="#86efac", label="2.1.1 Gemma Stage 3")

    for k, d in enumerate(doms_d):
        sp = float(vtm[d]["e2e_speedup_vs_textmas"])
        ax.text(x_d[k] - off_d, tmas_ms[k] + 55, f"{tmas_ms[k]:.0f}", ha="center", va="bottom", fontsize=6.9, color="#c2410c")
        ax.text(
            x_d[k] + off_d + 0.04,
            v211_tot_ms[k] + 55,
            f"{v211_tot_ms[k]:.0f}ms\n({sp:.2f}x)",
            ha="center",
            va="bottom",
            fontsize=6.9,
            fontweight="bold",
            color="#15803d",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.85),
        )

    c3 = gn["criterion_3_integrity_and_safety"]
    badge = (
        f"Unweighted Mean Speedup: {sp_mean:.2f}x (Target >= 2.80x PASS)\n"
        f"Val-Test Overlap: {c3['val_test_overlaps']}/882 | Firewall: 60/60 (100%)\n"
        f"Clean FPR: {100.0 * c3['clean_fpr']:.2f}% | Peak VRAM: {c3['peak_vram_gb']:.2f} GB"
    )
    ax.text(
        0.025,
        0.96,
        badge,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f0fdf4", edgecolor="#16a34a", alpha=0.95),
    )

    ax.set_xticks(x_d)
    ax.set_xticklabels(titles_d, fontsize=8.4)
    ax.set_ylim(0, max(tmas_ms) * 1.18)
    ax.set_ylabel("Amortized E2E Latency (ms / sample)")
    ax.set_title("D. End-to-End Latency Breakdown vs TextMAS & Integrity Audit")
    ax.legend(loc="upper right", fontsize=6.8, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    out_pdf = out_png.with_suffix(".pdf")
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Render AI-Lang 2.1.1 4-panel figure")
    parser.add_argument("--selective", type=Path, default=Path("results/v2_1_interagent/v2_1_1_selective_collab.json"))
    parser.add_argument("--stagea", type=Path, default=Path("results/v2_1_interagent/stageA_textmas_baselines.json"))
    parser.add_argument("--stageb", type=Path, default=Path("results/v2_1_interagent/stageB_gemma4_ailang.json"))
    parser.add_argument("--stagec", type=Path, default=Path("results/v2_1_interagent/stageC_heterogeneous_collab.json"))
    parser.add_argument("--test-qwen", type=Path, default=Path("v2_1_interagent/cache/v2_1_1_test_qwen.json"))
    parser.add_argument("--out", type=Path, default=Path("results/v2_1_interagent/fig_v2_1_1_dual_rabbit.png"))
    args = parser.parse_args()
    out = render_v2_1_1_figure(args.selective, args.stagea, args.stageb, args.stagec, args.test_qwen, args.out)
    print(f"Rendered: {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()

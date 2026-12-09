"""Publication-grade 4-panel Strict Pareto Dominance & Tournament Visualization."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def _plot_curve(
    ax: Any,
    pts: Sequence[dict[str, Any]],
    x_key: str,
    y_key: str,
    color: str,
    marker: str,
    label: str,
    lw: float = 2.0,
    ls: str = "-",
    ms: float = 6.0,
    zorder: int = 4,
) -> tuple[list[float], list[float]]:
    ordered = sorted(pts, key=lambda c: float(c[x_key]))
    xs = [float(c[x_key]) for c in ordered]
    ys = [100.0 * float(c[y_key]) for c in ordered]
    ax.plot(xs, ys, linestyle=ls, marker=marker, color=color, linewidth=lw, markersize=ms, label=label, zorder=zorder)
    return xs, ys


def render_tournament_4panel(
    eval_data: dict[str, Any],
    val_rounds_data: dict[str, Any],
    out_png: Path,
    out_pdf: Path | None = None,
) -> None:
    """Render 4-panel publication chart: 3-Dom Pareto, 5-Dom Pareto, Val Tournament + 6-Dom Delta, Latency/PTE Stack."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "legend.fontsize": 8.2,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2), dpi=300)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    baselines = eval_data["baselines"]
    tm = baselines["textmas_nl"]
    v22_curve = baselines["ai_lang_2_2_curve"]
    v23_curve = baselines["ai_lang_2_3_0_beta_curve"]
    v231_curve = baselines.get("ai_lang_2_3_1_curve", [])
    v22_ref = baselines["ai_lang_2_2_locked"]

    tir_sys = eval_data["tool_only_standard_tir"]
    pure_curve = eval_data["ai_lang_pure_curve"]
    pure_prim = eval_data["ai_lang_pure_primary"]
    kern_curve = eval_data["ai_lang_kernel_curve"]
    kern_prim = eval_data["ai_lang_kernel_primary"]
    verdict_tag = str((eval_data.get("verdict") or {}).get("verdict", "v2.4.0"))

    # ---------------- Panels A (3-Dom) and B (5-Dom) ----------------
    panel_specs = (
        (ax_a, "Panel A: 3-Domain Math Pareto Curves (N=260)", "speedup_3dom_math", "weighted_3dom_math_acc", 0.95, 5.10, 56.0, 95.5),
        (ax_b, "Panel B: 5-Domain Overall Pareto Curves (N=500)", "speedup_5dom_mean", "weighted_5dom_acc", 0.95, 4.90, 79.0, 97.5),
    )

    for ax, title, xk, yk, xmin, xmax, ymin, ymax in panel_specs:
        # Shaded Strict Dominance Zone above & right of v2.2_Locked
        v22_x = float(v22_ref[xk])
        v22_y = 100.0 * float(v22_ref[yk])
        tm_x = float(tm.get(xk, 1.0))
        tm_y = 100.0 * float(tm[yk])

        rect = patches.Rectangle(
            (v22_x, v22_y),
            xmax - v22_x,
            ymax - v22_y,
            facecolor="#D5F5E3",
            edgecolor="none",
            alpha=0.45,
            zorder=0,
            label="Strict Dominance Zone (> v2.2 Acc & Speed)",
        )
        ax.add_patch(rect)
        ax.axhline(tm_y, color="#4D5656", linestyle=":", linewidth=1.2, zorder=1)
        ax.axvline(v22_x, color="#2E86C1", linestyle=":", linewidth=1.1, zorder=1)

        # Curves
        _plot_curve(ax, v22_curve, xk, yk, "#2E86C1", "s", "AI-Lang 2.2 (Sweep)", lw=1.8, ls="--", ms=5.0, zorder=3)
        _plot_curve(ax, v23_curve, xk, yk, "#8E44AD", "^", "AI-Lang 2.3.0-beta (Sweep)", lw=1.8, ls="-.", ms=5.0, zorder=3)
        if v231_curve:
            _plot_curve(ax, v231_curve, xk, yk, "#95A5A6", "v", "AI-Lang 2.3.1 (Sweep)", lw=1.4, ls=":", ms=4.5, zorder=2)
        _plot_curve(ax, pure_curve, xk, yk, "#D35400", "D", "AI-Lang Pure Champion (Track D-Pure)", lw=2.2, ls="-", ms=5.8, zorder=5)
        _plot_curve(ax, kern_curve, xk, yk, "#117A65", "o", f"AI-Lang + AI-Kernel ({verdict_tag} Track D-Kernel)", lw=2.6, ls="-", ms=6.2, zorder=6)

        # TextMAS & Tool-Only Standard TIR markers
        ax.scatter([tm_x], [tm_y], s=110, color="#2C3E50", marker="P", zorder=7, label="TextMAS NL (4B Debate)")
        tir_x = float(tir_sys[xk])
        tir_y = 100.0 * float(tir_sys[yk])
        ax.scatter([tir_x], [tir_y], s=110, color="#C0392B", marker="X", zorder=7, label="Tool-Only Standard TIR")

        # Highlight Primary Locked Stars
        kp_x = float(kern_prim[xk])
        kp_y = 100.0 * float(kern_prim[yk])
        ax.scatter([kp_x], [kp_y], s=210, color="#0E6251", edgecolor="gold", linewidth=1.5, marker="*", zorder=9)

        pp_x = float(pure_prim[xk])
        pp_y = 100.0 * float(pure_prim[yk])
        ax.scatter([pp_x], [pp_y], s=170, color="#BA4A00", edgecolor="black", linewidth=1.0, marker="D", zorder=8)

        # Clean non-overlapping callouts
        ax.annotate(
            f"TextMAS\n{tm_y:.2f}% @ {tm_x:.2f}x",
            xy=(tm_x, tm_y),
            xytext=(tm_x + 0.14, tm_y + 2.8 if ax is ax_a else tm_y - 2.6),
            fontsize=8.0,
            fontweight="bold",
            color="#2C3E50",
            arrowprops={"arrowstyle": "->", "color": "#2C3E50", "lw": 0.9},
        )
        ax.annotate(
            f"TIR\n{tir_y:.1f}% @ {tir_x:.2f}x",
            xy=(tir_x, tir_y),
            xytext=(tir_x - 0.12 if ax is ax_a else tir_x + 0.16, tir_y - 3.8 if ax is ax_a else tir_y - 2.4),
            fontsize=8.0,
            fontweight="bold",
            color="#C0392B",
            arrowprops={"arrowstyle": "->", "color": "#C0392B", "lw": 0.9},
        )
        ax.annotate(
            f"v2.2 Locked\n{v22_y:.2f}% @ {v22_x:.2f}x",
            xy=(v22_x, v22_y),
            xytext=(v22_x + 0.55 if ax is ax_a else v22_x - 0.95, v22_y - 4.8 if ax is ax_a else v22_y - 2.3),
            fontsize=8.0,
            color="#2E86C1",
            arrowprops={"arrowstyle": "->", "color": "#2E86C1", "lw": 0.9},
        )
        ax.annotate(
            f"AI-Lang Pure\n{pp_y:.2f}% @ {pp_x:.2f}x",
            xy=(pp_x, pp_y),
            xytext=(pp_x + 0.62 if ax is ax_a else pp_x - 1.05, pp_y + 0.2 if ax is ax_a else pp_y + 0.5),
            fontsize=8.0,
            fontweight="bold",
            color="#A04000",
            bbox={"boxstyle": "round,pad=0.22", "fc": "#FDEBD0", "ec": "#D35400", "alpha": 0.92},
            arrowprops={"arrowstyle": "->", "color": "#D35400", "lw": 1.0},
        )
        ax.annotate(
            f"{verdict_tag} Kernel Champion\n{kp_y:.2f}% @ {kp_x:.2f}x",
            xy=(kp_x, kp_y),
            xytext=(kp_x + 0.25 if ax is ax_a else max(xmin + 0.45, kp_x - 0.55), min(ymax - 3.5, kp_y + 4.8) if ax is ax_a else min(ymax - 3.2, kp_y + 2.8)),
            fontsize=8.3,
            fontweight="bold",
            color="#0B5345",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#D1F2EB", "ec": "#117A65", "alpha": 0.95},
            arrowprops={"arrowstyle": "->", "color": "#117A65", "lw": 1.2},
        )

        # Vertical Iso-Latency & Horizontal Iso-Accuracy reference arrows vs v2.2 / TextMAS
        iso_lat = (eval_data.get("iso_metrics_kernel") or {}).get("iso_latency_vs_v22_3dom" if ax is ax_a else "iso_latency_vs_v22_5dom")
        if iso_lat is not None and iso_lat.get("cand_interp_acc") is not None:
            ax.annotate("", xy=(v22_x, 100.0 * float(iso_lat["cand_interp_acc"])), xytext=(v22_x, v22_y),
                        arrowprops={"arrowstyle": "<->", "color": "#117A65", "lw": 1.6, "ls": "--"})

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_xlabel("Mean End-to-End Speedup vs TextMAS NL (x)")
        ax.set_ylabel("Weighted Accuracy (%)")
        ax.set_title(title)
        ax.grid(True, alpha=0.25, linestyle="--")
        ax.legend(loc="lower left" if ax is ax_a else "lower right", frameon=True, framealpha=0.92, ncol=1)

    # ---------------- Panel C: 6-Domain Accuracy & Speedup Breakdown ----------------
    dom_order = ["gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay", "svamp_ood"]
    dom_labels = ["GSM8K\n(100)", "MATH-500\n(100)", "v1_p3_mix\n(60)", "Task1B-S\n(120)", "Task1B-R\n(120)", "SVAMP OOD\n(100)"]
    x = np.arange(len(dom_order))
    w = 0.25

    v22_doms = baselines.get("ai_lang_2_2_domains") or v22_ref.get("domains", {})
    pure_doms = pure_prim["domains"]
    kern_doms = kern_prim["domains"]
    tir_doms = tir_sys["domains"]

    acc_v22 = [100.0 * float((v22_doms.get(d) or {}).get("acc", (v22_doms.get(d) or {}).get("v2_2_acc", 0.0))) for d in dom_order]
    acc_pure = [100.0 * float(pure_doms.get(d, {}).get("acc", 0.0)) for d in dom_order]
    acc_kern = [100.0 * float(kern_doms.get(d, {}).get("acc", 0.0)) for d in dom_order]
    acc_tir = [100.0 * float(tir_doms.get(d, {}).get("acc", 0.0)) for d in dom_order]

    b1 = ax_c.bar(x - 1.5 * w, acc_v22, width=w * 0.9, color="#2E86C1", alpha=0.85, label="v2.2 Locked")
    b2 = ax_c.bar(x - 0.5 * w, acc_tir, width=w * 0.9, color="#C0392B", alpha=0.85, label="Tool-Only TIR")
    b3 = ax_c.bar(x + 0.5 * w, acc_pure, width=w * 0.9, color="#D35400", alpha=0.90, label="AI-Lang Pure")
    b4 = ax_c.bar(x + 1.5 * w, acc_kern, width=w * 0.9, color="#117A65", alpha=0.95, label="AI-Lang + Kernel")

    for bars in (b1, b4):
        for rect in bars:
            h = rect.get_height()
            if h > 0:
                ax_c.text(rect.get_x() + rect.get_width() / 2.0, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=7.2)

    # Secondary Val leaderboard inset summary in Panel C subtitle/footer
    val_lb = val_rounds_data.get("latest_leaderboard", [])
    lb_str = " | ".join(
        f"{r['track'].replace('track_', '').replace('_', '-')}: {100*r['val_3dom_acc']:.1f}%@{r['val_3dom_speedup']:.2f}x"
        for r in val_lb[:3]
    )
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(dom_labels)
    ax_c.set_ylim(0, 114)
    ax_c.set_ylabel("Domain Accuracy (%)")
    ax_c.set_title(f"Panel C: 6-Domain Test & OOD Accuracy Breakdown\n(Val: {lb_str})", fontsize=9.8)
    ax_c.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.92, ncol=2)

    # ---------------- Panel D: 3-Dom Latency (ms) & PTE Decomposition ----------------
    decomp = eval_data["latency_and_pte_3dom"]
    sys_names = [s["label"].replace("(v2.4.0)", f"({verdict_tag})") for s in decomp]
    y_pos = np.arange(len(sys_names))

    qwen_ms = np.array([s["qwen_ms"] for s in decomp])
    pref_ms = np.array([s["prefill_ms"] for s in decomp])
    kern_ms = np.array([s["kernel_ms"] for s in decomp])
    rep_ms = np.array([s["repair_ms"] for s in decomp])
    tot_ms = qwen_ms + pref_ms + kern_ms + rep_ms

    ax_d.barh(y_pos, qwen_ms, height=0.52, color="#3498DB", label="Stage-1 Fast/TIR Decode (ms)")
    ax_d.barh(y_pos, pref_ms, left=qwen_ms, height=0.52, color="#F39C12", label="0-Decode Bi-PARSE Prefill (ms)")
    ax_d.barh(y_pos, kern_ms, left=qwen_ms + pref_ms, height=0.52, color="#1ABC9C", label="Qwen AI-Kernel + Cert (ms)")
    ax_d.barh(y_pos, rep_ms, left=qwen_ms + pref_ms + kern_ms, height=0.52, color="#8E44AD", label="Gemma-4 Selective Repair (ms)")

    for i, s in enumerate(decomp):
        pte_val = s.get("avg_pte", 0.0)
        wb_val = s.get("avg_wire_bytes", 0.0)
        ax_d.text(
            tot_ms[i] + 45.0,
            i,
            f"{tot_ms[i]:.0f} ms | {pte_val:.0f} PTE | {wb_val:.0f} B",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if "Kernel" in s["label"] or "Pure" in s["label"] else "normal",
        )

    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(sys_names)
    ax_d.set_ylim(len(sys_names) + 0.95, -0.55)
    ax_d.set_xlim(0, max(tot_ms) * 1.48)
    ax_d.set_xlabel("3-Domain Weighted Mean Latency (ms) & Hardware-Normalized PTE")
    ax_d.set_title("Panel D: Wall-Clock Latency, PTE & Wire Bytes Breakdown")
    ax_d.grid(True, axis="x", alpha=0.25, linestyle="--")
    ax_d.legend(loc="lower right", frameon=True, framealpha=0.95, ncol=2, fontsize=7.6)

    fig.suptitle(
        f"AI-Lang 2.4.0 Tournament ({verdict_tag} Honest Verdict): 4B Pareto & Systems Evaluation (RTX 5080)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    if out_pdf is not None:
        fig.savefig(out_pdf)
    plt.close(fig)

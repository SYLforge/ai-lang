"""Publication-Grade 4-Panel Visualization for `v2_4_0_final/`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


def _plot_curve(ax: Any, pts: list[dict[str, Any]], xk: str, yk: str, color: str, marker: str, label: str, lw: float = 2.0, ls: str = "-") -> None:
    if not pts:
        return
    ordered = sorted(pts, key=lambda c: float(c[xk]))
    ax.plot(
        [float(c[xk]) for c in ordered],
        [100.0 * float(c[yk]) for c in ordered],
        linestyle=ls,
        marker=marker,
        color=color,
        linewidth=lw,
        markersize=5.0,
        label=label,
        zorder=4,
    )


def render_final_pareto_4panel(eval_data: dict[str, Any], out_png: Path, out_pdf: Path | None = None) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.6,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 11.2), dpi=300)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    refs = eval_data["frozen_references"]
    tm = refs["textmas_nl"]
    tir = refs["tool_only_standard_tir"]
    v22_curve = refs["ai_lang_2_2_curve"]
    v232 = refs["ai_lang_2_3_2_primary"]

    pure_s = eval_data["ai_lang_final_pure"]
    kern_s = eval_data["ai_lang_final_kernel"]
    verdict_tag = str(eval_data["verdict"]["verdict"])

    for ax, title, xk, yk, xmin, xmax, ymin, ymax in (
        (ax_a, "Panel A: 3-Domain Math Pareto (N=260, Frozen Test)", "speedup_3dom_math", "weighted_3dom_math_acc", 0.90, 5.10, 62.0, 94.0),
        (ax_b, "Panel B: 5-Domain Overall Pareto (N=500, Frozen Test)", "speedup_5dom_mean", "weighted_5dom_acc", 0.90, 4.90, 79.5, 98.5),
    ):
        t_spd = 2.05 if "3dom" in xk else 2.90
        t_acc = 84.0 if "3dom" in yk else 91.0
        ax.add_patch(
            patches.Rectangle(
                (t_spd, t_acc),
                xmax - t_spd,
                ymax - t_acc,
                facecolor="#D4EFDF",
                alpha=0.45,
                zorder=0,
                label=f"v2.4.0 Gate Zone (>={t_acc:.0f}%, >={t_spd:.2f}x)",
            )
        )
        tm_y = 100.0 * float(tm[yk])
        ax.axhline(tm_y, color="#2C3E50", linestyle=":", linewidth=1.1, zorder=1)
        _plot_curve(ax, v22_curve, xk, yk, "#2E86C1", "s", "AI-Lang 2.2 (Sweep)", lw=1.6, ls="--")
        _plot_curve(ax, eval_data.get("pure_sweep_curve", []), xk, yk, "#D35400", "D", f"{verdict_tag} Pure (Bayes VoI)", lw=2.0)
        _plot_curve(ax, eval_data.get("kernel_sweep_curve", []), xk, yk, "#117A65", "o", f"{verdict_tag} +Kernel (Bayes VoI)", lw=2.3)

        ax.scatter([1.0], [tm_y], s=115, color="#2C3E50", marker="P", zorder=7, label=f"TextMAS NL ({tm_y:.2f}% @ 1.00x)")
        ax.scatter([float(tir[xk])], [100.0 * float(tir[yk])], s=95, color="#C0392B", marker="X", zorder=7, label="Tool-Only TIR")
        ax.scatter([float(v232[xk])], [100.0 * float(v232[yk])], s=95, color="#16A085", marker="v", zorder=7, label=f"AI-Lang 2.3.2 ({100*v232[yk]:.2f}% @ {v232[xk]:.2f}x)")

        px, py = float(pure_s[xk]), 100.0 * float(pure_s[yk])
        kx, ky = float(kern_s[xk]), 100.0 * float(kern_s[yk])
        ax.scatter([px], [py], s=195, color="#E67E22", edgecolor="black", linewidth=1.1, marker="*", zorder=9, label=f"Locked Pure ({py:.2f}% @ {px:.2f}x)")
        ax.scatter([kx], [ky], s=235, color="#0B5345", edgecolor="gold", linewidth=1.4, marker="*", zorder=10, label=f"Locked +Kernel ({ky:.2f}% @ {kx:.2f}x)")

        ax.set_title(title)
        ax.set_xlabel("Speedup vs. TextMAS NL (x)")
        ax.set_ylabel("Weighted Accuracy (%)")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.grid(True, linestyle="--", alpha=0.28)
        ax.legend(loc=("lower left" if "3dom" in xk else "upper right"), framealpha=0.92)

    # Panel C: Per-Domain + SVAMP Direct + Virgin ZebraLogic
    dom_keys = ["gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay", "svamp_ood"]
    dom_lbls = ["GSM8K\n(100)", "MATH500\n(100)", "VR Mix\n(60)", "T1B-S\n(120)", "T1B-R\n(120)", "SVAMP\nOOD(100)", "ZebraLogic\n(80)"]
    svamp_tm_acc = 100.0 * float(eval_data["textmas_svamp_direct"]["acc"])
    zl = eval_data.get("virgin_zebralogic", {})
    zl_tm = 100.0 * float(zl.get("textmas_nl", {}).get("acc", 0.0))
    zl_p = 100.0 * float(zl.get("ai_lang_pure", {}).get("acc", 0.0))
    zl_k = 100.0 * float(zl.get("ai_lang_kernel", {}).get("acc", 0.0))

    tm_vals = [100.0 * refs["textmas_domains"].get(d, 0.0) for d in dom_keys[:-1]] + [svamp_tm_acc, zl_tm]
    p_vals = [100.0 * pure_s["domains"][d]["acc"] for d in dom_keys] + [zl_p]
    k_vals = [100.0 * kern_s["domains"][d]["acc"] for d in dom_keys] + [zl_k]

    xs = list(range(len(dom_lbls)))
    w = 0.25
    ax_c.bar([x - w for x in xs], tm_vals, width=w * 0.92, color="#34495E", label="TextMAS NL (Direct)")
    ax_c.bar(xs, p_vals, width=w * 0.92, color="#D35400", label=f"{verdict_tag} Pure (Merged)")
    ax_c.bar([x + w for x in xs], k_vals, width=w * 0.92, color="#0E6251", label=f"{verdict_tag} +Kernel (Merged)")
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels(dom_lbls)
    ax_c.set_ylim(20.0, 114.0)
    ax_c.set_ylabel("Accuracy (%)")
    ax_c.set_title("Panel C: Per-Domain + Direct SVAMP OOD + Virgin ZebraLogic (N=80)")
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax_c.legend(loc="upper center", ncol=3, framealpha=0.92)

    # Panel D: Total Wall-Clock Ratio (Sum T_base / Sum T_sys) & B=1 Audit
    labels_d = ["3-Dom Wall\n(Pure)", "3-Dom Wall\n(+Kernel)", "5-Dom Wall\n(Pure)", "5-Dom Wall\n(+Kernel)", "SVAMP Wall\n(+Kernel)", "Zebra Wall\n(+Kernel)"]
    vals_d = [
        float(pure_s["total_wall_ratio_3dom"]),
        float(kern_s["total_wall_ratio_3dom"]),
        float(pure_s["total_wall_ratio_5dom"]),
        float(kern_s["total_wall_ratio_5dom"]),
        float(kern_s.get("svamp_ood_speedup", 1.0) or 1.0),
        float(zl.get("ai_lang_kernel", {}).get("total_wall_ratio_vs_textmas", 1.0)),
    ]
    cols_d = ["#D35400", "#0E6251", "#E67E22", "#117A65", "#2980B9", "#8E44AD"]
    bars = ax_d.bar(range(len(labels_d)), vals_d, color=cols_d, width=0.56, alpha=0.92, zorder=3)
    ax_d.axhline(1.0, color="#2C3E50", linestyle=":", linewidth=1.2, label="TextMAS NL (1.00x)")
    for b, v in zip(bars, vals_d):
        ax_d.text(b.get_x() + b.get_width() / 2.0, v + 0.05, f"{v:.2f}x", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax_d.set_xticks(range(len(labels_d)))
    ax_d.set_xticklabels(labels_d, rotation=10, ha="right")
    ax_d.set_ylim(0.0, max(3.4, max(vals_d) + 0.5))
    ax_d.set_ylabel("Total Wall-Clock Speedup Ratio (Sum T_base / Sum T_sys)")
    b1_aud = eval_data.get("b1_single_request_audit", {})
    ax_d.set_title(
        f"Panel D: Total Wall-Clock Ratios & B=1 Latency (Merged Qwen {b1_aud.get('qwen_merged_solve_b1_median_ms', 0):.0f}ms vs TM {b1_aud.get('textmas_e2e_b1_sum_ms', 0):.0f}ms)"
    )
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax_d.legend(loc="upper right")

    fig.suptitle(
        f"AI-Lang 2.4.0 Final (Offline OPLoRA Merge + 3-Tier Batching + 1-DOF Bayes VoI) — Verdict: {verdict_tag}",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.962))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    if out_pdf is not None:
        fig.savefig(out_pdf)
    plt.close(fig)

"""Publication-grade 4-Panel Strict Pareto & Generalization Audit Visualization (`AI-Lang 2.4.0 Declarative`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


def _plot_curve(
    ax: Any,
    pts: Sequence[dict[str, Any]],
    x_key: str,
    y_key: str,
    color: str,
    marker: str,
    label: str,
    lw: float = 1.9,
    ls: str = "-",
    ms: float = 5.2,
    zorder: int = 4,
) -> None:
    if not pts:
        return
    ordered = sorted(pts, key=lambda c: float(c[x_key]))
    xs = [float(c[x_key]) for c in ordered]
    ys = [100.0 * float(c[y_key]) for c in ordered]
    ax.plot(xs, ys, linestyle=ls, marker=marker, color=color, linewidth=lw, markersize=ms, label=label, zorder=zorder)


def render_declarative_pareto_4panel(
    eval_data: dict[str, Any],
    out_png: Path,
    out_pdf: Path | None = None,
) -> None:
    """Render 4-panel chart: 3-Dom Math Pareto, 5-Dom Overall Pareto, Per-Domain Breakdown, and Non-Forgetting/OOF Gap."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.8,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 11.0), dpi=300)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    refs = eval_data["frozen_references"]
    tm = refs["textmas_nl"]
    tir = refs["tool_only_standard_tir"]
    v22_curve = refs["ai_lang_2_2_curve"]
    v23b_curve = refs["ai_lang_2_3_0_beta_curve"]
    v232 = refs["ai_lang_2_3_2_primary"]

    pure_curve = eval_data.get("pure_sweep_curve", [])
    kern_curve = eval_data.get("kernel_sweep_curve", [])
    pure_locked = eval_data["ai_lang_2_4_0_pure"]
    kern_locked = eval_data["ai_lang_2_4_0_kernel"]
    verdict_tag = str(eval_data["verdict"]["verdict"])

    panel_specs = (
        (ax_a, "Panel A: 3-Domain Math Pareto (N=260, Frozen Test)", "speedup_3dom_math", "weighted_3dom_math_acc", 0.90, 5.20, 62.0, 94.0),
        (ax_b, "Panel B: 5-Domain Overall Pareto (N=500, Frozen Test)", "speedup_5dom_mean", "weighted_5dom_acc", 0.90, 5.00, 80.0, 97.5),
    )

    for ax, title, xk, yk, xmin, xmax, ymin, ymax in panel_specs:
        tm_x = float(tm.get(xk, 1.0))
        tm_y = 100.0 * float(tm[yk])
        v22_lock = next((p for p in v22_curve if "Locked" in str(p.get("name", ""))), v22_curve[-1])
        v22_x = float(v22_lock[xk])
        v22_y = 100.0 * float(v22_lock[yk])

        # Highlight target win-win quadrant (> TextMAS Acc and >= 2.05x/2.90x Speed)
        target_spd = 2.05 if "3dom" in xk else 2.90
        target_acc = 84.0 if "3dom" in yk else 91.0
        rect = patches.Rectangle(
            (target_spd, target_acc),
            xmax - target_spd,
            ymax - target_acc,
            facecolor="#D4EFDF",
            edgecolor="none",
            alpha=0.50,
            zorder=0,
            label=f"v2.4.0 Gate Zone (>={target_acc:.0f}%, >={target_spd:.2f}x)",
        )
        ax.add_patch(rect)
        ax.axhline(tm_y, color="#2C3E50", linestyle=":", linewidth=1.2, zorder=1)
        ax.axvline(v22_x, color="#2E86C1", linestyle=":", linewidth=1.0, zorder=1)

        _plot_curve(ax, v22_curve, xk, yk, "#2E86C1", "s", "AI-Lang 2.2 (Sweep)", lw=1.7, ls="--", ms=4.8, zorder=3)
        _plot_curve(ax, v23b_curve, xk, yk, "#8E44AD", "^", "AI-Lang 2.3.0-beta (Sweep)", lw=1.7, ls="-.", ms=4.8, zorder=3)
        _plot_curve(ax, pure_curve, xk, yk, "#D35400", "D", f"{verdict_tag} Pure (Sweep)", lw=2.0, ls="-", ms=5.0, zorder=5)
        _plot_curve(ax, kern_curve, xk, yk, "#117A65", "o", f"{verdict_tag} + AI-Kernel (Sweep)", lw=2.4, ls="-", ms=5.4, zorder=6)

        ax.scatter([tm_x], [tm_y], s=115, color="#2C3E50", marker="P", zorder=7, label=f"TextMAS NL ({tm_y:.2f}% @ 1.00x)")
        ax.scatter([float(tir[xk])], [100.0 * float(tir[yk])], s=105, color="#C0392B", marker="X", zorder=7, label="Tool-Only Standard TIR")
        ax.scatter([float(v232[xk])], [100.0 * float(v232[yk])], s=95, color="#16A085", marker="v", zorder=7, label=f"AI-Lang 2.3.2 ({100*v232[yk]:.2f}% @ {v232[xk]:.2f}x)")

        # Locked Primary Operating Points (Stars)
        px, py = float(pure_locked[xk]), 100.0 * float(pure_locked[yk])
        kx, ky = float(kern_locked[xk]), 100.0 * float(kern_locked[yk])
        ax.scatter([px], [py], s=190, color="#E67E22", edgecolor="black", linewidth=1.1, marker="*", zorder=9, label=f"Locked Pure ({py:.2f}% @ {px:.2f}x)")
        ax.scatter([kx], [ky], s=230, color="#0B5345", edgecolor="gold", linewidth=1.4, marker="*", zorder=10, label=f"Locked +Kernel ({ky:.2f}% @ {kx:.2f}x)")

        ax.annotate(
            f"Locked +Kernel\n{ky:.2f}% @ {kx:.2f}x",
            xy=(kx, ky),
            xytext=(min(xmax - 1.2, kx + 0.35), max(ymin + 2.0, ky - 5.5)),
            fontsize=8.0,
            fontweight="bold",
            color="#0B5345",
            arrowprops={"arrowstyle": "->", "color": "#0B5345", "lw": 1.1},
            bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "#0B5345", "alpha": 0.90},
            zorder=11,
        )

        ax.set_title(title)
        ax.set_xlabel("Speedup vs. TextMAS NL (x)")
        ax.set_ylabel("Weighted Accuracy (%)")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.grid(True, linestyle="--", alpha=0.28)
        ax.legend(loc="lower left", framealpha=0.92, ncol=1)

    # ---------------- Panel C: Per-Domain Accuracy Comparison (Frozen Test + SVAMP OOD) ----------------
    dom_keys = ["gsm8k", "math500", "v1_p3_mix", "task1b_solve", "task1b_relay", "svamp_ood"]
    dom_labels = ["GSM8K\n(100)", "MATH-500\n(100)", "VR Mix\n(60)", "Task1B-S\n(120)", "Task1B-R\n(120)", "SVAMP\nOOD (100)"]
    bar_series = [
        ("TextMAS NL", [100.0 * refs["textmas_domains"].get(d, 0.0) for d in dom_keys], "#34495E"),
        ("AI-Lang 2.2", [100.0 * refs["v22_domains"].get(d, 0.0) for d in dom_keys], "#2E86C1"),
        ("AI-Lang 2.3.2", [100.0 * refs["v232_domains"].get(d, 0.0) for d in dom_keys], "#16A085"),
        (f"{verdict_tag} Pure", [100.0 * pure_locked["domains"][d]["acc"] for d in dom_keys], "#D35400"),
        (f"{verdict_tag} +Kernel", [100.0 * kern_locked["domains"][d]["acc"] for d in dom_keys], "#0E6251"),
    ]
    x_pos = list(range(len(dom_keys)))
    w = 0.16
    for s_idx, (lbl, vals, col) in enumerate(bar_series):
        offs = [x + (s_idx - 2.0) * w for x in x_pos]
        ax_c.bar(offs, vals, width=w * 0.92, color=col, label=lbl, alpha=0.92, zorder=3)
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(dom_labels)
    ax_c.set_ylim(45.0, 106.0)
    ax_c.set_ylabel("Accuracy (%)")
    ax_c.set_title("Panel C: Per-Domain Frozen Test (N=500) + Unseen SVAMP OOD (N=100)")
    ax_c.grid(True, axis="y", linestyle="--", alpha=0.28)
    ax_c.legend(loc="lower right", ncol=2, framealpha=0.92)

    # ---------------- Panel D: Zero-Forgetting & Val-to-Test Generalization Audit ----------------
    audit_labels = ["Qwen Base", "Qwen OPLoRA", "Gemma Base", "Gemma OPLoRA", "Val OOF 3-Dom", "Test 3-Dom (+K)"]
    q_base_m = 100.0 * float(eval_data["nonforgetting"]["qwen"]["base_macro"])
    q_new_m = 100.0 * float(eval_data["nonforgetting"]["qwen"]["oplora_macro"])
    g_base_m = 100.0 * float(eval_data["nonforgetting"]["gemma"]["base_macro"])
    g_new_m = 100.0 * float(eval_data["nonforgetting"]["gemma"]["oplora_macro"])
    val_oof_3 = 100.0 * float(eval_data["generalization_audit"]["kernel"]["val_oof_3dom_acc"])
    test_3 = 100.0 * float(kern_locked["weighted_3dom_math_acc"])

    d_vals = [q_base_m, q_new_m, g_base_m, g_new_m, val_oof_3, test_3]
    d_cols = ["#7F8C8D", "#2980B9", "#7F8C8D", "#8E44AD", "#27AE60", "#0E6251"]
    bars = ax_d.bar(range(len(audit_labels)), d_vals, color=d_cols, width=0.58, alpha=0.92, zorder=3)
    for bar, v in zip(bars, d_vals):
        ax_d.text(bar.get_x() + bar.get_width() / 2.0, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
    ax_d.set_xticks(range(len(audit_labels)))
    ax_d.set_xticklabels(audit_labels, rotation=12, ha="right")
    ax_d.set_ylim(50.0, 98.0)
    ax_d.set_ylabel("Macro Accuracy (%)")
    gap_pp = abs(val_oof_3 - test_3)
    ax_d.set_title(f"Panel D: Zero-Forgetting (MMLU/ARC-C/BBH) & Val->Test Gap ({gap_pp:.2f}%p)")
    ax_d.grid(True, axis="y", linestyle="--", alpha=0.28)

    fig.suptitle(
        f"AI-Lang Pure Declarative OPLoRA + GPU-PLE + Low-DOF (<=2) OOF Calibration — Verdict: {verdict_tag}",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.962))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    if out_pdf is not None:
        fig.savefig(out_pdf)
    plt.close(fig)

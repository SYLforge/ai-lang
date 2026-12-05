"""Publication-grade figure generation from real executed JSON experiment logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_phase1_figures(phase1_path: Path, out_dir: Path) -> None:
    with open(phase1_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    _apply_pub_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    b = data["baselines"]
    tiers: list[dict[str, Any]] = data["neural_tiers"]

    # --- Figure 1: Rate-Distortion Pareto Frontier (Accuracy vs Transmitted Bits) ---
    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    # Baselines
    nocomm_acc = b["no_comm"]["accuracy"] * 100.0
    ax.axhline(nocomm_acc, color="#6c757d", linestyle=":", linewidth=1.4, label=f"No-Comm Floor ({nocomm_acc:.1f}%)")

    nl_points = [
        ("Tier 0: NL English", b["nl_en"]["avg_utf8_bits"], b["nl_en"]["accuracy"] * 100.0, "#d95f02", "s"),
        ("Tier 0: NL Korean", b["nl_ko"]["avg_utf8_bits"], b["nl_ko"]["accuracy"] * 100.0, "#e7298a", "D"),
        ("Tier 1: Shorthand", b["shorthand"]["avg_utf8_bits"], b["shorthand"]["accuracy"] * 100.0, "#a6761d", "^"),
    ]
    for name, bits, acc, col, mk in nl_points:
        if bits > 0:
            ax.scatter([bits], [acc], color=col, marker=mk, s=90, zorder=5, label=name)

    # Neural tiers grouped by mode
    mode_styles = {
        "raw_mse": ("Tier 2: Raw MSE (No FSQ/SIGReg)", "#7570b3", "v"),
        "fsq_only": ("Tier 3: Pure FSQ (AI Vocab Only)", "#1b9e77", "P"),
        "ailang": ("Tier 4: Stratified AI-Lang (FSQ+SIGReg+Flow)", "#1f78b4", "o"),
    }
    plotted_modes: set[str] = set()
    ailang_pts: list[tuple[float, float]] = []

    for r in tiers:
        m = r["mode"]
        bits = r["info_metrics"]["bits_per_transmission"]
        acc = r["accuracy"] * 100.0
        lbl, col, mk = mode_styles[m]
        show_lbl = lbl if m not in plotted_modes else None
        plotted_modes.add(m)
        ax.scatter([bits], [acc], color=col, marker=mk, s=95, zorder=6, label=show_lbl)
        short_tag = f"M{r['num_packets']}-{r['residual_dtype']}"
        ax.annotate(short_tag, (bits, acc), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
        if m == "ailang":
            ailang_pts.append((bits, acc))
            if r.get("flow_recon_accuracy") is not None and r.get("flow_recon_bits"):
                f_bits = float(r["flow_recon_bits"])
                f_acc = float(r["flow_recon_accuracy"]) * 100.0
                ax.scatter([f_bits], [f_acc], color="#08306b", marker="*", s=130, zorder=7,
                           label="Tier 4: Flow-Recon (FSQ Wire Only)" if "flow_recon" not in plotted_modes else None)
                plotted_modes.add("flow_recon")

    if len(ailang_pts) > 1:
        ailang_pts.sort(key=lambda x: x[0])
        ax.plot([p[0] for p in ailang_pts], [p[1] for p in ailang_pts], color="#1f78b4", linewidth=1.6, alpha=0.75)

    ax.set_xscale("log")
    ax.set_xlabel("Transmitted Wire Budget per Message (Bits, log scale)")
    ax.set_ylabel("Held-Out Task Accuracy (%)")
    ax.set_title("Rate-Distortion Frontier: AI-Lang vs. Human Natural Language")
    ax.set_ylim(-2, 105)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        fontsize=8.0,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_rate_distortion.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_rate_distortion.pdf", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Manifold Effective Rank & Causal Faithfulness Audit ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))

    # Left: Effective rank for continuous-capable tiers
    rank_labels, rank_vals, rank_cols = [], [], []
    for r in tiers:
        er = r["info_metrics"]["effective_rank"]
        if er > 0:
            rank_labels.append(r["label"].replace("tier2_", "").replace("tier4_", ""))
            rank_vals.append(er)
            rank_cols.append("#7570b3" if r["mode"] == "raw_mse" else "#1f78b4")

    if rank_labels:
        x_pos = np.arange(len(rank_labels))
        ax1.bar(x_pos, rank_vals, color=rank_cols, alpha=0.9)
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(rank_labels, rotation=25, ha="right", fontsize=8)
    ax1.set_ylabel("Spectral Effective Rank (Roy & Vetterli)")
    ax1.set_title("Latent Manifold Geometry (Anti-Collapse)")

    # Right: Causal Audit across representative tiers
    rep_tiers = [r for r in tiers if r["num_packets"] == 4 and r["residual_dtype"] in ("bf16", "none", "int8")]
    if not rep_tiers:
        rep_tiers = tiers[:3]
    x2 = np.arange(len(rep_tiers))
    w = 0.25
    clean_v = [r["causal_audit"]["clean_acc"] * 100.0 for r in rep_tiers]
    zero_v = [r["causal_audit"]["zero_acc"] * 100.0 for r in rep_tiers]
    shuf_v = [r["causal_audit"]["shuffle_acc"] * 100.0 for r in rep_tiers]
    ax2.bar(x2 - w, clean_v, width=w, label="Clean AI-Lang", color="#1f78b4")
    ax2.bar(x2, zero_v, width=w, label="Zero Ablation", color="#e31a1c")
    ax2.bar(x2 + w, shuf_v, width=w, label="Shuffle Ablation", color="#ff7f00")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([r["label"].replace("tier2_", "").replace("tier3_", "").replace("tier4_", "") for r in rep_tiers], rotation=20, ha="right", fontsize=8)
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("Causal Faithfulness Audit (Packet Interventions)")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_manifold_and_causal.png")
    fig.savefig(out_dir / "fig2_manifold_and_causal.pdf")
    plt.close(fig)

    # --- Figure 4: Compositionality (TopSim), Cross-Arch & Interpreter ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
    t_labels = [r["label"].replace("tier2_", "").replace("tier3_", "").replace("tier4_", "") for r in tiers]
    topsims = [r["info_metrics"]["topographic_similarity"] for r in tiers]
    x_t = np.arange(len(t_labels))
    ax1.bar(x_t, topsims, color="#2ca02c", alpha=0.88)
    ax1.set_xticks(x_t)
    ax1.set_xticklabels(t_labels, rotation=25, ha="right", fontsize=8)
    ax1.set_ylabel("Topographic Similarity (Spearman)")
    ax1.set_title("Emergent Compositionality Across Tiers")

    # Right: Cross-Arch + Interpreter summary bars
    summary_names: list[str] = ["No-Comm\nFloor", "NL Standard\n(EN+KO)"]
    summary_vals: list[float] = [nocomm_acc, b["nl_standard"]["accuracy"] * 100.0]
    summary_cols: list[str] = ["#6c757d", "#d95f02"]

    best_ai = max([r for r in tiers if r["mode"] == "ailang"], key=lambda x: x["accuracy"], default=tiers[-1])
    summary_names.append("AI-Lang\n(Intra-Family)")
    summary_vals.append(best_ai["accuracy"] * 100.0)
    summary_cols.append("#1f78b4")

    if "cross_architecture" in data:
        ca = data["cross_architecture"]
        summary_names.append("AI-Lang\n(Cross-Arch)")
        summary_vals.append(ca["accuracy"] * 100.0)
        summary_cols.append("#1b9e77")

    interp_tier = next((r for r in tiers if r.get("interpreter") is not None), None)
    if interp_tier is not None:
        summary_names.append("Interpreter\nAns Recovery")
        summary_vals.append(interp_tier["interpreter"]["answer_recovery_rate"] * 100.0)
        summary_cols.append("#984ea3")

    xs = np.arange(len(summary_names))
    ax2.bar(xs, summary_vals, color=summary_cols, alpha=0.9)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(summary_names, fontsize=8.5)
    ax2.set_ylabel("Accuracy / Recovery (%)")
    ax2.set_ylim(0, 105)
    ax2.set_title("Cross-Model Bridge & Glass-Box Interpreter")

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_topsim_and_interpreter.png")
    fig.savefig(out_dir / "fig4_topsim_and_interpreter.pdf")
    plt.close(fig)

    # --- Figure 6: Task 1B Shannon Boundary & EN/KO Bilingual Robustness ---
    if "multihop_shannon_boundary" in data or any("breakdown" in r for r in tiers):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
        # Left: Bilingual EN vs KO accuracy
        b_names = ["NL Standard"]
        en_vals = [b["nl_en"]["accuracy"] * 100.0]
        ko_vals = [b["nl_ko"]["accuracy"] * 100.0]
        for r in tiers:
            bd = r.get("breakdown", {}).get("lang_acc", {})
            if "en" in bd and "ko" in bd:
                b_names.append(r["label"].replace("tier2_", "").replace("tier3_", "").replace("tier4_", ""))
                en_vals.append(bd["en"] * 100.0)
                ko_vals.append(bd["ko"] * 100.0)
        xb = np.arange(len(b_names))
        wb = 0.35
        ax1.bar(xb - wb / 2, en_vals, width=wb, label="English (EN)", color="#1f78b4")
        ax1.bar(xb + wb / 2, ko_vals, width=wb, label="Korean (KO)", color="#e7298a")
        ax1.set_xticks(xb)
        ax1.set_xticklabels(b_names, rotation=22, ha="right", fontsize=8)
        ax1.set_ylabel("Accuracy (%)")
        ax1.set_ylim(0, 108)
        ax1.set_title("Cross-Lingual Parity: EN vs. KO")
        ax1.legend(loc="upper right", frameon=True)

        # Right: Task 1B Shannon Entropy Boundary (Multi-Hop)
        mh = data.get("multihop_shannon_boundary")
        if mh:
            mh_names = ["No-Comm", "NL Standard"] + [
                r["label"].replace("tier3_", "").replace("tier4_", "") for r in mh["neural_tiers"]
            ]
            mh_vals = [
                mh["baselines"]["no_comm"]["accuracy"] * 100.0,
                mh["baselines"]["nl_standard"]["accuracy"] * 100.0,
            ] + [r["accuracy"] * 100.0 for r in mh["neural_tiers"]]
            mh_cols = ["#6c757d", "#d95f02"] + [
                "#1b9e77" if r["mode"] == "fsq_only" else "#1f78b4" for r in mh["neural_tiers"]
            ]
            xm = np.arange(len(mh_names))
            ax2.bar(xm, mh_vals, color=mh_cols, alpha=0.9)
            ax2.set_xticks(xm)
            ax2.set_xticklabels(mh_names, rotation=20, ha="right", fontsize=8.5)
            ax2.set_ylabel("Held-Out Accuracy (%)")
            ax2.set_ylim(0, 105)
            ax2.set_title("Task 1B: High-Entropy Multi-Hop Shannon Boundary")

        fig.tight_layout()
        fig.savefig(out_dir / "fig6_shannon_and_bilingual.png")
        fig.savefig(out_dir / "fig6_shannon_and_bilingual.pdf")
        plt.close(fig)


def plot_phase2_figures(phase2_path: Path, out_dir: Path) -> None:
    with open(phase2_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    _apply_pub_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    ai_r = data["ailang_rounds"]
    ctl_r = data["text_cot_control_rounds"]

    rounds = [r["round"] for r in ai_r]
    s_acc = [r["student_accuracy"] * 100.0 for r in ai_r]
    t_acc = [r["teacher_accuracy"] * 100.0 for r in ai_r]
    c_acc = [r["accuracy"] * 100.0 for r in ctl_r]

    # --- Figure 3: Mutual Co-Evolution (Phase 2) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.2))
    ax1.plot(rounds, s_acc, marker="o", linewidth=2.2, color="#1f78b4", label="AI-Lang Student (Self-Flow)")
    if any(r.get("guided_accuracy") is not None for r in ai_r):
        g_pts = [(r["round"], r["guided_accuracy"] * 100.0) for r in ai_r if r.get("guided_accuracy") is not None]
        ax1.plot(
            [p[0] for p in g_pts],
            [p[1] for p in g_pts],
            marker="D",
            linewidth=2.0,
            linestyle="-.",
            color="#984ea3",
            label="Teacher-Guided AI-Lang Student",
        )
    elif any(r.get("relay_accuracy") is not None for r in ai_r):
        relay_pts = [(r["round"], r["relay_accuracy"] * 100.0) for r in ai_r if r.get("relay_accuracy") is not None]
        ax1.plot(
            [p[0] for p in relay_pts],
            [p[1] for p in relay_pts],
            marker="D",
            linewidth=2.0,
            linestyle="-.",
            color="#984ea3",
            label="Teacher->Student AI-Lang Relay",
        )
    ax1.plot(rounds, t_acc, marker="s", linewidth=2.0, linestyle="--", color="#1b9e77", label="Co-Evolved Teacher (CoT)")
    ax1.plot(rounds, c_acc, marker="^", linewidth=1.8, linestyle=":", color="#d95f02", label="Text-CoT Control Student")
    ax1.set_xticks(rounds)
    ax1.set_xlabel("Mutual Co-Evolution Round")
    ax1.set_ylabel("Held-Out Reasoning Accuracy (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("Small Teacher <-> Small Student Mutual Co-Evolution")
    ax1.legend(loc="best", frameon=True)

    # Right panel: Latency comparison (last round)
    last_ai = ai_r[-1]
    last_ctl = ctl_r[-1]
    names = ["AI-Lang\nStudent", "Co-Evolved\nTeacher", "Text-CoT\nControl"]
    lats = [last_ai["student_latency_ms"], last_ai["teacher_latency_ms"], last_ctl["avg_latency_ms"]]
    cols = ["#1f78b4", "#1b9e77", "#d95f02"]
    if last_ai.get("guided_latency_ms") is not None:
        names.insert(1, "Teacher-Guided\nAI-Lang")
        lats.insert(1, last_ai["guided_latency_ms"])
        cols.insert(1, "#984ea3")
    elif last_ai.get("relay_latency_ms") is not None:
        names.insert(1, "AI-Lang\nRelay")
        lats.insert(1, last_ai["relay_latency_ms"])
        cols.insert(1, "#984ea3")
    x_l = np.arange(len(names))
    ax2.bar(x_l, lats, color=cols, alpha=0.9)
    for xi, lv in zip(x_l, lats):
        ax2.annotate(f"{lv:.0f}ms", (xi, lv + 25), ha="center", fontsize=8.0)
    ax2.set_xticks(x_l)
    ax2.set_xticklabels(names, fontsize=8.3)
    ax2.set_ylabel("Inference Latency (ms / sample)")
    ax2.set_ylim(0, max(lats) * 1.15)
    ax2.set_title("Inference Speedup via Latent Thought Compression")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_mutual_evolution.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_mutual_evolution.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_phase3_figures(phase3_path: Path, out_dir: Path) -> None:
    with open(phase3_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    _apply_pub_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    models: list[tuple[str, dict[str, Any], str]] = [
        ("Gemma 4\nE4B-it", data["gemma_4_e4b"], "#d95f02"),
        ("Qwen3.5-4B\nBase", data["qwen35_4b_base"], "#6c757d"),
    ]
    if "qwen35_4b_text_cot" in data:
        models.append(("Qwen3.5-4B\nText-CoT", data["qwen35_4b_text_cot"], "#1b9e77"))
    ai_entry = data["qwen35_4b_ailang"]
    models.append(("Qwen3.5-4B\nAI-Lang Stud.", ai_entry, "#1f78b4"))
    if "teacher_accuracy" in ai_entry:
        models.append(
            (
                "Qwen3.5-4B\nFlow Teacher",
                {
                    "verifiable_reasoning_acc": ai_entry["teacher_vr_acc"],
                    "gsm8k_acc": ai_entry["teacher_gsm8k_acc"],
                    "overall_accuracy": ai_entry["teacher_accuracy"],
                    "avg_latency_ms": ai_entry.get("guided_latency_ms", ai_entry["avg_latency_ms"]),
                },
                "#08306b",
            )
        )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    labels = [m[0] for m in models]
    x = np.arange(len(models))
    w = 0.24

    vr = [m[1]["verifiable_reasoning_acc"] * 100.0 for m in models]
    gsm = [m[1]["gsm8k_acc"] * 100.0 for m in models]
    ovr = [m[1]["overall_accuracy"] * 100.0 for m in models]

    ax1.bar(x - w, vr, width=w, label="Verifiable Reasoning", color="#1b9e77")
    ax1.bar(x, gsm, width=w, label="GSM8K", color="#7570b3")
    ax1.bar(x + w, ovr, width=w, label="Overall", color="#1f78b4")
    for xi, ov in zip(x, ovr):
        ax1.annotate(f"{ov:.1f}%", (xi + w, ov + 1.5), ha="center", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylabel("Held-Out Accuracy (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("4B-Class Reasoning: Gemma 4 E4B vs. AI-Lang Co-Evolution")
    ax1.legend(loc="upper left", frameon=True)

    # Right panel: Latency across evaluated 4B inference modes
    lats = [m[1]["avg_latency_ms"] for m in models[:4]]
    l_labels = [m[0] for m in models[:4]]
    l_cols = [m[2] for m in models[:4]]
    x2 = np.arange(len(lats))
    ax2.bar(x2, lats, color=l_cols, alpha=0.9)
    for xi, lv in zip(x2, lats):
        ax2.annotate(f"{lv:.0f}ms", (xi, lv + 40), ha="center", fontsize=8.0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(l_labels, fontsize=8.3)
    ax2.set_ylabel("Inference Latency (ms / sample)")
    ax2.set_ylim(0, max(lats) * 1.15)
    ax2.set_title("4B-Class Inference Latency on RTX 5080 (<=14.5GB VRAM)")

    fig.tight_layout()
    fig.savefig(out_dir / "fig5_4b_vs_gemma4.png", bbox_inches="tight")
    fig.savefig(out_dir / "fig5_4b_vs_gemma4.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render AI-Lang publication figures")
    parser.add_argument("--phase1", type=str, default="results/phase1_spectrum.json")
    parser.add_argument("--phase2", type=str, default="results/phase2_mutual.json")
    parser.add_argument("--phase3", type=str, default="results/phase3_scale_4b.json")
    parser.add_argument("--out-dir", type=str, default="results")
    args = parser.parse_args()

    out = Path(args.out_dir)
    if Path(args.phase1).exists():
        plot_phase1_figures(Path(args.phase1), out)
        print(f"Generated Phase 1 figures in {out}")
    if Path(args.phase2).exists():
        plot_phase2_figures(Path(args.phase2), out)
        print(f"Generated Phase 2 figures in {out}")
    if Path(args.phase3).exists():
        plot_phase3_figures(Path(args.phase3), out)
        print(f"Generated Phase 3 figures in {out}")


if __name__ == "__main__":
    main()

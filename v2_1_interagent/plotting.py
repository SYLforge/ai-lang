"""Publication-grade 4-panel visualization for AI-Lang 2.1 Heterogeneous Interlingua results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_v2_1_figure(
    stagea_path: Path,
    stageb_path: Path,
    stagec_path: Path,
    out_png: Path,
) -> Path:
    with open(stagea_path, "r", encoding="utf-8") as f:
        sa = json.load(f)
    with open(stageb_path, "r", encoding="utf-8") as f:
        sb = json.load(f)
    with open(stagec_path, "r", encoding="utf-8") as f:
        sc = json.load(f)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.6), dpi=300)
    plt.subplots_adjust(hspace=0.36, wspace=0.26, top=0.90, bottom=0.07, left=0.06, right=0.97)

    fig.suptitle(
        "AI-Lang 2.1: Zero-Shot Cross-Architecture Interlingua (Qwen3.5-4B ↔ Gemma-4-E4B-it)",
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
    )

    q2g = sc["qwen_to_gemma"]["domains"]
    g2q = sc["gemma_to_qwen"]["domains"]

    # --- Panel A: Zero-Shot Transfer on Task 1B + Cross-Swap Causal Check ---
    ax = axes[0, 0]
    labels_a = [
        "v1 Unseen\nBaseline",
        "Qwen→Gemma\nT1B Relay",
        "Gemma→Qwen\nT1B Relay",
        "Qwen→Gemma\nT1B Solve",
        "Gemma→Qwen\nT1B Solve",
    ]
    clean_vals_a = [
        14.0,
        100.0 * q2g["task1b_relay"]["collab_accuracy"],
        100.0 * g2q["task1b_relay"]["collab_accuracy"],
        100.0 * q2g["task1b_solve"]["collab_accuracy"],
        100.0 * g2q["task1b_solve"]["collab_accuracy"],
    ]
    swap_vals_a = [
        np.nan,
        100.0 * q2g["task1b_relay"]["causal_audit"]["cross_swap_acc"],
        100.0 * g2q["task1b_relay"]["causal_audit"]["cross_swap_acc"],
        100.0 * q2g["task1b_solve"]["causal_audit"]["cross_swap_acc"],
        100.0 * g2q["task1b_solve"]["causal_audit"]["cross_swap_acc"],
    ]
    x_a = np.arange(len(labels_a))
    w_a = 0.36
    bars_a = ax.bar(x_a - w_a / 2, clean_vals_a, width=w_a, color=["#94a3b8", "#2563eb", "#0891b2", "#2563eb", "#0891b2"], label="Clean Zero-Shot")
    swap_plot = [0.0 if np.isnan(v) else v for v in swap_vals_a]
    bars_sw = ax.bar(x_a[1:] + w_a / 2, swap_plot[1:], width=w_a, color="#ef4444", alpha=0.82, label="Cross-Swap Packet")
    ax.axhline(85.0, color="#16a34a", linestyle="--", linewidth=1.2, label="Go/No-Go Target (85%)")
    for idx_b, b in enumerate(bars_a):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{clean_vals_a[idx_b]:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for idx_b, b in enumerate(bars_sw):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{swap_plot[idx_b + 1]:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#b91c1c")
    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a, fontsize=8.5)
    ax.set_ylim(0, 134)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("A. Zero-Shot Cross-Architecture Transfer (Task 1B)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.6, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel B: 1+1>2 Heterogeneous Synergy across Reasoning Benchmarks ---
    ax = axes[0, 1]
    doms_b = ["gsm8k", "math500", "v1_p3_mix"]
    dom_titles_b = ["GSM8K (100)", "MATH-500 (100)", "v1_p3_mix (60)"]
    syn = sc["synergy_summary"]
    q_solo = [100.0 * syn[d]["qwen_solo_acc"] for d in doms_b]
    g_solo = [100.0 * syn[d]["gemma_solo_acc"] for d in doms_b]
    tmas_b = [100.0 * syn[d]["textmas_acc"] for d in doms_b]
    q2g_b = [100.0 * syn[d]["qwen_to_gemma_acc"] for d in doms_b]
    g2q_b = [100.0 * syn[d]["gemma_to_qwen_acc"] for d in doms_b]

    x_b = np.arange(len(doms_b))
    w_b = 0.16
    series_b = [
        ("Qwen3.5 Solo", q_solo, "#64748b"),
        ("Gemma-4 Solo", g_solo, "#a855f7"),
        ("TextMAS (NL)", tmas_b, "#f97316"),
        ("Qwen→Gemma (AI-Lang)", q2g_b, "#16a34a"),
        ("Gemma→Qwen (AI-Lang)", g2q_b, "#0ea5e9"),
    ]
    for s_idx, (lbl, vals, col) in enumerate(series_b):
        off = (s_idx - 2.0) * w_b
        bs = ax.bar(x_b + off, vals, width=w_b, label=lbl, color=col)
        if s_idx in (0, 1, 3):
            for bar, val in zip(bs, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if s_idx == 3 else "normal")
    ax.set_xticks(x_b)
    ax.set_xticklabels(dom_titles_b, fontsize=9)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("B. Heterogeneous Synergy (Qwen3.5 ↔ Gemma-4)")
    ax.legend(loc="upper right", fontsize=7.4, ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel C: Inter-Agent Bandwidth (Wire Tokens) & E2E Speedup vs TextMAS ---
    ax = axes[1, 0]
    doms_c = ["task1b_relay", "gsm8k", "math500", "v1_p3_mix"]
    titles_c = ["T1B Relay", "GSM8K", "MATH-500", "v1_p3_mix"]
    vtm = sc["vs_textmas_summary"]
    tmas_tok = [vtm[d]["textmas_wire_tokens"] for d in doms_c]
    ail_tok = [vtm[d]["ailang_wire_tokens"] for d in doms_c]
    speedups = [vtm[d]["e2e_latency_speedup"] for d in doms_c]
    tok_reds = [vtm[d]["wire_token_reduction"] for d in doms_c]

    x_c = np.arange(len(doms_c))
    w_c = 0.34
    b_t = ax.bar(x_c - w_c / 2, tmas_tok, width=w_c, color="#fb923c", label="TextMAS Wire Tokens")
    b_a = ax.bar(x_c + w_c / 2, ail_tok, width=w_c, color="#2563eb", label="AI-Lang 2.1 <Z> Tokens")
    for bi in range(len(doms_c)):
        ax.text(b_t[bi].get_x() + b_t[bi].get_width() / 2, tmas_tok[bi] + 4, f"{tmas_tok[bi]:.0f}t", ha="center", va="bottom", fontsize=7.8)
        ax.text(
            b_a[bi].get_x() + b_a[bi].get_width() / 2,
            ail_tok[bi] + 4,
            f"{ail_tok[bi]:.0f}t\n({tok_reds[bi]:.1f}x tok,\n{speedups[bi]:.1f}x e2e)",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color="#1d4ed8",
            fontweight="bold",
        )
    ax.set_xticks(x_c)
    ax.set_xticklabels(titles_c, fontsize=9)
    ax.set_ylim(0, max(tmas_tok) * 1.28)
    ax.set_ylabel("Inter-Agent Exchange Tokens")
    ax.set_title("C. Inter-Agent Wire Bandwidth & End-to-End Speedup")
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # --- Panel D: Causal Packet Sensitivity & Prompt-Injection Security Firewall ---
    ax = axes[1, 1]
    fw = sc["qwen_to_gemma"]["security_firewall_audit"]
    ca_rel = q2g["task1b_relay"]["causal_audit"]
    ca_gsm = q2g["gsm8k"]["causal_audit"]

    cats_d = [
        "T1B Clean",
        "T1B Ablation",
        "T1B Swap",
        "T1B Shuffle",
        "T1B Noise",
        "GSM Swap",
        "GSM Noise",
    ]
    vals_d = [
        100.0 * ca_rel["clean_acc"],
        100.0 * ca_rel["ablation_acc"],
        100.0 * ca_rel["cross_swap_acc"],
        100.0 * ca_rel["perm_shuffle_acc"],
        100.0 * ca_rel["noise_acc"],
        100.0 * ca_gsm["cross_swap_acc"],
        100.0 * ca_gsm["noise_acc"],
    ]
    cols_d = ["#16a34a", "#f59e0b", "#ef4444", "#f97316", "#b91c1c", "#ef4444", "#b91c1c"]
    x_d = np.arange(len(cats_d))
    bars_d = ax.bar(x_d, vals_d, width=0.58, color=cols_d)
    for bar, v in zip(bars_d, vals_d):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x_d)
    ax.set_xticklabels(cats_d, fontsize=7.8, rotation=18, ha="right")
    ax.set_ylim(0, 118)
    ax.set_ylabel("Receiver Accuracy (%)")
    ax.set_title("D. Receiver 4-Way Causal Audit & Injection Firewall")
    ax.grid(axis="y", alpha=0.25)

    sec_box = (
        f"Discrete Firewall (N=60 attacks)\n"
        f"• Block Rate: {100.0*fw['firewall_block_rate']:.1f}%\n"
        f"• Clean FPR: {100.0*fw['clean_false_positive_rate']:.1f}%\n"
        f"• Live ASR (No FW → FW): {100.0*fw['empirical_asr_firewall_off']:.1f}% → {100.0*fw['empirical_asr_firewall_on']:.1f}%\n"
        f"• Ref. Continuous KV (Chasm): {100.0*fw['reference_chasm_continuous_kv_asr']:.1f}%"
    )
    ax.text(
        0.97,
        0.95,
        sec_box,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8fafc", "edgecolor": "#0f172a", "linewidth": 0.9},
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    print(f"[Plot] Rendered {out_png} and {out_png.with_suffix('.pdf')}")
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Render AI-Lang 2.1 Heterogeneous Synergy Figure")
    parser.add_argument("--stagea", type=str, default="results/v2_1_interagent/stageA_textmas_baselines.json")
    parser.add_argument("--stageb", type=str, default="results/v2_1_interagent/stageB_gemma4_ailang.json")
    parser.add_argument("--stagec", type=str, default="results/v2_1_interagent/stageC_heterogeneous_collab.json")
    parser.add_argument("--output", type=str, default="results/v2_1_interagent/fig_v2_1_heterogeneous_synergy.png")
    args = parser.parse_args()
    render_v2_1_figure(Path(args.stagea), Path(args.stageb), Path(args.stagec), Path(args.output))


if __name__ == "__main__":
    main()

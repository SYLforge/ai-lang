"""Publication-Quality Visualizations for AI-Lang 2.3.0-alpha."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Okabe-Ito colorblind-safe palette
C_GREY = "#7F8C8D"
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_TEAL = "#009E73"
C_VERMIL = "#D55E00"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)


def plot_fourway_summary(ev: dict, out_dir: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 7.8,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6), dpi=300)
    fig.subplots_adjust(hspace=0.36, wspace=0.26, top=0.91, bottom=0.07, left=0.06, right=0.98)

    # --- Panel (a): 5-Mode Accuracy Comparison ---
    ax = axes[0, 0]
    _style_ax(ax)
    cats = ["GSM8K\n(N=100)", "MATH-500\n(N=100)", "v1_p3_mix\n(N=60)", "Weighted\n3-Dom (260)", "SVAMP OOD\n(N=100)"]
    doms = ev["modes_per_domain"]
    w3 = ev["weighted_3domain_acc"]

    def _vals(mkey: str, wkey: str) -> list[float]:
        d = doms[mkey]
        return [
            d["gsm8k"]["acc"] * 100.0,
            d["math500"]["acc"] * 100.0,
            d["v1_p3_mix"]["acc"] * 100.0,
            w3[wkey] * 100.0,
            d["svamp_ood"]["acc"] * 100.0,
        ]

    series = [
        ("A: 1D Full-Trace", _vals("modeA_full_trace", "modeA_full_trace"), C_GREY),
        ("B: 1D v2.2 Trunc", _vals("modeB_v22_truncate", "modeB_v22_truncate"), C_SKY),
        ("C: 2D Zero-Shot", _vals("modeC_2d_zeroshot", "modeC_2d_zeroshot"), C_ORANGE),
        ("D-Native: 2D OPLoRA", _vals("modeD_native_oplora", "modeD_native_oplora"), C_TEAL),
        ("D-Ctrl: 2D Lifted", _vals("modeD_controlled_oplora", "modeD_controlled_oplora"), C_BLUE),
    ]
    x = np.arange(len(cats))
    w = 0.155
    for idx, (lbl, vals, col) in enumerate(series):
        off = (idx - 2) * w
        bars = ax.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.5, zorder=3)
        if lbl.startswith("D-") or lbl.startswith("B:"):
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 1.2,
                    f"{v:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#222222",
                )

    ax.axhline(w3["textmas_reference"] * 100.0, color=C_VERMIL, linestyle="--", linewidth=1.2, zorder=2, label="TextMAS W3 (83.8%)")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 122)
    ax.set_title("(a) 5-Mode Solve Accuracy & Unseen OOD Transfer")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, fontsize=7.3)

    # --- Panel (b): Incomplete / Cutoff Count Reduction ---
    ax = axes[0, 1]
    _style_ax(ax)
    inc = ev["repair_incomplete_comparison"]
    dom_b = ["GSM8K\n(N=100)", "MATH-500\n(N=100)", "v1_p3_mix\n(N=60)", "Total Solve\n(N=260)"]
    d_keys = ["gsm8k", "math500", "v1_p3_mix"]
    mA_i = [inc[k]["modeA_count"] for k in d_keys]
    mB_i = [inc[k]["modeB_v22_count"] for k in d_keys]
    mDc_r2 = [doms["modeD_controlled_oplora"][k]["r2_incomplete_count"] for k in d_keys]
    mD_fin = [inc[k]["modeD_ctrl_count"] for k in d_keys]

    mA_i.append(sum(mA_i))
    mB_i.append(sum(mB_i))
    mDc_r2.append(sum(mDc_r2))
    mD_fin.append(sum(mD_fin))

    xb = np.arange(len(dom_b))
    wb = 0.20
    b_list = [
        ("Mode A (Full-Trace Cutoff)", mA_i, C_GREY),
        ("Mode B (v2.2 Trunc Cutoff)", mB_i, C_ORANGE),
        ("D-Ctrl Raw R2 Cutoff", mDc_r2, C_PURPLE),
        ("Mode D Final Incomplete", mD_fin, C_TEAL),
    ]
    for idx, (lbl, vals, col) in enumerate(b_list):
        bars = ax.bar(xb + (idx - 1.5) * wb, vals, width=wb, label=lbl, color=col, edgecolor="white", zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.35, str(v), ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(xb)
    ax.set_xticklabels(dom_b)
    ax.set_ylabel("Incomplete Repairs (Count)")
    ax.set_ylim(0, max(mA_i) + 5)
    ax.set_title("(b) Eliminating Incomplete Repairs via 2D Cascade")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # --- Panel (c): Wire Bandwidth Comparison (TextMAS vs v2.2 1D vs v2.3 Frame vs v2.3 XOR Delta) ---
    ax = axes[1, 0]
    _style_ax(ax)
    wc = ev["wire_compression_3domain"]
    dom_c = ["GSM8K", "MATH-500", "v1_p3_mix", "Weighted\nAvg (260)"]
    pd_c = wc["per_domain"]
    tm_b = [pd_c[k]["textmas_bytes"] for k in d_keys] + [wc["weighted_avg_textmas_bytes"]]
    v22_b = [pd_c[k]["v22_1d_packed_bytes"] for k in d_keys] + [wc["weighted_avg_v22_1d_bytes"]]
    fr_b = [pd_c[k]["v23_ctrl_frame_bytes"] for k in d_keys] + [wc["weighted_avg_v23_ctrl_frame_bytes"]]
    dx_b = [pd_c[k]["v23_ctrl_xor_delta_bytes"] for k in d_keys] + [wc["weighted_avg_v23_ctrl_xor_delta_bytes"]]

    xc = np.arange(len(dom_c))
    wc_b = 0.20
    c_list = [
        ("TextMAS UTF-8", tm_b, C_GREY),
        ("v2.3 Full 2D Frame", fr_b, C_ORANGE),
        ("v2.3 XOR Delta (17.4x cut)", dx_b, C_BLUE),
        ("v2.2 1D Packed (uncoded)", v22_b, C_TEAL),
    ]
    for idx, (lbl, vals, col) in enumerate(c_list):
        bars = ax.bar(xc + (idx - 1.5) * wc_b, vals, width=wc_b, label=lbl, color=col, edgecolor="white", zorder=3)
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                v * 1.12,
                f"{v:.0f}" if v >= 10 else f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )

    ax.set_yscale("log")
    ax.set_ylim(1.5, 8500)
    ax.set_xticks(xc)
    ax.set_xticklabels(dom_c)
    ax.set_ylabel("Wire Bytes per Problem (log scale)")
    ax.set_title("(c) Wire Bandwidth: Full 2D Frame vs Sparse XOR Delta")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.94, fontsize=7.3)

    # --- Panel (d): Task 1B Relay 4-Way Causal Audit + Zero-Forgetting ---
    ax = axes[1, 1]
    _style_ax(ax)
    ca_23 = ev["task1b_relay_120"]["modeD_native_causal_audit"]
    ca_22 = ev["task1b_relay_120"]["v22_causal_audit_ref"]

    labels_d = ["Normal\nRelay", "Positional\nScramble", "Zero\nPacket", "Random\nSwap", "MMLU\n(OPLoRA)", "ARC-C\n(OPLoRA)"]
    v22_vals = [
        ca_22["clean"] * 100.0,
        ca_22["perm_shuffle"] * 100.0,
        ca_22["ablation"] * 100.0,
        ca_22["cross_swap"] * 100.0,
        ev["training_audits"]["phase2b_gemma"]["native_nonforgetting"]["base"]["mmlu"]["accuracy"] * 100.0,
        ev["training_audits"]["phase2b_gemma"]["native_nonforgetting"]["base"]["arc_challenge"]["accuracy"] * 100.0,
    ]
    v23_vals = [
        ca_23["normal"]["accuracy"] * 100.0,
        ca_23["scramble"]["accuracy"] * 100.0,
        ca_23["zero"]["accuracy"] * 100.0,
        ca_23["random"]["accuracy"] * 100.0,
        ev["training_audits"]["phase2b_gemma"]["native_nonforgetting"]["oplora"]["mmlu"]["accuracy"] * 100.0,
        ev["training_audits"]["phase2b_gemma"]["native_nonforgetting"]["oplora"]["arc_challenge"]["accuracy"] * 100.0,
    ]

    xd = np.arange(len(labels_d))
    wd = 0.34
    b1 = ax.bar(xd - wd / 2, v22_vals, width=wd, label="Ref: v2.2 1D / Gemma Base", color=C_ORANGE, edgecolor="white", zorder=3)
    b2 = ax.bar(xd + wd / 2, v23_vals, width=wd, label="v2.3 2D HDC Grid / Gemma OPLoRA", color=C_BLUE, edgecolor="white", zorder=3)
    for b, v in list(zip(b1, v22_vals)) + list(zip(b2, v23_vals)):
        lbl_d = f"{v:.1f}" if (0 < v < 10 or abs(v - round(v)) >= 0.2) else f"{v:.0f}"
        ax.text(b.get_x() + b.get_width() / 2.0, v + 1.2, lbl_d, ha="center", va="bottom", fontsize=6.8)

    ax.axvline(3.5, color="#555555", linestyle=":", linewidth=1.1)
    ax.set_xticks(xd)
    ax.set_xticklabels(labels_d)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 114)
    ax.set_title("(d) Task 1B Causal Isolation & Gemma Non-Forgetting")
    ax.legend(loc="upper center", frameon=True, framealpha=0.92)

    fig.suptitle(
        "AI-Lang 2.3.0-alpha: 2D Tanner Grid, Denoising OPLoRA, XOR Delta & Causal Audit",
        fontsize=12.5,
        fontweight="bold",
        y=0.965,
    )
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig_v2_3_0_fourway_summary.{ext}", dpi=300)
    plt.close(fig)


def plot_noise_and_grid_visual(ev: dict, sample: dict, out_dir: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
        }
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.32]})
    fig.subplots_adjust(wspace=0.20, top=0.86, bottom=0.13, left=0.06, right=0.98)

    # --- Panel (a): Channel Corruption Resilience (0% - 20%) ---
    _style_ax(ax1)
    nr = ev["channel_noise_resilience"]["controlled_real_grids"]
    keys = ["0.00", "0.05", "0.10", "0.15", "0.20"]
    rates = [nr[k]["rate"] * 100.0 for k in keys]
    s1d = [nr[k]["survival_1d"] * 100.0 for k in keys]
    s2d = [nr[k]["survival_2d_ldpc"] * 100.0 for k in keys]

    ax1.plot(rates, s2d, marker="o", linewidth=2.4, markersize=7, color=C_TEAL, label="2D LDPC Row x Col Peeling (v2.3)", zorder=4)
    ax1.plot(rates, s1d, marker="s", linewidth=2.4, markersize=7, linestyle="--", color=C_VERMIL, label="Uncoded 1D Packet (v2.2 / Text)", zorder=3)
    for r, y2, y1 in zip(rates, s2d, s1d):
        ax1.annotate(f"{y2:.0f}%", (r, y2), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color=C_TEAL, fontweight="bold")
        if r in (0.0, 5.0, 20.0):
            ax1.annotate(f"{y1:.0f}%", (r, y1), textcoords="offset points", xytext=(0, 6 if y1 == 0 else -14), ha="center", fontsize=8, color=C_VERMIL, fontweight="bold")

    ax1.set_xlabel("Channel Slot / Byte Corruption Rate (%)")
    ax1.set_ylabel("Intact Payload Recovery Rate (%)")
    ax1.set_xticks(rates)
    ax1.set_ylim(-6, 114)
    ax1.set_title("(a) Channel Corruption Survival on Real Test Grids (N=100)")
    ax1.legend(loc="center right", frameon=True, framealpha=0.92)

    # --- Panel (b): Real 2D Tanner Grid + Syndrome + Repair Walkthrough ---
    ax2.axis("off")
    ax2.set_xlim(0, 10.2)
    ax2.set_ylim(0, 10)
    ax2.set_title("(b) Real Walkthrough: gsm8k_test_0608 (137 B Frame, 40 B XOR Delta)")

    def _box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.14,rounding_size=0.18", facecolor=fc, edgecolor=ec, linewidth=1.3)
        ax2.add_patch(rect)
        ax2.text(x + 0.16, y + h - 0.26, title, fontsize=8.1, fontweight="bold", va="top", color=ec)
        ax2.text(x + 0.16, y + h - 0.70, body, fontsize=7.0, va="top", family="monospace", color="#1A1A1A", linespacing=1.34)

    ex_id = sample.get("example_id", "gsm8k_test_0608")
    _box(
        0.18,
        6.5,
        4.5,
        3.0,
        f"1. Draft 2D Grid ({ex_id})",
        "v0(0,0)|D|EXPR| 25*.3     | 7.5\n"
        "v1(0,1)|D|EXPR| 25-v0     | 17.5\n"
        "v2(0,2)|H|EXPR| 50-v1-35  | 4.5 (bad)\n"
        "<ANS>4.5</ANS>  (Gold=8)",
        "#F4F8FB",
        C_BLUE,
    )
    _box(
        5.25,
        6.5,
        4.75,
        3.0,
        "2. 0-ms Syndrome + 1-Pass BP Mask",
        "ALG v2: 50-17.5-35 = -2.5 != 4.5\n"
        "Lock  : v0, v1 = CLAMPED_D\n"
        "Mask E: v2(0,2)|H|EXPR|50-v1-35|[MASK@v2]",
        "#FFF6EC",
        C_ORANGE,
    )
    _box(
        0.18,
        2.9,
        4.5,
        2.8,
        "3. Round-1 Gemma Patch + Cascade",
        "R1 Out: [PATCH@v2]=4.5 -> <ANS>4.5</ANS>\n"
        "Cascade check: syndrome != 0 (-2.5!=4.5)\n"
        "Zero-trust gate rejects R1 -> Round 2",
        "#FDF2F4",
        C_PURPLE,
    )
    _box(
        5.25,
        2.9,
        4.75,
        2.8,
        "4. Round-2 Guided Repair & XOR Delta",
        "R2 locks v0,v1; applies 30% off to $35\n"
        "0.7*(25+35)=42 -> 50-42=<ANS>8</ANS> (OK!)\n"
        f"Frame={sample.get('frame_bytes', 137)} B | XOR Delta={sample.get('xor_delta_bytes', 40)} B (-70.8%)",
        "#EFFAF3",
        C_TEAL,
    )
    _box(
        0.18,
        0.38,
        9.82,
        1.78,
        "Summary: Fast-Path = 0 B XOR Delta; Structural & Semantic Slips Caught",
        "Task 1B Causal: Normal 100% -> Scramble 0% (vs 88.3% 1D) | Firewall 60/60 | Peak VRAM 8.67 GB",
        "#F7F7F7",
        "#444444",
    )

    # Arrows
    ax2.annotate("", xy=(5.12, 8.0), xytext=(4.80, 8.0), arrowprops=dict(arrowstyle="->", lw=1.4, color="#555555"))
    ax2.annotate("", xy=(2.45, 5.85), xytext=(7.40, 6.40), arrowprops=dict(arrowstyle="->", lw=1.4, color="#555555"))
    ax2.annotate("", xy=(5.12, 4.3), xytext=(4.80, 4.3), arrowprops=dict(arrowstyle="->", lw=1.4, color="#555555"))

    fig.suptitle(
        "AI-Lang 2.3.0-alpha: 2D LDPC Channel Survival & Masked-Grid Spectral Repair Walkthrough",
        fontsize=12.0,
        fontweight="bold",
        y=0.955,
    )
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"fig_v2_3_0_noise_and_grid_visual.{ext}", dpi=300)
    plt.close(fig)


def main() -> None:
    ev = json.loads((RESULTS_DIR / "v2_3_0_alpha_eval.json").read_text(encoding="utf-8"))
    sample_path = RESULTS_DIR / "sample_2d_tanner_packet.json"
    sample = json.loads(sample_path.read_text(encoding="utf-8")) if sample_path.exists() else {}
    plot_fourway_summary(ev, RESULTS_DIR)
    plot_noise_and_grid_visual(ev, sample, RESULTS_DIR)
    print("Saved charts under", RESULTS_DIR)


if __name__ == "__main__":
    main()

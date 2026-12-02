#!/usr/bin/env python
"""Generate vector Fig2.{pdf,eps} directly from verified revision JSON artifacts.

ZERO HARDCODED NUMBERS: every value is read dynamically from:
  - results/revision/table2_audit.json
  - results/revision/table3_audit.json
  - results/revision/comment3_audit.json

Outputs:
  - figures/Fig2.pdf
  - figures/Fig2.eps

Usage:
  .venv/bin/python scripts/make_results_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REV = ROOT / "results" / "revision"
OUT_DIR = ROOT / "figures"


def main() -> None:
    t2 = json.loads((REV / "table2_audit.json").read_text())
    t3 = json.loads((REV / "table3_audit.json").read_text())["groups"]
    c3 = json.loads((REV / "comment3_audit.json").read_text())

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Computer Modern Roman"],
        "mathtext.fontset": "cm",
        "font.size": 8.0,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # Slightly wider & taller aspect ratio with extra width for Panel (b)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.40, 2.95), dpi=300,
        gridspec_kw={"width_ratios": [1.0, 1.35]},
    )
    fig.subplots_adjust(left=0.20, right=0.98, top=0.87, bottom=0.18, wspace=0.38)

    # ------------------------------------------------------------------
    # Panel (a): Matched-Regularization Paired Gains (G1) + Stage-2
    # ------------------------------------------------------------------
    panel_a_rows = [
        ("Spatial + Spatial (Seed)", "Spatial + Spatial (s_i != s_j)", "#4C72B0"),
        ("S-Ph + S-Ph (Seed, G1)", "S-Ph G1 + S-Ph G1 (s_i != s_j)", "#4C72B0"),
        ("S-Oc + S-Oc (Seed, G1)", "S-Oc G1 + S-Oc G1 (s_i != s_j)", "#4C72B0"),
        ("Spatial + S-Oc (Aug, G1)", "Spatial + S-Oc G1 (s_i = s_j)", "#DD8452"),
        ("S-Ph + S-Oc (Aug, G1)", "S-Ph G1 + S-Oc G1 (s_i = s_j)", "#C44E52"),
        ("Spatial + S-Oc (Stage 2)", "Spatial + S-Oc (s_i = s_j)", "#55A868"),
    ]

    y_pos = np.arange(len(panel_a_rows))[::-1]
    for y, (label, gkey, color) in zip(y_pos, panel_a_rows):
        g = t3[gkey]["G_paired_pt"]
        mean = g["mean"]
        ci_lo, ci_hi = g["bootstrap_95ci_pt"]
        ax1.errorbar(
            mean, y,
            xerr=[[mean - ci_lo], [ci_hi - mean]],
            fmt="o", color=color, ecolor=color,
            elinewidth=1.4, capsize=2.8, markersize=4.5, zorder=3,
        )
        ax1.text(ci_hi + 0.08, y, f"+{mean:.2f}", va="center", ha="left", fontsize=7.0, color="#222222")

    ax1.axvline(0.0, color="#888888", linestyle="--", linewidth=0.8, zorder=1)
    ax1.axhline(2.5, color="#CCCCCC", linestyle=":", linewidth=0.8, zorder=1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in panel_a_rows])
    ax1.set_xlabel(r"Paired Accuracy Gain $\mathcal{G}_{\mathrm{paired}}$ (pt, 95% CI)")
    ax1.set_title("(a) Controlled Diversity Gains", fontweight="bold", pad=6)
    ax1.set_xlim(0.0, 3.15)
    ax1.grid(axis="x", linestyle=":", alpha=0.4)

    # ------------------------------------------------------------------
    # Panel (b): Matched 50-Epoch Progression & RAF-DB Transfer
    # ------------------------------------------------------------------
    stages = ["Spatial", "S-Oc", "2-net", "6-net"]
    fer_vals = [
        t2["singles"]["b0_v2_50ep"]["accuracy"]["mean_pct"],
        t2["singles"]["b0_v4_50ep"]["accuracy"]["mean_pct"],
        t2["two_net_ensembles"]["Spatial+S-Oc (Stage2, alpha=0.5)"]["accuracy"]["mean_pct"],
        t2["six_net_ensembles"]["Spatial+S-Oc (6-net, alpha=0.50)"]["accuracy_pct"],
    ]
    raf = c3["rafdb"]
    raf6 = raf["six_net_raw_logit"]["accuracy"]
    raf_vals = [
        raf["singles"]["v2"]["accuracy_ddof1"]["mean_pct"],
        raf["singles"]["v4"]["accuracy_ddof1"]["mean_pct"],
        raf["two_net_raw_logit"]["accuracy_ddof1"]["mean_pct"],
        raf6 * 100.0 if raf6 <= 1.0 else raf6,
    ]
    x = np.arange(len(stages))
    w = 0.36
    bars_fer = ax2.bar(x - w / 2, fer_vals, width=w, color="#4C72B0", label="FER-2013 PrivateTest")
    bars_raf = ax2.bar(x + w / 2, raf_vals, width=w, color="#DD8452", label="RAF-DB (Zero-Tuning)")

    for bars in (bars_fer, bars_raf):
        for b in bars:
            h = b.get_height()
            ax2.text(
                b.get_x() + b.get_width() / 2, h + 0.55,
                f"{h:.1f}", ha="center", va="bottom", fontsize=6.6,
            )

    ax2.set_xticks(x)
    ax2.set_xticklabels(stages)
    ax2.set_ylabel("Top-1 Accuracy (%)")
    ax2.set_title("(b) FER-2013 & RAF-DB Transfer", fontweight="bold", pad=6)
    ax2.set_ylim(58.0, 93.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, edgecolor="#DDDDDD", fontsize=6.8, ncol=1)

    import argparse
    ap = argparse.ArgumentParser(description="Generate vector Figure 2 (Fig2.pdf & Fig2.eps).")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    out_dir = args.out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "Fig2.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "Fig2.eps", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_dir / 'Fig2.pdf'} and {out_dir / 'Fig2.eps'}")


if __name__ == "__main__":
    main()

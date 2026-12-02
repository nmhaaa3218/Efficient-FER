#!/usr/bin/env python
"""Generate vector Figure 1 (figures/Fig1.pdf & Fig1.eps).

Requirements addressed:
  - Explicitly depicts TWO parallel branches (Branch A: Spatial (CRP) and
    Branch B: Spatial-Occlusion (+Random Erasing)) fed by a shared 48 x 48 x 1
    grayscale input, converging into an explicit alpha = 0.5 equal logit fusion
    block (z_ens = 0.5 z^(A) + 0.5 z^(B) -> argmax).
  - Proper mathematical/typographic symbols (x, ->, +/-, alpha, bold z) with
    ZERO plain ASCII strings ('+/-', '->').
  - Crisp vector output saved to paper/src/Fig1.pdf, paper/src/Fig1.eps, and
    mirrored to paper/src/fig/arch_1ch.{pdf,eps}.

Usage:
  .venv/bin/python scripts/make_arch_figure.py
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
PAPER_V2 = ROOT / "figures"
PAPER_V2.mkdir(parents=True, exist_ok=True)


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    lines: list[str],
    facecolor: str,
    edgecolor: str,
    title_color: str = "#111827",
    fontsize_title: float = 8.5,
    fontsize_body: float = 7.4,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.25,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=3,
    )
    ax.add_patch(box)
    cx = x + w / 2.0
    n_lines = 1 + len(lines)
    # Vertical distribution inside box
    top = y + h * 0.78 if n_lines >= 3 else y + h * 0.68
    step = (h * 0.60) / max(1, n_lines - 1) if n_lines > 1 else 0.0
    ax.text(
        cx,
        top,
        title,
        ha="center",
        va="center",
        fontsize=fontsize_title,
        fontweight="bold",
        color=title_color,
        zorder=4,
    )
    for idx, line in enumerate(lines, start=1):
        ax.text(
            cx,
            top - idx * step,
            line,
            ha="center",
            va="center",
            fontsize=fontsize_body,
            color="#1F2937",
            zorder=4,
        )


def draw_arrow(ax, x0: float, y0: float, x1: float, y1: float, color: str = "#374151") -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=4.5,head_width=2.6",
        linewidth=1.2,
        color=color,
        zorder=2,
    )
    ax.add_patch(arr)


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(figsize=(10.5, 3.65), dpi=300)
    ax.set_xlim(0.0, 14.2)
    ax.set_ylim(0.0, 4.9)
    ax.axis("off")

    # Shared Input Box (left, centered vertically)
    in_x, in_y, in_w, in_h = 0.15, 1.75, 1.85, 1.40
    draw_box(
        ax,
        in_x,
        in_y,
        in_w,
        in_h,
        "Input Image",
        [r"$48 \times 48 \times 1$", "Grayscale", r"Norm $[-1, 1]$"],
        facecolor="#F3F4F6",
        edgecolor="#4B5563",
    )

    # Branch vertical centers
    y_top = 3.05
    y_bot = 0.55
    bh = 1.30

    # Branch background containers (subtle dashed frames)
    for yb, label, frame_col, bg_col in [
        (y_top - 0.15, r"Branch A: Spatial — $4.02\,$M Params, $0.023$ GFLOPs", "#2563EB", "#EFF6FF"),
        (y_bot - 0.15, r"Branch B: Spatial-Occlusion (+Random Erasing) — $4.02\,$M Params, $0.023$ GFLOPs", "#059669", "#ECFDF5"),
    ]:
        frame = FancyBboxPatch(
            (2.35, yb),
            8.25,
            bh + 0.42,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            linewidth=0.95,
            linestyle="--",
            edgecolor=frame_col,
            facecolor=bg_col,
            alpha=0.55,
            zorder=1,
        )
        ax.add_patch(frame)
        ax.text(
            2.52,
            yb + bh + 0.25,
            label,
            ha="left",
            va="center",
            fontsize=8.0,
            fontweight="bold",
            color=frame_col,
            zorder=4,
        )

    # Branch A & B internal blocks
    stem_x, stem_w = 2.55, 2.25
    bb_x, bb_w = 5.20, 2.80
    cls_x, cls_w = 8.40, 2.00

    for yb, stem_fc, stem_ec, z_sym in [
        (y_top, "#DBEAFE", "#2563EB", r"$\mathbf{z}^{(A)} \in \mathbb{R}^{7}$"),
        (y_bot, "#D1FAE5", "#059669", r"$\mathbf{z}^{(B)} \in \mathbb{R}^{7}$"),
    ]:
        draw_box(
            ax,
            stem_x,
            yb,
            stem_w,
            bh,
            "1-Channel Stem",
            [r"$\mathrm{Conv}_{3\times 3}\,(1 \rightarrow 32)$", r"Stride $2$, Pad $1$", r"$-66\%$ stem compute"],
            facecolor=stem_fc,
            edgecolor=stem_ec,
        )
        draw_box(
            ax,
            bb_x,
            yb,
            bb_w,
            bh,
            "EfficientNet-B0 Backbone",
            ["16 MBConv Blocks", "ImageNet Pretrained"],
            facecolor="#FEF3C7",
            edgecolor="#D97706",
        )
        draw_box(
            ax,
            cls_x,
            yb,
            cls_w,
            bh,
            "Classifier Head",
            [r"$\mathrm{Linear}\,(1280 \rightarrow 7)$", f"Logits {z_sym}"],
            facecolor="#FCE7F3",
            edgecolor="#DB2777",
        )
        yc = yb + bh / 2.0
        draw_arrow(ax, stem_x + stem_w, yc, bb_x, yc)
        draw_arrow(ax, bb_x + bb_w, yc, cls_x, yc)

    # Split arrows from Input to Branch A and Branch B
    in_rx = in_x + in_w
    in_cy = in_y + in_h / 2.0
    mid_split = 2.18
    ax.plot([in_rx, mid_split], [in_cy, in_cy], color="#374151", lw=1.2, zorder=2)
    ax.plot([mid_split, mid_split], [y_bot + bh / 2.0, y_top + bh / 2.0], color="#374151", lw=1.2, zorder=2)
    draw_arrow(ax, mid_split, y_top + bh / 2.0, stem_x, y_top + bh / 2.0)
    draw_arrow(ax, mid_split, y_bot + bh / 2.0, stem_x, y_bot + bh / 2.0)

    # Equal Logit Fusion Box (right, centered vertically)
    fus_x, fus_y, fus_w, fus_h = 11.15, 1.35, 2.90, 2.20
    draw_box(
        ax,
        fus_x,
        fus_y,
        fus_w,
        fus_h,
        r"Equal Logit Fusion ($\alpha = 0.5$)",
        [
            r"$\mathbf{z}_{\mathrm{ens}} = 0.5\,\mathbf{z}^{(A)} + 0.5\,\mathbf{z}^{(B)}$",
            r"$\hat{y} = \arg\max_k\,(\mathbf{z}_{\mathrm{ens}})_k$",
            r"2-Net Ensemble ($8.03\,$M Params)",
            r"$0.046$ GFLOPs  |  $4.06\,$ms CPU",
            r"FER-2013: $70.12 \pm 0.88\%$",
        ],
        facecolor="#EDE9FE",
        edgecolor="#7C3AED",
        title_color="#5B21B6",
        fontsize_title=8.4,
        fontsize_body=7.4,
    )

    # Converging arrows from Branch A & B heads to Fusion
    cls_rx = cls_x + cls_w
    mid_merge = 10.82
    ax.plot([cls_rx, mid_merge], [y_top + bh / 2.0, y_top + bh / 2.0], color="#374151", lw=1.2, zorder=2)
    ax.plot([cls_rx, mid_merge], [y_bot + bh / 2.0, y_bot + bh / 2.0], color="#374151", lw=1.2, zorder=2)
    ax.plot([mid_merge, mid_merge], [y_bot + bh / 2.0, y_top + bh / 2.0], color="#374151", lw=1.2, zorder=2)
    draw_arrow(ax, mid_merge, fus_y + fus_h / 2.0, fus_x, fus_y + fus_h / 2.0)

    import argparse
    ap = argparse.ArgumentParser(description="Generate vector Figure 1 (Fig1.pdf & Fig1.eps).")
    ap.add_argument("--out-dir", type=Path, default=PAPER_V2)
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.tight_layout(pad=0.15)
    pdf_out = out_dir / "Fig1.pdf"
    eps_out = out_dir / "Fig1.eps"
    fig.savefig(pdf_out, format="pdf", bbox_inches="tight")
    plt.close(fig)

    if shutil.which("pdftops"):
        subprocess.run(["pdftops", "-eps", str(pdf_out), str(eps_out)], check=True)
    else:
        fig.savefig(eps_out, format="eps", bbox_inches="tight")

    print(f"Wrote {pdf_out} and {eps_out}")


if __name__ == "__main__":
    main()

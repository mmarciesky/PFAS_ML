"""Parity plots: our DFT partition coefficients against experimental reference values.

Data: benchmark_rows.csv, written by Experimental_benchmark_AUDIT.ipynb. One row per
(molecule, property) with the preferred experimental value chosen by technique quality
(method_rank 1 best), our DFT value, and the class of the compound.

Why the strong acids are drawn separately
-----------------------------------------
Two of the ten logKaw points are fluorotelomer sulfonates (4:2 FTS, 6:2 FTS), flagged
strong_acid in the audit. Their errors are -6.16 and -5.15 log units against a spread of
under 0.6 for most of the rest. A neutral-species DFT calculation is not the right
comparison for a compound that is fully ionised in water, so they are plotted as open
crosses and excluded from the fitted statistics, with both numbers reported. Nothing is
silently dropped.

Output: parity_logKow_logKaw.png (slide width) and parity_stats.csv.
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "benchmark_rows.csv")
PNG = os.path.join(HERE, "parity_logKow_logKaw.png")
CSV = os.path.join(HERE, "parity_stats.csv")

# Slide figure: smallest text must clear 18 pt. Three sizes only, by role.
BASE, ANNOT, TICK = 24, 20, 18
INK, GREY = "#15232E", "#6B7A85"
TEAL, RUST = "#1F6F8B", "#B4561F"

plt.rcParams.update({
    "font.size": BASE, "axes.labelsize": BASE, "axes.titlesize": BASE,
    "legend.fontsize": ANNOT, "xtick.labelsize": TICK, "ytick.labelsize": TICK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlelocation": "left", "axes.titleweight": "regular",
    "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def stats(exp, dft):
    """Accuracy against the 1:1 line, plus the fitted slope that shows compression."""
    exp, dft = np.asarray(exp, float), np.asarray(dft, float)
    err = dft - exp
    sse = float((err ** 2).sum())
    sst = float(((exp - exp.mean()) ** 2).sum())
    slope, intercept = np.polyfit(exp, dft, 1) if len(exp) > 1 else (np.nan, np.nan)
    return dict(n=len(exp), MAE=float(np.abs(err).mean()),
                RMSE=float(np.sqrt((err ** 2).mean())),
                bias=float(err.mean()),
                R2_vs_parity=(1 - sse / sst) if sst > 0 else np.nan,
                slope=float(slope), intercept=float(intercept))


def panel(ax, d, prop, title):
    sub = d[d.prop == prop].dropna(subset=["value", "dft"]).copy()
    acid = sub[sub.strong_acid == True]          # noqa: E712 - column is object dtype
    keep = sub[sub.strong_acid != True]          # noqa: E712
    pf = keep[keep.klass == "PFAS"]
    fl = keep[keep.klass != "PFAS"]

    lo = min(sub.value.min(), sub.dft.min()) - 0.6
    hi = max(sub.value.max(), sub.dft.max()) + 0.6
    ax.plot([lo, hi], [lo, hi], ls="--", lw=1.6, color=GREY, zorder=1)

    # Empty series get no legend entry: "(n=0)" is a label that answers no question.
    if len(fl):
        ax.scatter(fl.value, fl.dft, s=90, facecolors="none", edgecolors=TEAL,
                   linewidths=1.8, label="Fluorinated", zorder=3)
    if len(pf):
        ax.scatter(pf.value, pf.dft, s=110, color=RUST, alpha=0.85,
                   label="PFAS", zorder=4)
    if len(acid):
        ax.scatter(acid.value, acid.dft, s=160, marker="x", color=INK,
                   linewidths=2.6, label="Strong acid (excluded from fit)", zorder=5)

    s = stats(keep.value, keep.dft)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Experimental %s" % title)
    ax.set_ylabel("Our DFT %s" % title)
    txt = ("n = %d\nMAE = %.2f\nslope = %.2f" % (s["n"], s["MAE"], s["slope"]))
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left",
            fontsize=ANNOT, color=INK, linespacing=1.35)
    return s, stats(sub.value, sub.dft) if len(acid) else None


def main():
    d = pd.read_csv(SRC)
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.0))

    s_ow, s_ow_all = panel(axes[0], d, "logKow", "log $K_{ow}$")
    s_aw, s_aw_all = panel(axes[1], d, "logKaw", "log $K_{aw}$")

    # Short enough that two left-aligned titles cannot run into each other.
    axes[0].set_title("Range compressed", pad=16)
    axes[1].set_title("Accurate, but thin", pad=16)

    # One shared legend in the figure's own whitespace, so no key sits on data.
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=ANNOT, bbox_to_anchor=(0.5, -0.02), handletextpad=0.4,
               columnspacing=2.0)
    fig.subplots_adjust(wspace=0.32, bottom=0.22, top=0.90)

    rows = []
    for name, s, s_all in [("logKow", s_ow, s_ow_all), ("logKaw", s_aw, s_aw_all)]:
        r = dict(property=name, subset="strong acids excluded", **s)
        rows.append(r)
        if s_all:
            rows.append(dict(property=name, subset="all points", **s_all))
    out = pd.DataFrame(rows)
    out.to_csv(CSV, index=False)

    fig.savefig(PNG)
    print(out.round(3).to_string(index=False))
    print("\nwrote %s" % PNG)

    # geometric check: text that collides, leaves the canvas, or is too small
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [t for ax in fig.axes for t in ax.texts + [ax.title, ax.xaxis.label, ax.yaxis.label]
             if t.get_text()]
    small = [(t.get_text()[:18], t.get_fontsize()) for t in texts if t.get_fontsize() < 18]
    boxes = [(t.get_text()[:18], t.get_window_extent(renderer=r)) for t in texts]
    clash = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                clash.append((boxes[i][0], boxes[j][0]))
    from PIL import Image
    im = Image.open(PNG)
    dpi = im.info.get("dpi", (400,))[0] or 400
    print("saved width %.2f in (target 13.33)" % (im.size[0] / dpi))
    print("text under 18 pt: %s" % (small or "none"))
    print("overlapping text: %s" % (clash or "none"))


if __name__ == "__main__":
    main()

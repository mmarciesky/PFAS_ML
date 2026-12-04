"""Figures for search 27. Page-width PNGs at 400 dpi.

Five figures:
  FIG1_dft_value.png         what the DFT block is worth, against each baseline
  FIG2_featureset_heatmap.png feature set x endpoint, best model per cell
  FIG3_model_ranking.png     which model family wins, across endpoints
  FIG4_stage2_confirm.png    Stage 2 mean +/- sd, select vs held-back seeds
  FIG5_graph_vs_classical.png best graph arm against best classical arm

Scores are MAE/IQR -- MAE divided by the observed interquartile range of that
test set -- so endpoints on wildly different scales (degC, log units, W m-2
ppb-1) can share an axis. Lower is better everywhere.

Style is set by hand: this skill's matplotlib helpers are not installed on this
machine, so apply_figure_style() is replaced by the rcParams block below (open
frames, three font sizes 9/8/7, outward ticks, frameless legends, 400 dpi,
tight bounding box).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib27 as L
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = os.path.abspath(os.path.join(L.RES, ".."))
SCREEN = os.path.join(OUT, "STAGE1_SCREEN.csv")
CONFIRM = os.path.join(OUT, "STAGE2_CONFIRM.csv")
DFTV = os.path.join(OUT, "DFT_VALUE.csv")

BASE, ANNO, TICK = 9, 8, 7
GREY = "#6b6b6b"
FOCAL = "#1f6f8b"
WARM = "#c2563a"
MUTED = ["#9aa7b1", "#b8a38c", "#8fa68e"]


def style():
    plt.rcParams.update({
        "font.size": BASE, "axes.titlesize": BASE, "axes.labelsize": BASE,
        "axes.titleweight": "regular", "axes.titlelocation": "left",
        "legend.fontsize": ANNO, "xtick.labelsize": TICK,
        "ytick.labelsize": TICK, "xtick.direction": "out",
        "ytick.direction": "out", "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "figure.dpi": 110,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.grid": False})


def primary(d):
    """fluorinated subset where it has at least 10 molecules, else all."""
    f = d[d.subset == "fluorinated"]
    return "fluorinated" if len(f) and f.n.max() >= 10 else "all"


def short(k):
    return {"radiative_efficiency": "radiative eff.",
            "acute_oral_ld50": "acute oral LD50",
            "thyroid_in_vitro": "thyroid in vitro",
            "solubility_ph68": "solubility pH6.8",
            "fraction_unbound": "fraction unbound"}.get(k, k.replace("_", " "))


def best_per(d, by, value="mae_over_iqr"):
    return d.groupby(by)[value].min()


# ------------------------------------------------------------------ figure 1

def fig1():
    t = pd.read_csv(DFTV)
    eps, rows = [], []
    for k, d in t.groupby("endpoint"):
        sub = primary(d)
        d = d[d.subset == sub]
        rec = dict(endpoint=k, n=int(d.n.max()))
        for tag in ("struct", "weak", "rich"):
            g = d[d.contrast == tag]
            rec[tag] = g.delta_pct.median() if len(g) else np.nan
            rec[tag + "_lo"] = g.delta_pct.min() if len(g) else np.nan
            rec[tag + "_hi"] = g.delta_pct.max() if len(g) else np.nan
        rows.append(rec)
        eps.append(k)
    D = pd.DataFrame(rows).sort_values("rich")
    y = np.arange(len(D))
    h = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(D) + 1.5))
    series = [("struct", "vs Morgan only", MUTED[0]),
              ("weak", "vs Morgan + 8 descriptors", WARM),
              ("rich", "vs Morgan + full RDKit + MACCS", FOCAL)]
    for i, (tag, lab, col) in enumerate(series):
        off = (i - 1) * h
        ax.barh(y + off, D[tag].values, height=h, color=col, label=lab,
                edgecolor="none")
        for yy, lo, hi in zip(y + off, D[tag + "_lo"], D[tag + "_hi"]):
            if np.isfinite(lo) and np.isfinite(hi):
                ax.plot([lo, hi], [yy, yy], color="#33333355", lw=0.7,
                        solid_capstyle="butt", zorder=3)
    ax.axvline(0, color="#333333", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(["%s  (n=%d)" % (short(k), n)
                        for k, n in zip(D.endpoint, D.n)])
    ax.set_xlabel("change in MAE when the DFT block is added (%)")
    ax.set_title("The DFT block earns most of its keep against a weak "
                 "descriptor baseline,\nand little or nothing against a rich "
                 "one\nbar = median over the model zoo, line = range over "
                 "models; right of zero = DFT helped", fontsize=BASE)
    ax.legend(loc="lower left", ncol=1)
    ax.margins(y=0.02)
    fig.text(0.0, -0.012, "Stage 1 screen, one seed, shipped split; "
             "fluorinated subset where n>=10, else all molecules. "
             "Source: DFT_VALUE.csv",
             fontsize=TICK, color=GREY)
    p = os.path.join(OUT, "FIG1_dft_value.png")
    fig.savefig(p)
    plt.close(fig)
    return p, fig


# ------------------------------------------------------------------ figure 2

FS_ORDER = ["morgan", "morgan_d8", "rich", "morgan_dft", "morgan_d8_dft",
            "rich_dft", "dft"]
FS_LABEL = {"morgan": "Morgan\nonly", "morgan_d8": "Morgan\n+8 desc",
            "rich": "Morgan+RDKit\n+MACCS", "morgan_dft": "Morgan\n+DFT",
            "morgan_d8_dft": "Morgan+8\n+DFT",
            "rich_dft": "Morgan+RDKit\n+MACCS+DFT", "dft": "DFT\nonly"}


def fig2():
    s = pd.read_csv(SCREEN)
    s = s[s.track == "leak_free"]
    cells, idx = [], []
    for k, d in s.groupby("endpoint"):
        sub = primary(d)
        d = d[d.subset == sub]
        row = [d[d.feature_set == f].mae_over_iqr.min() if
               len(d[d.feature_set == f]) else np.nan for f in FS_ORDER]
        cells.append(row)
        idx.append("%s  (n=%d)" % (short(k), int(d.n.max())))
    M = np.array(cells, float)
    order = np.argsort(np.nanmean(M, axis=1))
    M, idx = M[order], [idx[i] for i in order]
    fig, ax = plt.subplots(figsize=(7.2, 0.40 * len(idx) + 1.9))
    im = ax.imshow(M, cmap="viridis_r", aspect="auto", vmin=np.nanmin(M),
                   vmax=np.nanmax(M))
    ax.set_xticks(range(len(FS_ORDER)))
    ax.set_xticklabels([FS_LABEL[f] for f in FS_ORDER])
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels(idx)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if not np.isfinite(v):
                ax.text(j, i, "n.d.", ha="center", va="center", fontsize=TICK,
                        color=GREY)
                continue
            rel = (v - np.nanmin(M)) / max(np.nanmax(M) - np.nanmin(M), 1e-9)
            ax.text(j, i, ("%.2f" % v), ha="center", va="center",
                    fontsize=TICK, color="white" if rel > 0.55 else "#111111")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.015)
    cb.set_label("MAE / IQR  (lower = better)", fontsize=ANNO)
    cb.ax.tick_params(labelsize=TICK)
    ax.set_title("A full RDKit + MACCS block is the strongest feature set on "
                 "most endpoints\nbest model in the zoo per cell; "
                 "endpoints ordered by mean difficulty", fontsize=BASE)
    ax.text(0.0, -0.075 - 0.004 * len(idx), "Stage 1 screen, one seed, "
            "shipped split; fluorinated subset where n>=10, else all "
            "molecules. Source: STAGE1_SCREEN.csv",
            transform=ax.transAxes, fontsize=TICK, color=GREY)
    p = os.path.join(OUT, "FIG2_featureset_heatmap.png")
    fig.savefig(p)
    plt.close(fig)
    return p, fig


# ------------------------------------------------------------------ figure 3

def fig3():
    s = pd.read_csv(SCREEN)
    s = s[s.track == "leak_free"]
    recs = []
    for k, d in s.groupby("endpoint"):
        sub = primary(d)
        d = d[(d.subset == sub) & d.mae_over_iqr.notna()]
        for m, g in d.groupby("model"):
            recs.append(dict(endpoint=k, model=m, best=g.mae_over_iqr.min()))
    R = pd.DataFrame(recs)
    R["rank"] = R.groupby("endpoint").best.rank()
    order = R.groupby("model")["rank"].median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    rng = np.random.RandomState(0)
    for i, m in enumerate(order):
        v = R[R.model == m]["rank"].values
        ax.plot(i + rng.uniform(-0.12, 0.12, len(v)), v, "o", ms=4,
                color=FOCAL, alpha=0.5, mec="none")
        med = np.median(v)
        ax.plot([i - 0.28, i + 0.28], [med, med], color=WARM, lw=2.0,
                solid_capstyle="butt", zorder=4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_ylabel("rank within endpoint\n(1 = best of the zoo)")
    ax.invert_yaxis()
    ax.margins(x=0.04, y=0.08)
    ax.set_title("The stacked blend and XGBoost rank best across endpoints, "
                 "but every family wins\nsomewhere and ridge is last on "
                 "median\none point per endpoint, best feature set for that "
                 "model; red tick = median rank", fontsize=BASE)
    ax.text(0.0, -0.26, "Stage 1 screen, one seed, shipped split. "
            "A model is ranked on its own best feature set, so the ranking is "
            "of model families, not of arms. Source: STAGE1_SCREEN.csv",
            transform=ax.transAxes, fontsize=TICK, color=GREY)
    p = os.path.join(OUT, "FIG3_model_ranking.png")
    fig.savefig(p)
    plt.close(fig)
    return p, fig


# ------------------------------------------------------------------ figure 4

def fig4():
    if not os.path.exists(CONFIRM):
        return None, None
    c = pd.read_csv(CONFIRM)
    c = c[c.track == "leak_free"]
    eps = sorted(c.endpoint.unique())
    ncol = 3
    nrow = int(np.ceil(len(eps) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 1.55 * nrow + 1.2))
    axes = np.atleast_1d(axes).ravel()
    for ax, k in zip(axes, eps):
        d = c[c.endpoint == k]
        sub = primary(d)
        d = d[d.subset == sub]
        arms = (d[d.seed_group == "select"].sort_values("mae_mean").arm.tolist())
        yy = np.arange(len(arms))
        for grp, col, mk, dy in (("select", FOCAL, "o", -0.14),
                                 ("held_back", WARM, "s", 0.14)):
            g = d[d.seed_group == grp].set_index("arm").reindex(arms)
            ax.errorbar(g.mae_mean.values, yy + dy,
                        xerr=g.mae_sd.values, fmt=mk, ms=3.4, lw=0.9,
                        color=col, ecolor=col, capsize=1.8, mec="none")
        ax.set_yticks(yy)
        ax.set_yticklabels(arms, fontsize=TICK)
        ax.invert_yaxis()
        ax.set_title("%s  (n=%d, %s)" % (short(k), int(d.n.max()), sub),
                     fontsize=ANNO)
        ax.margins(x=0.16, y=0.12)
        ax.tick_params(labelsize=TICK)
    for ax in axes[len(eps):]:
        ax.axis("off")
    h = [Line2D([], [], color=FOCAL, marker="o", ls="", ms=4,
                label="selection seeds 42-46"),
         Line2D([], [], color=WARM, marker="s", ls="", ms=4,
                label="held-back seeds 47-51")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.005))
    fig.suptitle("Stage 2: every arm's MAE with its spread over ten split "
                 "seeds\nx-axis is MAE in each endpoint's own unit; "
                 "a gap smaller than the bars is not a difference",
                 fontsize=BASE, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.035, 1, 0.94))
    p = os.path.join(OUT, "FIG4_stage2_confirm.png")
    fig.savefig(p)
    plt.close(fig)
    return p, fig


# ------------------------------------------------------------------ figure 5

def fig5():
    s = pd.read_csv(SCREEN)
    s = s[s.track == "leak_free"]
    g = pd.read_csv(os.path.join(L.RES, "GNN_SCREEN_round25.csv"))
    extra = os.path.join(L.RES, "GNN_SCREEN_search27.csv")
    if os.path.exists(extra):
        g = pd.concat([g, pd.read_csv(extra)], ignore_index=True)
    # round 25's rows are track `leak_free_exact` and search 27's own graph rows
    # carry both tracks; drop `as_shipped` so no arm is credited with a score
    # that still contains train/test duplicates.
    g = g[g.track != "as_shipped"]
    rows = []
    for k in sorted(set(s.endpoint) & set(g.endpoint)):
        d = s[s.endpoint == k]
        sub = primary(d)
        d = d[d.subset == sub]
        gg = g[(g.endpoint == k) & (g.subset == sub) & g.mae_over_iqr.notna()]
        if not len(gg) or not len(d):
            continue
        bc = d.sort_values("mae_over_iqr").iloc[0]
        bg = gg.sort_values("mae_over_iqr").iloc[0]
        rows.append(dict(endpoint=k, n=int(d.n.max()), sub=sub,
                         classical=bc.mae_over_iqr, graph=bg.mae_over_iqr,
                         classical_arm="%s|%s" % (bc.feature_set, bc.model),
                         graph_arm=bg.model))
    R = pd.DataFrame(rows)
    R = R.sort_values("graph").reset_index(drop=True)
    nwin = int((R.graph < R.classical).sum())
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    lim = [0, max(R.classical.max(), R.graph.max()) * 1.30]
    ax.plot(lim, lim, color=GREY, lw=0.8, ls="--", zorder=1)
    ax.scatter(R.classical, R.graph, s=34, color=FOCAL, zorder=3,
               edgecolor="none")
    # Leader-line labels, pushed apart vertically so none overlaps another
    # (rule 6.9). Labels sit to the RIGHT of the cloud in free space.
    span = lim[1] - lim[0]
    gap = 0.040 * span
    lx = R.classical.max() + 0.10 * span
    ly = []
    for v in R.graph.values:
        y = v if not ly else max(v, ly[-1] + gap)
        ly.append(y)
    # if the stack has run off the top, slide the whole column down
    over = ly[-1] - (lim[1] - 0.01 * span)
    if over > 0:
        ly = [y - over for y in ly]
    for (_, r), y in zip(R.iterrows(), ly):
        ax.plot([r.classical, lx - 0.005 * span], [r.graph, y], lw=0.5,
                color="#999999", zorder=2)
        ax.text(lx, y, short(r.endpoint), fontsize=TICK, color="#222222",
                va="center", ha="left")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("best classical arm, MAE / IQR")
    ax.set_ylabel("best graph arm, MAE / IQR")
    ax.set_title("The best graph arm has a lower MAE than the best classical "
                 "arm on %d of %d endpoints\na point below the dashed line "
                 "favours the graph arm; read the caveat below"
                 % (nwin, len(R)), fontsize=BASE)
    ax.text(0.0, -0.19, "Graph arms: round-25 GNN matrix plus search 27's new "
            "frozen and multi-task arms. Classical: Stage-1 screen. Same "
            "shipped split, same test rows.\nNOT like for like: a graph arm's "
            "prediction is the MEAN over 3 (round 25) or 1 (search 27) seeds, "
            "so the round-25 arms carry a 3-model ensemble the\nclassical "
            "single fits do not. Sources: STAGE1_SCREEN.csv, "
            "GNN_SCREEN_round25.csv, GNN_SCREEN_search27.csv.",
            transform=ax.transAxes, fontsize=TICK, color=GREY)
    p = os.path.join(OUT, "FIG5_graph_vs_classical.png")
    fig.savefig(p)
    plt.close(fig)
    R.to_csv(os.path.join(L.RES, "FIG5_data.csv"), index=False)
    return p, fig


if __name__ == "__main__":
    style()
    which = sys.argv[1:] or ["1", "2", "3", "4", "5"]
    for w in which:
        fn = {"1": fig1, "2": fig2, "3": fig3, "4": fig4, "5": fig5}[w]
        try:
            p, fig = fn()
            print("wrote %s" % p if p else "fig%s skipped (inputs missing)" % w)
        except Exception as e:
            import traceback
            print("fig%s FAILED %s: %s" % (w, type(e).__name__, e))
            traceback.print_exc()

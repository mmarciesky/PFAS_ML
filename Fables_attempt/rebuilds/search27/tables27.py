"""Emit the markdown tables SEARCH_SUMMARY.md quotes, each with its source file.

Writes search27/results/TABLES.md. Every table names the CSV its numbers came
from, so an auditor can re-derive any figure in the summary without guessing.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib27 as L
import numpy as np
import pandas as pd

OUT = os.path.abspath(os.path.join(L.RES, ".."))
SCREEN = os.path.join(OUT, "STAGE1_SCREEN.csv")
CONFIRM = os.path.join(OUT, "STAGE2_CONFIRM.csv")
DFTV = os.path.join(OUT, "DFT_VALUE.csv")
DIG = os.path.join(OUT, "DFT_VALUE_digest.csv")


def primary(d):
    f = d[d.subset == "fluorinated"]
    return "fluorinated" if len(f) and f.n.max() >= 10 else "all"


def row(*c):
    return "| " + " | ".join(str(x) for x in c) + " |"


def sep(n):
    return "|" + "|".join(["---"] * n) + "|"


def f(x, d=4):
    return "-" if x is None or not np.isfinite(x) else ("%.*f" % (d, x))


def t_stage1(w):
    s = pd.read_csv(SCREEN)
    s = s[s.track == "leak_free"]
    w.append("## Stage 1: best arm per endpoint (screen, 1 seed, shipped split)\n")
    w.append("Source: `STAGE1_SCREEN.csv`. MAE/IQR divides MAE by the observed "
             "interquartile range of that test set, so columns are comparable "
             "across endpoints. These are SCREEN numbers at reduced budgets: "
             "use them for ranking, not as final performance.\n")
    hd = ("endpoint", "subset", "n", "best arm", "MAE", "MAE/IQR", "RMSE", "R2",
          "best structure-only", "best weak (M+8)", "best rich (M+RDKit+MACCS)")
    w.append(row(*hd)); w.append(sep(len(hd)))
    for k, d in s.groupby("endpoint"):
        sub = primary(d)
        d = d[(d.subset == sub) & d.mae.notna()]
        if not len(d):
            continue
        b = d.sort_values("mae").iloc[0]
        def bestfs(name):
            g = d[d.feature_set == name]
            if not len(g):
                return "-"
            r = g.sort_values("mae").iloc[0]
            return "`%s` %s" % (r.model, f(r.mae))
        w.append(row(k, sub, int(b.n), "`%s|%s`" % (b.feature_set, b.model),
                     f(b.mae), f(b.mae_over_iqr), f(b.rmse), f(b.r2, 3),
                     bestfs(L.STRUCT_CONTROL), bestfs(L.WEAK_CONTROL),
                     bestfs(L.RICH_CONTROL)))
    w.append("")


def t_dft(w):
    if not os.path.exists(DIG):
        return
    D = pd.read_csv(DIG)
    w.append("## What the DFT block is worth, by baseline\n")
    w.append("Source: `DFT_VALUE.csv` (per model) and `DFT_VALUE_digest.csv` "
             "(per endpoint). Paired contrasts: identical model, seed, split "
             "and rows, the DFT block the only change. Positive = the DFT "
             "block lowered MAE. `k/n` counts the models in the zoo that "
             "improved.\n")
    hd = ("endpoint", "subset", "n", "vs Morgan", "vs Morgan+8desc",
          "vs rich (Morgan+RDKit+MACCS)")
    w.append(row(*hd)); w.append(sep(len(hd)))
    for _, r in D.sort_values("median_pct_rich").iterrows():
        cells = []
        for tag in ("struct", "weak", "rich"):
            m = r.get("median_pct_%s" % tag)
            kk = r.get("models_helped_%s" % tag)
            nn = r.get("models_%s" % tag)
            cells.append("-" if m is None or not np.isfinite(m)
                         else "%+.1f%% (%d/%d)" % (m, kk, nn))
        w.append(row(r.endpoint, r.subset, int(r.n), *cells))
    w.append("")
    w.append("Pooled over endpoints (median of the per-endpoint medians):\n")
    for tag, lab in (("struct", "Morgan only"), ("weak", "Morgan + 8 desc"),
                     ("rich", "Morgan + full RDKit + MACCS")):
        c = "median_pct_%s" % tag
        if c in D:
            w.append("- against **%s**: %+.2f%% median MAE change; the median "
                     "model improved on %d of %d endpoints"
                     % (lab, D[c].median(), int((D[c] > 0).sum()),
                        int(D[c].notna().sum())))
    w.append("")


def t_stage2(w):
    if not os.path.exists(CONFIRM):
        w.append("## Stage 2\n\nNot run.\n")
        return
    c = pd.read_csv(CONFIRM)
    c = c[c.track == "leak_free"]
    w.append("## Stage 2: confirmation over ten split seeds\n")
    w.append("Source: `STAGE2_CONFIRM.csv`. Split basis differs from Stage 1 "
             "(pooled random 80/20 per seed, not the shipped split) so that "
             "deterministic models have a spread at all -- see "
             "`search27/stage2.py`. A gap counts only if it exceeds the pooled "
             "seed spread; `spreads` is that ratio.\n")
    hd = ("endpoint", "subset", "n", "best arm", "MAE select", "MAE held-back",
          "rich control", "gap vs rich", "spreads", "verdict")
    w.append(row(*hd)); w.append(sep(len(hd)))
    for k, d in c.groupby("endpoint"):
        sub = primary(d)
        d = d[d.subset == sub]
        sel = d[d.seed_group == "select"].sort_values("mae_mean")
        if not len(sel):
            continue
        b = sel.iloc[0]
        hb = d[(d.seed_group == "held_back") & (d.arm == b.arm)]
        hbs = ("%s +/- %s" % (f(hb.iloc[0].mae_mean), f(hb.iloc[0].mae_sd))
               if len(hb) else "-")
        sp = b.get("gap_vs_rich_in_spreads", np.nan)
        verdict = ("beats rich control" if b.get("beats_rich")
                   else "not a difference")
        w.append(row(k, sub, int(b.n), "`%s`" % b.arm,
                     "%s +/- %s" % (f(b.mae_mean), f(b.mae_sd)), hbs,
                     "`%s` %s" % (b.get("ctrl_rich_arm", "-"),
                                  f(b.get("ctrl_rich_mae", np.nan))),
                     f(b.get("gap_vs_rich_mae", np.nan)), f(sp, 2), verdict))
    w.append("")


def t_graph(w):
    p = os.path.join(L.RES, "GNN_SCREEN_round25.csv")
    if not os.path.exists(p):
        return
    g = pd.read_csv(p)
    extra = os.path.join(L.RES, "GNN_SCREEN_search27.csv")
    if os.path.exists(extra):
        g = pd.concat([g, pd.read_csv(extra)], ignore_index=True)
    g = g[g.track != "as_shipped"]      # never credit a leaky score
    w.append("## Graph and transfer-learning arms\n")
    w.append("Source: `search27/results/GNN_SCREEN_round25.csv` (round 25's own "
             "14-arm matrix, 3 seeds, read not re-run) and "
             "`GNN_SCREEN_search27.csv` (search 27's new frozen and "
             "multi-task arms, 1 seed). Same shipped split and test rows as "
             "Stage 1.\n")
    # Each arm is compared to the plain `gnn` control FROM ITS OWN SOURCE: the
    # round-25 matrix averaged 3 seeds and search 27's new arms are 1 seed, so
    # comparing across the two would mix a 3-seed mean with a 1-seed draw.
    hd = ("endpoint", "subset", "n", "best graph arm", "source", "MAE/IQR",
          "its own `gnn` control", "change vs that control")
    w.append(row(*hd)); w.append(sep(len(hd)))
    for k, d in g.groupby("endpoint"):
        sub = primary(d)
        d = d[(d.subset == sub) & d.mae_over_iqr.notna()]
        if not len(d):
            continue
        b = d.sort_values("mae_over_iqr").iloc[0]
        base = d[(d.model == "gnn") & (d.source == b.source)]
        bv = base.iloc[0].mae_over_iqr if len(base) else np.nan
        w.append(row(k, sub, int(b.n), "`%s`" % b.model,
                     "round25" if "round25" in str(b.source) else "search27",
                     f(b.mae_over_iqr, 3), f(bv, 3),
                     "-" if not np.isfinite(bv) else
                     "%+.1f%%" % (100.0 * (bv - b.mae_over_iqr) / bv)))
    w.append("")
    w.append("### Per-arm standing, pooled over endpoints\n")
    rows = []
    for (m, src), d in g.groupby(["model", "source"]):
        rr = []
        for k, dd in d.groupby("endpoint"):
            sub = primary(dd)
            dd = dd[dd.subset == sub]
            base = g[(g.endpoint == k) & (g.subset == sub)
                     & (g.model == "gnn") & (g.source == src)]
            if not len(dd) or not len(base):
                continue
            bv = base.iloc[0].mae_over_iqr
            if np.isfinite(bv) and np.isfinite(dd.iloc[0].mae_over_iqr):
                rr.append(100.0 * (bv - dd.iloc[0].mae_over_iqr) / bv)
        if rr:
            rows.append(dict(arm=m,
                             source=("round25" if "round25" in str(src)
                                     else "search27"),
                             median_pct_vs_gnn=np.median(rr),
                             endpoints_improved=int(sum(x > 0 for x in rr)),
                             endpoints=len(rr)))
    T = pd.DataFrame(rows).sort_values("median_pct_vs_gnn", ascending=False)
    hd = ("arm", "source", "median MAE/IQR change vs plain `gnn`",
          "endpoints improved")
    w.append(row(*hd)); w.append(sep(len(hd)))
    for _, r in T.iterrows():
        w.append(row("`%s`" % r.arm, r.source, "%+.2f%%" % r.median_pct_vs_gnn,
                     "%d / %d" % (r.endpoints_improved, r.endpoints)))
    w.append("")
    T.to_csv(os.path.join(L.RES, "GRAPH_ARM_STANDING.csv"), index=False)


if __name__ == "__main__":
    w = ["# Search 27 tables", ""]
    t_stage1(w)
    t_dft(w)
    t_stage2(w)
    t_graph(w)
    p = os.path.join(L.RES, "TABLES.md")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(w) + "\n")
    print("wrote %s (%d lines)" % (p, len(w)))

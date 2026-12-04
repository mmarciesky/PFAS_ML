"""Collapse campaign 26 into the tables, with the selection rule written down.

The rules, applied mechanically so they cannot drift
----------------------------------------------------
1. An arm is CHOSEN using seeds 42-46 only. Seeds 47-51 are then reported for
   that same already-chosen arm, as the honest check. No arm is ever chosen
   because it did well on 47-51.

2. A win is only called when the gap clears the spread. Two columns say so,
   both computed, neither hidden:
       gap_vs_control_sd   gap / sd(control)      -- the brief's rule
       gap_vs_pooled_sd    gap / sqrt(sd_a^2+sd_b^2)
   verdict is "win" only when BOTH exceed 1.0, "inside spread" otherwise.
   An arm with sd = 0 (RidgeCV and SVR are deterministic; their only seed
   dependence is the fold shuffle, which they do not use) gets no free pass:
   the pooled sd then falls back to the other arm's sd.

3. MAE and MAE/IQR are reported beside R2 everywhere. On a leave-one-subclass-out
   test set R2 is computed against the variance of ONE chemical family, which is
   much smaller than the dataset's, so R2 goes negative while MAE is unchanged.
   MAE/IQR is the column to read there.

Writes into campaign26/:
    CAMPAIGN26_ALL.csv       every scored row, every seed
    CAMPAIGN26_AGG.csv       mean/sd per arm x track x subset x seed group
    CLUSTEROUT_TABLE.csv     per endpoint, graph vs classical, cluster-out
    LOSO_TABLE.csv           per endpoint x held-out family
    JOB2_MULTISEED_TABLE.csv the shipped split with BOTH families carrying sd,
                             and an explicit contradiction flag against
                             baseline/BASELINE_TABLE.csv
"""
import os
import sys
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lib26 as L
import numpy as np
import pandas as pd

TIER = "fluorinated"     # the project's primary read
TRACK = "leak_free"


def load_all():
    rows = []
    for p in sorted(glob.glob(os.path.join(L.RES, "*__classical.csv"))
                    + glob.glob(os.path.join(L.RES, "*__gnn.csv"))):
        d = pd.read_csv(p)
        d["source_file"] = os.path.basename(p)
        rows.append(d)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _verdict(gap, sd_win, sd_lose):
    """win / inside spread / worse, by the two-column rule in the docstring."""
    if not np.isfinite(gap):
        return "", np.nan, np.nan
    if gap <= 0:
        return "worse-or-equal", np.nan, np.nan
    sds = [s for s in (sd_win, sd_lose) if np.isfinite(s) and s > 0]
    if not sds:
        # NEITHER side has a usable spread -- typically a one-seed arm, whose sd
        # is unknown rather than zero. The earlier version of this function let
        # `pooled` go NaN here, both criteria evaluate to +inf, and ANY positive
        # gap was returned as "win": a gap of 1e-9 passed. With no spread to
        # clear, nothing can be called a win.
        return "inside spread (no spread available)", np.nan, np.nan
    ctrl = sd_lose if (np.isfinite(sd_lose) and sd_lose > 0) else np.nan
    pooled = float(np.sqrt(sum(s * s for s in sds)))
    a = gap / ctrl if ctrl == ctrl else np.inf
    b = gap / pooled
    v = "win" if (a > 1.0 and b > 1.0) else "inside spread"
    return v, a, b


def _sd(row, col="rmse_std"):
    """An arm's sd, or NaN where it is UNKNOWN rather than zero.

    pandas' std() of a single value is NaN, and writing that out as 0.0 would
    claim the arm was measured to have no seed variance. One deterministic
    estimator (RidgeCV, SVR) genuinely has sd 0 across these seeds, and that is
    reported as 0 -- but it is only trustworthy when `seeds` > 1.
    """
    v = row.get(col, np.nan)
    try:
        n = int(row.get("seeds", 0))
    except Exception:
        n = 0
    if n < 2 or v != v:
        return np.nan
    return float(v)


def _pick(agg, tier_names, metric="rmse"):
    """Best arm on the SELECT seeds among `tier_names`, with its held-back row."""
    sel = agg[(agg.seed_group == "select") & (agg.model.isin(tier_names))]
    sel = sel.dropna(subset=["%s_mean" % metric])
    if not len(sel):
        return None, None
    best = sel.sort_values("%s_mean" % metric).iloc[0]
    held = agg[(agg.seed_group == "held_back") & (agg.model == best.model)]
    return best, (held.iloc[0] if len(held) else None)


def unit_table(df, mode, tier=TIER, track=TRACK):
    out = []
    sub = df[(df.split_mode == mode) & (df.track == track) & (df.subset == tier)]
    for (key, param), d in sub.groupby(["endpoint", "split_param"]):
        agg = L.agg26(d)
        gnn_arms = sorted(d[d.tier == "GNN"].model.unique())
        cls_arms = sorted(d[d.tier == "independent"].model.unique())
        ctrl = agg[(agg.model == "gnn") & (agg.seed_group == "select")]
        gb, gh = _pick(agg, gnn_arms)
        cb, ch = _pick(agg, cls_arms)
        row = dict(endpoint=key, split=param, tier=tier, track=track,
                   n=int(d.n.max()) if len(d) else 0,
                   obs_iqr=round(float(d.obs_iqr.dropna().median()), 4)
                   if d.obs_iqr.notna().any() else np.nan,
                   unit=d.unit.iloc[0] if len(d) else "")
        for tag, b, h in (("gnn_best", gb, gh), ("classical_best", cb, ch)):
            if b is None:
                continue
            row[tag] = b.model
            row[tag + "_rmse"] = round(float(b.rmse_mean), 4)
            row[tag + "_rmse_sd"] = _sd(b)
            row[tag + "_mae"] = round(float(b.mae_mean), 4)
            row[tag + "_mae_iqr"] = round(float(b.mae_over_iqr_mean), 4)
            row[tag + "_r2"] = round(float(b.r2_mean), 4)
            row[tag + "_seeds"] = int(b.seeds)
            if h is not None:
                row[tag + "_rmse_heldback"] = round(float(h.rmse_mean), 4)
                row[tag + "_rmse_heldback_sd"] = _sd(h)
                row[tag + "_mae_iqr_heldback"] = round(float(h.mae_over_iqr_mean), 4)
        if len(ctrl):
            c = ctrl.iloc[0]
            row["control_gnn_rmse"] = round(float(c.rmse_mean), 4)
            row["control_gnn_rmse_sd"] = _sd(c)
            row["control_gnn_mae_iqr"] = round(float(c.mae_over_iqr_mean), 4)
            row["control_gnn_seeds"] = int(c.seeds)
        # graph vs classical, on identical rows
        if gb is not None and cb is not None:
            ga, ca = float(gb.rmse_mean), float(cb.rmse_mean)
            gs, cs = _sd(gb), _sd(cb)
            if ga <= ca:
                v, a, b2 = _verdict(ca - ga, gs, cs)
                row["winner"] = ("GNN" if v == "win"
                                 else "tie" if v.startswith("inside spread")
                                 else "classical")
            else:
                v, a, b2 = _verdict(ga - ca, cs, gs)
                row["winner"] = ("classical" if v == "win"
                                 else "tie" if v.startswith("inside spread")
                                 else "GNN")
            row["gap_rmse"] = round(abs(ga - ca), 4)
            row["gap_pct"] = round(100 * abs(ga - ca) / max(ga, ca), 2)
            row["gap_vs_control_sd"] = round(a, 2) if np.isfinite(a) else np.inf
            row["gap_vs_pooled_sd"] = round(b2, 2) if np.isfinite(b2) else np.inf
            row["verdict"] = v
        # best arm vs the plain-gnn control, which is what a feature claim needs
        if gb is not None and len(ctrl):
            c = ctrl.iloc[0]
            gap = float(c.rmse_mean) - float(gb.rmse_mean)
            v, a, _ = _verdict(gap, _sd(gb), _sd(c))
            row["gnn_best_beats_control"] = v
        out.append(row)
    return pd.DataFrame(out).sort_values(["endpoint", "split"])


def job2_table(df, tier=TIER, track=TRACK):
    """The shipped split with both families carrying spread.

    The classical side is campaign 26 (this run, multi-seed). The graph side is
    read from baseline/results/*_baseline.csv, which already ran multi-seed on
    the same shipped split -- refitting it would change nothing and cost GPU
    hours. n is printed for both so a row-count mismatch cannot hide.
    """
    base_dir = os.path.join(L.ROOT, "baseline", "results")
    bt = pd.read_csv(os.path.join(L.ROOT, "baseline", "BASELINE_TABLE.csv"))
    bt = bt[bt.tier == tier] if "tier" in bt.columns else bt
    out = []
    sub = df[(df.split_mode == "shipped") & (df.track == track)
             & (df.subset == tier) & (df.tier == "independent")]
    for key, d in sub.groupby("endpoint"):
        agg = L.agg26(d)
        cb, ch = _pick(agg, sorted(d.model.unique()))
        if cb is None:
            continue
        row = dict(endpoint=key, tier=tier, n_classical=int(d.n.max()),
                   unit=d.unit.iloc[0],
                   classical_best=cb.model,
                   classical_rmse=round(float(cb.rmse_mean), 4),
                   classical_rmse_sd=_sd(cb),
                   classical_mae=round(float(cb.mae_mean), 4),
                   classical_mae_iqr=round(float(cb.mae_over_iqr_mean), 4),
                   classical_r2=round(float(cb.r2_mean), 4),
                   classical_seeds=int(cb.seeds))
        if ch is not None:
            row["classical_rmse_heldback"] = round(float(ch.rmse_mean), 4)
            row["classical_rmse_heldback_sd"] = _sd(ch)
        p = os.path.join(base_dir, "%s_baseline.csv" % key)
        if os.path.exists(p):
            b = pd.read_csv(p)
            b = b[(b["agg"] == "single") & (b.track == track) & (b.subset == tier)]
            if len(b):
                ba = L.agg26(b.assign(seed_group="baseline"))
                ctrl = ba[ba.model == "gnn"]
                best = ba.dropna(subset=["rmse_mean"]).sort_values("rmse_mean").iloc[0]
                row.update(n_gnn=int(b.n.max()),
                           gnn_best=best.model,
                           gnn_rmse=round(float(best.rmse_mean), 4),
                           gnn_rmse_sd=_sd(best),
                           gnn_mae=round(float(best.mae_mean), 4),
                           gnn_seeds=int(best.seeds))
                if len(ctrl):
                    row["control_gnn_rmse"] = round(float(ctrl.iloc[0].rmse_mean), 4)
                    row["control_gnn_rmse_sd"] = _sd(ctrl.iloc[0])
                    row["control_gnn_seeds"] = int(ctrl.iloc[0].seeds)
        if "gnn_rmse" in row:
            g, c = row["gnn_rmse"], row["classical_rmse"]
            gs, cs = row["gnn_rmse_sd"], row["classical_rmse_sd"]
            if c <= g:
                v, a, b2 = _verdict(g - c, cs, gs)
                row["winner_now"] = ("classical" if v == "win"
                                     else "tie" if v.startswith("inside spread")
                                     else "GNN")
            else:
                v, a, b2 = _verdict(c - g, gs, cs)
                row["winner_now"] = ("GNN" if v == "win"
                                     else "tie" if v.startswith("inside spread")
                                     else "classical")
            row["gap_rmse"] = round(abs(g - c), 4)
            row["gap_pct"] = round(100 * abs(g - c) / max(g, c), 2)
            row["gap_vs_control_sd"] = round(a, 2) if np.isfinite(a) else np.inf
            row["gap_vs_pooled_sd"] = round(b2, 2) if np.isfinite(b2) else np.inf
            row["verdict_now"] = v
        bb = bt[bt.endpoint == key]
        if len(bb):
            row["baseline_best_family"] = bb.iloc[0].get("best_family")
            row["baseline_best_arm"] = bb.iloc[0].get("best_arm")
            if "winner_now" in row:
                was = str(row["baseline_best_family"])
                now = row["winner_now"]
                row["contradicts_baseline"] = bool(
                    (now == "tie" and was in ("independent", "GNN"))
                    or (now in ("GNN", "classical")
                        and {"GNN": "GNN", "classical": "independent"}[now] != was))
        out.append(row)
    return pd.DataFrame(out).sort_values("endpoint")


def main():
    df = load_all()
    if not len(df):
        print("no campaign 26 results yet")
        return
    df.to_csv(os.path.join(HERE, "CAMPAIGN26_ALL.csv"), index=False)
    print("CAMPAIGN26_ALL.csv: %d rows, %d units, %d arms"
          % (len(df), df.source_file.nunique(), df.model.nunique()))

    keys = ["endpoint", "split_mode", "split_param", "model", "track",
            "subset", "seed_group"]
    agg = L.agg26(df, by=tuple(keys))
    agg.to_csv(os.path.join(HERE, "CAMPAIGN26_AGG.csv"), index=False)
    print("CAMPAIGN26_AGG.csv: %d rows" % len(agg))

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 80)
    for mode, name in (("cluster_out", "CLUSTEROUT_TABLE.csv"),
                       ("loso", "LOSO_TABLE.csv")):
        for tier in (TIER, "all"):
            t = unit_table(df, mode, tier=tier)
            if not len(t):
                continue
            fn = name if tier == TIER else name.replace(".csv", "_alltier.csv")
            t.to_csv(os.path.join(HERE, fn), index=False)
            print("\n=== %s  (%s tier, %s track)" % (fn, tier, TRACK))
            cols = [c for c in ("endpoint", "split", "n", "obs_iqr", "unit",
                                "gnn_best", "gnn_best_rmse", "gnn_best_rmse_sd",
                                "gnn_best_mae_iqr", "gnn_best_r2",
                                "control_gnn_rmse", "control_gnn_rmse_sd",
                                "gnn_best_beats_control",
                                "classical_best", "classical_best_rmse",
                                "classical_best_rmse_sd", "classical_best_mae_iqr",
                                "gap_pct", "gap_vs_pooled_sd", "winner", "verdict")
                    if c in t.columns]
            print(t[cols].to_string(index=False))
            if "gnn_best_beats_control" in t.columns:
                vc = t.gnn_best_beats_control.fillna("(no control)").value_counts()
                print("\n  best GNN arm vs the plain-gnn control, %d %s units: %s"
                      % (len(t), mode, vc.to_dict()))
                wins = t[t.gnn_best_beats_control == "win"]
                if len(wins):
                    print("  arms that CLEAR the control's spread: %s"
                          % ", ".join("%s/%s:%s" % (r.endpoint, r.split, r.gnn_best)
                                      for _, r in wins.iterrows()))
                else:
                    print("  NO arm on ANY endpoint clears the control's spread "
                          "on this split. The control is the model to beat.")

    j = job2_table(df)
    if len(j):
        j.to_csv(os.path.join(HERE, "JOB2_MULTISEED_TABLE.csv"), index=False)
        print("\n=== JOB2_MULTISEED_TABLE.csv  (%s tier, %s track)" % (TIER, TRACK))
        cols = [c for c in ("endpoint", "n_classical", "n_gnn",
                            "classical_best", "classical_rmse", "classical_rmse_sd",
                            "classical_mae_iqr",
                            "gnn_best", "gnn_rmse", "gnn_rmse_sd",
                            "control_gnn_rmse", "control_gnn_rmse_sd",
                            "gap_pct", "gap_vs_pooled_sd", "winner_now",
                            "verdict_now", "baseline_best_family",
                            "contradicts_baseline") if c in j.columns]
        print(j[cols].to_string(index=False))
        if "verdict_now" in j.columns:
            print("\nwins that clear the pooled spread: %d of %d scored endpoints"
                  % ((j.verdict_now == "win").sum(), len(j)))
            print("ties (gap inside the spread):        %d"
                  % (j.verdict_now == "inside spread").sum())
        if "contradicts_baseline" in j.columns:
            bad = j[j.contradicts_baseline.fillna(False)]
            if len(bad):
                print("\n*** CONTRADICTS baseline/BASELINE_TABLE.csv on %d endpoints: %s"
                      % (len(bad), ", ".join(bad.endpoint)))


if __name__ == "__main__":
    main()

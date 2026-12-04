"""Collapse round 28 into CONFIRM_TABLE.csv -- cluster-out only, spread-aware.

What this table is, and the one thing it refuses to do
-----------------------------------------------------
Every metric column in CONFIRM_TABLE.csv is measured on the SAME cluster-out
test set (Butina cutoff 0.60, ECFP4 2048, 5 folds, fold 0 held out) by code in
this repository. Rows are therefore comparable to each other.

Published RMSE/R2 figures in baseline/BASELINE_TABLE.csv are NOT. Their authors
measured them on their own, far easier, random or scaffold splits. Moving such
a number into a cluster-out column would compare a model tested on molecules
resembling its training set against a model tested on whole chemical families it
has never seen. This script therefore does two separate things:

  * it emits the published figure in its own clearly suffixed columns
    (published_rmse_THEIR_SPLIT / published_r2_THEIR_SPLIT) and writes the
    literal string NOT_MEASURABLE_ON_THIS_SPLIT into every cluster-out metric
    column of that row, rather than leaving a blank somebody could read as
    "missing data" instead of "not a comparable quantity";
  * where an arm in this repository reproduces a published-equivalent
    architecture AND has been run under cluster-out, it is emitted as a normal,
    fully comparable row, labelled arm_kind="our_reproduction" so it is never
    mistaken for the authors' own figure.

Verdict rule is campaign 26's, unchanged: a gain counts only when it clears
BOTH gap/sd(control) > 1 and gap/sqrt(sd_arm^2 + sd_control^2) > 1. Percent gain
is reported regardless of verdict, because effect size and significance are
different questions.

Arms are selected on seeds 42-46 (SELECT). Seeds 47-51 (HELD_BACK) are reported
for the same arms and never used to choose one.
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "campaign26"))

import lib26 as L                                             # noqa: E402
import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402

C26 = os.path.join(ROOT, "campaign26", "results")
RES = os.path.join(HERE, "results")
TRACK = "leak_free"
NOT_MEAS = "NOT_MEASURABLE_ON_THIS_SPLIT"
METRICS = ("mae", "mae_over_iqr", "r2", "rmse")

# Published-equivalent architectures that exist in this codebase. OPERA is the
# only one: lib/opera_rebuild.py rebuilds the OPERA kNN/consensus model for the
# four physchem endpoints OPERA covers. Nothing in the repository reproduces a
# published model for solubility_ph68, fraction_unbound, mdr1_efflux or
# hlm_clearance, because no published model was identified for them.
REPRO_ARMS = ("opera_rebuild", "claude_opera", "opera_dft")


def load_rows():
    """Every cluster-out scored row: round 28's per-seed CSVs plus campaign 26's."""
    out = []
    for p in sorted(glob.glob(os.path.join(RES, "*.csv"))):
        d = pd.read_csv(p)
        d["round"] = "confirm28"
        d["source_file"] = os.path.basename(p)
        out.append(d)
    for p in (sorted(glob.glob(os.path.join(C26, "*cluster_out*__gnn.csv")))
              + sorted(glob.glob(os.path.join(C26, "*cluster_out*__classical.csv")))):
        d = pd.read_csv(p)
        d["round"] = "campaign26"
        d["source_file"] = os.path.basename(p)
        out.append(d)
    if not out:
        return pd.DataFrame()
    df = pd.concat(out, ignore_index=True)
    df = df[df.split_mode == "cluster_out"].copy()
    # Round 28 refits some (endpoint, arm, seed) triples campaign 26 already ran,
    # so that every arm of a task-B endpoint is measured under one code path.
    # Without this de-duplication the shared seeds 42-44 / 47-49 would be
    # counted twice, which would shrink the very sd the verdict rests on.
    df["_pref"] = (df["round"] == "confirm28").astype(int)
    df = (df.sort_values("_pref", ascending=False)
            .drop_duplicates(subset=["endpoint", "split_param", "model",
                                     "track", "subset", "seed"], keep="first")
            .drop(columns=["_pref"]))
    return df


def _sd(v, seeds):
    """sd, or NaN where it is UNKNOWN rather than measured to be zero."""
    if seeds is None or int(seeds) < 2 or v != v:
        return np.nan
    return float(v)


def _verdict(gap, sd_arm, sd_ctrl):
    if not np.isfinite(gap) or gap <= 0:
        return ("worse-or-equal" if np.isfinite(gap) else ""), np.nan, np.nan
    sds = [s for s in (sd_arm, sd_ctrl) if np.isfinite(s) and s > 0]
    if not sds:
        return "inside spread (no spread available)", np.nan, np.nan
    pooled = float(np.sqrt(sum(s * s for s in sds)))
    a = gap / sd_ctrl if (np.isfinite(sd_ctrl) and sd_ctrl > 0) else np.inf
    b = gap / pooled
    return ("win" if (a > 1.0 and b > 1.0) else "inside spread"), a, b


def agg_one(d):
    """mean/sd/seed-count per (model, seed_group) for one endpoint x tier."""
    rows = []
    for (model, sg), g in d.groupby(["model", "seed_group"], dropna=False):
        r = dict(model=model, seed_group=sg, seeds=int(len(g)),
                 n=int(g.n.median()),
                 obs_iqr=float(g.obs_iqr.median()),
                 rounds="+".join(sorted(g["round"].unique())))
        for m in METRICS:
            r[m] = float(g[m].mean())
            r[m + "_sd"] = _sd(float(g[m].std()), len(g))
        rows.append(r)
    return pd.DataFrame(rows)


def build(df, tier):
    bt = pd.read_csv(os.path.join(ROOT, "baseline", "BASELINE_TABLE.csv"))
    out = []
    sub = df[(df.track == TRACK) & (df.subset == tier)].dropna(subset=["mae"])
    for (key, param), d in sub.groupby(["endpoint", "split_param"]):
        a = agg_one(d)
        unit = d.unit.dropna().iloc[0] if d.unit.notna().any() else ""
        btr = bt[(bt.endpoint == key) & (bt.tier == tier)]
        prior_arm = str(btr.iloc[0].best_arm) if len(btr) else ""
        pub_rmse = float(btr.iloc[0].published_rmse) if len(btr) else np.nan
        pub_r2 = float(btr.iloc[0].published_r2) if len(btr) else np.nan

        for _, r in a.iterrows():
            kind = ("gnn_control" if r.model == "gnn"
                    else "our_reproduction" if r.model in REPRO_ARMS
                    else "arm")
            row = dict(endpoint=key, split="cluster_out/%s" % param, tier=tier,
                       track=TRACK, unit=unit, arm=r.model, arm_kind=kind,
                       seed_group=r.seed_group, seeds=r.seeds, n_test=r.n,
                       obs_iqr=round(r.obs_iqr, 4), measured_in=r.rounds,
                       is_prior_best_arm=bool(r.model == prior_arm))
            for m in METRICS:
                row[m] = round(r[m], 4)
                row[m + "_sd"] = (round(r[m + "_sd"], 4)
                                  if np.isfinite(r[m + "_sd"]) else np.nan)
            ctrl = a[(a.model == "gnn") & (a.seed_group == r.seed_group)]
            if len(ctrl) and r.model != "gnn":
                c = ctrl.iloc[0]
                for m in ("mae", "rmse"):
                    gap = float(c[m]) - float(r[m])
                    v, s1, s2 = _verdict(gap, r[m + "_sd"], c[m + "_sd"])
                    row["%s_gap_vs_control" % m] = round(gap, 4)
                    row["%s_pct_gain_vs_control" % m] = round(
                        100.0 * gap / float(c[m]), 2) if float(c[m]) else np.nan
                    # NaN where no verdict was computed at all (the arm is no
                    # better than the control, so there is no gap to divide);
                    # inf only where the control genuinely has zero measured
                    # spread. Collapsing both to inf, as the first draft did,
                    # printed "inf spread units" against every arm that LOST.
                    row["%s_gap_vs_control_sd" % m] = (
                        round(s1, 2) if np.isfinite(s1) else s1)
                    row["%s_gap_vs_pooled_sd" % m] = (
                        round(s2, 2) if np.isfinite(s2) else s2)
                    row["%s_verdict" % m] = v
                row["r2_delta_vs_control"] = round(float(r.r2) - float(c.r2), 4)
                row["mae_iqr_delta_vs_control"] = round(
                    float(r.mae_over_iqr) - float(c.mae_over_iqr), 4)
            out.append(row)

        # The prior best model for this endpoint, as BASELINE_TABLE records it.
        # Flagged, not silently dropped, when it has no cluster-out run: a blank
        # there would read as a missing measurement rather than a missing run.
        if prior_arm and prior_arm not in set(a.model):
            out.append(dict(
                endpoint=key, split="cluster_out/%s" % param, tier=tier,
                track=TRACK, unit=unit, arm=prior_arm,
                arm_kind="prior_best_arm_NOT_RUN_ON_THIS_SPLIT",
                seed_group="", seeds=0, n_test=int(d.n.median()),
                is_prior_best_arm=True, measured_in="",
                **{m: NOT_MEAS for m in METRICS},
                note=("baseline/BASELINE_TABLE.csv best_arm for this endpoint; "
                      "measured on the SHIPPED split, never run under "
                      "cluster-out, so no comparable number exists here")))

        # The authors' own published figure. Never placed in a comparable column.
        if np.isfinite(pub_rmse) or np.isfinite(pub_r2):
            out.append(dict(
                endpoint=key, split="cluster_out/%s" % param, tier=tier,
                track=TRACK, unit=unit, arm="PUBLISHED (authors' own split)",
                arm_kind="published_OTHER_SPLIT_NOT_COMPARABLE",
                seed_group="", seeds=0, n_test=np.nan, measured_in="",
                published_rmse_THEIR_SPLIT=pub_rmse,
                published_r2_THEIR_SPLIT=pub_r2,
                **{m: NOT_MEAS for m in METRICS},
                note=("measured by the authors on their OWN easy split; "
                      "cannot be compared with any cluster-out number in this "
                      "table. A cluster-out column for this row would be "
                      "meaningless, so it reads " + NOT_MEAS)))
    if not out:
        return pd.DataFrame()
    t = pd.DataFrame(out)
    front = ["endpoint", "split", "tier", "arm", "arm_kind", "seed_group",
             "seeds", "n_test", "unit", "obs_iqr", "mae", "mae_sd",
             "mae_over_iqr", "mae_over_iqr_sd", "r2", "r2_sd", "rmse", "rmse_sd",
             "mae_pct_gain_vs_control", "mae_gap_vs_pooled_sd", "mae_verdict"]
    cols = [c for c in front if c in t.columns]
    return t[cols + [c for c in t.columns if c not in cols]].sort_values(
        ["endpoint", "tier", "arm_kind", "arm", "seed_group"])


def main():
    df = load_rows()
    if not len(df):
        print("no cluster-out rows found")
        return
    df.to_csv(os.path.join(HERE, "CONFIRM_ALL_ROWS.csv"), index=False)
    print("rows: %d  endpoints: %s" % (len(df), sorted(df.endpoint.unique())))
    tabs = [build(df, tier) for tier in ("all", "fluorinated")]
    t = pd.concat([x for x in tabs if len(x)], ignore_index=True)
    t.to_csv(os.path.join(HERE, "CONFIRM_TABLE.csv"), index=False)
    print("CONFIRM_TABLE.csv: %d rows" % len(t))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    show = ["endpoint", "arm", "seeds", "n_test", "mae", "mae_sd",
            "mae_over_iqr", "r2", "mae_pct_gain_vs_control",
            "mae_gap_vs_pooled_sd", "mae_verdict"]
    for tier in ("all", "fluorinated"):
        for sg in ("select", "held_back"):
            v = t[(t.tier == tier) & (t.seed_group == sg)]
            if not len(v):
                continue
            print("\n===== tier=%s  seeds=%s  (cluster-out fold 0, %s)"
                  % (tier, sg, TRACK))
            print(v[[c for c in show if c in v.columns]].to_string(index=False))


if __name__ == "__main__":
    main()

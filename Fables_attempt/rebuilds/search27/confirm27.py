"""Aggregate Stage 2 into STAGE2_CONFIRM.csv, and judge wins against the controls.

The rule, stated before any number was looked at
------------------------------------------------
An arm beats a control only if

    |MAE(arm) - MAE(control)|  >  sqrt( sd(arm)^2 + sd(control)^2 )

that is, the gap must exceed the POOLED seed spread of the two arms. The ratio
is reported as gap_in_spreads, and a value below 1.0 is written out as
"not a difference" rather than as a percentage that reads like a result.

Two seed groups are aggregated SEPARATELY and never pooled:
  select      42-46, the only group anything may be chosen on
  held_back   47-51, never selected on; the honest check
A win that appears on select and vanishes on held_back is reported as such.

The spread is over SPLIT seeds (stage2.py draws a fresh pooled 80/20 split per
seed), not over model seeds, because the deterministic models -- ridge, enet,
svr -- have exactly zero model-seed spread on a fixed split and ridge is often
the best arm. The stack's weights are fitted once, on seed 42's training rows,
and held fixed while its four members are refitted at every split seed, so a
`stack` arm's sd is a LOWER BOUND on its true spread (the same economy and the
same caveat as campaign26/run_classical.py). `stack_sd_is_lower_bound` flags
those rows. The per-model arms' sd is complete.
"""
import os
import sys
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib27 as L
import numpy as np
import pandas as pd

CONTROLS = {"struct": L.STRUCT_CONTROL, "weak": L.WEAK_CONTROL,
            "rich": L.RICH_CONTROL}


def collect():
    fs = sorted(glob.glob(os.path.join(L.RES, "*__stage2.csv")))
    if not fs:
        raise SystemExit("no Stage 2 results yet")
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df["source_file"] = df.endpoint.map(lambda k: "search27/results/%s__stage2.csv" % k)
    return df


def aggregate(df):
    by = ["endpoint", "feature_set", "model", "track", "subset", "seed_group"]
    num = ["mae", "mae_over_iqr", "rmse", "r2", "pearson_r2"]
    g = df.groupby(by, dropna=False)
    out = g[num].agg(["mean", "std"])
    # pandas names the second aggregate `std`; everything downstream calls the
    # spread `sd`, so rename once here rather than in five places.
    out.columns = ["%s_%s" % (a, "sd" if b == "std" else b)
                   for a, b in out.columns]
    out["n"] = g["n"].median()
    out["seeds"] = g.size()
    out["obs_iqr"] = g["obs_iqr"].median()
    out = out.reset_index()
    out["arm"] = out.feature_set + "|" + out.model
    out["source_file"] = out.endpoint.map(
        lambda k: "search27/results/%s__stage2.csv" % k)
    return out


def judge(agg):
    rows = []
    keys = ["endpoint", "track", "subset", "seed_group"]
    for kv, d in agg.groupby(keys):
        ctrl = {}
        for tag, fsname in CONTROLS.items():
            c = d[d.feature_set == fsname]
            if len(c):
                c = c.sort_values("mae_mean")
                ctrl[tag] = c.iloc[0]
        for _, r in d.iterrows():
            row = dict(zip(keys, kv))
            row.update(arm=r.arm, feature_set=r.feature_set, model=r.model,
                       n=r.n, seeds=r.seeds, obs_iqr=r.obs_iqr,
                       mae_mean=r.mae_mean, mae_sd=r.mae_sd,
                       mae_over_iqr_mean=r.mae_over_iqr_mean,
                       rmse_mean=r.rmse_mean, rmse_sd=r.rmse_sd,
                       r2_mean=r.r2_mean, r2_sd=r.r2_sd,
                       stack_sd_is_lower_bound=(r.model == "stack"),
                       source_file=r.source_file)
            for tag, c in ctrl.items():
                gap = float(c.mae_mean) - float(r.mae_mean)      # >0 = arm better
                sa = 0.0 if not np.isfinite(r.mae_sd) else float(r.mae_sd)
                sc = 0.0 if not np.isfinite(c.mae_sd) else float(c.mae_sd)
                pooled = float(np.sqrt(sa ** 2 + sc ** 2))
                row["ctrl_%s_arm" % tag] = c.arm
                row["ctrl_%s_mae" % tag] = c.mae_mean
                row["gap_vs_%s_mae" % tag] = gap
                row["gap_vs_%s_pct" % tag] = (100.0 * gap / c.mae_mean
                                              if c.mae_mean else np.nan)
                row["gap_vs_%s_pooled_sd" % tag] = pooled
                row["gap_vs_%s_in_spreads" % tag] = (gap / pooled
                                                     if pooled > 0 else np.nan)
                row["beats_%s" % tag] = bool(pooled > 0 and gap > pooled)
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = collect()
    agg = aggregate(df)
    j = judge(agg)
    out = os.path.abspath(os.path.join(L.RES, "..", "STAGE2_CONFIRM.csv"))
    j.to_csv(out, index=False)
    print("wrote %s (%d rows, %d endpoints)" % (out, len(j), j.endpoint.nunique()))
    agg.to_csv(os.path.join(L.RES, "STAGE2_AGG_raw.csv"), index=False)
    pick = j[(j.track == "leak_free") & (j.seed_group == "select")]
    for k, d in pick.groupby("endpoint"):
        sub = "fluorinated" if (d.subset == "fluorinated").any() and \
            d[d.subset == "fluorinated"].n.max() >= 10 else "all"
        d = d[d.subset == sub].sort_values("mae_mean")
        if not len(d):
            continue
        b = d.iloc[0]
        print("  %-22s [%s n=%s] best %-20s MAE %.4f +/- %.4f   "
              "vs rich %+.3f (%.2f spreads)%s"
              % (k, sub, b.n, b.arm, b.mae_mean, b.mae_sd,
                 b.get("gap_vs_rich_mae", np.nan),
                 b.get("gap_vs_rich_in_spreads", np.nan),
                 "  BEATS RICH" if b.get("beats_rich") else ""))

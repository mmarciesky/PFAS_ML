"""Collect Stage 1 into STAGE1_SCREEN.csv and choose what Stage 2 confirms.

Selection rule, fixed before any result was read:
  * score on MAE, leak_free track
  * primary subset = `fluorinated` where it has at least 10 test molecules,
    otherwise `all`; the chosen subset is recorded per endpoint
  * take the 3 best arms, then ADD the three controls at their own best model
    -- morgan (structure only), morgan_d8 (weak) and rich (rich) -- so every
    DFT arm is read against the rich control and not only the weak one
  * Stage 1 ran at seed 42, a SELECT seed. No held-back seed is involved in
    any part of this choice.
"""
import os
import sys
import glob
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib27 as L
import numpy as np
import pandas as pd

TOPK = 3


def collect():
    fs = sorted(glob.glob(os.path.join(L.RES, "*__stage1.csv")))
    if not fs:
        raise SystemExit("no Stage 1 results yet")
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df["source_file"] = ""
    for f in fs:
        k = os.path.basename(f).split("__")[0]
        df.loc[df.endpoint == k, "source_file"] = os.path.basename(f)
    out = os.path.join(L.RES, "..", "STAGE1_SCREEN.csv")
    out = os.path.abspath(out)
    df.to_csv(out, index=False)
    print("wrote %s (%d rows, %d endpoints, %d arms)"
          % (out, len(df), df.endpoint.nunique(), df.model.nunique()))
    return df


def primary_subset(d):
    f = d[(d.subset == "fluorinated") & (d.track == "leak_free")]
    if len(f) and f.n.max() >= 10:
        return "fluorinated"
    return "all"


def pick(df):
    rows = []
    for k, d in df.groupby("endpoint"):
        sub = primary_subset(d)
        g = d[(d.subset == sub) & (d.track == "leak_free") & d.mae.notna()]
        if not len(g):
            continue
        g = g.sort_values("mae")
        tr, _, _ = L.load_split(k)
        top = g.head(TOPK)
        chosen = []
        for _, r in top.iterrows():
            chosen.append((r.model_label if "model_label" in r else
                           "%s|%s" % (r.feature_set, r.model), "top%d" % (len(chosen) + 1)))
        for ctrl in (L.STRUCT_CONTROL, L.WEAK_CONTROL, L.RICH_CONTROL):
            c = g[g.feature_set == ctrl]
            if not len(c):
                continue
            arm = "%s|%s" % (ctrl, c.iloc[0].model)
            if arm not in [a for a, _ in chosen]:
                chosen.append((arm, "control_%s" % ctrl))
        for arm, why in chosen:
            fsn, mn = arm.split("|", 1)
            r = g[(g.feature_set == fsn) & (g.model == mn)].iloc[0]
            rows.append(dict(endpoint=k, arm=arm, reason=why,
                             primary_subset=sub, stage1_mae=r.mae,
                             stage1_mae_over_iqr=r.mae_over_iqr,
                             stage1_rmse=r.rmse, stage1_r2=r.r2,
                             stage1_n=r.n, n_train=len(tr)))
    p = pd.DataFrame(rows)
    out = os.path.join(L.RES, "STAGE2_PLAN.csv")
    p.to_csv(out, index=False)
    print("wrote %s (%d arm-endpoint pairs over %d endpoints)"
          % (out, len(p), p.endpoint.nunique()))
    for k, d in p.groupby("endpoint"):
        print("  %-22s [%s] %s" % (k, d.primary_subset.iloc[0],
                                   ", ".join("%s(%s)" % (r.arm, r.reason)
                                             for _, r in d.iterrows())))
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect-only", action="store_true")
    a = ap.parse_args()
    df = collect()
    if not a.collect_only:
        pick(df)

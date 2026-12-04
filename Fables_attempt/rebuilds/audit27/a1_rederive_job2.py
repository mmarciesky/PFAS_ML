"""AUDIT 1: re-derive JOB2_MULTISEED_TABLE.csv and the alltier tables
independently of aggregate26.py / lib26.agg26. Pure pandas, no project code."""
import os, glob, sys, numpy as np, pandas as pd

R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
C26 = os.path.join(R, "campaign26")
OUT = os.path.join(R, "audit27")
SELECT = [42, 43, 44, 45, 46]
HELD = [47, 48, 49, 50, 51]

rows = []
for p in sorted(glob.glob(os.path.join(C26, "results", "*__classical.csv")) +
                glob.glob(os.path.join(C26, "results", "*__gnn.csv"))):
    x = pd.read_csv(p)
    x["source_file"] = os.path.basename(p)
    rows.append(x)
ALL = pd.concat(rows, ignore_index=True)
print("raw rows:", ALL.shape, "files:", ALL.source_file.nunique())

# compare against the agent's own CAMPAIGN26_ALL.csv
ag = pd.read_csv(os.path.join(C26, "CAMPAIGN26_ALL.csv"))
print("CAMPAIGN26_ALL.csv rows:", len(ag), " my concat:", len(ALL),
      " DIFF" if len(ag) != len(ALL) else " same")

sub = ALL[(ALL.split_mode == "shipped") & (ALL.track == "leak_free") &
          (ALL.subset == "fluorinated") & (ALL.tier == "independent")]
print("\n--- classical shipped/fluorinated/leak_free inventory")
print(sub.groupby("endpoint").agg(
    nseed=("seed", "nunique"), seeds=("seed", lambda s: sorted(s.unique())),
    narm=("model", "nunique"), nrow=("rmse", "size"),
    nmin=("n", "min"), nmax=("n", "max")).to_string())

print("\n--- seed_group labelling check (must match SELECT/HELD)")
bad = sub[((sub.seed.isin(SELECT)) & (sub.seed_group != "select")) |
          ((sub.seed.isin(HELD)) & (sub.seed_group != "held_back"))]
print("mislabelled rows:", len(bad))

# ------------------------------------------------------- re-derive classical side
jt = pd.read_csv(os.path.join(C26, "JOB2_MULTISEED_TABLE.csv"))
recs = []
for ep, d in sub.groupby("endpoint"):
    s = d[d.seed.isin(SELECT)].dropna(subset=["rmse"])
    if not len(s):
        continue
    m = s.groupby("model").rmse.agg(["mean", "std", "size"])
    best = m["mean"].idxmin()
    bd = s[s.model == best]
    h = d[(d.seed.isin(HELD)) & (d.model == best)].dropna(subset=["rmse"])
    recs.append(dict(
        endpoint=ep, my_best=best,
        my_rmse=round(bd.rmse.mean(), 4), my_rmse_sd=round(bd.rmse.std(), 4),
        my_mae=round(bd.mae.mean(), 4),
        my_mae_iqr=round(bd.mae_over_iqr.mean(), 4),
        my_r2=round(bd.r2.mean(), 4), my_seeds=bd.seed.nunique(),
        my_rows=len(bd), my_n=int(bd.n.max()),
        my_hb=round(h.rmse.mean(), 4) if len(h) else np.nan,
        my_hb_sd=round(h.rmse.std(), 4) if len(h) > 1 else np.nan,
        my_hb_seeds=h.seed.nunique()))
mine = pd.DataFrame(recs)
cmp = jt.merge(mine, on="endpoint", how="outer")
cols = ["endpoint", "classical_best", "my_best", "classical_rmse", "my_rmse",
        "classical_rmse_sd", "my_rmse_sd", "classical_mae", "my_mae",
        "classical_mae_iqr", "my_mae_iqr", "classical_r2", "my_r2",
        "classical_seeds", "my_seeds", "my_rows", "n_classical", "my_n",
        "classical_rmse_heldback", "my_hb", "classical_rmse_heldback_sd",
        "my_hb_sd", "my_hb_seeds"]
cmp = cmp[[c for c in cols if c in cmp.columns]]
print("\n=== JOB2 classical side: theirs vs mine")
print(cmp.to_string(index=False))
cmp.to_csv(os.path.join(OUT, "A1_job2_classical_recheck.csv"), index=False)

for a, b in [("classical_rmse", "my_rmse"), ("classical_rmse_sd", "my_rmse_sd"),
             ("classical_mae", "my_mae"), ("classical_mae_iqr", "my_mae_iqr"),
             ("classical_r2", "my_r2"),
             ("classical_rmse_heldback", "my_hb"),
             ("classical_rmse_heldback_sd", "my_hb_sd")]:
    dd = (cmp[a] - cmp[b]).abs().max()
    print("maxabsdiff %-28s %.3e %s" % (a, dd, "OK" if dd < 5e-5 else "*** MISMATCH"))
print("best-arm agreement:", (cmp.classical_best == cmp.my_best).all())
print("seed-count agreement:", (cmp.classical_seeds == cmp.my_seeds).all())

# ------------------------------------------------------- re-derive GNN side
print("\n=== JOB2 GNN side (read from baseline/results/*_baseline.csv)")
grecs = []
for ep in jt.endpoint:
    p = os.path.join(R, "baseline", "results", "%s_baseline.csv" % ep)
    if not os.path.exists(p):
        grecs.append(dict(endpoint=ep, note="baseline csv missing"))
        continue
    b = pd.read_csv(p)
    b = b[(b["agg"] == "single") & (b.track == "leak_free") &
          (b.subset == "fluorinated")]
    bb = b.dropna(subset=["rmse"])
    m = bb.groupby("model").rmse.agg(["mean", "std", "size"])
    best = m["mean"].idxmin()
    bd = bb[bb.model == best]
    ctrl = bb[bb.model == "gnn"]
    grecs.append(dict(
        endpoint=ep, my_gnn_best=best,
        my_gnn_rmse=round(bd.rmse.mean(), 4),
        my_gnn_rmse_sd=round(bd.rmse.std(), 4),
        my_gnn_mae=round(bd.mae.mean(), 4),
        my_gnn_rows=len(bd),
        my_gnn_nseed=(bd.seed.nunique() if "seed" in bd.columns else -1),
        my_gnn_seedlist=(sorted(bd.seed.unique()) if "seed" in bd.columns else None),
        my_gnn_n=int(bd.n.max()),
        my_ctrl_rmse=round(ctrl.rmse.mean(), 4) if len(ctrl) else np.nan,
        my_ctrl_sd=round(ctrl.rmse.std(), 4) if len(ctrl) > 1 else np.nan,
        n_arms_considered=len(m)))
g = pd.DataFrame(grecs)
cg = jt[["endpoint", "gnn_best", "gnn_rmse", "gnn_rmse_sd", "gnn_mae",
         "gnn_seeds", "n_gnn", "control_gnn_rmse",
         "control_gnn_rmse_sd"]].merge(g, on="endpoint", how="outer")
print(cg.to_string(index=False))
cg.to_csv(os.path.join(OUT, "A1_job2_gnn_recheck.csv"), index=False)
print("\ncolumns of a baseline csv:")
print(pd.read_csv(os.path.join(R, "baseline", "results",
                               "ppb_rat_baseline.csv")).columns.tolist())

"""AUDIT 2: the 'win -> tie' flip claim, seed-set asymmetry, and whether the
claimed wins survive test-set resampling (not just seed spread)."""
import os, glob, numpy as np, pandas as pd

R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
C26 = os.path.join(R, "campaign26")
OUT = os.path.join(R, "audit27")
jt = pd.read_csv(os.path.join(C26, "JOB2_MULTISEED_TABLE.csv"))

print("=" * 78)
print("A. Did the classical NUMBER move, or only gain an error bar?")
print("=" * 78)
bt = pd.read_csv(os.path.join(R, "baseline", "BASELINE_TABLE.csv"))
print("BASELINE_TABLE columns:", bt.columns.tolist())
print(bt.head(3).to_string())
sel = bt[bt.endpoint.isin(jt.endpoint)]
if "tier" in bt.columns:
    print("\ntier values:", bt.tier.unique())
print("\n--- baseline rows for the 9 job2 endpoints")
keep = [c for c in ["endpoint", "tier", "best_family", "best_arm", "best_rmse",
                    "independent_best", "independent_rmse", "gnn_best",
                    "gnn_rmse", "n", "gap_pct", "verdict"] if c in bt.columns]
print(sel[keep].to_string(index=False))

print("\n" + "=" * 78)
print("B. Seed-set asymmetry: which seeds back each side of each comparison?")
print("=" * 78)
rows = []
for p in sorted(glob.glob(os.path.join(C26, "results", "*__classical.csv"))):
    rows.append(pd.read_csv(p))
CL = pd.concat(rows, ignore_index=True)
CL = CL[(CL.split_mode == "shipped") & (CL.track == "leak_free") &
        (CL.subset == "fluorinated")]
recs = []
for _, r in jt.iterrows():
    ep = r.endpoint
    c = CL[(CL.endpoint == ep) & (CL.model == r.classical_best) &
           (CL.seed.isin([42, 43, 44, 45, 46]))].dropna(subset=["rmse"])
    b = pd.read_csv(os.path.join(R, "baseline", "results", "%s_baseline.csv" % ep))
    b = b[(b["agg"] == "single") & (b.track == "leak_free") &
          (b.subset == "fluorinated")].dropna(subset=["rmse"])
    gb = b[b.model == r.gnn_best]
    gc = b[b.model == "gnn"]
    recs.append(dict(endpoint=ep,
                     classical_arm=r.classical_best,
                     classical_seeds=sorted(c.seed.unique()),
                     gnn_arm=r.gnn_best,
                     gnn_seeds=sorted(gb.seed.unique()),
                     control_seeds=sorted(gc.seed.unique()),
                     n_classical_arms_on_select=CL[(CL.endpoint == ep) &
                          (CL.seed.isin([42,43,44,45,46]))].dropna(subset=["rmse"]).model.nunique(),
                     n_gnn_arms=b.model.nunique(),
                     gnn_heldback_seeds="NONE (no select/held split on GNN side)"))
asym = pd.DataFrame(recs)
pd.set_option("display.width", 240); pd.set_option("display.max_columns", 40)
print(asym.to_string(index=False))
asym.to_csv(os.path.join(OUT, "A2_seed_asymmetry.csv"), index=False)

print("\n" + "=" * 78)
print("C. Do the claimed wins survive TEST-SET resampling, not just seed noise?")
print("=" * 78)
print("Paired bootstrap over test molecules, using the saved prediction vectors.")
# inventory the preds npz
for p in sorted(glob.glob(os.path.join(C26, "results", "*__classical_preds.npz")))[:2]:
    z = np.load(p, allow_pickle=True)
    print(os.path.basename(p), "keys:", list(z.keys())[:12])
    for k in list(z.keys())[:12]:
        try:
            print("   ", k, np.asarray(z[k]).shape, np.asarray(z[k]).dtype)
        except Exception as e:
            print("   ", k, "ERR", e)
for p in sorted(glob.glob(os.path.join(R, "baseline", "results", "*_preds*.npz")))[:3]:
    z = np.load(p, allow_pickle=True)
    print(os.path.basename(p), "keys:", list(z.keys())[:12])

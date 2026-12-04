"""AUDIT 7: (a) thyroid_in_vitro test-set size anomaly; (b) proof that the
held-back seeds were not selected on; (c) re-derive LOSO_TABLE_alltier and
CLUSTEROUT_TABLE_alltier."""
import os, sys, glob, numpy as np, pandas as pd
R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
C26 = os.path.join(R, "campaign26"); OUT = os.path.join(R, "audit27")
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60)

print("=" * 78)
print("A. thyroid_in_vitro: how many test rows did the baseline actually score?")
print("=" * 78)
z = np.load(os.path.join(R, "baseline", "results",
                         "thyroid_in_vitro_baseline_preds.npz"), allow_pickle=True)
print("npz keys:", list(z.keys()))
print("obs len:", len(z["obs"]), " smiles len:", len(z["smiles"]),
      " unique smiles:", len(set(map(str, z["smiles"]))))
print("duplicated smiles count:",
      len(z["smiles"]) - len(set(map(str, z["smiles"]))))
print("first 6 smiles:", [str(s) for s in z["smiles"][:6]])
print("obs first 6:", np.asarray(z["obs"], float)[:6])
print("is it the same 10 rows twice? ",
      [str(s) for s in z["smiles"][:10]] == [str(s) for s in z["smiles"][10:20]])
b = pd.read_csv(os.path.join(R, "baseline", "results", "thyroid_in_vitro_baseline.csv"))
print("\nbaseline csv n values for thyroid:")
print(b.groupby(["track", "subset"]).n.agg(["min", "max", "size"]).to_string())
bt = pd.read_csv(os.path.join(R, "baseline", "BASELINE_TABLE.csv"))
print("\nBASELINE_TABLE thyroid rows:")
print(bt[bt.endpoint == "thyroid_in_vitro"].to_string(index=False))

print("\n" + "=" * 78)
print("B. were the held-back seeds (47-49) used for selection?")
print("=" * 78)
rows = [pd.read_csv(p) for p in glob.glob(os.path.join(C26, "results", "*__classical.csv"))]
CL = pd.concat(rows, ignore_index=True)
sub = CL[(CL.split_mode == "shipped") & (CL.track == "leak_free") &
         (CL.subset == "fluorinated")].dropna(subset=["rmse"])
jt = pd.read_csv(os.path.join(C26, "JOB2_MULTISEED_TABLE.csv"))
rr = []
for ep, d in sub.groupby("endpoint"):
    sel = d[d.seed_group == "select"].groupby("model").rmse.mean()
    hb = d[d.seed_group == "held_back"].groupby("model").rmse.mean()
    allm = d.groupby("model").rmse.mean()
    chosen = jt[jt.endpoint == ep].classical_best.iloc[0]
    rr.append(dict(endpoint=ep, chosen=chosen,
                   argmin_select=sel.idxmin(), argmin_heldback=hb.idxmin(),
                   argmin_allseeds=allm.idxmin(),
                   chosen_is_select_argmin=(chosen == sel.idxmin()),
                   chosen_is_heldback_argmin=(chosen == hb.idxmin()),
                   heldback_rank_of_chosen=int(hb.rank().loc[chosen]),
                   n_arms=len(sel)))
h = pd.DataFrame(rr)
print(h.to_string(index=False))
print("\nchosen == select argmin on all %d endpoints: %s"
      % (len(h), h.chosen_is_select_argmin.all()))
print("endpoints where held-back would have chosen a DIFFERENT arm: %d of %d"
      % ((~h.chosen_is_heldback_argmin).sum(), len(h)))
print("  (that mismatch is the EXPECTED signature of not selecting on held-back)")
h.to_csv(os.path.join(OUT, "A7_heldback_independence.csv"), index=False)

print("\n" + "=" * 78)
print("C. re-derive LOSO_TABLE_alltier / CLUSTEROUT_TABLE_alltier")
print("=" * 78)
ALLR = [pd.read_csv(p) for p in
        glob.glob(os.path.join(C26, "results", "*__classical.csv")) +
        glob.glob(os.path.join(C26, "results", "*__gnn.csv"))]
A = pd.concat(ALLR, ignore_index=True)
for mode, fn in (("loso", "LOSO_TABLE_alltier.csv"),
                 ("cluster_out", "CLUSTEROUT_TABLE_alltier.csv")):
    tbl = pd.read_csv(os.path.join(C26, fn))
    s = A[(A.split_mode == mode) & (A.track == "leak_free") & (A.subset == "all")]
    out = []
    for (ep, par), d in s.groupby(["endpoint", "split_param"]):
        d = d.dropna(subset=["rmse"])
        g = d[d.tier == "GNN"]; c = d[d.tier == "independent"]
        rec = dict(endpoint=ep, split=par, my_n=int(d.n.max()))
        for tag, dd in (("gnn", g), ("cls", c)):
            if not len(dd):
                continue
            sel = dd[dd.seed_group == "select"]
            if not len(sel):
                continue
            m = sel.groupby("model").rmse.mean()
            bst = m.idxmin(); bd = sel[sel.model == bst]
            rec[tag + "_best"] = bst
            rec[tag + "_rmse"] = round(bd.rmse.mean(), 4)
            rec[tag + "_sd"] = round(bd.rmse.std(), 4) if len(bd) > 1 else 0.0
            rec[tag + "_mae_iqr"] = round(bd.mae_over_iqr.mean(), 4)
            rec[tag + "_r2"] = round(bd.r2.mean(), 4)
            rec[tag + "_seeds"] = bd.seed.nunique()
        ct = sel = d[(d.model == "gnn") & (d.seed_group == "select")]
        if len(ct):
            rec["ctrl_rmse"] = round(ct.rmse.mean(), 4)
            rec["ctrl_sd"] = round(ct.rmse.std(), 4) if len(ct) > 1 else 0.0
        out.append(rec)
    mine = pd.DataFrame(out)
    print("\n--- %s : their table (%d rows) vs mine (%d rows)"
          % (fn, len(tbl), len(mine)))
    print("THEIRS:")
    kc = [c for c in ["endpoint", "split", "n", "gnn_best", "gnn_best_rmse",
                      "gnn_best_rmse_sd", "gnn_best_mae_iqr", "gnn_best_r2",
                      "gnn_best_seeds", "classical_best", "classical_best_rmse",
                      "classical_best_rmse_sd", "classical_best_seeds",
                      "control_gnn_rmse", "control_gnn_rmse_sd", "winner",
                      "verdict"] if c in tbl.columns]
    print(tbl[kc].to_string(index=False))
    print("MINE:")
    print(mine.to_string(index=False))
    mine.to_csv(os.path.join(OUT, "A7_my_%s" % fn), index=False)

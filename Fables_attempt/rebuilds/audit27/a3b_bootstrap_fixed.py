"""AUDIT 3b: paired bootstrap over test molecules, using the SAME statistic the
tables report: mean over seeds of per-seed RMSE. (a3 accidentally bootstrapped
the RMSE of the seed-averaged prediction, which silently ensembles the GNN
seeds and is NOT what JOB2 reports.)"""
import os, sys, numpy as np, pandas as pd
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")
R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
C26 = os.path.join(R, "campaign26")
OUT = os.path.join(R, "audit27")
sys.path.insert(0, os.path.join(R, "lib"))
import evaluate as EV

jt = pd.read_csv(os.path.join(C26, "JOB2_MULTISEED_TABLE.csv"))
rng = np.random.RandomState(20261204)
NB = 4000
recs = []
for _, r in jt.iterrows():
    ep = r.endpoint
    zc = np.load(os.path.join(C26, "results",
                 "%s__shipped__shipped__classical_preds.npz" % ep), allow_pickle=True)
    zg = np.load(os.path.join(R, "baseline", "results",
                 "%s_baseline_preds.npz" % ep), allow_pickle=True)
    sc = [str(s) for s in zc["smiles"]]
    sg = [str(s) for s in zg["smiles"]]
    idx = {s: i for i, s in enumerate(sg)}
    perm = np.array([idx[s] for s in sc])
    nF = np.array([EV.n_fluorine(x) for x in sc])
    m = (~np.asarray(zc["leaked"], bool)) & (nF > 0)
    sel = np.where(m)[0]
    O = np.asarray(zc["obs"], float)[sel]
    ck = sorted(k for k in zc.keys() if k.startswith(r.classical_best + "|seed")
                and int(k.split("seed")[1]) in (42, 43, 44, 45, 46))
    gk = sorted(k for k in zg.keys() if k.startswith(r.gnn_best + "|seed")
                and "ensemble" not in k)
    Ec = np.array([(O - np.asarray(zc[k], float)[sel]) ** 2 for k in ck])   # (S,n)
    Eg = np.array([(O - np.asarray(zg[k], float)[perm][sel]) ** 2 for k in gk])
    n = len(O)
    stat_c = np.sqrt(Ec.mean(1)).mean()
    stat_g = np.sqrt(Eg.mean(1)).mean()
    d = np.empty(NB)
    for i in range(NB):
        b = rng.randint(0, n, n)
        d[i] = np.sqrt(Ec[:, b].mean(1)).mean() - np.sqrt(Eg[:, b].mean(1)).mean()
    gap = stat_c - stat_g                     # >0 => GNN better
    lo, hi = np.percentile(d, [2.5, 97.5])
    frac_flip = float((np.sign(d) != np.sign(gap)).mean())
    recs.append(dict(endpoint=ep, n=n, seeds_c=len(ck), seeds_g=len(gk),
                     my_classical_rmse=round(float(stat_c), 4),
                     tbl_classical_rmse=r.classical_rmse,
                     my_gnn_rmse=round(float(stat_g), 4), tbl_gnn_rmse=r.gnn_rmse,
                     tbl_winner=r.winner_now, tbl_verdict=r.verdict_now,
                     tbl_gap=round(abs(r.classical_rmse - r.gnn_rmse), 4),
                     tbl_gap_vs_pooled_sd=r.gap_vs_pooled_sd,
                     my_gap=round(float(gap), 4),
                     boot_ci_lo=round(float(lo), 4), boot_ci_hi=round(float(hi), 4),
                     boot_p=round(float(2 * min(frac_flip, 1 - frac_flip)), 4),
                     ci_excludes_zero=bool(lo > 0 or hi < 0),
                     bootstrap_sd=round(float(d.std()), 4),
                     seed_pooled_sd=round(float(np.sqrt(r.classical_rmse_sd**2
                                                       + r.gnn_rmse_sd**2)), 4)))
t = pd.DataFrame(recs)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 50)
print("=== RMSE re-derivation from raw prediction vectors (must match table)")
print(t[["endpoint", "n", "seeds_c", "seeds_g", "my_classical_rmse",
         "tbl_classical_rmse", "my_gnn_rmse", "tbl_gnn_rmse"]].to_string(index=False))
print("max |my - tbl| classical: %.2e   gnn: %.2e"
      % ((t.my_classical_rmse - t.tbl_classical_rmse).abs().max(),
         (t.my_gnn_rmse - t.tbl_gnn_rmse).abs().max()))
print("\n=== seed spread vs TEST-SET spread for the same gap")
print(t[["endpoint", "n", "tbl_winner", "tbl_verdict", "tbl_gap",
         "seed_pooled_sd", "bootstrap_sd", "tbl_gap_vs_pooled_sd",
         "boot_ci_lo", "boot_ci_hi", "boot_p", "ci_excludes_zero"]].to_string(index=False))
t["gap_vs_bootstrap_sd"] = (t.tbl_gap / t.bootstrap_sd).round(2)
t["sd_ratio_test_over_seed"] = (t.bootstrap_sd / t.seed_pooled_sd).round(1)
print("\n=== the headline: how big is test-set noise vs the seed noise they used?")
print(t[["endpoint", "n", "tbl_verdict", "tbl_gap_vs_pooled_sd",
         "gap_vs_bootstrap_sd", "sd_ratio_test_over_seed"]].to_string(index=False))
t.to_csv(os.path.join(OUT, "A3b_bootstrap_job2_fixed.csv"), index=False)

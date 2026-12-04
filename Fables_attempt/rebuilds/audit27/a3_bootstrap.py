"""AUDIT 3: (a) are classical and GNN sides of JOB2 scored on IDENTICAL rows?
(b) paired bootstrap over test molecules -- does each claimed win survive
test-set sampling noise, not just seed noise?"""
import os, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
C26 = os.path.join(R, "campaign26")
OUT = os.path.join(R, "audit27")
jt = pd.read_csv(os.path.join(C26, "JOB2_MULTISEED_TABLE.csv"))
import sys
sys.path.insert(0, os.path.join(R, "lib"))
import evaluate as EV

rng = np.random.RandomState(20261204)
NB = 4000
recs = []
for _, r in jt.iterrows():
    ep = r.endpoint
    pc = os.path.join(C26, "results", "%s__shipped__shipped__classical_preds.npz" % ep)
    pg = os.path.join(R, "baseline", "results", "%s_baseline_preds.npz" % ep)
    if not (os.path.exists(pc) and os.path.exists(pg)):
        recs.append(dict(endpoint=ep, note="preds missing"))
        continue
    zc = np.load(pc, allow_pickle=True)
    zg = np.load(pg, allow_pickle=True)
    sc = [str(s) for s in zc["smiles"]]
    sg = [str(s) for s in zg["smiles"]]
    same_order = (len(sc) == len(sg)) and all(a == b for a, b in zip(sc, sg))
    same_set = sorted(sc) == sorted(sg)
    # fluorinated + leak_free mask, computed independently on each file
    def mask(z, s):
        nF = np.array([EV.n_fluorine(x) for x in s])
        return (~np.asarray(z["leaked"], bool)) & (nF > 0)
    mc, mg = mask(zc, sc), mask(zg, sg)
    # arms
    ck = [k for k in zc.keys() if k.startswith(r.classical_best + "|seed")]
    gk = [k for k in zg.keys() if k.startswith(r.gnn_best + "|seed")]
    ck = [k for k in ck if int(k.split("seed")[1]) in (42, 43, 44, 45, 46)]
    obs_c, obs_g = np.asarray(zc["obs"], float), np.asarray(zg["obs"], float)

    rec = dict(endpoint=ep, n_c=int(mc.sum()), n_g=int(mg.sum()),
               rows_same_order=same_order, rows_same_set=same_set,
               classical_arm=r.classical_best, gnn_arm=r.gnn_best,
               c_seedkeys=len(ck), g_seedkeys=len(gk))
    # recompute reported RMSEs straight from the prediction vectors
    rc = np.mean([np.sqrt(np.mean((obs_c[mc] - np.asarray(zc[k], float)[mc])**2))
                  for k in ck])
    rg = np.mean([np.sqrt(np.mean((obs_g[mg] - np.asarray(zg[k], float)[mg])**2))
                  for k in gk])
    rec.update(my_classical_rmse=round(float(rc), 4),
               tbl_classical_rmse=r.classical_rmse,
               my_gnn_rmse=round(float(rg), 4), tbl_gnn_rmse=r.gnn_rmse)

    if same_set:
        # align GNN onto classical row order, then paired bootstrap
        idx = {s: i for i, s in enumerate(sg)}
        perm = np.array([idx[s] for s in sc])
        assert np.allclose(obs_g[perm], obs_c, equal_nan=True) or \
               np.nanmax(np.abs(obs_g[perm] - obs_c)) < 1e-9, "obs disagree"
        sel = np.where(mc)[0]
        # seed-mean prediction per molecule for each side
        Pc = np.mean([np.asarray(zc[k], float) for k in ck], axis=0)[sel]
        Pg = np.mean([np.asarray(zg[k], float)[perm] for k in gk], axis=0)[sel]
        O = obs_c[sel]
        ec, eg = (O - Pc) ** 2, (O - Pg) ** 2
        n = len(O)
        d = np.empty(NB)
        for i in range(NB):
            b = rng.randint(0, n, n)
            d[i] = np.sqrt(ec[b].mean()) - np.sqrt(eg[b].mean())
        obs_gap = np.sqrt(ec.mean()) - np.sqrt(eg.mean())   # >0 => GNN better
        lo, hi = np.percentile(d, [2.5, 97.5])
        p_sign_flip = float((d * np.sign(obs_gap) <= 0).mean())
        rec.update(boot_gap_classical_minus_gnn=round(float(obs_gap), 4),
                   boot_ci_lo=round(float(lo), 4), boot_ci_hi=round(float(hi), 4),
                   boot_p_two_sided=round(2 * min(p_sign_flip, 1 - p_sign_flip), 4),
                   boot_ci_excludes_zero=bool(lo > 0 or hi < 0))
    rec.update(tbl_winner_now=r.winner_now, tbl_verdict=r.verdict_now,
               tbl_gap_vs_pooled_sd=r.gap_vs_pooled_sd)
    recs.append(rec)

t = pd.DataFrame(recs)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 50)
print("=== A. like-for-like row check + RMSE re-derivation from prediction vectors")
print(t[["endpoint", "n_c", "n_g", "rows_same_order", "rows_same_set",
         "c_seedkeys", "g_seedkeys", "my_classical_rmse", "tbl_classical_rmse",
         "my_gnn_rmse", "tbl_gnn_rmse"]].to_string(index=False))
print("\n=== B. paired bootstrap over test molecules (positive gap = GNN better)")
print(t[["endpoint", "n_c", "tbl_winner_now", "tbl_verdict",
         "tbl_gap_vs_pooled_sd", "boot_gap_classical_minus_gnn",
         "boot_ci_lo", "boot_ci_hi", "boot_p_two_sided",
         "boot_ci_excludes_zero"]].to_string(index=False))
t.to_csv(os.path.join(OUT, "A3_bootstrap_job2.csv"), index=False)

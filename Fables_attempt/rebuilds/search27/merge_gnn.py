"""Fold round 25's GNN arm matrix into the search-27 Stage-1 screen.

rebuilds/results/GNN_ALL.csv already holds 14 graph / transfer-learning arms x
14 endpoints on this same shipped split at 3 seeds each. Re-running them at ONE
seed would be weaker evidence than what is on disk, so they are READ, not
re-run. Two things are added here that GNN_ALL.csv does not carry:

  mae_over_iqr   computed from the observed values in the matching
                 results/<endpoint>_gnn*_preds.npz, so MAE is readable on a
                 narrow-range target
  track          round 25's gnn_run.py dropped exact-SMILES train/test
                 duplicates from TEST before scoring, so these rows are
                 labelled `leak_free_exact`. That is NOT the same filter as
                 search 27's InChIKey leak mask: InChIKey catches the same
                 molecule written two ways and exact matching does not (on
                 acute_oral_ld50, 155 vs 189 duplicates). The label keeps the
                 difference visible instead of pretending the two are one
                 track.

Nothing is written outside search27/.
"""
import os
import sys
import glob

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib27 as L
import numpy as np
import pandas as pd
import evaluate as EV

R25 = os.path.join(L.ROOT, "results")


def iqr_table():
    """Observed IQR per (endpoint, subset) from round 25's own prediction files."""
    rows = []
    for p in sorted(glob.glob(os.path.join(R25, "*_gnn_preds.npz"))):
        key = os.path.basename(p)[:-len("_gnn_preds.npz")]
        z = np.load(p, allow_pickle=True)
        obs = np.asarray(z["obs"], float)
        smi = [str(s) for s in z["smiles"]]
        nF = np.array([EV.n_fluorine(s) for s in smi])
        r4 = np.array([(EV.longest_pf_run(s) >= 4) if nF[i] else False
                       for i, s in enumerate(smi)])
        for tag, m in (("all", np.ones(len(obs), bool)), ("fluorinated", nF > 0),
                       ("non-fluorinated", nF == 0), ("run>=4 (PFAS)", r4)):
            if m.sum() < 4:
                continue
            rows.append(dict(endpoint=key, subset=tag, obs_iqr=L.iqr(obs[m]),
                             obs_sd=float(obs[m].std()), iqr_source=os.path.basename(p)))
    return pd.DataFrame(rows)


def main():
    src = os.path.join(R25, "GNN_ALL.csv")
    g = pd.read_csv(src)
    q = iqr_table()
    g = g.merge(q, on=["endpoint", "subset"], how="left")
    g["mae_over_iqr"] = g.mae / g.obs_iqr
    g["track"] = "leak_free_exact"
    g["feature_set"] = "graph"
    g["stage"] = 1
    g["seed_group"] = "select"
    g["n_seeds"] = 3
    g["split_mode"] = "shipped"
    g["source"] = "round25 results/GNN_ALL.csv (3 seeds, averaged predictions)"
    g["source_file"] = "results/GNN_ALL.csv"
    out = os.path.join(L.RES, "GNN_SCREEN_round25.csv")
    g.to_csv(out, index=False)
    print("wrote %s (%d rows, %d arms, %d endpoints)"
          % (out, len(g), g.model.nunique(), g.endpoint.nunique()))
    print(q.to_string(index=False))


if __name__ == "__main__":
    main()

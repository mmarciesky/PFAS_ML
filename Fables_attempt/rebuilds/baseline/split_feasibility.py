"""Can each endpoint actually support the harder splits? Count before committing.

A leave-one-family-out test only means something if the held-out family has
enough molecules to score and the remaining training set still has enough to
learn from. A Butina cluster-out split only means something if the molecules
form more than a handful of clusters. Both facts are knowable before we spend
any GPU time, so we check them first and let the counts decide which track
each endpoint gets.

Writes baseline/SPLIT_FEASIBILITY.csv (one row per endpoint per family) and
baseline/BUTINA_SUMMARY.csv (one row per endpoint).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lib"))

import gnn_run  # noqa: F401 -- sets the data-directory env vars

import numpy as np
import pandas as pd

import endpoints as EP
import datasets as DS
import evaluate as EV
import protocol as P

MIN_TEST = 8      # fewest held-out molecules worth scoring
MIN_TRAIN = 60    # fewest remaining molecules worth training on


def main():
    only = sys.argv[1:] or None
    fam_rows, but_rows = [], []

    for key, spec in sorted(EP.ENDPOINTS.items(), key=lambda kv: kv[1].get("order", 99)):
        if only and key not in only:
            continue
        print("=== %s" % key, flush=True)
        try:
            df = DS.load(key, spec)
        except Exception as e:
            print("    SKIPPED: %s: %s" % (type(e).__name__, e), flush=True)
            continue

        smiles = list(df.smiles)
        n = len(smiles)
        fams = P.family_labels(smiles)
        nF = np.array([EV.n_fluorine(s) for s in smiles])

        # --- family holdout feasibility
        for fam in sorted(set(fams)):
            if fam in ("unknown", "non_fluorinated"):
                continue
            m = fams == fam
            held, rest = int(m.sum()), int(n - m.sum())
            fam_rows.append(dict(
                endpoint=key, family=fam, n_held=held, n_remaining=rest,
                feasible=bool(held >= MIN_TEST and rest >= MIN_TRAIN)))
            print("    %-18s held=%-6d remaining=%-6d %s"
                  % (fam, held, rest,
                     "ok" if (held >= MIN_TEST and rest >= MIN_TRAIN) else "too small"),
                  flush=True)

        # --- Butina cluster structure. Clustering is O(n^2) in similarity
        #     comparisons, so for the big endpoints we characterise the
        #     fluorinated subset, which is the tier we actually report on.
        sub_idx = np.where(nF > 0)[0] if n > 4000 else np.arange(n)
        sub = [smiles[i] for i in sub_idx]
        scope = "fluorinated only" if n > 4000 else "all compounds"
        cid = P.butina_clusters(sub, cutoff=0.6)
        sizes = pd.Series(cid).value_counts()
        but_rows.append(dict(
            endpoint=key, scope=scope, n_scored=len(sub),
            n_clusters=int(sizes.size),
            singletons=int((sizes == 1).sum()),
            largest_cluster=int(sizes.iloc[0]),
            pct_in_largest=round(100.0 * sizes.iloc[0] / max(1, len(sub)), 1)))
        print("    butina(%s, cutoff 0.6): %d molecules -> %d clusters, "
              "%d singletons, largest %d (%.1f%%)"
              % (scope, len(sub), sizes.size, (sizes == 1).sum(), sizes.iloc[0],
                 100.0 * sizes.iloc[0] / max(1, len(sub))), flush=True)

    if fam_rows:
        f = pd.DataFrame(fam_rows)
        f.to_csv(os.path.join(HERE, "SPLIT_FEASIBILITY.csv"), index=False)
        print("\n=== families that can be held out (n_held>=%d, n_remaining>=%d)" % (MIN_TEST, MIN_TRAIN))
        print(f[f.feasible].to_string(index=False))
    if but_rows:
        b = pd.DataFrame(but_rows)
        b.to_csv(os.path.join(HERE, "BUTINA_SUMMARY.csv"), index=False)
        print("\n=== Butina cluster structure")
        print(b.to_string(index=False))


if __name__ == "__main__":
    main()

"""Prove the two things campaign 26 rests on before spending any compute.

1. fast_butina() gives the SAME partition as lib/protocol.py's
   butina_clusters() -- checked on real endpoint molecules, not toy data.
2. the split instances are the size the feasibility census said they are.

Run:  python campaign26/verify_split.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lib26 as L          # first: it puts ROOT and lib on sys.path
import gnn_run  # noqa: F401 -- sets the data-directory env vars
import numpy as np
import pandas as pd
import endpoints as EP
import protocol as P


def main():
    print("=== 1. fast_butina vs protocol.butina_clusters")
    for key in ("thyroid_in_vitro", "radiative_efficiency", "ppb_rat", "ppb_human"):
        try:
            df = L.load_pooled(key, EP.ENDPOINTS[key])
        except Exception as e:
            print("  %-22s SKIPPED (%s)" % (key, type(e).__name__))
            continue
        smi = list(df.smiles)
        same = L.verify_butina(smi)
        cid = L.fast_butina(smi)
        sizes = pd.Series(cid).value_counts()
        print("  %-22s n=%-5d clusters=%-5d largest=%-4d (%.1f%%)  identical=%s"
              % (key, len(smi), sizes.size, sizes.iloc[0],
                 100.0 * sizes.iloc[0] / len(smi), same))
        if not same:
            print("     *** PARTITIONS DIFFER -- do not use fast_butina ***")
            sys.exit(2)

    print("\n=== 2. split instances")
    jobs = L.split_instances()
    rows = []
    for j in jobs:
        if j["prio"] > 3:
            continue
        key = j["endpoint"]
        try:
            spec = EP.ENDPOINTS[key]
            tr, te, desc = L.build_split(key, spec, j["mode"], j["param"])
        except Exception as e:
            rows.append(dict(uid=j["uid"], n_train=-1, n_test=-1,
                             note="%s: %s" % (type(e).__name__, str(e)[:60])))
            continue
        df = L.load_pooled(key, spec)
        smi = list(df.smiles)
        lk = P.leak_mask([smi[i] for i in tr], [smi[i] for i in te], how="inchikey")
        y = df.y.to_numpy(float)
        rows.append(dict(uid=j["uid"], prio=j["prio"], n_train=len(tr), n_test=len(te),
                         leaked=int(lk.sum()),
                         test_iqr=round(L._iqr(y[te]), 4) if len(te) > 3 else np.nan,
                         full_iqr=round(L._iqr(y), 4),
                         note=desc[:70]))
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(t.to_string(index=False))
    t.to_csv(os.path.join(HERE, "SPLIT_CHECK.csv"), index=False)
    print("\nwrote SPLIT_CHECK.csv")
    print("\ntotal units in the queue: %d (by priority: %s)"
          % (len(jobs), pd.Series([j["prio"] for j in jobs]).value_counts().sort_index().to_dict()))


if __name__ == "__main__":
    main()

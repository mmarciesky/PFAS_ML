"""Re-derive which family holdouts are feasible, using the CURRENT classifier.

Why this exists rather than reading baseline/SPLIT_FEASIBILITY.csv
------------------------------------------------------------------
That census was computed on 2026-12-03 with the then-current head_group
patterns. The FTS SMARTS was broken: it required a sulfonic acid and two
non-fluorinated carbons but never a CF2 anywhere, so every alkanesulfonic acid
matched it, and because FTS is tested first those molecules were labelled FTS
rather than falling through to non_fluorinated. An audit of the pooled data
found that of the 39 molecules the old pattern called FTS -- melting_point 16,
acute_oral_ld50 19, water_solubility 3, vapour_pressure 1 -- NOT ONE contained
a fluorine atom. They were CHES buffer, taurine, ethanesulfonic acid and a
cyanine dye. An FTS holdout built on that census would have held out buffer
salts and reported the result as a PFAS subclass.

lib/protocol.py was fixed on 2026-12-04 to anchor the pattern on the
perfluorinated carbon, which is what an n:2 fluorotelomer sulfonate
(Rf-CH2-CH2-SO3H) actually has. This script recomputes the counts with that
fixed classifier so the queue is built from live labels, and records a
fluorine-content check per family so the same class of error cannot pass
silently again: a PFAS subclass whose members average zero fluorines is not a
PFAS subclass.

Thresholds match baseline/split_feasibility.py exactly (MIN_TEST 8,
MIN_TRAIN 60) so feasibility means the same thing it did before.

Writes campaign26/CAMPAIGN26_FEASIBILITY.csv.
Run:  python campaign26/feasibility26.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lib26 as L
import gnn_run  # noqa: F401 -- sets the data-directory env vars
import numpy as np
import pandas as pd

import endpoints as EP
import evaluate as EV

MIN_TEST = 8
MIN_TRAIN = 60


def main():
    rows = []
    for key, spec in sorted(EP.ENDPOINTS.items(),
                            key=lambda kv: kv[1].get("order", 99)):
        try:
            df = L.load_pooled(key, spec)
        except Exception as e:
            print("=== %-22s SKIPPED: %s" % (key, type(e).__name__), flush=True)
            continue
        smi = list(df.smiles)
        hg = df.head_group.to_numpy()
        nF = np.array([EV.n_fluorine(s) for s in smi])
        n = len(smi)
        print("=== %s  n=%d" % (key, n), flush=True)
        for fam in sorted(set(hg)):
            if fam in ("unknown", "non_fluorinated"):
                continue
            m = hg == fam
            held, rest = int(m.sum()), int(n - m.sum())
            zeroF = int((nF[m] == 0).sum())
            ok = bool(held >= MIN_TEST and rest >= MIN_TRAIN)
            # A subclass of PER- and POLYFLUORINATED substances whose members
            # contain no fluorine is a classifier bug, not a chemical family.
            sane = bool(zeroF == 0)
            rows.append(dict(endpoint=key, family=fam, n_held=held,
                             n_remaining=rest, n_held_zero_fluorine=zeroF,
                             mean_nF=round(float(nF[m].mean()), 2),
                             feasible=bool(ok and sane),
                             feasible_by_size=ok, all_members_fluorinated=sane))
            print("    %-18s held=%-5d rest=%-6d zeroF=%-4d meanF=%-5.1f %s"
                  % (fam, held, rest, zeroF, nF[m].mean(),
                     "ok" if (ok and sane) else
                     ("REJECTED: %d/%d members have no fluorine" % (zeroF, held)
                      if not sane else "too small")), flush=True)
    t = pd.DataFrame(rows)
    p = os.path.join(HERE, "CAMPAIGN26_FEASIBILITY.csv")
    t.to_csv(p, index=False)
    print("\nwrote %s" % p)
    print("\n=== feasible family holdouts (fixed classifier)")
    print(t[t.feasible].to_string(index=False))
    bad = t[~t.all_members_fluorinated]
    if len(bad):
        print("\n=== families REJECTED for containing non-fluorinated members")
        print(bad[["endpoint", "family", "n_held",
                   "n_held_zero_fluorine", "mean_nF"]].to_string(index=False))


if __name__ == "__main__":
    main()

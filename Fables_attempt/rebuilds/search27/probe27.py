"""Pre-flight: does the round-25 DFT feature cache HIT for the rows search 27 uses?

The DFT block costs an XGBoost per-bond BDE pass over every molecule, which is
the single most expensive step in the project. featcache keys on the sha256 of
the SMILES list, so it only hits if search 27 assembles exactly the same rows
round 25 did. This script answers that WITHOUT computing anything, so a miss is
discovered in seconds rather than after an hour of silent recomputation.
"""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib27 as L
import featcache
import pandas as pd

rows = []
for k in L.KEYS:
    try:
        tr, te, origin = L.load_split(k)
    except NotImplementedError as e:
        rows.append(dict(endpoint=k, status="DATA UNAVAILABLE", note=str(e)[:60]))
        continue
    except Exception as e:
        rows.append(dict(endpoint=k, status="LOAD FAILED",
                         note="%s: %s" % (type(e).__name__, e)))
        continue
    d = dict(endpoint=k, n_train=len(tr), n_test=len(te), split_origin=origin)
    for side, smi in (("train", list(tr.smiles)), ("test", list(te.smiles))):
        p = os.path.join(featcache.CACHE, "%s_%s_%s.parquet"
                         % (k, side, featcache._key(smi)))
        d["dft_%s_cached" % side] = os.path.exists(p)
        d["dft_%s_path" % side] = os.path.basename(p)
    rows.append(d)

t = pd.DataFrame(rows)
print("lightgbm available:", L.HAVE_LGBM, " catboost available:", L.HAVE_CAT)
print(t.to_string(index=False))
t.to_csv(os.path.join(L.RES, "PREFLIGHT.csv"), index=False)

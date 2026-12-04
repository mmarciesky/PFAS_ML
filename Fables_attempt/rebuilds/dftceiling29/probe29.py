"""Pre-flight: for every endpoint, can the arms be built, do the caches hit,
and are the rows identical across arms? Fits nothing. Run this first."""
import os
import sys
import time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib29 as L
import pandas as pd

only = sys.argv[1:] or L.KEYS
rows = []
for key in only:
    try:
        t0 = time.time()
        ref = None
        for arm in ("asis", "dft", "dft_bde", "logkaw"):
            Xtr, Xte, ytr, yte, str_, ste, meta = L.arm_matrix(key, arm)
            if ref is None:
                ref = meta
            same = (meta["sha_train_smiles"] == ref["sha_train_smiles"]
                    and meta["sha_test_smiles"] == ref["sha_test_smiles"]
                    and meta["sha_ok"] == ref["sha_ok"])
            rows.append(dict(endpoint=key, arm=arm, n_train=len(ytr),
                             n_test=len(yte), n_feats=meta["n_feats"],
                             n_dft=meta["n_dft_cols"], rows_identical=same,
                             sha_train=meta["sha_train_smiles"],
                             sha_test=meta["sha_test_smiles"],
                             split_origin=meta["split_origin"]))
        print("%-22s ok  %.0fs  train=%d test=%d  feats asis->dft_bde" % (
            key, time.time() - t0, rows[-1]["n_train"], rows[-1]["n_test"]),
            flush=True)
    except NotImplementedError as e:
        print("%-22s DATA NOT AVAILABLE: %s" % (key, str(e)[:80]), flush=True)
    except Exception as e:
        import traceback
        print("%-22s FAILED %s: %s" % (key, type(e).__name__, e), flush=True)
        traceback.print_exc()
T = pd.DataFrame(rows)
T.to_csv(os.path.join(L.RES, "..", "PROBE29.csv"), index=False)
print(T.to_string(index=False))
print("\nrows identical across arms everywhere:", bool(T.rows_identical.all()))

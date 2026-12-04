"""Search 27 Stage 1: the cheap WIDE screen. Classical / feature-set axis.

One split (the shipped one), ONE model seed (42), reduced tree and iteration
budgets, early stopping on. The point is a RANKING, not a final number; Stage 2
re-runs the survivors properly at ten seeds. Nothing is ever selected on the
held-back seeds, and Stage 1 never touches them at all.

The grid is feature_set x model, for each endpoint:

  feature sets   morgan | morgan_d8 | rich | morgan_dft | morgan_d8_dft
                 | rich_dft | dft                      (lib27.FEATURE_SETS)
  models         ridge enet svr rf et hgb xgb (+lgbm/cat if importable)
                 plus `stack`, an NNLS stack over the zoo's out-of-fold
                 predictions, on three feature sets only (the two controls and
                 rich_dft) because a stack costs ~4x a single fit.

Every row carries MAE, MAE/IQR, RMSE and R2 on all / fluorinated /
non-fluorinated / run>=4 subsets, for both the as_shipped and leak_free tracks.

Usage
-----
    python search27/stage1.py --endpoint ppb_rat
    python search27/stage1.py --worker 0 --nworkers 2
"""
import os
import sys
import json
import time
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib27 as L
import numpy as np
import pandas as pd
import protocol as P

SEED = L.SELECT[0]                     # 42; a selection seed, never a held-back one
STACK_SETS = ("morgan_d8", "rich", "rich_dft")


def run_endpoint(key, budget="screen", force=False, featuresets=None):
    out_csv = os.path.join(L.RES, "%s__stage1.csv" % key)
    if os.path.exists(out_csv) and not force:
        print("-- skip %s (done)" % key, flush=True)
        return
    fss = featuresets or list(L.FEATURE_SETS)
    frames, store, t00 = [], {}, time.time()
    for fs in fss:
        t0 = time.time()
        try:
            Xtr, Xte, ytr, yte, smi_tr, smi_te, cols, meta = L.matrices(key, fs)
        except Exception as e:
            print("   %s / %s: FEATURISE FAILED %s: %s"
                  % (key, fs, type(e).__name__, e), flush=True)
            continue
        # 20, not best_models' 30, so thyroid_in_vitro (29 train / 10 test) is
        # SCREENED rather than silently dropped. Its numbers are not
        # interpretable at that size and the summary says so; the alternative
        # was an endpoint missing from the table with no reason given.
        if len(yte) < 5 or len(ytr) < 20:
            print("   %s: too small (train=%d test=%d)" % (key, len(ytr), len(yte)),
                  flush=True)
            return
        leaked = P.leak_mask(smi_tr, smi_te, how="inchikey")
        z = L.zoo(len(ytr), seed=SEED, budget=budget)
        print("== %s / %-14s train=%d test=%d feats=%d leaked=%d iqr=%.4f"
              % (key, fs, len(ytr), len(yte), Xtr.shape[1], int(leaked.sum()),
                 L.iqr(yte)), flush=True)
        names = list(z)
        for nm in names:
            ts = time.time()
            try:
                p = L.fit_predict(nm, z[nm], Xtr, ytr, Xte, seed=SEED)
            except Exception as e:
                print("     [%s] failed: %s" % (nm, e), flush=True)
                continue
            lab = "%s|%s" % (fs, nm)
            frames.append(L.score26(yte, p, smi_te, leaked, label=lab,
                                    extra=dict(stage=1, feature_set=fs, model=nm,
                                               seed=SEED, seed_group="select",
                                               n_feats=Xtr.shape[1],
                                               budget=budget,
                                               secs=round(time.time() - ts, 1))))
            store[lab] = np.asarray(p, float)
            print("     %-6s %.1fs" % (nm, time.time() - ts), flush=True)
        if fs in STACK_SETS:
            ts = time.time()
            try:
                # A Stage-1 stack costs ~4x a single fit per member, so the
                # screen stacks a cheap four: one linear, one bagged, two
                # boosted. Stage 2 stacks the whole zoo.
                blend, full, w, oof_rmse, blend_oof = L.stack(
                    Xtr, ytr, Xte, seed=SEED, folds=3, budget=budget,
                    names=["ridge", "et", "hgb", "xgb"])
                lab = "%s|stack" % fs
                frames.append(L.score26(
                    yte, blend, smi_te, leaked, label=lab,
                    extra=dict(stage=1, feature_set=fs, model="stack", seed=SEED,
                               seed_group="select", n_feats=Xtr.shape[1],
                               budget=budget, secs=round(time.time() - ts, 1),
                               stack_weights=json.dumps({k: float(v)
                                                         for k, v in w.items()}),
                               stack_oof_rmse=round(blend_oof, 5))))
                store[lab] = np.asarray(blend, float)
                print("     stack  %.1fs  w=%s oof=%.4f"
                      % (time.time() - ts, w, blend_oof), flush=True)
            except Exception as e:
                print("     [stack] failed: %s: %s" % (type(e).__name__, e), flush=True)
        print("   %s / %s done in %.0fs" % (key, fs, time.time() - t0), flush=True)

    if not frames:
        print("-- %s: nothing scored" % key, flush=True)
        return
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "endpoint", key)
    out["split_mode"] = "shipped"
    out["split_origin"] = meta["split_origin"]
    out["unit"] = L.EP.ENDPOINTS[key].get("unit")
    out["lgbm_available"] = L.HAVE_LGBM
    out["catboost_available"] = L.HAVE_CAT
    out["total_secs"] = round(time.time() - t00, 1)
    out.to_csv(out_csv, index=False)
    np.savez(os.path.join(L.RES, "%s__stage1_preds.npz" % key),
             obs=yte, smiles=np.array(smi_te, dtype=object), leaked=leaked,
             **store)
    print("   wrote %s (%.0fs)" % (os.path.basename(out_csv), time.time() - t00),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--budget", default="screen")
    ap.add_argument("--featuresets", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    fss = a.featuresets.split(",") if a.featuresets else None
    # cheapest endpoint first, so an interrupted screen has covered breadth
    keys = [a.endpoint] if a.endpoint else L.KEYS
    if not a.endpoint:
        cost = {}
        for k in keys:
            try:
                tr, te, _ = L.load_split(k)
                cost[k] = len(tr)
            except Exception:
                cost[k] = 10 ** 9
        keys = sorted(keys, key=lambda k: cost[k])
        keys = [k for i, k in enumerate(keys) if i % a.nworkers == a.worker]
    print("stage1 worker %d/%d: %s" % (a.worker, a.nworkers, ", ".join(keys)),
          flush=True)
    for k in keys:
        try:
            run_endpoint(k, budget=a.budget, force=a.force, featuresets=fss)
        except NotImplementedError as e:
            print("-- %s: DATA NOT AVAILABLE -- %s" % (k, str(e)[:100]), flush=True)
        except Exception as e:
            import traceback
            print("-- %s FAILED %s: %s" % (k, type(e).__name__, e), flush=True)
            traceback.print_exc()
    print("stage1 worker %d finished" % a.worker, flush=True)


if __name__ == "__main__":
    main()

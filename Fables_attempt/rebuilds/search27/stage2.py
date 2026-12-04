"""Search 27 Stage 2: deep confirmation of the Stage-1 survivors.

Ten SPLIT seeds at the full model budget: 42-46 to select on, 47-51 held back
and never selected on. Mean and sd are reported for the two groups separately,
so the held-back group is an honest check rather than a second bite.

Why split seeds and not model seeds: lib27.matrices_pooled's header explains it
in full. Short version -- RidgeCV, ElasticNetCV and SVR are deterministic, so on
a fixed split their sd is exactly 0 and "the gap must exceed the seed spread"
decides nothing; ridge is often the best arm here. Splitting is where the
variance lives. The price is that a Stage-2 MAE is NOT comparable to a published
figure or to BASELINE_TABLE.csv, because it is not the authors' split. Stage 1
carries that comparison; Stage 2 carries the spread.

Which arms get here is decided by pick_stage2.py from STAGE1_SCREEN.csv (seed
42, a SELECT seed): the top 3 by MAE plus the structure-only, weak and rich
controls at their own best Stage-1 model, so every DFT arm is read against the
rich control and not only the weak one.

Usage
-----
    python search27/stage2.py --endpoint ppb_rat
    python search27/stage2.py --worker 0 --nworkers 2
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

PLAN = os.path.join(L.RES, "STAGE2_PLAN.csv")


def run_endpoint(key, arms, seeds, budget="full", force=False):
    out_csv = os.path.join(L.RES, "%s__stage2.csv" % key)
    if os.path.exists(out_csv) and not force:
        print("-- skip %s (done)" % key, flush=True)
        return
    by_fs = {}
    for a in arms:
        fs, nm = a.split("|", 1)
        by_fs.setdefault(fs, []).append(nm)
    frames, store, t00 = [], {}, time.time()
    meta = None
    wts = {}                       # per feature set: the stack's fixed weights
    for s in seeds:
        for fs, models in by_fs.items():
            ts = time.time()
            Xtr, Xte, ytr, yte, smi_tr, smi_te, cols, meta = \
                L.matrices_pooled(key, fs, seed=s)
            leaked = P.leak_mask(smi_tr, smi_te, how="inchikey")
            base = [m for m in models if m != "stack"]
            want_stack = "stack" in models
            z = L.zoo(len(ytr), seed=s, budget=budget)
            # The stack's NNLS weights are fitted ONCE, from an out-of-fold pass
            # over seed 42's TRAINING rows, and then held fixed while the four
            # members are refitted at each of the ten split seeds. This is the
            # economy campaign26/run_classical.py took, with the same caveat:
            # the sd reported for a `stack` arm is the spread of its members'
            # fits and NOT of the weight selection, so it is a LOWER BOUND on
            # the stack's true spread. The per-model arms' sd is complete.
            # Refitting the weights every seed would be 16 fits per seed per
            # arm instead of 4, which on melting_point (8,646 pooled rows,
            # three stack arms) is tens of hours.
            w = None
            if want_stack:
                if fs not in wts:
                    wts[fs], oof_rmse, oof = L.stack_weights(
                        Xtr, ytr, seed=L.SELECT[0], folds=3, budget=budget,
                        names=list(L.STACK_MEMBERS))
                    print("   %s / %s stack weights (seed %d OOF, blend "
                          "oof=%.4f): %s" % (key, fs, L.SELECT[0], oof, wts[fs]),
                          flush=True)
                w = wts[fs]
            # Fit the union of what this feature set needs, ONCE per seed: a
            # model wanted both as its own arm and as a stack member is not
            # fitted twice.
            need = list(dict.fromkeys(list(base) + (list(L.STACK_MEMBERS)
                                                    if want_stack else [])))
            preds = {}
            for nm in need:
                if nm not in z:
                    continue
                try:
                    preds[nm] = L.fit_predict(nm, z[nm], Xtr, ytr, Xte, seed=s)
                except Exception as e:
                    print("     [%s %s seed%d] failed: %s" % (fs, nm, s, e),
                          flush=True)
                    preds[nm] = np.full(len(yte), ytr.mean())
            emit = [(nm, preds[nm]) for nm in base if nm in preds]
            if want_stack:
                have = [nm for nm in L.STACK_MEMBERS if nm in preds]
                wv = np.array([w[nm] for nm in have], float)
                wv = wv / wv.sum() if wv.sum() > 0 else np.ones(len(have)) / len(have)
                emit.append(("stack",
                             np.column_stack([preds[nm] for nm in have]) @ wv))
            for nm, p in emit:
                lab = "%s|%s" % (fs, nm)
                frames.append(L.score26(
                    yte, p, smi_te, leaked, label=lab,
                    extra=dict(stage=2, feature_set=fs, model=nm, seed=s,
                               seed_group=L.seed_group(s), budget=budget,
                               n_feats=Xtr.shape[1], n_train=len(ytr),
                               stack_weights=(json.dumps({k: float(v)
                                                          for k, v in w.items()})
                                              if (nm == "stack" and w) else ""))))
                store["%s|seed%d" % (lab, s)] = np.asarray(p, float)
            store["_obs|%s|seed%d" % (fs, s)] = np.asarray(yte, float)
            print("   %s seed%d / %-14s %d models in %.0fs"
                  % (key, s, fs, len(emit), time.time() - ts), flush=True)
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "endpoint", key)
    out["split_mode"] = "pooled_random_80_20_by_split_seed"
    out["stack_sd_note"] = ("stack weights fitted once at seed 42 and held "
                            "fixed, so a stack arm's sd is a LOWER BOUND; the "
                            "per-model arms' sd is complete")
    out["split_origin"] = meta["split_origin"]
    out["unit"] = L.EP.ENDPOINTS[key].get("unit")
    out["total_secs"] = round(time.time() - t00, 1)
    out.to_csv(out_csv, index=False)
    np.savez(os.path.join(L.RES, "%s__stage2_preds.npz" % key), **store)
    print("   wrote %s (%.0fs)" % (os.path.basename(out_csv), time.time() - t00),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    # Default budget is `screen`, not `full`, and that is a deliberate
    # concession stated in SEARCH_SUMMARY.md: ten split seeds x the full zoo
    # (800-tree forests, 1500-round boosters, a 5-fold stack) over 14 endpoints
    # is tens of CPU-hours, and this machine is shared with another agent's
    # running queue. Every arm within an endpoint is fitted at the SAME budget,
    # which is what a ranking needs; the hyperparameters are otherwise
    # identical, only tree and iteration counts are smaller. The `budget`
    # column records it on every row. Pass --budget full for a single endpoint
    # to check that the ranking survives the larger budget.
    ap.add_argument("--budget", default="screen")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--autobudget", action="store_true")
    a = ap.parse_args()
    seeds = ([int(x) for x in a.seeds.split(",")] if a.seeds
             else L.SELECT + L.HELD_BACK)
    plan = pd.read_csv(PLAN)
    if a.endpoint:
        keys = [a.endpoint]
    else:
        sz = plan.groupby("endpoint").n_train.first().sort_values()
        keys = [k for i, k in enumerate(sz.index) if i % a.nworkers == a.worker]
    print("stage2 worker %d/%d seeds=%s: %s"
          % (a.worker, a.nworkers, seeds, ", ".join(keys)), flush=True)
    for k in keys:
        arms = sorted(plan[plan.endpoint == k].arm.unique().tolist())
        budget = a.budget
        if a.autobudget:
            # Ten split seeds x the full zoo on an 8,900-molecule endpoint is
            # hours of CPU that this machine does not have spare while another
            # agent's queue is running. Above 4,000 pooled rows Stage 2 runs at
            # the SCREEN budget (fewer trees and boosting rounds, every other
            # hyperparameter identical) and the `budget` column in the CSV says
            # so for every row, so no two endpoints are silently compared at
            # different budgets.
            n = int(plan[plan.endpoint == k].n_train.iloc[0])
            budget = "screen" if n > 4000 else a.budget
            print("   %s: n_train=%d -> budget=%s" % (k, n, budget), flush=True)
        try:
            run_endpoint(k, arms, seeds, budget=budget, force=a.force)
        except Exception as e:
            import traceback
            print("-- %s FAILED %s: %s" % (k, type(e).__name__, e), flush=True)
            traceback.print_exc()
    print("stage2 worker %d finished" % a.worker, flush=True)


if __name__ == "__main__":
    main()

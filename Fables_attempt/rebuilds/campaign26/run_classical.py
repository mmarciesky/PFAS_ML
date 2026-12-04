"""Campaign 26, classical / independent tier: multi-seeded, on all three splits.

What this fixes
---------------
baseline/BASELINE_TABLE.csv has an asymmetry Nate flagged: the GNN rows carry a
seed standard deviation and the classical rows are a SINGLE FIT AT SEED ZERO.
A point estimate always looks like whichever side of its own spread it landed
on, so a table that gives one family error bars and the other none is biased
towards the family without them. This runner gives the classical tier the same
treatment: ten seeds, 42-46 to select on and 47-51 held back.

It also runs the same tier against the two splits that had been implemented in
lib/protocol.py and never fitted: Butina cluster-out, and leave-one-subclass-out
by head group.

Nothing in claude_overnight/best_models.py is edited. Its featurisation
(build_matrix), cleaning (clean), model zoo (model_zoo), fitting (fit_predict)
and blending (oof_blend) are imported unchanged, following the pattern
baseline/run_tiers.py established. FIXED_XGB_PARAMS and the rest of the zoo are
left exactly as they are: cell 32 records a 40-trial Optuna study losing to
them, 0.263 vs 0.257, across five split seeds.

One deliberate economy, stated plainly
--------------------------------------
oof_blend refits the whole zoo over five folds purely to fit the NNLS blend
weights -- about 36 model fits, six times the cost of the 6 fits that produce
one seed's test predictions. Running it ten times per split instance was not
affordable: the single-seed pass over 13 endpoints took 2.5 CPU-hours on its
own, and campaign 26 has 50+ split instances.

So the blend weights are fitted ONCE per split instance, from a seed-42
out-of-fold pass over the training rows only, and then held fixed while the six
base models are refitted at each of the ten seeds. Consequence, which the
aggregation step repeats: the spread reported for `claude_blend` is the spread
of the base fits and NOT of the weight selection, so it is a LOWER BOUND on the
blend's true seed spread. The per-model arms (ridge/rf/et/hgb/xgb/svr) have no
such caveat -- their spread is complete.

CPU only; never imports torch. Safe to run beside the GPU queue.

Usage
-----
    python campaign26/run_classical.py --worker 0 --nworkers 3 --maxprio 3
    python campaign26/run_classical.py --uid ppb_rat__loso__fluorinated_other
"""
import os
import sys
import json
import time
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lib26 as L            # first: puts ROOT, lib and claude_overnight on the path

os.environ.setdefault("CLAUDE_THREADS", "4")

import gnn_run  # noqa: F401 -- sets the data-directory env vars
import numpy as np
import pandas as pd

import endpoints as EP
import protocol as P
import best_models as BM


def _groups_for(key, mode, df, tr):
    """What the blend's out-of-fold folds should be grouped by.

    oof_blend's docstring is explicit about why this matters: weights tuned on
    an interpolation task and applied to an extrapolation task are mis-weighted.
    Both campaign splits ARE extrapolation tasks, so the folds are grouped by
    the same thing the test set is held out by.
    """
    if mode == "cluster_out":
        return L.clusters_for(key, list(df.smiles))[tr]
    if mode == "loso":
        return df.head_group.to_numpy()[tr]
    if "family" in df.columns and df.family.nunique() > 3:
        return df.family.to_numpy()[tr]
    return None


def run_unit(job, seeds=None, force=False):
    key, mode, param = job["endpoint"], job["mode"], job["param"]
    uid = job["uid"]
    out_csv = os.path.join(L.RES, "%s__classical.csv" % uid)
    if os.path.exists(out_csv) and not force:
        print("-- skip %s (done)" % uid, flush=True)
        return None
    seeds = seeds or (L.SELECT + L.HELD_BACK)
    t0 = time.time()
    spec = EP.ENDPOINTS[key]
    df = L.load_pooled(key, spec)
    tr_i, te_i, desc = L.build_split(key, spec, mode, param)
    if len(te_i) < 5 or len(tr_i) < 30:
        print("-- %s: too small (train=%d test=%d)" % (uid, len(tr_i), len(te_i)),
              flush=True)
        return None

    # Featurise the WHOLE endpoint once and index into it. Cluster-out folds and
    # family holdouts all cut the same pool of molecules, so featurising per
    # split would repeat the most expensive step 5-7 times per endpoint.
    smi_all = list(df.smiles)
    X_all, ok_all = BM.build_matrix(smi_all, "%s_c26pool" % key)
    tr_i = np.array([i for i in tr_i if ok_all[i]])
    te_i = np.array([i for i in te_i if ok_all[i]])
    Xtr, Xte, _ = BM.clean(X_all[tr_i], X_all[te_i])
    y = df.y.to_numpy(float)
    ytr, yte = y[tr_i], y[te_i]
    smi_tr = [smi_all[i] for i in tr_i]
    smi_te = [smi_all[i] for i in te_i]
    fam_te = df.head_group.to_numpy()[te_i]

    leaked = P.leak_mask(smi_tr, smi_te, how="inchikey")
    print("== %s\n   %s\n   train=%d test=%d feats=%d leaked=%d test_iqr=%.4f"
          % (uid, desc, len(ytr), len(yte), Xtr.shape[1], int(leaked.sum()),
             L._iqr(yte) if len(yte) > 3 else float("nan")), flush=True)

    # Where the blend weights already exist for EXACTLY this split, reuse them
    # rather than refitting a 36-fit out-of-fold pass to rediscover them.
    # baseline/results/<key>_tiers.csv holds the weights run_tiers.py fitted on
    # the shipped split with this same zoo, this same featurisation and these
    # same rows, so for job 2 reusing them is not an approximation: it is the
    # baseline's own blend, now refitted at six seeds. The weight source is
    # recorded in the output so this is auditable.
    names, w, wsrc = None, None, None
    if mode == "shipped":
        p = os.path.join(L.ROOT, "baseline", "results", "%s_tiers.csv" % key)
        if os.path.exists(p):
            try:
                w0 = json.loads(pd.read_csv(p).blend_weights.iloc[0])
                zk = set(BM.model_zoo(len(ytr), seed=L.SELECT[0]))
                if set(w0) == zk:
                    names = list(w0)
                    w = {k: float(v) for k, v in w0.items()}
                    wsrc = "baseline/results/%s_tiers.csv (seed 0 OOF)" % key
            except Exception as e:
                print("   (could not reuse baseline weights: %s)" % e, flush=True)
    if w is None:
        groups = _groups_for(key, mode, df, tr_i)
        zoo = BM.model_zoo(len(ytr), seed=L.SELECT[0])
        blend42, full42, w, oof_rmse, blend_oof = BM.oof_blend(
            zoo, Xtr, ytr, Xte, seed=L.SELECT[0], groups=groups)
        names = list(full42)
        w = {k: float(v) for k, v in w.items()}
        wsrc = ("campaign26 OOF at seed %d, folds grouped by the split's own "
                "holdout unit" % L.SELECT[0])
        print("   oof(seed %d): %s | blend=%.4f"
              % (L.SELECT[0], "  ".join("%s=%.4f" % kv for kv in oof_rmse.items()),
                 blend_oof), flush=True)
    else:
        full42 = None
    print("   blend weights %s  <- %s" % (w, wsrc), flush=True)

    frames, store = [], {}
    for s in seeds:
        ts = time.time()
        if s == L.SELECT[0] and full42 is not None:
            preds = dict(full42)      # already fitted by the OOF pass
        else:
            preds = {}
            for nm in names:
                z = BM.model_zoo(len(ytr), seed=s)[nm]
                try:
                    preds[nm] = BM.fit_predict(nm, z, Xtr, ytr, Xte, seed=s)
                except Exception as e:
                    print("     [%s seed%d] failed: %s" % (nm, s, e), flush=True)
                    preds[nm] = np.full(len(yte), ytr.mean())
        blend = np.column_stack([preds[nm] for nm in names]) @ np.array(
            [w[nm] for nm in names], float)
        for nm, p in list(preds.items()) + [("blend", blend)]:
            label = "claude_%s" % nm
            frames.append(L.score26(yte, p, smi_te, leaked, label=label,
                                    extra=dict(seed=s,
                                               seed_group=L.seed_group(s),
                                               tier="independent")))
            store["%s|seed%d" % (label, s)] = np.asarray(p, float)
        print("     seed%d done in %.0fs" % (s, time.time() - ts), flush=True)

    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "endpoint", key)
    out.insert(1, "split_mode", mode)
    out.insert(2, "split_param", param)
    out["split_desc"] = desc
    out["unit"] = spec.get("unit")
    out["blend_weights"] = json.dumps(w)
    out["blend_weights_source"] = wsrc
    out["blend_weights_note"] = ("weights fitted once and held fixed across "
                                 "seeds, so claude_blend's sd is a LOWER BOUND; "
                                 "the per-model arms' sd is complete")
    out["secs"] = round(time.time() - t0, 1)
    out.to_csv(out_csv, index=False)
    np.savez(os.path.join(L.RES, "%s__classical_preds.npz" % uid),
             obs=yte, smiles=np.array(smi_te, dtype=object), leaked=leaked,
             family=np.array(fam_te, dtype=object), **store)
    print("   wrote %s (%.0fs)" % (os.path.basename(out_csv), time.time() - t0),
          flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--maxprio", type=int, default=3)
    ap.add_argument("--uid", default=None)
    ap.add_argument("--seeds", default=None, help="comma list; default 42-51")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else None

    jobs = L.split_instances()
    # Cheapest first WITHIN each priority band. ExtraTrees and RandomForest at
    # 800 trees over 3,400 features cost roughly linearly in training rows, so
    # boiling_point and acute_oral_ld50 are an order of magnitude dearer than
    # ppb_rat. Doing them last means an interrupted campaign has covered many
    # endpoints rather than two. n_train comes from campaign26/SPLIT_CHECK.csv,
    # written by verify_split.py.
    size = {}
    sc = os.path.join(HERE, "SPLIT_CHECK.csv")
    if os.path.exists(sc):
        t = pd.read_csv(sc)
        size = {r.uid: (int(r.n_train) if r.n_train > 0 else 10 ** 9)
                for _, r in t.iterrows()}
    for j in jobs:
        j["cost"] = size.get(j["uid"], 10 ** 6)
    order = sorted(jobs, key=lambda j: (j["run_order"], j["cost"], j["uid"]))
    for rank, j in enumerate(order):
        j["rank"] = rank
    if a.uid:
        jobs = [j for j in order if j["uid"] == a.uid]
    else:
        jobs = [j for j in order if j["prio"] <= a.maxprio
                and j["rank"] % a.nworkers == a.worker]
    print("worker %d/%d: %d units, seeds=%s\n  order: %s"
          % (a.worker, a.nworkers, len(jobs), seeds or "42-51",
             ", ".join("%s(%d)" % (j["uid"], j["cost"]) for j in jobs[:40])),
          flush=True)
    for j in jobs:
        try:
            run_unit(j, seeds=seeds, force=a.force)
        except NotImplementedError as e:
            print("-- %s: DATA NOT AVAILABLE -- %s" % (j["uid"], str(e)[:120]),
                  flush=True)
        except Exception as e:
            import traceback
            print("-- %s FAILED: %s: %s" % (j["uid"], type(e).__name__, e), flush=True)
            traceback.print_exc()
    print("worker %d finished" % a.worker, flush=True)


if __name__ == "__main__":
    main()

"""Fit the best_models classical zoo twice (or five times) on IDENTICAL rows.

One unit = one (endpoint, arm). Units are resumable: a unit whose CSV exists is
skipped, so a worker can be killed and restarted without losing work.

Usage
-----
    python dftceiling29/run29.py --units boiling_point:asis,boiling_point:dft
    python dftceiling29/run29.py --worker 0 --nworkers 2 --arms asis,dft
    python dftceiling29/run29.py --unit vapour_pressure:dft --seeds 47,48,49,50,51
"""
import os
import sys
import json
import time
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lib29 as L
import numpy as np
import pandas as pd

import best_models as BM

# Priority order Nate set: boiling_point (where the chemistry story lives and
# where DFT has the largest measured effect), then vapour_pressure, then the
# other two endpoints where the classical tier beats published, then the rest.
PRIORITY = ["boiling_point", "vapour_pressure", "melting_point",
            "water_solubility"]
ARM_ORDER = ["asis", "dft", "logkaw", "dft_bde", "logkow"]


def unit_csv(key, arm, suffix=""):
    return os.path.join(L.RES, "%s__%s%s.csv" % (key, arm, suffix))


def run_unit(key, arm, seeds, force=False, fixedonly=False):
    out_csv = unit_csv(key, arm)
    if os.path.exists(out_csv) and not force:
        print("-- skip %s:%s (done)" % (key, arm), flush=True)
        return None
    t0 = time.time()
    Xtr, Xte, ytr, yte, smi_tr, smi_te, meta = L.arm_matrix(key, arm)
    if len(yte) < 5 or len(ytr) < 30:
        print("-- %s:%s too small (train=%d test=%d)" % (key, arm, len(ytr),
                                                         len(yte)), flush=True)
        return None
    leaked, leak_src = L.leak_mask_for(key, smi_tr, smi_te)
    print("== %s : %s\n   %s\n   train=%d test=%d feats=%d (+%d dft) "
          "leaked=%d (%s) test_iqr=%.4f\n   sha train=%s test=%s ok=%s"
          % (key, arm, meta["split_origin"], len(ytr), len(yte),
             meta["n_feats"], meta["n_dft_cols"], int(leaked.sum()), leak_src,
             L26_iqr(yte), meta["sha_train_smiles"], meta["sha_test_smiles"],
             meta["sha_ok"]), flush=True)

    zoo0 = BM.model_zoo(len(ytr), seed=L.SELECT[0])
    names = list(zoo0)

    # Blend weights, fitted ONCE per arm from a seed-42 out-of-fold pass, then
    # held fixed while the base models are refitted at every seed. This is
    # campaign26/run_classical.py's stated economy and it carries the same
    # caveat: claude_blend's sd is a LOWER BOUND, the per-model arms' is not.
    # The fixed-weight blend: the same weights for every arm of this endpoint,
    # so the DFT columns are the only thing that differs between arms.
    wfix = L.baseline_weights(key, names)
    wfix_src = ("baseline/results/%s_tiers.csv (seed 0 OOF, as-is features)" % key
                if wfix else "none -- baseline weights unavailable or zoo mismatch")
    print("   fixed weights %s  <- %s" % (wfix, wfix_src), flush=True)

    # --fixedonly skips the per-arm out-of-fold weight pass, which is 30 of the
    # 60 model fits in a unit. It is used only where the machine cannot afford
    # the full pass, and only where baseline weights exist. What is lost is the
    # claude_blend arm (weights re-fitted for THIS feature set); what remains is
    # claude_blendfw -- one weight vector shared by every arm -- plus the six
    # per-model arms, which have no weight-fitting step at all. If anything that
    # is the more conservative contrast for the DFT arms, since their blend
    # weights were chosen on the as-is features.
    w, full42 = None, None
    if fixedonly and wfix:
        print("   --fixedonly: skipping the per-arm OOF weight pass", flush=True)
    else:
        groups = L.groups_for(key, meta["split_origin"])
        blend42, full42, w, oof_rmse, blend_oof = BM.oof_blend(
            zoo0, Xtr, ytr, Xte, seed=L.SELECT[0], groups=groups)
        w = {k: float(v) for k, v in w.items()}
        print("   oof(seed %d): %s | blend=%.4f\n   weights %s"
              % (L.SELECT[0], "  ".join("%s=%.4f" % kv for kv in oof_rmse.items()),
                 blend_oof, w), flush=True)

    frames, store = [], {}
    for s in seeds:
        ts = time.time()
        if s == L.SELECT[0] and full42 is not None:
            preds = dict(full42)        # already fitted by the OOF pass
        else:
            preds = {}
            for nm in names:
                z = BM.model_zoo(len(ytr), seed=s)[nm]
                try:
                    preds[nm] = BM.fit_predict(nm, z, Xtr, ytr, Xte, seed=s)
                except Exception as e:
                    print("     [%s seed%d] failed: %s" % (nm, s, e), flush=True)
                    preds[nm] = np.full(len(yte), ytr.mean())
        Pm = np.column_stack([preds[nm] for nm in names])
        extra = {}
        if w:
            extra["blend"] = Pm @ np.array([w[nm] for nm in names], float)
        if wfix:
            extra["blendfw"] = Pm @ np.array([wfix[nm] for nm in names], float)
        for nm, p in list(preds.items()) + list(extra.items()):
            label = "claude_%s" % nm
            frames.append(L.score26(yte, p, smi_te, leaked, label=label,
                                    extra=dict(seed=s,
                                               seed_group=L.seed_group(s),
                                               arm=arm)))
            store["%s|seed%d" % (label, s)] = np.asarray(p, float)
        print("     seed%d done in %.0fs" % (s, time.time() - ts), flush=True)

    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "endpoint", key)
    # `arm` is already a column: score26 carried it through `extra`.
    for k2, v in meta.items():
        out[k2] = v
    out["unit"] = L.EP.ENDPOINTS[key].get("unit")
    out["leak_source"] = leak_src
    out["blend_weights"] = json.dumps(w) if w else ""
    out["blend_weights_fixed"] = json.dumps(wfix) if wfix else ""
    out["blend_weights_fixed_source"] = wfix_src
    out["blend_note"] = ("claude_blend weights fitted once per arm at seed %d "
                         "and held fixed across seeds, so its sd is a LOWER "
                         "BOUND; claude_blendfw uses one weight vector shared "
                         "by every arm; the per-model arms have no weight step"
                         % L.SELECT[0])
    out["secs"] = round(time.time() - t0, 1)
    out.to_csv(out_csv, index=False)
    np.savez(os.path.join(L.RES, "%s__%s_preds.npz" % (key, arm)),
             obs=yte, smiles=np.array(smi_te, dtype=object), leaked=leaked,
             **store)
    print("   wrote %s (%.0fs)" % (os.path.basename(out_csv), time.time() - t0),
          flush=True)
    return out


def L26_iqr(v):
    try:
        return L.L26._iqr(v)
    except Exception:
        return float("nan")


def plan(arms, keys=None):
    """Units in the order Nate set: the two volatility endpoints' control and
    DFT arms first, then their per-property arms, then the rest cheapest-first
    so an interrupted run has covered many endpoints rather than two."""
    keys = keys or L.KEYS
    pri = [k for k in PRIORITY if k in keys]
    rest = [k for k in keys if k not in pri]
    # cheapest first among the rest, by cached training-matrix size
    def cost(k):
        try:
            tr, _, _ = L.load_split(k)
            return len(tr)
        except Exception:
            return 10 ** 9
    rest = sorted(rest, key=cost)
    core = [a for a in ("asis", "dft") if a in arms]
    extra = [a for a in ARM_ORDER if a in arms and a not in core]
    units = []
    for k in pri[:2]:
        units += [(k, a) for a in core]
    for k in pri[:2]:
        units += [(k, a) for a in extra]
    for k in pri[2:]:
        units += [(k, a) for a in core + extra]
    for k in rest:
        units += [(k, a) for a in core + extra]
    return units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="asis,dft,logkaw,dft_bde")
    ap.add_argument("--endpoints", default=None)
    ap.add_argument("--unit", default=None, help="endpoint:arm")
    ap.add_argument("--units", default=None, help="comma list of endpoint:arm")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--seeds", default=None, help="default 42-46")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fixedonly", action="store_true",
                    help="skip the per-arm OOF blend-weight pass (half the "
                         "fits); claude_blendfw and the per-model arms remain")
    a = ap.parse_args()
    seeds = ([int(x) for x in a.seeds.split(",")] if a.seeds else list(L.SELECT))
    arms = [x for x in a.arms.split(",") if x]
    bad = [x for x in arms if x not in L.ARMS]
    if bad:
        sys.exit("unknown arm(s): %s" % bad)

    if a.unit or a.units:
        raw = (a.units or a.unit).split(",")
        units = [tuple(x.split(":")) for x in raw if x]
    else:
        keys = a.endpoints.split(",") if a.endpoints else None
        units = plan(arms, keys)
        units = [u for i, u in enumerate(units) if i % a.nworkers == a.worker]
    print("worker %d/%d  seeds=%s  %d units\n  %s"
          % (a.worker, a.nworkers, seeds, len(units),
             ", ".join("%s:%s" % u for u in units)), flush=True)
    for key, arm in units:
        try:
            run_unit(key, arm, seeds, force=a.force, fixedonly=a.fixedonly)
        except NotImplementedError as e:
            print("-- %s:%s DATA NOT AVAILABLE -- %s" % (key, arm, str(e)[:120]),
                  flush=True)
        except Exception as e:
            import traceback
            print("-- %s:%s FAILED %s: %s" % (key, arm, type(e).__name__, e),
                  flush=True)
            traceback.print_exc()
    print("worker %d finished" % a.worker, flush=True)


if __name__ == "__main__":
    main()

"""
run_sweep.py -- fit every arm of the noise-tolerance sweep and write the long
results table.

Usage
    python run_sweep.py --anchors-only            # control vs clean, dev seeds
    python run_sweep.py                           # the full sweep
    python run_sweep.py --endpoints vapour_pressure boiling_point

Output: sweep_raw.csv, one row per (endpoint, group, k, seed, subset).
Nothing is aggregated here; aggregation and threshold-finding live in
thresholds.py, so the raw fits can be re-examined without refitting.
"""
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tolerance_lib as T                                     # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_EPS = ["vapour_pressure", "boiling_point", "melting_point", "mdr1_efflux"]


def run_endpoint(key, groups, ks, seeds, out_rows, log):
    spec, tr, te, _, _, origin, ycol = T.load_baseline(key)
    ytr = tr[ycol].to_numpy(float)
    yte = te[ycol].to_numpy(float)
    smi = te.smiles.tolist()
    iqr_y = T.target_iqr(yte)
    Xtr, Xte = T.a1_matrices(key, tr.smiles, te.smiles)
    Ftr, Fte = T.dft_block(key, tr.smiles, te.smiles)
    log(f"=== {key}: train={len(tr)} test={len(te)} split={origin} "
        f"baseline={Xtr.shape[1]} cols  target IQR={iqr_y:.4g} {spec.get('unit')}")

    # control: baseline only, one fit per seed
    for sd in seeds:
        p = T.fit_predict_rf(Xtr, ytr, Xte, sd)
        t = T.score(yte, p, smi, "control", iqr_y)
        t["endpoint"], t["group"], t["k"], t["seed"] = key, "control", np.nan, sd
        t["n_dft_cols"], t["split_origin"], t["unit"] = 0, origin, spec.get("unit")
        out_rows.append(t)

    for g in groups:
        cols = T.group_columns(g, Ftr)
        if not cols:
            log(f"  group {g}: no columns, skipped")
            continue
        Atr, Ate = T.numeric(Ftr, cols), T.numeric(Fte, cols)
        sig1 = T.spreads(Atr)                   # spread from TRAIN only
        for k in ks:
            t0 = time.time()
            for sd in seeds:
                # independent draws for train and test, both derived from the seed
                Btr = T.add_noise(Atr, sig1 * k, seed=10_000 + 97 * sd)
                Bte = T.add_noise(Ate, sig1 * k, seed=20_000 + 97 * sd)
                Jtr, Jte = T.build_arm(Xtr, Xte, Btr, Bte)
                p = T.fit_predict_rf(Jtr, ytr, Jte, sd)
                t = T.score(yte, p, smi, f"{g}_k{k:g}", iqr_y)
                t["endpoint"], t["group"], t["k"], t["seed"] = key, g, k, sd
                t["n_dft_cols"] = len(cols)
                t["split_origin"], t["unit"] = origin, spec.get("unit")
                t["mean_spread"] = float(np.mean(sig1[sig1 > 0])) if np.any(sig1 > 0) else np.nan
                out_rows.append(t)
            log(f"  {g:8s} k={k:<5g} {len(seeds)} seeds in {time.time()-t0:5.1f}s")
    # record the per-column spreads, which convert k into absolute units later
    rows = []
    for g in groups:
        cols = T.group_columns(g, Ftr)
        if not cols:
            continue
        s = T.spreads(T.numeric(Ftr, cols))
        for c, v in zip(cols, s):
            rows.append(dict(endpoint=key, group=g, column=c, spread_iqr=v))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoints", nargs="*", default=DEFAULT_EPS)
    ap.add_argument("--anchors-only", action="store_true")
    ap.add_argument("--out", default="sweep_raw.csv")
    a = ap.parse_args()

    ks = [0.0] if a.anchors_only else T.K_GRID
    seeds = T.DEV_SEEDS if a.anchors_only else (T.DEV_SEEDS + T.HOLDOUT_SEEDS)
    groups = list(T.GROUPS)

    logp = os.path.join(HERE, "sweep_log.txt" if not a.anchors_only else "anchor_log.txt")
    fh = open(logp, "w", encoding="utf-8")

    def log(m):
        print(m, flush=True)
        fh.write(m + "\n")
        fh.flush()

    log(f"k grid    : {ks}")
    log(f"seeds     : {seeds}  (dev {T.DEV_SEEDS}, holdout {T.HOLDOUT_SEEDS})")
    rows, spreads = [], []
    for key in a.endpoints:
        t0 = time.time()
        try:
            sp = run_endpoint(key, groups, ks, seeds, rows, log)
            spreads.append(sp)
        except Exception as e:
            import traceback
            log(f"{key}: FAILED {type(e).__name__}: {e}")
            traceback.print_exc()
            continue
        log(f"--- {key} done in {time.time()-t0:.0f}s")
        # write after every endpoint, so an interrupted sweep still leaves
        # usable results rather than nothing at all
        pd.concat(rows, ignore_index=True).to_csv(
            os.path.join(HERE, a.out), index=False)
        pd.concat(spreads, ignore_index=True).to_csv(
            os.path.join(HERE, "feature_spreads.csv"), index=False)
        log(f"    checkpoint written ({len(rows)} frames)")
    if rows:
        R = pd.concat(rows, ignore_index=True)
        R.to_csv(os.path.join(HERE, a.out), index=False)
        log(f"wrote {a.out}  ({len(R)} rows)")
    if spreads:
        S = pd.concat(spreads, ignore_index=True)
        S.to_csv(os.path.join(HERE, "feature_spreads.csv"), index=False)
        log("wrote feature_spreads.csv")
    fh.close()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()

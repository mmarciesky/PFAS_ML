"""Refit the independent (`claude_*`) tier so it can sit in the baseline table.

Why a refit is needed at all
----------------------------
The independent tier wrote summary CSVs and nothing else. No per-compound
predictions were kept, so its numbers cannot be rescored on a corrected test
set, and it cannot be compared against the GNN row by row. One refit fixes that
permanently: predictions are saved this time.

It also scored the whole shipped test set, duplicates included, while the GNN
dropped them. That is the mismatch that made four endpoints not quite
comparable. Here both numbers come out of one fit, exactly as in
run_baseline.py: predict every test row, apply the duplicate filter when
scoring.

This file changes nothing in claude_overnight/best_models.py. It imports that
module's own featurisation, model zoo and blending so the models are identical
to the ones already reported, and only the scoring and the saved output differ.

CPU only. It does not touch the GPU, so it can run alongside the GNN queue.

Usage:
    python baseline/run_tiers.py              # every endpoint
    python baseline/run_tiers.py boiling_point ppb_rat
"""
import os
import sys
import json
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lib"))
sys.path.insert(0, os.path.join(ROOT, "claude_overnight"))

import gnn_run  # noqa: F401 -- sets the data-directory env vars

import numpy as np
import pandas as pd

import endpoints as EP
import datasets as DS
import protocol as P
import best_models as BM

RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)


def run_endpoint(key, spec, seed=0):
    t0 = time.time()
    df = DS.load(key, spec)
    ycol = "y" if "y" in df.columns else df.columns[1]
    df = df[df[ycol].notna() & df["smiles"].notna()].copy()
    df, split_origin = BM.ensure_split(df)
    tr = df[df["split"] == "train"]
    te = df[df["split"] == "test"]
    if len(te) < 5 or len(tr) < 30:
        print("  %s: too small (train=%d test=%d), skipped" % (key, len(tr), len(te)))
        return None

    Xtr_raw, ok_tr = BM.build_matrix(tr["smiles"].tolist(), "%s_train" % key)
    Xte_raw, ok_te = BM.build_matrix(te["smiles"].tolist(), "%s_test" % key)
    tr = tr[ok_tr]
    te = te[ok_te]
    Xtr_raw, Xte_raw = Xtr_raw[ok_tr], Xte_raw[ok_te]
    Xtr, Xte, _ = BM.clean(Xtr_raw, Xte_raw)
    ytr = tr[ycol].to_numpy(float)
    yte = te[ycol].to_numpy(float)
    smi = te["smiles"].tolist()

    # The duplicate flags come from the frozen manifest wherever it covers this
    # endpoint, so this tier and the GNN are judged against the same rows. The
    # manifest is keyed on the SMILES as loaded; featurisation may have dropped
    # a few, hence the fallback.
    leaked = P.manifest_leak_mask(key, smi, how="inchikey")
    src = "manifest"
    if leaked is None:
        leaked = P.leak_mask(tr["smiles"].tolist(), smi, how="inchikey")
        src = "computed"

    print("  %s: train=%d test=%d feats=%d leaked=%d (%s) split=%s"
          % (key, len(ytr), len(yte), Xtr.shape[1], int(leaked.sum()), src,
             split_origin), flush=True)

    groups = (tr["family"].to_numpy()
              if ("family" in tr.columns and "leave-family-out" in split_origin)
              else None)
    zoo = BM.model_zoo(len(ytr), seed=seed)
    blend, full, w, oof_rmse, blend_oof = BM.oof_blend(
        zoo, Xtr, ytr, Xte, seed=seed, groups=groups)
    print("    oof rmse: " + "  ".join("%s=%.4f" % (k, v) for k, v in oof_rmse.items())
          + "  | blend=%.4f" % blend_oof, flush=True)

    frames, store = [], {}
    for nm, p in list(full.items()) + [("blend", blend)]:
        label = "claude_%s" % nm
        t = P.score_dual(yte, p, smi, leaked, label=label,
                         extra=dict(seed=seed, agg="single"))
        if t is not None:
            frames.append(t)
        store["%s|seed%d" % (label, seed)] = np.asarray(p, float)

    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "endpoint", key)
    out["unit"] = spec.get("unit")
    out["split_origin"] = split_origin
    out["blend_weights"] = json.dumps(w)
    out["secs"] = round(time.time() - t0, 1)
    out.to_csv(os.path.join(RES, "%s_tiers.csv" % key), index=False)

    np.savez(os.path.join(RES, "%s_tiers_preds.npz" % key),
             obs=yte, smiles=np.array(smi, dtype=object), leaked=leaked,
             family=P.family_labels(smi), **store)
    print("    wrote %s_tiers.csv  (%.0fs)" % (key, time.time() - t0), flush=True)
    return out


def main():
    only = sys.argv[1:] or None
    order = sorted(EP.ENDPOINTS.items(), key=lambda kv: kv[1].get("order", 99))
    rows = []
    for key, spec in order:
        if only and key not in only:
            continue
        out = os.path.join(RES, "%s_tiers.csv" % key)
        if os.path.exists(out):
            print("-- skip %s (already done)" % key, flush=True)
            rows.append(pd.read_csv(out))
            continue
        try:
            r = run_endpoint(key, spec)
            if r is not None:
                rows.append(r)
        except Exception as e:
            print("  %s FAILED: %s: %s" % (key, type(e).__name__, e), flush=True)
    if rows:
        allr = pd.concat(rows, ignore_index=True)
        allr.to_csv(os.path.join(RES, "TIERS_ALL.csv"), index=False)
        print("\nwrote TIERS_ALL.csv (%d rows)" % len(allr))


if __name__ == "__main__":
    main()

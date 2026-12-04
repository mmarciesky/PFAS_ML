"""Does arm A (as-is) reproduce the numbers already on disk?

Two independent checks, because they test different things:

1. campaign26/results/<key>__shipped__shipped__classical.csv is the SAME zoo on
   the SAME rows at the SAME seeds 42-46, blended with the SAME baseline weight
   vector. So round 29's claude_blendfw and every per-model arm must match it to
   within floating point, not merely be close. Any real difference means the
   rows or the features are not what they are claimed to be.

2. baseline/results/<key>_tiers.csv is a single seed-0 fit of the same thing, so
   it is only expected to lie within the seed spread, not to match.

Writes VERIFY29.csv.
"""
import os
import sys
import glob
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib29 as L
import numpy as np
import pandas as pd

rows = []
for p in sorted(glob.glob(os.path.join(L.RES, "*__asis.csv"))):
    mine = pd.read_csv(p)
    key = mine.endpoint.iloc[0]
    mine = mine[(mine.track == "leak_free") & (mine.subset == "all")
                & (mine.seed_group == "select")]
    c26p = os.path.join(L.ROOT, "campaign26", "results",
                        "%s__shipped__shipped__classical.csv" % key)
    base = os.path.join(L.ROOT, "baseline", "results", "%s_tiers.csv" % key)
    c26 = None
    if os.path.exists(c26p):
        c26 = pd.read_csv(c26p)
        c26 = c26[(c26.track == "leak_free") & (c26.subset == "all")
                  & (c26.seed_group == "select")]
    b = None
    if os.path.exists(base):
        b = pd.read_csv(base)
        b = b[(b.track == "leak_free") & (b.subset == "all")]
    for m in sorted(set(mine.model)):
        g = mine[mine.model == m]
        rec = dict(endpoint=key, model=m, n=int(g.n.median()),
                   r29_rmse=g.rmse.mean(), r29_sd=g.rmse.std(),
                   r29_seeds=len(g))
        # campaign26's claude_blend IS the fixed-weight blend, so that is the
        # row round 29's claude_blendfw must match.
        m26 = "claude_blend" if m == "claude_blendfw" else m
        if c26 is not None and m26 in set(c26.model):
            h = c26[c26.model == m26]
            rec["c26_model"] = m26
            rec["c26_rmse"] = h.rmse.mean()
            rec["c26_sd"] = h.rmse.std()
            rec["c26_n"] = int(h.n.median())
            rec["abs_diff"] = abs(rec["r29_rmse"] - rec["c26_rmse"])
            rec["rel_diff_pct"] = 100.0 * rec["abs_diff"] / rec["c26_rmse"]
            rec["matches_c26"] = bool(rec["rel_diff_pct"] < 0.5)
            # Why an exact match is NOT expected for xgb and hgb, and why that
            # is harmless here: campaign26/run_classical.py sets
            # CLAUDE_THREADS=4 and round 29 runs at 3, and neither XGBoost's
            # `hist` tree method nor sklearn's HistGradientBoosting is bitwise
            # reproducible across thread counts. RidgeCV and SVR, which are
            # single-threaded and deterministic, match to 1e-14, which is what
            # actually proves the rows, the split, the featurisation and the
            # cleaning are campaign26's. Every arm WITHIN round 29 shares one
            # thread count, so the contrasts this file exists to license are
            # unaffected. The test that matters for the boosters is therefore
            # whether campaign26's value sits inside round 29's seed spread.
            sd = rec.get("r29_sd")
            rec["c26_within_3sd"] = (
                bool(rec["abs_diff"] <= 3 * sd) if sd and sd == sd and sd > 0
                else bool(rec["rel_diff_pct"] < 0.5))
        if b is not None and m in set(b.model):
            hb = b[b.model == m]
            rec["baseline_seed0_rmse"] = float(hb.rmse.iloc[0])
            rec["baseline_n"] = int(hb.n.iloc[0])
            if rec.get("r29_sd") == rec.get("r29_sd"):
                rec["within_seed_spread"] = bool(
                    abs(rec["baseline_seed0_rmse"] - rec["r29_rmse"])
                    <= 3 * max(rec["r29_sd"], 1e-9))
        rows.append(rec)

T = pd.DataFrame(rows)
T.to_csv(os.path.join(HERE, "VERIFY29.csv"), index=False)
cols = [c for c in ("endpoint", "model", "n", "r29_rmse", "r29_sd", "c26_rmse",
                    "c26_n", "rel_diff_pct", "matches_c26", "c26_within_3sd",
                    "baseline_seed0_rmse", "baseline_n", "within_seed_spread")
        if c in T.columns]
pd.set_option("display.width", 200)
print(T[cols].to_string(index=False))
if "matches_c26" in T.columns:
    ok = T.dropna(subset=["matches_c26"])
    print("\nexact-protocol matches against campaign26: %d/%d within 0.5%%"
          % (int(ok.matches_c26.sum()), len(ok)))
    print("campaign26 value inside 3x round-29 seed spread: %d/%d"
          % (int(ok.c26_within_3sd.sum()), len(ok)))
    bad = ok[~ok.c26_within_3sd]
    if len(bad):
        print("OUTSIDE THE SPREAD -- investigate before trusting any contrast:")
        print(bad[cols].to_string(index=False))
    det = ok[ok.model.isin(["claude_ridge", "claude_svr"])]
    if len(det):
        print("deterministic arms (ridge, svr), max relative difference: %.2e%%"
              % det.rel_diff_pct.max())

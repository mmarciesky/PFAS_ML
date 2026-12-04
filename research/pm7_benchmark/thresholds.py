"""
thresholds.py -- turn the raw sweep into tolerance thresholds, and compare them
with the MEASURED semiempirical noise from Part 1.

Definitions, so there is no ambiguity about what k* means
---------------------------------------------------------
For one endpoint, one feature group and one test subset:

    advantage A(k) = mean over seeds of [ MAE(control, seed)
                                        - MAE(arm at noise k, seed) ]

The difference is taken WITHIN a seed and then averaged. A positive A means the
feature block reduces error. A(0) is what the clean feature is worth.

    k*_half   the noise level at which A has fallen to A(0)/2
    k*_zero   the noise level at which A reaches zero

Both are found by linear interpolation between the two grid points that bracket
the first downward crossing, not by snapping to the nearest grid point. If the
curve never crosses inside the swept range the threshold is reported as
"> 1.5", which is an honest statement about the range we measured rather than an
extrapolation.

A threshold is only computed where the clean advantage is real, meaning
A(0) > 2 * standard error of A(0). Where it is not, the row says
"no measurable advantage" and no threshold is invented. That is the outcome the
brief asked to be reported plainly if it happened.

Absolute units
--------------
k multiplies each column's own robust spread, so k* converts to physical units
by multiplying by that spread. For a one-column group the conversion is exact.
For the BDE block, whose 73 columns have different spreads, the median column
spread is used and the range is reported alongside, because a single number
would hide the variation.
"""
import os
import json
import numpy as np
import pandas as pd

import tolerance_lib as T

HERE = os.path.dirname(os.path.abspath(__file__))
SUBSETS = ["all", "fluorinated"]        # run>=4 cells hold 4-15 molecules: too few


def advantage_curve(R, endpoint, group, subset, seeds):
    """A(k) with its standard error, from paired per-seed differences."""
    ctrl = R[(R.endpoint == endpoint) & (R.group == "control") &
             (R.subset == subset) & (R.seed.isin(seeds))]
    arm = R[(R.endpoint == endpoint) & (R.group == group) &
            (R.subset == subset) & (R.seed.isin(seeds))]
    cmap = dict(zip(ctrl.seed, ctrl.mae))
    rows = []
    for k, d in arm.groupby("k"):
        diffs = [cmap[s] - m for s, m in zip(d.seed, d.mae)
                 if s in cmap and np.isfinite(m) and np.isfinite(cmap[s])]
        if len(diffs) < 2:
            continue
        diffs = np.asarray(diffs, float)
        rows.append(dict(k=float(k), n_seeds=len(diffs),
                         adv=float(diffs.mean()),
                         adv_sd=float(diffs.std(ddof=1)),
                         adv_se=float(diffs.std(ddof=1) / np.sqrt(len(diffs)))))
    return pd.DataFrame(rows).sort_values("k").reset_index(drop=True)


def first_crossing(ks, vals, level):
    """Where does the curve first fall to `level`? Linear interpolation."""
    ks, vals = np.asarray(ks, float), np.asarray(vals, float)
    if len(ks) < 2 or vals[0] <= level:
        return np.nan
    for i in range(1, len(ks)):
        if vals[i] <= level:
            x0, x1, y0, y1 = ks[i - 1], ks[i], vals[i - 1], vals[i]
            if y0 == y1:
                return float(x1)
            return float(x0 + (y0 - level) * (x1 - x0) / (y0 - y1))
    return np.inf          # never crossed inside the swept range


def isotonic_down(vals):
    """Monotone non-increasing fit, as a robustness check on a noisy curve."""
    try:
        from sklearn.isotonic import IsotonicRegression
        x = np.arange(len(vals))
        return IsotonicRegression(increasing=False).fit_transform(x, vals)
    except Exception:
        return np.asarray(vals, float)


def analyse(R, spreads, seeds, label):
    out = []
    for (ep, g), _ in R[R.group != "control"].groupby(["endpoint", "group"]):
        sp = spreads[(spreads.endpoint == ep) & (spreads.group == g)].spread_iqr
        sp = sp[sp > 0]
        med_spread = float(sp.median()) if len(sp) else np.nan
        for sub in SUBSETS:
            C = advantage_curve(R, ep, g, sub, seeds)
            if not len(C) or 0.0 not in set(C.k):
                continue
            a0 = float(C.loc[C.k == 0, "adv"].iloc[0])
            se0 = float(C.loc[C.k == 0, "adv_se"].iloc[0])
            real = bool(a0 > 2 * se0)
            iso = isotonic_down(C.adv.to_numpy())
            rec = dict(
                seed_set=label, endpoint=ep, group=g, subset=sub,
                n_test=int(R[(R.endpoint == ep) & (R.subset == sub)].n.iloc[0]),
                n_dft_cols=int(R[(R.endpoint == ep) & (R.group == g)].n_dft_cols.iloc[0]),
                unit=T.GROUPS[g]["unit"],
                clean_advantage_mae=a0, clean_advantage_se=se0,
                advantage_is_real=real,
                median_col_spread=med_spread,
                col_spread_min=float(sp.min()) if len(sp) else np.nan,
                col_spread_max=float(sp.max()) if len(sp) else np.nan,
            )
            if real:
                kh = first_crossing(C.k, C.adv, 0.5 * a0)
                kz = first_crossing(C.k, C.adv, 0.0)
                kh_i = first_crossing(C.k, iso, 0.5 * a0)
                kz_i = first_crossing(C.k, iso, 0.0)
                rec.update(k_half=kh, k_zero=kz,
                           k_half_isotonic=kh_i, k_zero_isotonic=kz_i,
                           abs_half=kh * med_spread if np.isfinite(kh) else np.nan,
                           abs_zero=kz * med_spread if np.isfinite(kz) else np.nan)
            else:
                rec.update(k_half=np.nan, k_zero=np.nan,
                           k_half_isotonic=np.nan, k_zero_isotonic=np.nan,
                           abs_half=np.nan, abs_zero=np.nan)
            out.append(rec)
    return pd.DataFrame(out)


def curves_table(R, seeds, label):
    rows = []
    for (ep, g), _ in R[R.group != "control"].groupby(["endpoint", "group"]):
        for sub in SUBSETS:
            C = advantage_curve(R, ep, g, sub, seeds)
            if not len(C):
                continue
            C["endpoint"], C["group"], C["subset"], C["seed_set"] = ep, g, sub, label
            rows.append(C)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main():
    R = pd.read_csv(os.path.join(HERE, "sweep_raw.csv"))
    spreads = pd.read_csv(os.path.join(HERE, "feature_spreads.csv"))
    P1 = pd.read_csv(os.path.join(HERE, "part1_semiempirical_error.csv"))

    dev = analyse(R, spreads, T.DEV_SEEDS, "dev")
    hold = analyse(R, spreads, T.HOLDOUT_SEEDS, "holdout")
    allv = analyse(R, spreads, T.DEV_SEEDS + T.HOLDOUT_SEEDS, "all8")
    TH = pd.concat([dev, hold, allv], ignore_index=True)
    TH.to_csv(os.path.join(HERE, "pm7_tolerance_results.csv"), index=False)

    CU = pd.concat([curves_table(R, T.DEV_SEEDS, "dev"),
                    curves_table(R, T.HOLDOUT_SEEDS, "holdout"),
                    curves_table(R, T.DEV_SEEDS + T.HOLDOUT_SEEDS, "all8")],
                   ignore_index=True)
    CU.to_csv(os.path.join(HERE, "tolerance_curves.csv"), index=False)

    # ---------------- the verdict table: tolerance vs MEASURED pm7 noise
    verdict = []
    for _, r in hold.iterrows():
        maps = T.GROUPS[r.group]["maps_to"]
        if maps is None:
            continue
        for method in T.SEMIEMPIRICAL_METHODS:
            m = P1[(P1.prop == maps) & (P1.method == method)]
            if not len(m):
                continue
            m = m.iloc[0]
            noise = float(m.resid_sd_affine)
            row = dict(endpoint=r.endpoint, group=r.group, subset=r.subset,
                       feature_unit=r.unit, method=method,
                       measured_property=maps, measured_n=int(m.n),
                       measured_noise=noise,
                       measured_noise_unit=m.unit,
                       mapping=T.GROUPS[r.group]["mapping"],
                       advantage_is_real=bool(r.advantage_is_real),
                       tol_half_abs=r.abs_half, tol_zero_abs=r.abs_zero,
                       k_half=r.k_half, k_zero=r.k_zero,
                       col_spread=r.median_col_spread)
            if not r.advantage_is_real:
                row["verdict"] = "untestable (no measurable clean advantage)"
                row["noise_over_tol_half"] = np.nan
            elif not np.isfinite(r.abs_half):
                row["verdict"] = "usable (tolerance beyond the swept range)"
                row["noise_over_tol_half"] = np.nan
            else:
                ratio = noise / r.abs_half if r.abs_half > 0 else np.inf
                row["noise_over_tol_half"] = ratio
                row["verdict"] = ("hopeless" if ratio >= 2 else
                                  "marginal" if ratio >= 0.8 else "usable")
            verdict.append(row)
    V = pd.DataFrame(verdict)
    V.to_csv(os.path.join(HERE, "verdict_table.csv"), index=False)

    pd.set_option("display.width", 260)
    print("=" * 110)
    print("TOLERANCE THRESHOLDS -- held-back seeds", T.HOLDOUT_SEEDS)
    print("=" * 110)
    cols = ["endpoint", "group", "subset", "n_test", "n_dft_cols",
            "clean_advantage_mae", "clean_advantage_se", "advantage_is_real",
            "k_half", "k_zero", "median_col_spread", "abs_half", "abs_zero"]
    print(hold[cols].round(4).to_string(index=False))
    print("\n--- the same on the dev seeds, for comparison ---")
    print(dev[cols].round(4).to_string(index=False))
    print("\n" + "=" * 110)
    print("VERDICT: measured semiempirical noise against measured tolerance")
    print("=" * 110)
    if len(V):
        print(V[["endpoint", "group", "subset", "method", "measured_property",
                 "measured_n", "measured_noise", "tol_half_abs", "tol_zero_abs",
                 "noise_over_tol_half", "verdict"]].round(4).to_string(index=False))
    return TH, CU, V


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    main()

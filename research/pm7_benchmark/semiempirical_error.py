"""
semiempirical_error.py -- Part 1 and Part 2.

Part 1: how far is a semiempirical quantum property from the DFT reference, and
        more to the point, how much of that distance is IRREDUCIBLE?

Why the distinction decides the question
----------------------------------------
A machine-learning model does not care what a feature's zero is or what units
it is in. If PM7 reports every dipole 0.6 D too high, the model subtracts 0.6
and loses nothing. If PM7 reports every dipole too high by a variable amount,
the model cannot undo it, and the information the feature carried is gone.

So for each property we report three numbers:

  raw MAE / raw SD      the ordinary accuracy figures, for orientation
  resid_sd_affine       the standard deviation left after fitting
                        reference ~ a * semiempirical + b
  r2_affine             how much of the reference variance that fit explains

`resid_sd_affine` is the number that matters. It is the noise a downstream model
is stuck with, in the reference property's own units. It is what Part 3 compares
against the measured tolerance threshold.

Part 2: does that irreducible noise grow with fluorine content? Semiempirical
        parameterisations are fitted largely to general organic chemistry. If
        the residual widens with n_F, the method is worst exactly where PFAS
        live, and a general-chemistry benchmark understates the problem.
"""
import os
import json
import numpy as np
import pandas as pd

import pm7_data as PD

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = HERE


def robust_spread(v, how="iqr"):
    """Scale of a property. IQR/1.349 matches a Gaussian SD but ignores outliers."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 4:
        return np.nan
    if how == "sd":
        return float(v.std(ddof=1))
    iqr = float(np.subtract(*np.percentile(v, [75, 25])))
    return iqr / 1.349 if iqr > 0 else float(v.std(ddof=1))


def affine_residual(ref, test):
    """Fit ref ~ a*test + b by least squares; return slope, intercept, resid sd, R2.

    Regressing the REFERENCE on the SEMIEMPIRICAL value is the right direction:
    the semiempirical number is what a model would be handed as a feature, and
    the question is how well it stands in for the DFT value.
    """
    ref = np.asarray(ref, float)
    test = np.asarray(test, float)
    m = np.isfinite(ref) & np.isfinite(test)
    ref, test = ref[m], test[m]
    n = len(ref)
    if n < 6 or test.std() == 0:
        return dict(n=n, slope=np.nan, intercept=np.nan,
                    resid_sd=np.nan, r2_affine=np.nan)
    a, b = np.polyfit(test, ref, 1)
    resid = ref - (a * test + b)
    # n-2 degrees of freedom: two parameters were fitted.
    sd = float(np.sqrt((resid ** 2).sum() / (n - 2)))
    sst = float(((ref - ref.mean()) ** 2).sum())
    return dict(n=n, slope=float(a), intercept=float(b), resid_sd=sd,
                r2_affine=float(1 - (resid ** 2).sum() / sst) if sst > 0 else np.nan)


def summarise_property(t):
    """One row of Part 1 for one (property, method) pair."""
    ref, test = t.ref.to_numpy(float), t.test.to_numpy(float)
    d = test - ref
    unit = t.unit.iloc[0]
    aff = affine_residual(ref, test)
    sst = float(((ref - ref.mean()) ** 2).sum())
    spread = robust_spread(ref)
    row = dict(
        prop=t.prop.iloc[0], method=t.method.iloc[0], unit=unit, n=int(len(t)),
        ref_spread_iqr=spread,
        ref_sd=float(ref.std(ddof=1)),
        raw_me=float(d.mean()),                       # signed: the systematic part
        raw_mae=float(np.abs(d).mean()),
        raw_rmse=float(np.sqrt((d ** 2).mean())),
        raw_sd=float(d.std(ddof=1)),                  # scatter about the offset
        r2_raw=float(1 - (d ** 2).sum() / sst) if sst > 0 else np.nan,
        pearson_r=float(np.corrcoef(ref, test)[0, 1]) if len(t) > 2 else np.nan,
        slope=aff["slope"], intercept=aff["intercept"],
        resid_sd_affine=aff["resid_sd"], r2_affine=aff["r2_affine"],
    )
    # the scale-relative figures: noise as a fraction of the property's own spread
    row["raw_mae_over_iqr"] = row["raw_mae"] / spread if spread and np.isfinite(spread) else np.nan
    row["resid_sd_over_iqr"] = row["resid_sd_affine"] / spread if spread and np.isfinite(spread) else np.nan
    return row


# ------------------------------------------------------------------- Part 2

def fluorination_trend(t, nbins=4):
    """Does the affine residual widen with fluorine content?

    Two readings of the same question, because neither alone is convincing:
      - a Spearman correlation between |residual| and n_F, with a permutation
        p-value, which needs no assumption about the shape of the trend;
      - the residual SD inside fluorination bins, which says how big the effect
        is rather than merely whether it exists.
    """
    ref, test = t.ref.to_numpy(float), t.test.to_numpy(float)
    nF = t.nF.to_numpy(float)
    frac = t.frac_F.to_numpy(float)
    m = np.isfinite(ref) & np.isfinite(test) & np.isfinite(nF)
    ref, test, nF, frac = ref[m], test[m], nF[m], frac[m]
    if len(ref) < 20:
        return None, None
    a, b = np.polyfit(test, ref, 1)
    resid = ref - (a * test + b)
    absr = np.abs(resid)

    def spearman(x, y):
        rx = pd.Series(x).rank().to_numpy()
        ry = pd.Series(y).rank().to_numpy()
        if rx.std() == 0 or ry.std() == 0:
            return np.nan
        return float(np.corrcoef(rx, ry)[0, 1])

    rho_n = spearman(nF, absr)
    mf = np.isfinite(frac)
    rho_f = spearman(frac[mf], absr[mf]) if mf.sum() >= 20 else np.nan
    rng = np.random.RandomState(0)
    null = np.array([spearman(rng.permutation(nF), absr) for _ in range(2000)])
    p_n = float((np.abs(null) >= abs(rho_n)).mean()) if np.isfinite(rho_n) else np.nan

    summary = dict(prop=t.prop.iloc[0], method=t.method.iloc[0],
                   unit=t.unit.iloc[0], n=int(len(ref)),
                   spearman_absresid_vs_nF=rho_n,
                   perm_p_two_sided=p_n,
                   spearman_absresid_vs_fracF=rho_f)

    # binned residual SD. Quantile edges, so each bin holds a usable count.
    edges = np.unique(np.quantile(nF, np.linspace(0, 1, nbins + 1)))
    rows = []
    if len(edges) >= 3:
        idx = np.clip(np.digitize(nF, edges[1:-1]), 0, len(edges) - 2)
        for k in range(len(edges) - 1):
            s = idx == k
            if s.sum() < 6:
                continue
            rows.append(dict(prop=t.prop.iloc[0], method=t.method.iloc[0],
                             unit=t.unit.iloc[0], bin=k,
                             nF_lo=float(edges[k]), nF_hi=float(edges[k + 1]),
                             n=int(s.sum()),
                             nF_median=float(np.median(nF[s])),
                             resid_sd=float(resid[s].std(ddof=1)),
                             resid_mae=float(absr[s].mean())))
    return summary, pd.DataFrame(rows)


# ---------------------------------------------------------------------- main

def run(verbose=True):
    paired, part1, part2, bins = [], [], [], []
    for method in PD.SEMIEMPIRICAL:
        t_all = PD.all_paired(method)
        if not len(t_all):
            continue
        paired.append(t_all)
        for prop, t in t_all.groupby("prop", sort=False):
            part1.append(summarise_property(t))
            s, b = fluorination_trend(t)
            if s is not None:
                part2.append(s)
            if b is not None and len(b):
                bins.append(b)
    P1 = pd.DataFrame(part1)
    P2 = pd.DataFrame(part2)
    BIN = pd.concat(bins, ignore_index=True) if bins else pd.DataFrame()
    PAIR = pd.concat(paired, ignore_index=True) if paired else pd.DataFrame()

    check = PD.bde_reconstruction_check()

    P1.to_csv(os.path.join(OUT, "part1_semiempirical_error.csv"), index=False)
    P2.to_csv(os.path.join(OUT, "part2_fluorination_trend.csv"), index=False)
    BIN.to_csv(os.path.join(OUT, "part2_fluorination_bins.csv"), index=False)
    PAIR.to_csv(os.path.join(OUT, "paired_values.csv"), index=False)
    json.dump(check, open(os.path.join(OUT, "bde_reconstruction_check.json"), "w"),
              indent=2)

    if verbose:
        pd.set_option("display.width", 250)
        print("=" * 100)
        print("PART 1  semiempirical vs omega-B97X-V, MEASURED on Nate's own table")
        print("=" * 100)
        cols = ["prop", "method", "unit", "n", "ref_spread_iqr", "raw_me", "raw_mae",
                "raw_sd", "r2_raw", "slope", "resid_sd_affine", "r2_affine",
                "resid_sd_over_iqr"]
        print(P1[cols].round(4).to_string(index=False))
        print("\nBDE reconstruction check (join quality, not physics):")
        print("  " + json.dumps(check))
        print("\n" + "=" * 100)
        print("PART 2  does the irreducible residual widen with fluorine content?")
        print("=" * 100)
        print(P2.round(4).to_string(index=False))
        if len(BIN):
            print()
            print(BIN.round(4).to_string(index=False))
    return P1, P2, BIN, PAIR, check


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    run()

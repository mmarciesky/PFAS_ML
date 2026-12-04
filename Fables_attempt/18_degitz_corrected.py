"""
Degitz hTTR, with the response direction established rather than assumed.

Two corrections to what came before, both from the same root cause.

I assumed "% activity" meant residual T4 binding, so that a potent compound
would drive the number down and the curve would fall. Looking at the actual
curves, it is the opposite: % activity here is T4 *displacement* activity. It
rises from about zero at the lowest dose to about one hundred at the highest.
These are ordinary increasing sigmoids.

Correction one. Script 16 tested whether the EC50 sat inside the tested window
by asking whether activity ever dropped to 50% or below. Since every curve
starts near zero, that test was satisfied by all 84 compounds automatically
and told us nothing. The right test is whether activity ever rises *above*
50%.

Correction two. Script 17 took the steepest slope and kept only negative
values, so it discarded every curve and reported a median of nan.

The lesson is the ordinary one: look at the data before writing the filter.
Both mistakes would have passed unnoticed as plausible-looking numbers.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPORTS = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\reports")
pd.set_option("display.width", 200)

cr = pd.read_csv(REPORTS / "15_degitz_concentration_response.csv")
for c in ("Median % Activity", "Min % Activity", "Max % Activity"):
    cr[c] = pd.to_numeric(cr[c], errors="coerce")
cr["logc"] = np.log10(pd.to_numeric(cr["Conc"], errors="coerce"))

print("=" * 72)
print("Which curves yield a real potency value?")
print("=" * 72)

rows = []
for (enz, dts, name), g in cr.groupby(["enzyme", "DTXSID", "Preferred_Name"]):
    g = g.dropna(subset=["logc", "Median % Activity"]).sort_values("logc")
    if len(g) < 4:
        continue
    y = g["Median % Activity"].to_numpy()
    x = g["logc"].to_numpy()

    band = (y >= 20) & (y <= 80)
    if band.sum() >= 3:
        slope = np.polyfit(x[band], y[band], 1)[0]
    else:
        slope = np.polyfit(x, y, 1)[0]

    # EC50 by linear interpolation on the first upward crossing of 50.
    ec50 = np.nan
    for i in range(len(y) - 1):
        if y[i] < 50 <= y[i + 1]:
            f = (50 - y[i]) / (y[i + 1] - y[i])
            ec50 = 10 ** (x[i] + f * (x[i + 1] - x[i]))
            break

    rows.append({
        "enzyme": enz, "DTXSID": dts, "name": name, "n_conc": len(g),
        "act_lo": y.min(), "act_hi": y.max(), "range": y.max() - y.min(),
        "slope": slope, "ec50_uM": ec50,
        "replicate_range": (g["Max % Activity"] - g["Min % Activity"]).mean(),
    })

prof = pd.DataFrame(rows)
ttr = prof[prof["enzyme"] == "hTTR"].copy()

print(f"  hTTR compounds with a curve        {len(ttr)}")
print(f"  activity rises above 50%           {int((ttr['act_hi'] >= 50).sum())}"
      f"   <- EC50 bracketed by real data")
print(f"  response range >= 30 points        {int((ttr['range'] >= 30).sum())}")
print(f"  EC50 located by interpolation      {int(ttr['ec50_uM'].notna().sum())}")
print(f"  never exceeds 20% (inactive)       {int((ttr['act_hi'] < 20).sum())}"
      f"   <- censored, must be excluded or modelled as such")

usable = ttr[ttr["ec50_uM"].notna()]
print(f"\n  USABLE REGRESSION SET: {len(usable)} compounds")
print(f"  EC50 range {usable['ec50_uM'].min():.4g} to "
      f"{usable['ec50_uM'].max():.4g} uM"
      f"  ({np.log10(usable['ec50_uM'].max() / usable['ec50_uM'].min()):.2f}"
      f" orders of magnitude)")
print(f"  log10 EC50  SD {np.log10(usable['ec50_uM']).std():.3f}")
print(f"  Hill slope median {usable['slope'].median():.1f} activity points"
      f" per decade  (IQR {usable['slope'].quantile(.25):.1f} to"
      f" {usable['slope'].quantile(.75):.1f})")

# ------------------------------------------------- noise floor
print("\n" + "=" * 72)
print("Noise floor, propagated from replicate spread through the curve")
print("=" * 72)
rr = usable["replicate_range"].mean()
slope = abs(usable["slope"].median())
print(f"  mean replicate range, hTTR : {rr:.2f} activity points")
print(f"  median Hill slope          : {slope:.1f} points per decade")
print("\n  d2 converts the range of n replicates into a standard deviation.")
for n, d2 in ((2, 1.128), (3, 1.693), (4, 2.059)):
    sigma = rr / d2
    sd_log = sigma / slope
    print(f"    n={n}: activity sigma {sigma:.2f} pts"
          f"  ->  log10 EC50 SD {sd_log:.4f}"
          f"  ->  MAE floor {sd_log * np.sqrt(2 / np.pi):.4f} log units")

sd_log3 = (rr / 1.693) / slope
floor3 = sd_log3 * np.sqrt(2 / np.pi)
spread = np.log10(usable["ec50_uM"]).std()
mean_mae = spread * np.sqrt(2 / np.pi)
print(f"\n  Taking n=3 as the middle case:")
print(f"    label SD                     {spread:.3f} log units")
print(f"    mean-prediction MAE          {mean_mae:.3f}")
print(f"    irreducible MAE floor        {floor3:.4f}")
print(f"    headroom for all features    {mean_mae - floor3:.3f}"
      f"  ({100 * (mean_mae - floor3) / mean_mae:.1f}% of baseline)")
print(f"    noise as a share of signal   {100 * floor3 / mean_mae:.2f}%")

print("\n  Measured floors elsewhere, for scale:")
for k, v in (("Degitz hTTR (this)", floor3), ("LD50, his own set", 0.243),
             ("ECOTOX EC50", 0.400), ("ECOTOX BCF", 0.390),
             ("ECOTOX pooled fish LC50", 0.406), ("ECOTOX NOEC", 0.790)):
    print(f"    {k:28s} {v:.3f}")

# ------------------------------------------------- the other eight assays
print("\n" + "=" * 72)
print("The other eight thyroid targets")
print("=" * 72)
oth = (prof[prof["enzyme"] != "hTTR"]
       .groupby("enzyme")
       .agg(compounds=("DTXSID", "nunique"),
            with_ec50=("ec50_uM", lambda s: int(s.notna().sum())),
            median_range=("range", "median"),
            replicate_range=("replicate_range", "mean"))
       .sort_values("with_ec50", ascending=False))
print(oth.to_string())
print("\n  Note how much noisier these are than hTTR: replicate ranges of"
      "\n  12-18 activity points against 2.9 for hTTR. The deiodinases are"
      "\n  the mechanistically interesting ones for the redox models, and they"
      "\n  are also the ones with few compounds and the worst precision.")

prof.to_csv(REPORTS / "18_degitz_all_curves.csv", index=False)
usable.to_csv(REPORTS / "18_degitz_httr_ec50.csv", index=False)
print(f"\nwrote 18_degitz_all_curves.csv  ({len(prof)} rows)")
print(f"wrote 18_degitz_httr_ec50.csv   ({len(usable)} compounds)")

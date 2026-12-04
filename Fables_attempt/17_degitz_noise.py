"""
Does the Degitz screen carry its own noise estimate?

It reports Median, Min and Max % Activity per point, which means replicates
were run and then summarised. We never see the individual replicates, but the
min-to-max spread across them is a direct read on measurement noise at that
point --- and for a well-behaved assay the range of n replicates relates to
the standard deviation by a known factor.

This matters because every other entry in the catalogue either has repeated
measurements we can pool (ECOTOX) or has none at all (the high-throughput
zebrafish screen), and in the second case no minimum detectable effect can be
calibrated. If Degitz carries replicate spread, it belongs in the first
category.

One caution on the conversion. For n replicates drawn from a normal
distribution the expected range is d2(n) * sigma, where d2 is the standard
control-chart constant: 1.128 for n=2, 1.693 for n=3, 2.059 for n=4. We do not
know n, so we report the implied sigma under each assumption rather than pick
one. The honest answer is a bracket, not a number.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPORTS = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\reports")
pd.set_option("display.width", 200)

D2 = {2: 1.128, 3: 1.693, 4: 2.059, 5: 2.326}

frames = []
for tag in ("single_concentration", "concentration_response"):
    df = pd.read_csv(REPORTS / f"15_degitz_{tag}.csv")
    df["sheet"] = tag
    frames.append(df)
d = pd.concat(frames, ignore_index=True)

for c in ("Median % Activity", "Min % Activity", "Max % Activity"):
    d[c] = pd.to_numeric(d[c], errors="coerce")

d["spread"] = d["Max % Activity"] - d["Min % Activity"]
ok = d[d["spread"].notna()]

print("=" * 72)
print("Degitz replicate spread, in percentage points of activity")
print("=" * 72)
print(f"  points with a reported min and max: {len(ok):,} of {len(d):,}")
if len(ok) == 0:
    print("  no replicate information present")
    raise SystemExit

print(f"  median spread {ok['spread'].median():.2f}"
      f"   mean {ok['spread'].mean():.2f}"
      f"   90th pct {ok['spread'].quantile(0.9):.2f}")
print(f"  points where min == max (single replicate?): "
      f"{int((ok['spread'] == 0).sum()):,}")

print("\n  by assay:")
per = (ok.groupby("enzyme")["spread"]
       .agg(points="size", median="median", mean="mean",
            p90=lambda s: s.quantile(0.9))
       .sort_values("median"))
print(per.to_string())

mean_range = ok["spread"].mean()
print(f"\n  implied replicate SD, mean range = {mean_range:.2f} points:")
for n, d2 in D2.items():
    print(f"    if n={n} replicates : sigma = {mean_range / d2:.2f} activity points")

# What that noise means for a potency value depends on how steeply activity
# falls with concentration. A steep curve converts a given activity error into
# a small concentration error; a shallow one magnifies it.
print("\n" + "=" * 72)
print("Converting activity noise into potency noise, hTTR")
print("=" * 72)
ttr = d[(d["enzyme"] == "hTTR") & (d["sheet"] == "concentration_response")].copy()
ttr["logc"] = np.log10(pd.to_numeric(ttr["Conc"], errors="coerce"))

# First attempt here used local finite differences and returned a median
# slope of -0.3 activity points per decade. That is impossible: these curves
# fall about ninety points across four and a half decades, so the average
# slope alone must be near -20. The finite differences were being destroyed by
# ties in concentration (diff(x) = 0 gives an infinite slope) and by
# non-monotone wobble between adjacent points.
#
# The fix is to stop looking at adjacent pairs and fit a line through the
# transition region --- the points lying between 20% and 80% activity, which
# is where the curve is approximately straight in log concentration. Least
# squares through those points is a sound estimate of the Hill slope and is
# immune to both problems.
slopes = []
for dts, g in ttr.groupby("DTXSID"):
    g = g.dropna(subset=["logc", "Median % Activity"]).sort_values("logc")
    y = g["Median % Activity"].to_numpy()
    x = g["logc"].to_numpy()
    band = (y >= 20) & (y <= 80)
    if band.sum() >= 3:
        slopes.append(np.polyfit(x[band], y[band], 1)[0])
    elif len(g) >= 4 and (y.max() - y.min()) >= 30:
        # Transition sampled too sparsely to isolate; fall back to the overall
        # gradient across the full tested window.
        slopes.append(np.polyfit(x, y, 1)[0])

slopes = np.array([s for s in slopes if np.isfinite(s) and s < 0])
print(f"  curves with a usable transition: {len(slopes)}")
print(f"  Hill slope, median {np.median(slopes):.1f} activity points"
      f" per decade of concentration")
print(f"             IQR {np.percentile(slopes, 25):.1f} to"
      f" {np.percentile(slopes, 75):.1f}")

# Use hTTR's own replicate spread, not the average across all nine assays.
# hTTR is much the tightest of them and borrowing the pooled figure would
# overstate its noise by a factor of two.
ttr_range = ok.loc[ok["enzyme"] == "hTTR", "spread"].mean()
print(f"\n  hTTR mean replicate range {ttr_range:.2f} activity points"
      f"  (pooled across all nine assays it is {mean_range:.2f})")
for n, d2 in ((2, 1.128), (3, 1.693)):
    sigma = ttr_range / d2
    implied = sigma / abs(np.median(slopes))
    print(f"  if n={n}: activity sigma {sigma:.2f} points / slope"
          f" {abs(np.median(slopes)):.1f} per decade"
          f"  ->  potency SD ~ {implied:.3f} log10 units"
          f"  -> MAE floor ~ {implied * np.sqrt(2 / np.pi):.3f}")

print("\n  For comparison, measured floors elsewhere in the catalogue:")
print("    LD50 (his own dataset)      0.243 log units")
print("    ECOTOX BCF                  0.390")
print("    ECOTOX pooled fish LC50     0.406")
print("    ECOTOX EC50                 0.400")
print("    ECOTOX NOEC                 0.790")

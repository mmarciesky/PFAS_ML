"""
04_label_noise.py  --  How noisy is a rat oral LD50?

This is the number that sets the floor on everything. If two labs measure the
same chemical and disagree by half a log unit, then no model -- however good
its features -- can score better than that disagreement. The minimum
detectable effect is built directly on it.

Acute_Oral_Toxicity.xlsx is record-level: one row per published measurement,
with a reference and a record ID. So the same chemical appears several times,
and the spread across those repeats IS the label noise. Measured, not assumed.

Two quantities come out of this:

  sd_within   the spread among repeat measurements of one chemical
  sd_mean     the noise left in a chemical's AVERAGED label, which is what a
              model actually trains on: sd_within / sqrt(n_records)

Writes reports/04_label_noise.txt and labels/ld50_rat_oral_aggregated.csv
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ML   = Path(r"C:\Users\nateb\Documents\ML")
TOX  = ML / "Toxicology_Model" / "Data"
HERE = ML / "Fables_attempt"
(HERE / "reports").mkdir(parents=True, exist_ok=True)
(HERE / "labels").mkdir(parents=True, exist_ok=True)

LINES = []
def say(s=""):
    print(s, flush=True)
    LINES.append(str(s))

df = pd.read_excel(TOX / "Acute_Oral_Toxicity.xlsx")
say(f"raw rows  {len(df)}")
say()

say("COLUMN VALUES THAT DECIDE THE FILTERS")
for c in ["Endpoint", "Units", "Response Modifier", "Data Type", "Mixture", "Sex", "Species"]:
    if c in df.columns:
        vc = df[c].astype(str).value_counts(dropna=False).head(8)
        say(f"  {c}")
        for k, v in vc.items():
            say(f"      {str(k)[:48]:48s} {v}")
say()

# ------------------------------------------------------------------ filters
# Each filter gets reported so the attrition is visible, not hidden.
def step(frame, mask, label):
    out = frame[mask]
    say(f"  {label:48s} {len(frame):>6} -> {len(out):>6}")
    return out

say("FILTERING TO CLEAN SINGLE-SUBSTANCE LD50 VALUES")
d = df.copy()
d = step(d, d["Endpoint"].astype(str).str.upper().eq("LD50"), "Endpoint == LD50")
d = step(d, d["Species"].astype(str).str.lower().eq("rat"), "Species == Rat")
d = step(d, d["Route"].astype(str).str.lower().eq("oral"), "Route == Oral")

d["Response_num"] = pd.to_numeric(d["Response"], errors="coerce")
d = step(d, d["Response_num"].notna() & (d["Response_num"] > 0), "Response numeric and > 0")

# Units must be a single consistent scale or the spread is meaningless.
units = d["Units"].astype(str).str.strip().str.lower()
main_unit = units.value_counts().idxmax()
say(f"  dominant unit                                    '{main_unit}'")
d = step(d, units.eq(main_unit), f"Units == {main_unit}")

# A censored value ("> 5000") is not a measurement of the same kind.
if "Response Modifier" in d.columns:
    mod = d["Response Modifier"].astype(str).str.strip().str.lower()
    d = step(d, mod.isin(["nan", "", "=", "none"]), "uncensored (no >, <, ~ modifier)")

if "Mixture" in d.columns:
    mx = d["Mixture"].astype(str).str.strip().str.lower()
    d = step(d, ~mx.isin(["true", "yes", "1"]), "not a mixture")

if "Percent Active" in d.columns:
    pa = pd.to_numeric(d["Percent Active"], errors="coerce")
    d = step(d, pa.isna() | (pa >= 99), "Percent Active >= 99 (or unstated)")

d = step(d, d["CASRN"].notna(), "CASRN present")
say()

# -------------------------------------------------------- the noise itself
d["logLD50"] = np.log10(d["Response_num"])
g = d.groupby("CASRN")["logLD50"]
sizes = g.size()

say("REPLICATE STRUCTURE")
say(f"  chemicals (unique CASRN)        {len(sizes)}")
say(f"  with 1 record                   {(sizes == 1).sum()}")
say(f"  with 2-4 records                {((sizes >= 2) & (sizes <= 4)).sum()}")
say(f"  with 5+ records                 {(sizes >= 5).sum()}")
say(f"  median records per chemical     {sizes.median():.0f}")
say()

rep = sizes[sizes >= 2].index
sd_within = g.std(ddof=1).loc[rep].dropna()
rng = (g.max() - g.min()).loc[rep].dropna()

# Pooled estimate is the right one: it weights each chemical by its degrees of
# freedom instead of letting a 2-record chemical count as much as a 20-record one.
ss = ((g.apply(lambda s: ((s - s.mean()) ** 2).sum())).loc[rep]).sum()
dof = (sizes.loc[rep] - 1).sum()
sd_pooled = float(np.sqrt(ss / dof))

say("LABEL NOISE, log10(mg/kg)")
say(f"  chemicals with repeats          {len(sd_within)}")
say(f"  pooled sd_within                {sd_pooled:.4f}   <-- per single measurement")
say(f"  median per-chemical sd          {sd_within.median():.4f}")
say(f"  mean per-chemical sd            {sd_within.mean():.4f}")
say(f"  median max-min range            {rng.median():.4f}")
say(f"  90th pct max-min range          {np.percentile(rng, 90):.4f}")
say()

agg = pd.DataFrame({
    "CASRN": sizes.index,
    "logLD50_mean": g.mean().values,
    "logLD50_median": g.median().values,
    "n_records": sizes.values,
    "sd_within": g.std(ddof=1).values,
})
agg["sd_of_mean"] = sd_pooled / np.sqrt(agg["n_records"])

say("NOISE IN THE AVERAGED LABEL  (what a model is actually fit to)")
for n in [1, 2, 3, 5, 10]:
    say(f"  chemical with {n:>2} record(s): sd_of_mean = {sd_pooled/np.sqrt(n):.4f}")
say(f"  across this set: median sd_of_mean {agg['sd_of_mean'].median():.4f}, "
    f"mean {agg['sd_of_mean'].mean():.4f}")
say()

say("WHAT THIS IMPLIES FOR A MODEL'S BEST POSSIBLE SCORE")
# A perfect model predicts the true value; the residual it still shows is the
# noise in the label it is being scored against. For a normal error, the mean
# absolute deviation is sd * sqrt(2/pi).
mad = agg["sd_of_mean"].mean() * np.sqrt(2 / np.pi)
say(f"  irreducible MAE against averaged labels  ~{mad:.4f} log units")
say(f"  irreducible MAE if every label were a single record  "
    f"~{sd_pooled*np.sqrt(2/np.pi):.4f} log units")
say()

agg.to_csv(HERE / "labels" / "ld50_rat_oral_aggregated.csv", index=False)
(HERE / "reports" / "04_label_noise.txt").write_text("\n".join(LINES), encoding="utf-8")
say(f"wrote {HERE / 'labels' / 'ld50_rat_oral_aggregated.csv'}  ({len(agg)} chemicals)")
say(f"wrote {HERE / 'reports' / '04_label_noise.txt'}")

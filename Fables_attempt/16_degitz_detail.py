"""
Detail on the Degitz thyroid screen, and on the EPA ion-exchange selectivity
sheet.

Two questions about Degitz that decide whether it is a real target.

First, are the concentration-response curves actually fittable? Eleven or
twelve concentrations per compound is promising, but a curve only yields a
potency value if the response actually moves across those concentrations. A
compound that sits at 100% activity from the lowest dose to the highest is
inactive, and an inactive compound contributes a censored label, not a
measurement --- the same problem as ">5000 mg/kg" in the LD50 set. So we count
how many of the 84 hTTR compounds show enough response range to fit.

Second, how is the set spread across the fluorination range? Nate's platform
has to handle PFAS and their replacements, and a replacement may carry one
fluorine. A set that is all C8 perfluoroalkyls would teach nothing about the
short end. We can read chain length off the preferred names here without
waiting for structures.

The ion-exchange question is simpler: figure_05 carries a column literally
named chain_length next to one named selectivity, which means the incumbent
descriptor is sitting in the file. We want to know how many distinct compounds
that covers.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DL = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\audit2\dl")
REPORTS = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\reports")
pd.set_option("display.width", 220)

cr = pd.read_csv(REPORTS / "15_degitz_concentration_response.csv")
sc = pd.read_csv(REPORTS / "15_degitz_single_concentration.csv")

print("=" * 72)
print("Degitz hTTR concentration-response: are the curves fittable?")
print("=" * 72)

ttr = cr[cr["enzyme"] == "hTTR"].copy()
ttr["act"] = pd.to_numeric(ttr["Median % Activity"], errors="coerce")

prof = (ttr.groupby(["DTXSID", "Preferred_Name"])
        .agg(n_conc=("Conc", "nunique"),
             act_min=("act", "min"),
             act_max=("act", "max"),
             conc_lo=("Conc", "min"),
             conc_hi=("Conc", "max"))
        .reset_index())
prof["range"] = prof["act_max"] - prof["act_min"]

# A curve needs to fall far enough to locate a midpoint. Below 50% activity at
# the top dose means the EC50 is inside the tested window; otherwise the
# potency value is an extrapolation and should be treated as censored.
prof["crosses_50"] = prof["act_min"] <= 50
prof["range_ge_30"] = prof["range"] >= 30

print(f"  compounds with hTTR curves      {len(prof)}")
print(f"  response range >= 30 points     {int(prof['range_ge_30'].sum())}")
print(f"  activity drops to <= 50%        {int(prof['crosses_50'].sum())}"
      f"   <- EC50 inside the tested window")
print(f"  both                            "
      f"{int((prof['crosses_50'] & prof['range_ge_30']).sum())}")
print(f"  flat / inactive (range < 10)    {int((prof['range'] < 10).sum())}")
print(f"\n  tested concentration window: {prof['conc_lo'].min():.4g} to "
      f"{prof['conc_hi'].max():.4g} uM")
print(f"  median response range: {prof['range'].median():.1f} points")

print("\n  the ten strongest responders:")
print(prof.nsmallest(10, "act_min")[
    ["Preferred_Name", "n_conc", "act_min", "act_max", "range"]
].to_string(index=False))


# ------------------------------------------------- fluorination spread
def fluorinated_carbons(name):
    """Read a perfluoroalkyl chain length out of a preferred name.

    This is a coarse reading and only used to describe the spread of the set,
    never as a feature. Structures from stage 3 replace it.
    """
    s = str(name).lower()
    # n:m fluorotelomer notation, e.g. "6:2 fluorotelomer sulfonic acid"
    m = re.match(r"^\s*(\d+):(\d+)\b", s)
    if m:
        return int(m.group(1))
    GREEK = {"methan": 1, "ethan": 2, "propan": 3, "butan": 4, "pentan": 5,
             "hexan": 6, "heptan": 7, "octan": 8, "nonan": 9, "decan": 10,
             "undecan": 11, "dodecan": 12, "tridecan": 13, "tetradecan": 14,
             "hexadecan": 16, "octadecan": 18,
             "propano": 3, "butano": 4, "pentano": 5, "hexano": 6,
             "heptano": 7, "octano": 8, "nonano": 9, "decano": 10,
             "undecano": 11, "dodecano": 12}
    if "perfluoro" in s or "fluoro" in s:
        for stem, n in sorted(GREEK.items(), key=lambda kv: -len(kv[0])):
            if stem in s:
                return n
    if "trifluoromethyl" in s or "trifluoro" in s:
        return 1
    return np.nan


uniq = sc[["DTXSID", "Preferred_Name", "CASRN"]].drop_duplicates("DTXSID").copy()
uniq["n_cf"] = uniq["Preferred_Name"].map(fluorinated_carbons)

print("\n" + "=" * 72)
print("Degitz: spread across the fluorination range (134 screened compounds)")
print("=" * 72)
print(f"  chain length read from the name for "
      f"{int(uniq['n_cf'].notna().sum())} of {len(uniq)}")
bins = uniq["n_cf"].value_counts().sort_index()
for k, v in bins.items():
    print(f"    {int(k):>3} fluorinated carbons : {v:>3} compounds  "
          f"{'#' * int(v)}")
short = uniq[uniq["n_cf"] <= 3]
print(f"\n  compounds at 3 or fewer fluorinated carbons: {len(short)}"
      f"   <- the replacement end of the range")
if len(short):
    print("    " + "\n    ".join(short["Preferred_Name"].astype(str).head(14)))

uniq.to_csv(REPORTS / "16_degitz_compounds.csv", index=False)
prof.to_csv(REPORTS / "16_degitz_httr_curves.csv", index=False)

# ------------------------------------------------- AEX selectivity
print("\n" + "=" * 72)
print("EPA anion-exchange selectivity, figure_05")
print("=" * 72)
al = pd.ExcelFile(DL / "AEX_PFAS_figure_data_V1.xlsx")
f5 = al.parse("figure_05")
print(f"  {len(f5)} rows")
print(f"  resins      : {f5['resin'].dropna().unique().tolist()}")
print(f"  counter ions: {f5['counter_ion'].dropna().unique().tolist()}")
print(f"  classes     : {f5['chemical_class'].dropna().unique().tolist()}")
print(f"  chain lengths: {sorted(f5['chain_length'].dropna().unique().tolist())}")
print(f"  sources     : {f5['data_source'].dropna().unique().tolist()}")
print(f"\n  distinct class x chain combinations (i.e. distinct compounds): "
      f"{f5.groupby(['chemical_class', 'chain_length']).ngroups}")
print("\n  selectivity by class and chain length:")
piv = f5.pivot_table(index=["chemical_class", "chain_length"],
                     columns="resin", values="selectivity", aggfunc="mean")
print(piv.to_string())

for sh in ("figure_06_panel_a", "figure_06_panel_b"):
    df = al.parse(sh)
    print(f"\n  [{sh}] distinct chemicals: {df['chemical'].nunique()}")
    print(f"     {df['chemical'].dropna().unique().tolist()[:20]}")

f5.to_csv(REPORTS / "16_aex_selectivity.csv", index=False)
print(f"\nwrote 16_degitz_compounds.csv, 16_degitz_httr_curves.csv, "
      f"16_aex_selectivity.csv")

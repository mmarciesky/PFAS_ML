"""
Stage 2 on ECOTOX: how much fluorine-containing chemistry is in here, and is
any of it dense enough to train on?

A word on how we find the fluorinated compounds, because this is where the
analysis could go wrong quietly.

ECOTOX ships no structures. It gives a CAS number, a name, and a DTXSID. So
the first pass has to work from names, and names are treacherous. "Fluorene",
"fluoranthene" and "fluorescein" all look fluorinated and contain no fluorine
at all --- they are named for fluorescence, not the halogen. Meanwhile half the
modern pesticide catalogue carries a CF3 group behind a trade name that never
says so: trifluralin, fipronil, flufenacet.

So the name pass is deliberately a *floor*, not an estimate. It matches the
substituent prefix "fluoro" and the explicit PFAS vocabulary, and it excludes
the fluorescence words by name. Every count it produces is a number we can
defend as real. The compounds it misses get picked up in stage 3, which
resolves DTXSIDs to actual structures and counts fluorine atoms properly.

Read the numbers here as "at least this much", never "this much".
"""

from pathlib import Path

import pandas as pd

DL = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\audit2\dl")
ROOT = next((DL / "ecotox").rglob("tests.txt")).parent      # results.txt, tests.txt
VAL = next((DL / "ecotox").rglob("chemicals.txt")).parent   # chemicals.txt, species.txt
REPORTS = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\reports")
REPORTS.mkdir(exist_ok=True)

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 60)

# ---------------------------------------------------------------- chemicals
chem = pd.read_csv(
    VAL / "chemicals.txt", sep="|", dtype=str, encoding="utf-8",
    encoding_errors="replace", on_bad_lines="warn",
)
chem["chemical_name"] = chem["chemical_name"].fillna("")
low = chem["chemical_name"].str.lower()

# Words that merely sound fluorinated.
FLUORESCENCE = ("fluoren", "fluoranth", "fluoresc", "fluorone", "fluorane")
sounds_only = low.str.contains("|".join(FLUORESCENCE), regex=True)

# The substituent prefix, plus the PFAS vocabulary spelled out.
ORGANOFLUORINE = (
    "fluoro", "perfluor", "polyfluor", "fluorinated",
    "pfoa", "pfos", "pfba", "pfbs", "pfhxa", "pfhxs", "pfna", "pfda",
    "pfpea", "pfhpa", "pfunda", "pfdoda", "genx", "hfpo", "fosa",
    "telomer", "fluorotelomer", "pfas",
)
looks_organo = low.str.contains("|".join(ORGANOFLUORINE), regex=True)

# Inorganic fluoride salts: real fluorine, not organofluorine. Counted apart.
inorganic = low.str.contains(r"fluorid|fluorosilic|fluoborat|fluoroborat", regex=True)

chem["is_organofluorine"] = looks_organo & ~sounds_only
chem["is_inorganic_f"] = inorganic & ~chem["is_organofluorine"]

n_org = int(chem["is_organofluorine"].sum())
n_inorg = int(chem["is_inorganic_f"].sum())
print(f"chemicals in ECOTOX              {len(chem):>8,}")
print(f"  organofluorine by name (floor) {n_org:>8,}")
print(f"  inorganic fluoride salts       {n_inorg:>8,}")
print(f"  excluded as fluorescence words {int(sounds_only.sum()):>8,}")
print(f"  carry a DTXSID                 {int(chem['dtxsid'].notna().sum()):>8,}"
      f"  ({100 * chem['dtxsid'].notna().mean():.1f}%)")

org_cas = set(chem.loc[chem["is_organofluorine"], "cas_number"])

# ---------------------------------------------------------------- tests
tests = pd.read_csv(
    ROOT / "tests.txt", sep="|", dtype=str, encoding="utf-8",
    encoding_errors="replace", on_bad_lines="warn",
    usecols=["test_id", "test_cas", "species_number", "study_type",
             "test_type", "exposure_type", "media_type",
             "exposure_duration_mean", "exposure_duration_unit"],
)
tests["is_org"] = tests["test_cas"].isin(org_cas)
org_tests = tests[tests["is_org"]]
print(f"\ntests total                      {len(tests):>8,}")
print(f"  on organofluorine compounds    {len(org_tests):>8,}")
print(f"  distinct such compounds tested {org_tests['test_cas'].nunique():>8,}")

# ---------------------------------------------------------------- results
res = pd.read_csv(
    ROOT / "results.txt", sep="|", dtype=str, encoding="utf-8",
    encoding_errors="replace", on_bad_lines="warn",
    usecols=["result_id", "test_id", "endpoint", "effect", "measurement",
             "conc1_mean", "conc1_mean_op", "conc1_unit",
             "bcf1_mean", "bcf1_mean_op", "bcf1_unit",
             "obs_duration_mean", "obs_duration_unit"],
)
print(f"results total                    {len(res):>8,}")

merged = res.merge(
    org_tests[["test_id", "test_cas", "species_number", "study_type", "media_type"]],
    on="test_id", how="inner",
)
print(f"  on organofluorine compounds    {len(merged):>8,}")
print(f"  distinct such compounds        {merged['test_cas'].nunique():>8,}")

merged = merged.merge(
    chem[["cas_number", "chemical_name"]],
    left_on="test_cas", right_on="cas_number", how="left",
)

# ------------------------------------------------- what is a usable label?
# A label is usable if it carries a number and that number is not censored.
# ">1000" and "<0.1" are not measurements; they are statements about the
# limits of the experiment. Keeping them would poison a regression.
num = pd.to_numeric(merged["conc1_mean"], errors="coerce")
op = merged["conc1_mean_op"].fillna("")
merged["usable_conc"] = num.notna() & (num > 0) & (op.str.strip() == "")

bcf = pd.to_numeric(merged["bcf1_mean"], errors="coerce")
bop = merged["bcf1_mean_op"].fillna("")
merged["usable_bcf"] = bcf.notna() & (bcf > 0) & (bop.str.strip() == "")

print(f"\n  with an uncensored concentration {int(merged['usable_conc'].sum()):>8,}")
print(f"  with an uncensored BCF           {int(merged['usable_bcf'].sum()):>8,}")
print(f"  censored concentrations dropped  {int((num.notna() & (op.str.strip() != '')).sum()):>8,}")

# ------------------------------------------------- endpoint density
print("\n=== top endpoints, organofluorine, uncensored ===")
good = merged[merged["usable_conc"]]
tab = (good.groupby("endpoint")
       .agg(records=("result_id", "size"), compounds=("test_cas", "nunique"),
            species=("species_number", "nunique"))
       .sort_values("compounds", ascending=False))
print(tab.head(25).to_string())

print("\n=== endpoint x species, the modelable cells (>=25 compounds) ===")
cell = (good.groupby(["endpoint", "species_number"])
        .agg(records=("result_id", "size"), compounds=("test_cas", "nunique"))
        .reset_index())
cell = cell[cell["compounds"] >= 25].sort_values("compounds", ascending=False)
sp = pd.read_csv(VAL / "species.txt", sep="|", dtype=str, encoding="utf-8",
                 encoding_errors="replace",
                 usecols=["species_number", "common_name", "latin_name", "ecotox_group"])
cell = cell.merge(sp, on="species_number", how="left")
print(cell.head(40).to_string(index=False))

print("\n=== BCF records on organofluorine compounds ===")
bcf_rows = merged[merged["usable_bcf"]]
if len(bcf_rows):
    print(f"  records {len(bcf_rows):,}   compounds {bcf_rows['test_cas'].nunique():,}"
          f"   species {bcf_rows['species_number'].nunique():,}")
    print("\n  by unit:")
    print(bcf_rows["bcf1_unit"].value_counts().head(10).to_string())
    print("\n  compounds with the most BCF records:")
    top = (bcf_rows.groupby("chemical_name")
           .agg(records=("result_id", "size"), species=("species_number", "nunique"))
           .sort_values("records", ascending=False).head(20))
    print(top.to_string())

# ------------------------------------------------- save
out = REPORTS / "11_ecotox_organofluorine.csv"
good.to_csv(out, index=False)
print(f"\nwrote {out}  ({len(good):,} rows)")

bout = REPORTS / "11_ecotox_bcf.csv"
bcf_rows.to_csv(bout, index=False)
print(f"wrote {bout}  ({len(bcf_rows):,} rows)")

cout = REPORTS / "11_ecotox_chemicals_flagged.csv"
chem.to_csv(cout, index=False)
print(f"wrote {cout}  ({len(chem):,} rows)")

"""
Stage 4: which of the ECOTOX cells is actually worth modelling?

Stage 2 counted compounds. Counting is the easy half. A cell with 220
compounds and a label nobody can reproduce is worth less than a cell with 100
compounds and a label that holds to a quarter of a log unit. So this stage
asks three harder questions.

QUESTION ONE: is the label a measurement or a test-design artifact?

ECOTOX's endpoints are not equivalent. LC50, EC50 and AC50 are interpolated
potency values --- you fit the dose-response curve and read off the
concentration at half effect. They are properties of the chemical. NOEC and
LOEC are different animals. The NOEC is the highest concentration at which
nobody saw an effect, which means it is pinned to whichever concentrations the
experimenter happened to choose. Double the dose spacing and the NOEC moves,
though the chemical has not changed. That is why NOEC is the largest cell in
the dataset and still the weakest target.

So we separate them and report them apart. The 220-compound NOEC cell is not
comparable to the 103-compound AC50 cell, and treating them as interchangeable
would be the kind of mistake that only shows up after you have trained
something.

QUESTION TWO: how noisy is the label?

We can measure this rather than assume it. Where the same compound was tested
on the same species for the same endpoint more than once, the spread across
those repeats is irreducible --- no model can predict it, because the
experiments themselves disagree. Take the pooled within-group standard
deviation, convert to a mean absolute deviation, and that is the floor. An
expected effect smaller than the floor is not detectable at any sample size.
This is the same calculation we ran on LD50, where it came out at 0.243 log
units.

QUESTION THREE: how many independent studies, not records?

A cell with 500 records from 12 papers has 12 independent units, not 500. Our
standard errors --- and therefore the minimum detectable effect --- scale with
the independent count. Counting records would make every cell look about six
times better than it is. So we count distinct references too.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DL = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\audit2\dl")
ROOT = next((DL / "ecotox").rglob("tests.txt")).parent
VAL = next((DL / "ecotox").rglob("chemicals.txt")).parent
REPORTS = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\reports")

pd.set_option("display.width", 220)

# Interpolated potency values: properties of the chemical.
INTERPOLATED = {"LC50", "EC50", "AC50", "IC50", "LD50", "EC10", "AC10", "LC10",
                "EC25", "AC05", "AC20", "BMD10", "ACC", "AC1std"}
# Threshold values: pinned to the dose ladder the experimenter chose.
THRESHOLD = {"NOEC", "LOEC", "NOEL", "LOEL", "NR", "NR-ZERO", "NR-LETH"}

good = pd.read_csv(REPORTS / "11_ecotox_organofluorine.csv", dtype=str, low_memory=False)
good["conc"] = pd.to_numeric(good["conc1_mean"], errors="coerce")

# Attach the reference, so we can count independent studies.
tests = pd.read_csv(ROOT / "tests.txt", sep="|", dtype=str, encoding="utf-8",
                    encoding_errors="replace", on_bad_lines="warn",
                    usecols=["test_id", "reference_number"])
good = good.merge(tests, on="test_id", how="left")

sp = pd.read_csv(VAL / "species.txt", sep="|", dtype=str, encoding="utf-8",
                 encoding_errors="replace",
                 usecols=["species_number", "common_name", "ecotox_group"])
good = good.merge(sp, on="species_number", how="left")

good["kind"] = np.where(good["endpoint"].isin(INTERPOLATED), "interpolated",
                 np.where(good["endpoint"].isin(THRESHOLD), "threshold", "other"))

# A concentration is only comparable to another concentration in the same
# unit. mg/L dominates aquatic work; we restrict to it rather than attempt
# conversions that need molecular weights we do not yet have.
print("=== concentration units, interpolated endpoints ===")
print(good.loc[good["kind"] == "interpolated", "conc1_unit"]
      .value_counts().head(12).to_string())

MASS_PER_VOL = {"mg/L", "ug/L", "ng/L", "mg/dm3", "ug/dm3", "ppb", "ppm"}
TO_MGL = {"mg/L": 1.0, "mg/dm3": 1.0, "ppm": 1.0,
          "ug/L": 1e-3, "ug/dm3": 1e-3, "ppb": 1e-3, "ng/L": 1e-6}

aq = good[good["conc1_unit"].isin(MASS_PER_VOL) & good["conc"].notna()].copy()
aq["mgL"] = aq["conc"] * aq["conc1_unit"].map(TO_MGL)
aq = aq[aq["mgL"] > 0]
aq["log_mgL"] = np.log10(aq["mgL"])
print(f"\naquatic records on a common mg/L scale: {len(aq):,}"
      f"   compounds {aq['test_cas'].nunique():,}")


def noise_floor(frame, label):
    """Pooled within-group SD across repeats, and the MAE floor it implies.

    Grouping is compound x species x endpoint. Groups of one contribute
    nothing and are dropped. The SD-to-MAE conversion assumes normal errors:
    E|x| = sigma * sqrt(2/pi).
    """
    g = frame.groupby(["test_cas", "species_number", "endpoint"])["log_mgL"]
    counts = g.count()
    multi = counts[counts >= 2]
    if len(multi) == 0:
        print(f"  {label}: no repeated measurements")
        return
    sds = g.std().loc[multi.index]
    n = multi.values
    pooled = np.sqrt(np.sum((n - 1) * sds.values ** 2) / np.sum(n - 1))
    print(f"  {label}:")
    print(f"      replicate groups {len(multi):,}   measurements {int(n.sum()):,}")
    print(f"      pooled within-group SD {pooled:.3f} log units")
    print(f"      implied irreducible MAE {pooled * np.sqrt(2 / np.pi):.3f} log units")
    print(f"      median repeats per group {int(np.median(n))}"
          f"   max {int(n.max())}")


print("\n=== label noise floor, measured from repeats ===")
for kind in ("interpolated", "threshold"):
    noise_floor(aq[aq["kind"] == kind], kind)
for ep in ("LC50", "EC50", "AC50", "NOEC"):
    noise_floor(aq[aq["endpoint"] == ep], ep)

# ------------------------------------------------ the candidate cells
print("\n=== candidate cells, ranked by independent studies ===")
cells = (aq.groupby(["kind", "endpoint", "common_name", "ecotox_group"])
         .agg(compounds=("test_cas", "nunique"),
              records=("log_mgL", "size"),
              studies=("reference_number", "nunique"),
              spread=("log_mgL", lambda s: s.max() - s.min()),
              sd=("log_mgL", "std"))
         .reset_index())
cells = cells[cells["compounds"] >= 30].sort_values(
    ["kind", "compounds"], ascending=[True, False])
print(cells.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

# ------------------------------------------------ pooled fish acute mortality
# One species gives 55-82 compounds. Acute fish LC50 is a standardised assay
# and the species effect is modest next to the chemical effect, so pooling
# across fish buys a much larger set at the cost of a species term. Worth
# measuring before deciding.
print("\n=== pooled acute fish LC50 ===")
fish = aq[(aq["endpoint"] == "LC50")
          & aq["ecotox_group"].fillna("").str.contains("Fish")]
print(f"  compounds {fish['test_cas'].nunique():,}   records {len(fish):,}"
      f"   species {fish['species_number'].nunique():,}"
      f"   studies {fish['reference_number'].nunique():,}")
print(f"  log10 mg/L  range {fish['log_mgL'].min():.2f} to {fish['log_mgL'].max():.2f}"
      f"   SD {fish['log_mgL'].std():.2f}")
noise_floor(fish, "pooled fish LC50")

print("\n=== pooled aquatic invertebrate EC50 ===")
inv = aq[(aq["endpoint"] == "EC50")
         & aq["ecotox_group"].fillna("").str.contains("Crustacean|Insect", regex=True)]
print(f"  compounds {inv['test_cas'].nunique():,}   records {len(inv):,}"
      f"   species {inv['species_number'].nunique():,}"
      f"   studies {inv['reference_number'].nunique():,}")

# ------------------------------------------------ BCF
print("\n=== BCF, harmonised ===")
bcf = pd.read_csv(REPORTS / "11_ecotox_bcf.csv", dtype=str, low_memory=False)
bcf["v"] = pd.to_numeric(bcf["bcf1_mean"], errors="coerce")
# BCF is dimensionless in principle; the units here are all volume per mass
# of organism, differing only by factors of a thousand.
TO_LKG = {"L/kg": 1.0, "ml/g": 1.0, "kg/L": 1.0, "g/ml": 1.0,
          "L/g": 1e3, "L/mg": 1e6, "ml/kg": 1e-3}
bcf["lkg"] = bcf["v"] * bcf["bcf1_unit"].map(TO_LKG)
bh = bcf[bcf["lkg"] > 0].copy()
bh["log_bcf"] = np.log10(bh["lkg"])
print(f"  harmonised records {len(bh):,} of {len(bcf):,}"
      f"   compounds {bh['test_cas'].nunique():,}"
      f"   species {bh['species_number'].nunique():,}")
print(f"  log10 BCF  range {bh['log_bcf'].min():.2f} to {bh['log_bcf'].max():.2f}"
      f"   SD {bh['log_bcf'].std():.2f}")
g = bh.groupby(["test_cas", "species_number"])["log_bcf"]
c = g.count()
m = c[c >= 2]
if len(m):
    sds = g.std().loc[m.index]
    n = m.values
    pooled = np.sqrt(np.sum((n - 1) * sds.values ** 2) / np.sum(n - 1))
    print(f"  replicate groups {len(m):,}   pooled SD {pooled:.3f}"
          f"   implied MAE floor {pooled * np.sqrt(2 / np.pi):.3f} log units")

aq.to_csv(REPORTS / "13_ecotox_aquatic_mgL.csv", index=False)
bh.to_csv(REPORTS / "13_ecotox_bcf_harmonised.csv", index=False)
print(f"\nwrote 13_ecotox_aquatic_mgL.csv  ({len(aq):,} rows)")
print(f"wrote 13_ecotox_bcf_harmonised.csv  ({len(bh):,} rows)")

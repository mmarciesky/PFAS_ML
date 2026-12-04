"""Which molecules are worth running DFT on next, for logKow and logKaw.

A molecule is a candidate when it has an experimental reference value but no DFT
value yet. Two groups are treated differently:

  PFAS            every one is worth running - there are few of them and they are
                  the whole point. Written out in full.
  Fluorinated     thousands are missing, so this ranks them by what makes a run
                  cheap and informative: few heavy atoms (cost) and many fluorines
                  (relevance), and prints the counts per cell so a batch can be
                  chosen deliberately rather than by eye.

Writes:
  dft_candidates_PFAS.csv           every missing PFAS, both properties
  dft_candidates_fluorinated.csv    every missing fluorinated, ranked
  dft_candidates_counts.csv         the n_F x heavy_atoms grid
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

pref = pd.read_csv(os.path.join(HERE, "experimental_reference_preferred.csv"))
mydft = pd.read_csv(os.path.join(HERE, "data", "MY_DFT_Partition_Coefficents.csv"))
have = set(mydft.Inchikey)

# Only real measurements. tier "computed" is COSMO-RS filling a gap, not a reference.
exp = pref[pref.tier.isin(["primary", "disputed"])].copy()
exp["has_dft"] = exp.inchikey.isin(have)
miss = exp[~exp.has_dft].copy()

print("experimental values without a DFT value: %d" % len(miss))
print(miss.groupby(["klass", "prop"]).size().to_string())

# ---------------------------------------------------------------- PFAS: all of them
pfas = miss[miss.klass == "PFAS"].copy()
pfas["runnable_under_ceiling"] = pfas.heavy_atoms <= 31
pfas = pfas.sort_values(["prop", "heavy_atoms"])
cols = ["smiles", "prop", "value", "abbrev", "inchikey", "heavy_atoms", "n_F",
        "strong_acid", "tier", "sources_used", "runnable_under_ceiling"]
pfas[cols].to_csv(os.path.join(HERE, "dft_candidates_PFAS.csv"), index=False)
print("\nwrote dft_candidates_PFAS.csv  (%d rows, %d unique molecules, %d under the ceiling)"
      % (len(pfas), pfas.inchikey.nunique(), int(pfas.runnable_under_ceiling.sum())))
print(pfas.groupby(["prop", "runnable_under_ceiling"]).size().to_string())

# ---------------------------------------------------------------- fluorinated: ranked
fl = miss[miss.klass != "PFAS"].copy()
# Cheap first, fluorine-rich first. Heavy-atom count drives cost superlinearly, so it
# leads; within a size band, more fluorine is more relevant to this project.
fl["F_fraction"] = fl.n_F / fl.heavy_atoms
fl = fl.sort_values(["heavy_atoms", "n_F"], ascending=[True, False])
fl[["smiles", "prop", "value", "inchikey", "heavy_atoms", "n_F", "F_fraction",
    "tier", "sources_used"]].to_csv(
        os.path.join(HERE, "dft_candidates_fluorinated.csv"), index=False)
print("\nwrote dft_candidates_fluorinated.csv  (%d rows)" % len(fl))

# ---------------------------------------------------------------- the grid
ha_bins = [0, 6, 8, 10, 12, 15, 20, 25, 31, 999]
ha_lab = ["<=6", "7-8", "9-10", "11-12", "13-15", "16-20", "21-25", "26-31", ">31"]
nf_bins = [0, 1, 2, 3, 5, 8, 12, 999]
nf_lab = ["1", "2", "3", "4-5", "6-8", "9-12", "13+"]

fl["ha_band"] = pd.cut(fl.heavy_atoms, ha_bins, labels=ha_lab)
fl["nf_band"] = pd.cut(fl.n_F, nf_bins, labels=nf_lab)
grid = pd.crosstab(fl.nf_band, fl.ha_band)
grid.to_csv(os.path.join(HERE, "dft_candidates_counts.csv"))

print("\n=== fluorinated candidates: how many, by fluorine count x heavy atoms ===")
print("(columns are heavy atoms - cost; rows are number of F - relevance)")
print(grid.to_string())

print("\n--- cumulative count if you take everything at or below a size ---")
run = 0
for lab in ha_lab:
    n = int(grid[lab].sum()) if lab in grid.columns else 0
    run += n
    print("   up to %-6s %5d molecules   (cumulative %d)" % (lab, n, run))

print("\n--- the cheap, fluorine-rich corner: <=10 heavy atoms ---")
cheap = fl[fl.heavy_atoms <= 10]
print("%d molecules, of which %d have 4+ fluorines" % (len(cheap), int((cheap.n_F >= 4).sum())))
print(cheap.sort_values(["n_F", "heavy_atoms"], ascending=[False, True])
      [["smiles", "prop", "value", "heavy_atoms", "n_F"]].head(25)
      .to_string(index=False, max_colwidth=40))

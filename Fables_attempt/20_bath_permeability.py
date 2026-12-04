"""
The Bath gas-permeability deposit: what is actually in it, and how much of it
is fluorinated?

This is the first openly licensed (CC-BY 4.0) polymer property set we have in
hand, and it is the test case for the whole polymer direction. If the
fluorinated subset is big enough, the logKaw and logKow models get a target
beyond the thirty-heavy-atom DFT ceiling.

One thing to check before trusting anything else. The first rows display as:

    Poly(chlorotrifluoroethylene)   *C(C(F)(F)*)()F     "C, H, , F"
    Poly(vinyl chloride), PVC       *CC()*              "C, H, "

Both SMILES have an empty bracket pair where a chlorine belongs, and both
Atoms strings have a gap in the element list. PVC's repeat unit must be
*CC(Cl)*. So "Cl" is being dropped somewhere --- either in the deposited file
or in transit. We read the raw bytes to find out which, because a silently
de-chlorinated SMILES would produce wrong features for every halogenated
polymer in the set, and those are exactly the ones we care about.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SRC = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\audit2\dl\bath_permeability\Dataset.csv")
REPORTS = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\reports")
pd.set_option("display.width", 220)

# ---------------------------------------------------------------- byte check
raw = SRC.read_bytes()
print(f"file size {len(raw):,} bytes")
print(f"contains b'Cl' ? {b'Cl' in raw}")
print(f"count of b'Cl' : {raw.count(b'Cl')}")
print(f"first bytes    : {raw[:60]!r}")

GASES = ["He (Barrer)", "H2", "CO2", "N2", "O2", "CH4"]

df = pd.read_csv(SRC)
print(f"\nrows {len(df)}   columns {list(df.columns)}")

# ---------------------------------------------------------------- coverage
print("\n=== label coverage ===")
for g in GASES:
    v = pd.to_numeric(df[g], errors="coerce")
    print(f"  {g:14s} values {v.notna().sum():>4}"
          f"   range {v.min():.2g} to {v.max():.4g} Barrer")

num = df[GASES].apply(pd.to_numeric, errors="coerce")
complete = num.notna().all(axis=1)
print(f"\n  polymers with all six gases : {int(complete.sum())}")
print(f"  polymers with >= 3 gases     : {int((num.notna().sum(axis=1) >= 3).sum())}")
print(f"  SMILES present               : {int(df['SMILES'].notna().sum())}")
print(f"  Tg present                   : "
      f"{int(pd.to_numeric(df['Tg (K)'], errors='coerce').notna().sum())}")

# ---------------------------------------------------------------- families
print("\n=== chemical families ===")
fam = df["Chemical Family"].fillna("(blank)").value_counts()
print(fam.to_string())

# ---------------------------------------------------------------- fluorine
# Two independent routes to "is this fluorinated": the family label, and the
# structure. They should agree; where they do not, the structure wins.
df["fam_fluoro"] = df["Chemical Family"].fillna("").str.contains(
    "fluoro", case=False)

def f_count(smi):
    """Count fluorine in a repeat unit.

    Polymer SMILES mark connection points with asterisks. RDKit reads those
    as wildcard atoms, which is fine for counting elements --- we are not
    building features here, only describing the set.
    """
    if not isinstance(smi, str) or not smi.strip():
        return np.nan
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return np.nan
    return sum(1 for a in m.GetAtoms() if a.GetSymbol() == "F")

df["n_F"] = df["SMILES"].map(f_count)
parsed = df["n_F"].notna()
print(f"\n=== fluorine, from structure ===")
print(f"  SMILES that parse            {int(parsed.sum())} of {len(df)}")
print(f"  carry at least one F         {int((df['n_F'] > 0).sum())}")
print(f"  labelled a fluoropolymer     {int(df['fam_fluoro'].sum())}")
print(f"  both                         "
      f"{int((df['fam_fluoro'] & (df['n_F'] > 0)).sum())}")
print(f"  F in structure, other family "
      f"{int(((df['n_F'] > 0) & ~df['fam_fluoro']).sum())}"
      f"   <- fluorine outside the fluoropolymer class")

flu = df[df["n_F"] > 0].copy()
print(f"\n  fluorinated polymers: {len(flu)}")
if len(flu):
    print(f"  F per repeat unit: median {flu['n_F'].median():.0f}"
          f"   range {int(flu['n_F'].min())} to {int(flu['n_F'].max())}")
    nf = num[df["n_F"] > 0]
    print(f"  of these, all six gases: {int(nf.notna().all(axis=1).sum())}"
          f"   >= 3 gases: {int((nf.notna().sum(axis=1) >= 3).sum())}")
    print("\n  the fluorinated set:")
    show = flu[["Polymer", "Chemical Family", "n_F", "Category"] + GASES]
    print(show.to_string(index=False, max_colwidth=42))

# ---------------------------------------------------------------- spread
print("\n=== how much does fluorination move permeability? ===")
# O2 is the most completely measured gas in most of these sets, so use it to
# compare. This is description, not a model: no claim about causation.
o2 = pd.to_numeric(df["O2"], errors="coerce")
for label, mask in (("fluorinated", df["n_F"] > 0),
                    ("not fluorinated", (df["n_F"] == 0))):
    s = np.log10(o2[mask & (o2 > 0)])
    if len(s):
        print(f"  {label:16s} n={len(s):>3}  log10 O2 permeability"
              f"  median {s.median():.2f}  range {s.min():.2f} to {s.max():.2f}")

sel = o2 / pd.to_numeric(df["N2"], errors="coerce")
print("\n  O2/N2 selectivity:")
for label, mask in (("fluorinated", df["n_F"] > 0),
                    ("not fluorinated", (df["n_F"] == 0))):
    s = sel[mask & np.isfinite(sel)]
    if len(s):
        print(f"    {label:16s} n={len(s):>3}  median {s.median():.2f}"
              f"  range {s.min():.2f} to {s.max():.2f}")

df.to_csv(REPORTS / "20_bath_permeability_flagged.csv", index=False)
print(f"\nwrote 20_bath_permeability_flagged.csv")

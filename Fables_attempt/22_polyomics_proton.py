"""Count what the two newly pulled sets actually contain.

Both arrived with row counts that are almost certainly not compound counts,
which is the trap that turned a "1,227-record" sorption set into 47 compounds
earlier in this project. So count unique structures, not lines.

PolyOmics PFAS.csv is the RadonPy consortium's fluorinated subset. It is
computed data (MD plus QM), not measurement, and it carries the same leakage
hazard as PI1070: if it ships qm_homo / qm_lumo / qm_dipole / qm_polarizability
columns, then appending Nate's predictions of those very quantities to a target
computed in the same pipeline is circular. So we check for those columns
explicitly and report them.

CleanedConductivityDatabase.tsv is experimental, literature-extracted, and
carries a per-row Source column -- good provenance. But conductivity rows are
temperature and composition sweeps over a small set of molecules, so the
compound count is what matters.
"""

import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DL = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\audit2\dl\redox")
REPORTS = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\reports")
pd.set_option("display.width", 200)


def n_fluorine(smi):
    """Count fluorine in a SMILES, bracket-aware so Fe is never counted."""
    if not isinstance(smi, str) or not smi:
        return 0
    n = 0
    for b in re.findall(r"\[([^\]]*)\]", smi):
        n += len(re.findall(r"(?<![A-Za-z])F(?![a-z])", b))
    n += len(re.findall(r"(?<![A-Za-z])F(?![a-z])", re.sub(r"\[[^\]]*\]", "", smi)))
    return n


# ------------------------------------------------------- PolyOmics
print("=" * 72)
print("PolyOmics PFAS.csv  (RadonPy consortium, CC BY 4.0, COMPUTED)")
print("=" * 72)
po = pd.read_csv(DL / "PolyOmics_PFAS.csv", low_memory=False)
print(f"  rows {len(po):,}   columns {len(po.columns)}")

smicols = [c for c in po.columns if "smiles" in c.lower()]
print(f"  smiles columns: {smicols[:6]}")
key = "smiles_list" if "smiles_list" in po.columns else smicols[0]
print(f"  using '{key}'")
print(f"  UNIQUE STRUCTURES: {po[key].nunique():,}")

qm = [c for c in po.columns if c.lower().startswith("qm_")]
print(f"\n  *** LEAKAGE CHECK: {len(qm)} qm_ columns ***")
for c in qm[:16]:
    print(f"      {c}")

# Which properties actually carry values?
TARGETS = ("refractive", "dielectric", "thermal_cond", "density", "abbe",
           "tg", "sp_total", "sp_ced", "sp_vdw", "sp_ele", "Rg", "cp", "volume")
found = []
for c in po.columns:
    if any(t in c.lower() for t in TARGETS) and not c.lower().endswith(
            ("_min", "_max", "_std", "_count")):
        nn = po[c].notna().sum()
        if nn > 0:
            found.append((c, nn))
print(f"\n  candidate target columns with values ({len(found)}):")
for c, nn in sorted(found, key=lambda x: -x[1])[:22]:
    s = pd.to_numeric(po[c], errors="coerce").dropna()
    if len(s):
        print(f"      {c:38s} n={nn:>5,}  {s.min():.4g} to {s.max():.4g}")

po["n_F"] = po[key].map(n_fluorine)
print(f"\n  fluorine per structure: median {po['n_F'].median():.0f}"
      f"   range {po['n_F'].min()} to {po['n_F'].max()}")
print(f"  rows with zero fluorine: {(po['n_F'] == 0).sum():,}"
      f"   <- a file named PFAS.csv should have few of these")
if "copoly_type" in po.columns:
    print(f"  copolymer types: {po['copoly_type'].value_counts().head(5).to_dict()}")

# ------------------------------------------------------- proton conductivity
print("\n" + "=" * 72)
print("CleanedConductivityDatabase.tsv  (CC BY 4.0, EXPERIMENTAL)")
print("=" * 72)
pc = pd.read_csv(DL / "CleanedConductivityDatabase.tsv", sep="\t", low_memory=False)
print(f"  rows {len(pc):,}   columns: {list(pc.columns)}")
print(f"  UNIQUE matrix SMILES : {pc['SMILES'].nunique()}")
print(f"  UNIQUE dopant SMILES : {pc['Dopant SMILES'].nunique()}")
print(f"  distinct sources     : {pc['Source'].nunique()}"
      f"   <- this is the independent-cluster count, not {len(pc):,}")

pc["nF_matrix"] = pc["SMILES"].map(n_fluorine)
pc["nF_dopant"] = pc["Dopant SMILES"].map(n_fluorine)
fm = pc[pc["nF_matrix"] > 0]
fd = pc[pc["nF_dopant"] > 0]
print(f"\n  rows with a fluorinated matrix : {len(fm):,}"
      f"   unique matrices {fm['SMILES'].nunique()}")
print(f"  rows with a fluorinated dopant : {len(fd):,}"
      f"   unique dopants {fd['Dopant SMILES'].nunique()}")
either = pc[(pc["nF_matrix"] > 0) | (pc["nF_dopant"] > 0)]
print(f"  rows with fluorine anywhere    : {len(either):,}"
      f"   sources {either['Source'].nunique()}")

cond = pd.to_numeric(pc["Conductivity"], errors="coerce").dropna()
if len(cond):
    import numpy as np
    pos = cond[cond > 0]
    print(f"\n  conductivity: n={len(cond):,}  {pos.min():.3g} to {pos.max():.3g}"
          f"   ({np.log10(pos.max() / pos.min()):.1f} orders of magnitude)")
t = pd.to_numeric(pc["Temperature"], errors="coerce").dropna()
if len(t):
    print(f"  temperature: {t.min():.0f} to {t.max():.0f}"
          f"   <- must be a feature, not ignored")

if len(fm):
    print("\n  the fluorinated matrix molecules:")
    for s, g in list(fm.groupby("SMILES"))[:12]:
        print(f"    {n_fluorine(s):>3} F  n={len(g):>4}  {s[:62]}")

either.to_csv(REPORTS / "22_proton_conductivity_fluorinated.csv", index=False)
print(f"\nwrote 22_proton_conductivity_fluorinated.csv ({len(either):,} rows)")

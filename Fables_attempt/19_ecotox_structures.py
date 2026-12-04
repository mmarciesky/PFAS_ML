"""
Stage 5: count fluorine from the molecule rather than the name, and ask how
each candidate ECOTOX target is spread across the fluorination range.

Three questions.

ONE. How badly did the name pass undercount? Stage 2 matched the substituent
prefix "fluoro" and the PFAS vocabulary, which cannot see a CF3 group hiding
behind a trade name. Now that we have structures we count fluorine atoms
directly. Note this only checks for *false negatives among compounds we
already matched* --- it cannot find the agrochemicals the name pass never
flagged at all. For that we would have to resolve all 18,598 ECOTOX
chemicals, which is a separate and much longer job. What we can measure here
is the false-positive rate: how many name-matched compounds turn out to carry
no fluorine.

TWO. Where does each compound sit on the fluorination range? Nate's platform
has to screen PFAS *and* their replacements, and a replacement may carry a
single fluorine. A target set that is all C8 perfluoroalkyls teaches nothing
about the short end, however many compounds it has. So for each candidate
endpoint we report the distribution, not just the count.

THREE. Does the set satisfy the OECD 2021 PFAS definition --- at least one
fully fluorinated methyl or methylene carbon, carrying no H and no other
halogen? That line separates "PFAS" from "fluorinated organic", and both
matter here for different reasons.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPORTS = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt\reports")
pd.set_option("display.width", 200)

sm = pd.read_csv(REPORTS / "12_ecotox_smiles.csv", dtype=str)
print(f"resolution: {sm['smiles'].notna().sum()} of {len(sm)} "
      f"({100 * sm['smiles'].notna().mean():.1f}%)")
if sm["err"].notna().any():
    print("\nfailure reasons:")
    print(sm["err"].value_counts().head(6).to_string())

# OECD 2021: a PFAS contains at least one fully fluorinated CF3 or CF2 carbon.
# "Fully fluorinated" means the carbon bears no hydrogen and no halogen other
# than fluorine. These two SMARTS encode exactly that.
CF3 = Chem.MolFromSmarts("[CX4;H0](F)(F)F")
CF2 = Chem.MolFromSmarts("[CX4;H0;!$([CX4](F)(F)F)](F)(F)")

rows = []
for r in sm.itertuples():
    if not isinstance(r.smiles, str) or not r.smiles:
        continue
    m = Chem.MolFromSmiles(r.smiles)
    if m is None:
        rows.append({"test_cas": r.test_cas, "parse_ok": False})
        continue
    nF = sum(1 for a in m.GetAtoms() if a.GetSymbol() == "F")
    nC = sum(1 for a in m.GetAtoms() if a.GetSymbol() == "C")
    cf3 = len(m.GetSubstructMatches(CF3))
    cf2 = len(m.GetSubstructMatches(CF2))
    rows.append({
        "test_cas": r.test_cas, "parse_ok": True, "smiles": r.smiles,
        "n_F": nF, "n_C": nC, "n_CF3": cf3, "n_CF2": cf2,
        "oecd_pfas": (cf3 + cf2) > 0,
        "mw": Descriptors.MolWt(m),
        "f_per_c": nF / nC if nC else np.nan,
    })

st = pd.DataFrame(rows)
ok = st[st["parse_ok"]].copy()
print(f"\nparsed {len(ok)} structures ({int((~st['parse_ok']).sum())} failed)")

print("\n=== was the name pass right? ===")
print(f"  carry at least one fluorine      {int((ok['n_F'] > 0).sum()):>5}"
      f"   ({100 * (ok['n_F'] > 0).mean():.1f}%)")
print(f"  carry NO fluorine (false match)  {int((ok['n_F'] == 0).sum()):>5}")
print(f"  meet the OECD PFAS definition    {int(ok['oecd_pfas'].sum()):>5}"
      f"   ({100 * ok['oecd_pfas'].mean():.1f}%)")
print(f"  fluorinated but NOT OECD-PFAS    "
      f"{int(((ok['n_F'] > 0) & ~ok['oecd_pfas']).sum()):>5}"
      f"   <- the replacement space")

if (ok["n_F"] == 0).any():
    print("\n  examples of name matches carrying no fluorine:")
    bad = ok[ok["n_F"] == 0].head(5)
    for r in bad.itertuples():
        print(f"    {r.test_cas}  {r.smiles[:60]}")

print("\n=== fluorine count distribution ===")
# Ten labels need eleven edges. pd.cut with right=False makes half-open
# intervals [lo, hi), so each edge is the first value of its bin.
edges = [0, 1, 2, 3, 4, 6, 10, 14, 18, 26, np.inf]
lab = ["0", "1", "2", "3", "4-5", "6-9", "10-13", "14-17", "18-25", "26+"]
ok["F_bin"] = pd.cut(ok["n_F"], bins=edges, labels=lab, right=False)
vc = ok["F_bin"].value_counts().reindex(lab)
for k, v in vc.items():
    if pd.notna(v):
        print(f"    {k:>6} F : {int(v):>4}  {'#' * min(int(v) // 3, 60)}")

print(f"\n  1 to 3 fluorines: {int(((ok['n_F'] >= 1) & (ok['n_F'] <= 3)).sum())}"
      f"   <- the single-fluorine replacement end")
print(f"  17 or more      : {int((ok['n_F'] >= 17).sum())}"
      f"   <- long-chain legacy PFAS")

ok.to_csv(REPORTS / "19_ecotox_structures.csv", index=False)


# ------------------------------------------------- spread within each target
def spread(frame, label, cas_col="test_cas"):
    j = frame.drop_duplicates(cas_col).merge(
        ok[["test_cas", "n_F", "n_CF3", "n_CF2", "oecd_pfas", "mw"]],
        left_on=cas_col, right_on="test_cas", how="left")
    have = j[j["n_F"].notna()]
    print(f"\n  {label}")
    print(f"    compounds {len(j)}   with a structure {len(have)}"
          f"   ({100 * len(have) / max(len(j), 1):.0f}%)")
    if not len(have):
        return
    print(f"    OECD PFAS {int(have['oecd_pfas'].sum())}"
          f"   fluorinated non-PFAS "
          f"{int(((have['n_F'] > 0) & ~have['oecd_pfas'].astype(bool)).sum())}")
    print(f"    fluorine count: median {have['n_F'].median():.0f}"
          f"   range {int(have['n_F'].min())} to {int(have['n_F'].max())}")
    print(f"    1-3 F: {int(((have['n_F'] >= 1) & (have['n_F'] <= 3)).sum())}"
          f"    4-9 F: {int(((have['n_F'] >= 4) & (have['n_F'] <= 9)).sum())}"
          f"    10-16 F: {int(((have['n_F'] >= 10) & (have['n_F'] <= 16)).sum())}"
          f"    17+ F: {int((have['n_F'] >= 17).sum())}")
    print(f"    MW median {have['mw'].median():.0f}"
          f"   range {have['mw'].min():.0f} to {have['mw'].max():.0f}")


print("\n" + "=" * 70)
print("Fluorination spread inside each candidate target")
print("=" * 70)

aq = pd.read_csv(REPORTS / "13_ecotox_aquatic_mgL.csv", dtype=str, low_memory=False)
aq["eg"] = aq["ecotox_group"].fillna("")

spread(aq[(aq["endpoint"] == "LC50") & aq["eg"].str.contains("Fish")],
       "pooled acute fish LC50")
spread(aq[(aq["endpoint"] == "EC50") & (aq["common_name"] == "Water Flea")],
       "EC50 Daphnia magna")
spread(aq[(aq["endpoint"] == "EC50") & (aq["common_name"] == "Green Algae")],
       "EC50 green algae")
bh = pd.read_csv(REPORTS / "13_ecotox_bcf_harmonised.csv", dtype=str, low_memory=False)
spread(bh, "BCF (harmonised)")

print("\nwrote 19_ecotox_structures.csv")

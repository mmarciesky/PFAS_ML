import os, sys
sys.path.insert(0, r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\lib")
os.environ.setdefault("PFAS_MODELS", r"C:\Users\nateb\Documents\ML\ML_Models")
import pandas as pd, numpy as np
from rdkit import Chem
import graph_features as gfx

d = pd.read_csv(r"C:\Users\nateb\Documents\ML\Data\BDE_Table.csv")
print("rows", len(d), " parents", d.Parent_SMILES.nunique())
print("\nby Solvent x Protonation:")
print(d.groupby(["Solvent", "Protonation"]).size().to_string())
print("\nbond_type counts:")
print(d.bond_type.value_counts().to_string())
print("\nBDE range:", round(d["BDE_wB97X-V"].min(), 1), "to", round(d["BDE_wB97X-V"].max(), 1))

# does Bond_Index line up with my canonicalised molH? and does fragment matching work?
sub = d[(d.Solvent == "Water")]
print("\nWater rows:", len(sub), " parents:", sub.Parent_SMILES.nunique())

hit_idx = hit_frag = tot = 0
nomol = 0
for parent, g in list(sub.groupby("Parent_SMILES"))[:400]:
    molH = gfx._canon_with_H(parent)
    if molH is None:
        nomol += 1
        continue
    bonds = gfx._enumerate_bonds(molH)
    bykey = {}
    for b in bonds:
        bykey[frozenset((b["frag1"], b["frag2"]))] = b["bond"]
    nb = molH.GetNumBonds()
    for r in g.itertuples(index=False):
        tot += 1
        # (a) does the stored Bond_Index name a bond that exists, same element pair?
        bi = int(r.Bond_Index)
        if bi < nb:
            bd = molH.GetBondWithIdx(bi)
            pair = "-".join(sorted([bd.GetBeginAtom().GetSymbol(),
                                    bd.GetEndAtom().GetSymbol()]))
            if pair == r.bond_type:
                hit_idx += 1
        # (b) does the fragment pair match one of my enumerated bonds?
        try:
            f1 = Chem.MolToSmiles(Chem.MolFromSmiles(r.Frag1_SMILES, sanitize=False))
            f2 = Chem.MolToSmiles(Chem.MolFromSmiles(r.Frag2_SMILES, sanitize=False))
        except Exception:
            continue
        if frozenset((f1, f2)) in bykey:
            hit_frag += 1

print(f"\nover {tot} rows from 400 parents (unparseable parents: {nomol})")
print(f"  Bond_Index element-pair agrees : {hit_idx} ({100*hit_idx/max(tot,1):.1f}%)")
print(f"  fragment-pair match found      : {hit_frag} ({100*hit_frag/max(tot,1):.1f}%)")

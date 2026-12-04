import os, sys
sys.path.insert(0, r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\lib")
os.environ.setdefault("PFAS_MODELS", r"C:\Users\nateb\Documents\ML\ML_Models")
import pandas as pd
from rdkit import Chem
import graph_features as gfx

d = pd.read_csv(r"C:\Users\nateb\Documents\ML\Data\BDE_Table.csv")
sub = d[d.Solvent == "Water"]

def build(parent, how):
    if how == "raw":
        return Chem.MolFromSmiles(parent)
    if how == "raw_addH":
        m = Chem.MolFromSmiles(parent)
        return Chem.AddHs(m) if m else None
    if how == "noSanitize_addH":
        m = Chem.MolFromSmiles(parent, sanitize=False)
        if m is None: return None
        try: Chem.SanitizeMol(m)
        except Exception: pass
        return Chem.AddHs(m)
    if how == "canon_addH":
        return gfx._canon_with_H(parent)
    return None

HOWS = ["raw", "raw_addH", "noSanitize_addH", "canon_addH"]
score = {h: [0, 0] for h in HOWS}

for parent, g in list(sub.groupby("Parent_SMILES"))[:600]:
    for how in HOWS:
        m = build(parent, how)
        if m is None:
            continue
        nb = m.GetNumBonds()
        for r in g.itertuples(index=False):
            bi = int(r.Bond_Index)
            score[how][1] += 1
            if bi >= nb:
                continue
            bd = m.GetBondWithIdx(bi)
            pair = "-".join(sorted([bd.GetBeginAtom().GetSymbol(),
                                    bd.GetEndAtom().GetSymbol()]))
            if pair == r.bond_type:
                score[how][0] += 1

print("Bond_Index -> element-pair agreement, by how the parent molecule is built:")
for h in HOWS:
    ok, tot = score[h]
    print(f"  {h:18s} {ok}/{tot}  = {100*ok/max(tot,1):.1f}%")

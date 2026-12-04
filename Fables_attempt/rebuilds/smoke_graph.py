import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
os.environ.setdefault("PFAS_MODELS", r"C:\Users\nateb\Documents\ML\ML_Models")

import numpy as np
from rdkit import Chem
import graph_features as gfx

TESTS = {
    "PFOA":    "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "PFOS":    "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "6:2 FTS": "OS(=O)(=O)CCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "benzene": "c1ccccc1",
    "ethanol": "CCO",
}

print("NODE_DIM", gfx.NODE_DIM, " EDGE_DIM", gfx.EDGE_DIM)
maps = gfx.per_bond_bde(list(TESTS.values()), verbose=False)

for (name, smi), bm in zip(TESTS.items(), maps):
    molH = gfx._canon_with_H(smi)
    g = gfx.mol_graph(smi, bm)
    X, ei, E = g
    # group predicted BDE by bond element pair
    byp = {}
    for b in molH.GetBonds():
        v = bm.get(b.GetIdx())
        if v is None:
            continue
        p = "-".join(sorted([b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()]))
        byp.setdefault(p, []).append(v)
    nb = molH.GetNumBonds()
    print(f"\n{name}: atoms={X.shape[0]} bonds={nb} scored={len(bm)} "
          f"unscored={nb - len(bm)}  node={X.shape} edge={E.shape}")
    for p in sorted(byp):
        v = np.array(byp[p])
        print(f"   {p:5s} n={len(v):3d}  min={v.min():7.1f}  mean={v.mean():7.1f}  max={v.max():7.1f}")
    # sanity: the known-flag column must match the scored count
    known = E[:, -1].sum() / 2
    assert abs(known - len(bm)) < 1e-6, (known, len(bm))
print("\nknown-flag column agrees with scored-bond count in every case.")

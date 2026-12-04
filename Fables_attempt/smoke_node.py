import os, sys
R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
sys.path.insert(0, os.path.join(R, "lib"))
os.environ.setdefault("PFAS_MODELS", r"C:\Users\nateb\Documents\ML\ML_Models")
import numpy as np
import graph_features as gfx

TESTS = {
    "PFOS":    "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
    "6:2 FTS": "OS(=O)(=O)CCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",
}
maps = gfx.per_bond_bde(list(TESTS.values()))
print("NODE_BDE_DIM", gfx.NODE_BDE_DIM)
for (name, smi), bm in zip(TESTS.items(), maps):
    molH = gfx._canon_with_H(smi)
    Xe, _, _ = gfx.mol_graph(smi, bm, with_bde=True, with_node_bde=False)
    Xn, _, _ = gfx.mol_graph(smi, bm, with_bde=True, with_node_bde=True)
    print(f"\n{name}: node dims {Xe.shape[1]} -> {Xn.shape[1]} "
          f"(+{Xn.shape[1]-Xe.shape[1]})")
    B = gfx.node_bde_block(molH, bm)
    # report the atom whose weakest incident bond is weakest overall
    known = B[:, 0] > 0
    if known.any():
        idx = np.where(known)[0][np.argmin(B[known, 1])]
        a = molH.GetAtomWithIdx(int(idx))
        raw = B[idx, 1] * gfx.BDE_SD + gfx.BDE_MU
        print(f"  weakest-bonded atom: idx {idx} ({a.GetSymbol()}), "
              f"min incident BDE {raw:.1f} kcal/mol")
        nb = [n.GetSymbol() for n in a.GetNeighbors()]
        print(f"    its neighbours: {nb}")
    # C-F column sanity: only carbons/fluorines should have has_CF set
    hasCF = B[:, 6] > 0
    syms = {molH.GetAtomWithIdx(int(i)).GetSymbol() for i in np.where(hasCF)[0]}
    print(f"  atoms with a C-F incident bond: {int(hasCF.sum())}, elements {syms}")
    assert syms <= {"C", "F"}, syms
print("\nnode-BDE block behaves: C-F flag only on C and F atoms.")

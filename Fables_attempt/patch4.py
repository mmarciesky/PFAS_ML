p = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\lib\graph_features.py"
s = open(p, encoding="utf-8").read()

add = '''

def mol_raw_addH(smi):
    """AddHs(MolFromSmiles(smi)) with NO canonicalisation.

    This is the construction Nate's DFT BDE_Table.csv indexes its Bond_Index
    against: 99.3% element-pair agreement, versus 90.9% for the canonicalised
    _canon_with_H used elsewhere (canonicalisation reorders bonds). Needed only
    to map stored ground-truth BDE onto a graph; XGBoost predictions are
    unaffected because they key off fragment fingerprints, not bond order.
    """
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi.strip() else None
    return Chem.AddHs(m) if m is not None else None


def mol_graph_from(molH, bde_map=None, with_bde=True):
    """Same as mol_graph but takes an already-built molecule."""
    if molH is None or molH.GetNumAtoms() == 0:
        return None
    try:
        AllChem.ComputeGasteigerCharges(molH)
    except Exception:
        pass
    X = np.array([atom_features(a) for a in molH.GetAtoms()], dtype=np.float32)
    src, dst, E = [], [], []
    for b in molH.GetBonds():
        bde = bde_map.get(b.GetIdx()) if (with_bde and bde_map is not None) else None
        ef = bond_features(b, bde)
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        src += [i, j]; dst += [j, i]; E += [ef, ef]
    if not src:
        return (np.nan_to_num(X), np.zeros((2, 0), dtype=np.int64),
                np.zeros((0, EDGE_DIM), dtype=np.float32))
    return (np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0),
            np.array([src, dst], dtype=np.int64),
            np.nan_to_num(np.array(E, dtype=np.float32), nan=0.0,
                          posinf=0.0, neginf=0.0))
'''
s = s.rstrip() + "\n" + add
open(p, "w", encoding="utf-8").write(s)
print("graph_features: added mol_raw_addH + mol_graph_from")

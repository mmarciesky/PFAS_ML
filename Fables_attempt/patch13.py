"""Add (a) node-level BDE features and (b) BDE noise injection."""
P = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds\lib\graph_features.py"
s = open(P, encoding="utf-8").read()

ADD = '''

# ---------------------------------------------------------- node-level BDE

NODE_BDE_DIM = 8


def node_bde_block(molH, bde_map):
    """Per-ATOM encoding of the BDE model's output.

    Edges carry each bond's own BDE. This instead asks, for every atom: how
    weak is the weakest bond you are part of, and is it a C-F? That is the
    quantity a chemist reads off a molecule when judging where it breaks, and
    it is not recoverable from edge features by a shallow network, because it
    needs a min over an atom's incident bonds.

    Columns: [known, min, mean, softmin, count/4, min_CF, has_CF, min_CC]
    BDE values centred/scaled as elsewhere; 0 where unknown.
    """
    n = molH.GetNumAtoms()
    B = np.zeros((n, NODE_BDE_DIM), dtype=np.float32)
    if not bde_map:
        return B
    inc = [[] for _ in range(n)]
    incCF = [[] for _ in range(n)]
    incCC = [[] for _ in range(n)]
    for b in molH.GetBonds():
        v = bde_map.get(b.GetIdx())
        if v is None:
            continue
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        pair = "-".join(sorted([b.GetBeginAtom().GetSymbol(),
                                b.GetEndAtom().GetSymbol()]))
        for k in (i, j):
            inc[k].append(v)
            if pair == "C-F":
                incCF[k].append(v)
            elif pair == "C-C":
                incCC[k].append(v)
    for k in range(n):
        if not inc[k]:
            continue
        a = np.asarray(inc[k], dtype=np.float64)
        B[k, 0] = 1.0
        B[k, 1] = (a.min() - BDE_MU) / BDE_SD
        B[k, 2] = (a.mean() - BDE_MU) / BDE_SD
        B[k, 3] = (_softmin(a) - BDE_MU) / BDE_SD
        B[k, 4] = min(len(a), 4) / 4.0
        if incCF[k]:
            B[k, 5] = (min(incCF[k]) - BDE_MU) / BDE_SD
            B[k, 6] = 1.0
        if incCC[k]:
            B[k, 7] = (min(incCC[k]) - BDE_MU) / BDE_SD
    return np.nan_to_num(B, nan=0.0, posinf=0.0, neginf=0.0)


def noisy_map(bde_map, sd, rng):
    """Corrupt every BDE value with gaussian noise of the given sd (kcal/mol).

    Used to ask whether the BDE model's ACCURACY is the limiting factor. The
    model's own error is about 1 kcal/mol on C-F and C-C, so if results are flat
    from sd=0 to sd=5 then accuracy is not what is holding the features back and
    more BDE training data would not change the downstream result.
    """
    if not bde_map or not sd:
        return bde_map
    return {k: v + float(rng.normal(0.0, sd)) for k, v in bde_map.items()}
'''
s = s.rstrip() + "\n" + ADD

# wire both into mol_graph
old = '''def mol_graph(smi, bde_map=None, with_bde=True):'''
new = '''def mol_graph(smi, bde_map=None, with_bde=True, with_node_bde=False):'''
assert s.count(old) == 1
s = s.replace(old, new)

old2 = '''    X = np.array([atom_features(a) for a in molH.GetAtoms()], dtype=np.float32)

    src, dst, E = [], [], []'''
new2 = '''    X = np.array([atom_features(a) for a in molH.GetAtoms()], dtype=np.float32)
    if with_node_bde:
        X = np.hstack([X, node_bde_block(molH, bde_map)])

    src, dst, E = [], [], []'''
assert s.count(old2) == 1
s = s.replace(old2, new2)

old3 = '''def build_graphs(smiles, y=None, with_bde=True, graph_feats=None,
                 solvent="Water", verbose=False, bde_maps=None):'''
new3 = '''def build_graphs(smiles, y=None, with_bde=True, graph_feats=None,
                 solvent="Water", verbose=False, bde_maps=None,
                 with_node_bde=False, bde_noise=0.0, noise_seed=0):'''
assert s.count(old3) == 1
s = s.replace(old3, new3)

old4 = '''    smiles = list(smiles)
    if not with_bde:
        bde_maps = None
    elif bde_maps is None:'''
new4 = '''    smiles = list(smiles)
    if not (with_bde or with_node_bde):
        bde_maps = None
    elif bde_maps is None:'''
assert s.count(old4) == 1
s = s.replace(old4, new4)

old5 = '''    data, kept = [], []
    for i, s in enumerate(smiles):
        g = mol_graph(s, bde_maps[i] if bde_maps is not None else None, with_bde)'''
new5 = '''    _rng = np.random.RandomState(noise_seed)
    data, kept = [], []
    for i, s in enumerate(smiles):
        _bm = bde_maps[i] if bde_maps is not None else None
        if bde_noise:
            _bm = noisy_map(_bm, bde_noise, _rng)
        g = mol_graph(s, _bm, with_bde, with_node_bde)'''
assert s.count(old5) == 1
s = s.replace(old5, new5)

open(P, "w", encoding="utf-8").write(s)
print("graph_features.py: node_bde_block + noisy_map wired into mol_graph/build_graphs")

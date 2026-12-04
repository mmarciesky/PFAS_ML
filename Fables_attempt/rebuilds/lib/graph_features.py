"""Molecular graphs with per-bond BDE on the edges.

The point of this module: predict_bde_scalars() compresses per-bond BDE into 75
molecule-level scalars (bde_min, CF_softmin, ...). That throws away WHICH bond
has which strength. A message-passing network can carry the BDE on the edge it
belongs to, so the per-bond structure survives into the model.

Graphs are built on the SAME molecule object the BDE enumerator uses -
_canon_with_H(smi), i.e. canonicalised with explicit hydrogens - so bond indices
line up with the predicted BDE values. Explicit H is wanted here anyway: C-H
bonds carry real BDE values.

IMPORTANT: the enumerator only scores SINGLE bonds, and skips any bond whose
removal does not split the molecule in two (every ring bond). Those edges get
bde=0 and bde_known=0. Without that flag the network cannot tell a missing
value from a weak bond.
"""
import os
import numpy as np
import pandas as pd
import pickle
from rdkit import Chem
from rdkit.Chem import AllChem

from pfas_dft_features import (
    MODELS, _canon_with_H, _enumerate_bonds, _fp_smi, _softmin,
    predict_dft_scalars, predict_bde_scalars,
)

# ---------------------------------------------------------------- node features

ELEMENTS = ["H", "C", "N", "O", "F", "S", "Cl", "Br", "I", "P", "Si"]
HYBRID = [Chem.HybridizationType.S, Chem.HybridizationType.SP,
          Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
          Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2]
BONDTYPES = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
             Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]
# bond element pairs worth naming; everything else falls in "other"
PAIRS = ["C-C", "C-F", "C-H", "C-O", "C-N", "C-S", "C-Cl", "H-O", "H-N", "F-S"]

# onehot() appends an 'other' slot, so each block is len+1
NODE_DIM = (len(ELEMENTS) + 1) + (6 + 1) + (len(HYBRID) + 1) + 7
EDGE_DIM = len(BONDTYPES) + 1 + 1 + 1 + 1 + len(PAIRS) + 1 + 1 + 1

# BDE values run roughly 60-160 kcal/mol; centre and scale so the network sees
# something near unit variance without learning the offset from scratch.
BDE_MU, BDE_SD = 100.0, 25.0


def _onehot(vals, v):
    out = [0.0] * (len(vals) + 1)
    try:
        out[vals.index(v)] = 1.0
    except ValueError:
        out[-1] = 1.0
    return out


def atom_features(a):
    f = _onehot(ELEMENTS, a.GetSymbol())
    f += _onehot([0, 1, 2, 3, 4, 5], a.GetDegree())
    f += _onehot(HYBRID, a.GetHybridization())
    f += [
        float(a.GetFormalCharge()),
        1.0 if a.GetIsAromatic() else 0.0,
        1.0 if a.IsInRing() else 0.0,
        float(a.GetTotalNumHs(includeNeighbors=True)) / 4.0,
        float(a.GetNumRadicalElectrons()),
        float(a.GetMass()) / 100.0,
    ]
    gc = a.GetDoubleProp("_GasteigerCharge") if a.HasProp("_GasteigerCharge") else 0.0
    if not np.isfinite(gc):
        gc = 0.0
    f.append(float(gc))
    return f


def bond_features(b, bde=None):
    za, zb = b.GetBeginAtom().GetSymbol(), b.GetEndAtom().GetSymbol()
    pair = "-".join(sorted([za, zb]))
    f = _onehot(BONDTYPES, b.GetBondType())
    f += [
        1.0 if b.GetIsConjugated() else 0.0,
        1.0 if b.IsInRing() else 0.0,
        1.0 if b.GetStereo() != Chem.BondStereo.STEREONONE else 0.0,
    ]
    f += _onehot(PAIRS, pair)
    if bde is None or not np.isfinite(bde):
        f += [0.0, 0.0]                      # value, known
    else:
        f += [(float(bde) - BDE_MU) / BDE_SD, 1.0]
    return f


# ----------------------------------------------------------------- per-bond BDE

def per_bond_bde(smiles, solvent="Water", verbose=False):
    """Return a list (aligned to `smiles`) of {bond_idx_in_molH: bde}.

    Same enumeration and same batched prediction as predict_bde_scalars, but the
    per-bond frame is kept instead of being aggregated away.
    """
    smiles = list(smiles)
    mdl = pickle.load(open(os.path.join(MODELS, "xgboost_bde_model_optimized.pkl"), "rb"))
    enc = pickle.load(open(os.path.join(MODELS, "solvent_encoder.pkl"), "rb"))
    sol = enc.transform(pd.DataFrame({"Solvent": [solvent]}))[0]

    _fpcache = {}

    def fpc(smi):
        v = _fpcache.get(smi)
        if v is None:
            v = _fp_smi(smi)
            _fpcache[smi] = v
        return v

    out = [dict() for _ in smiles]
    buf_X, buf_meta = [], []

    def flush():
        if not buf_X:
            return
        pred = mdl.predict(np.vstack(buf_X))
        for (idx, bi), p in zip(buf_meta, pred):
            out[idx][bi] = float(p)
        buf_X.clear()
        buf_meta.clear()

    for idx, s in enumerate(smiles):
        molH = _canon_with_H(s) if isinstance(s, str) and s.strip() else None
        if molH is None:
            continue
        bonds = _enumerate_bonds(molH)
        if not bonds:
            continue
        pfp = fpc(Chem.MolToSmiles(molH))
        for b in bonds:
            buf_X.append(np.hstack([pfp, fpc(b["frag1"]), fpc(b["frag2"]), sol]))
            buf_meta.append((idx, b["bond"]))
        if len(buf_X) >= 20000:
            flush()
        if verbose and idx and idx % 500 == 0:
            print(f"    ...{idx}/{len(smiles)} molecules", flush=True)
    flush()
    return out


# --------------------------------------------------------------------- graph build

def mol_graph(smi, bde_map=None, with_bde=True, with_node_bde=False):
    """One molecule -> (node_feat [n,NODE_DIM], edge_index [2,2m], edge_feat [2m,EDGE_DIM]).

    Edges are undirected, stored in both directions with the same features.
    Returns None if the SMILES will not parse.
    """
    molH = _canon_with_H(smi) if isinstance(smi, str) and smi.strip() else None
    if molH is None or molH.GetNumAtoms() == 0:
        return None
    try:
        AllChem.ComputeGasteigerCharges(molH)
    except Exception:
        pass

    X = np.array([atom_features(a) for a in molH.GetAtoms()], dtype=np.float32)
    if with_node_bde:
        X = np.hstack([X, node_bde_block(molH, bde_map)])

    src, dst, E = [], [], []
    for b in molH.GetBonds():
        bde = None
        if with_bde and bde_map is not None:
            bde = bde_map.get(b.GetIdx())
        ef = bond_features(b, bde)
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        src += [i, j]
        dst += [j, i]
        E += [ef, ef]

    if not src:                                    # single atom, no bonds
        edge_index = np.zeros((2, 0), dtype=np.int64)
        E = np.zeros((0, EDGE_DIM), dtype=np.float32)
    else:
        edge_index = np.array([src, dst], dtype=np.int64)
        E = np.array(E, dtype=np.float32)

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    E = np.nan_to_num(E, nan=0.0, posinf=0.0, neginf=0.0)
    return X, edge_index, E


def build_graphs(smiles, y=None, with_bde=True, graph_feats=None,
                 solvent="Water", verbose=False, bde_maps=None,
                 with_node_bde=False, bde_noise=0.0, noise_seed=0):
    """Featurise a list of SMILES into PyG Data objects.

    with_bde      - put the predicted per-bond BDE on each edge
    graph_feats   - optional [n, k] array concatenated at readout (DFT scalars)
    Returns (data_list, kept_index) where kept_index indexes the input list.
    """
    from torch_geometric.data import Data
    import torch

    smiles = list(smiles)
    if not (with_bde or with_node_bde):
        bde_maps = None
    elif bde_maps is None:
        if verbose:
            print(f"  per-bond BDE for {len(smiles)} molecules...", flush=True)
        bde_maps = per_bond_bde(smiles, solvent=solvent, verbose=verbose)

    _rng = np.random.RandomState(noise_seed)
    data, kept = [], []
    for i, s in enumerate(smiles):
        _bm = bde_maps[i] if bde_maps is not None else None
        if bde_noise:
            _bm = noisy_map(_bm, bde_noise, _rng)
        g = mol_graph(s, _bm, with_bde, with_node_bde)
        if g is None:
            continue
        X, ei, E = g
        d = Data(x=torch.from_numpy(X),
                 edge_index=torch.from_numpy(ei),
                 edge_attr=torch.from_numpy(E))
        if y is not None:
            d.y = torch.tensor([float(y[i])], dtype=torch.float32)
        if graph_feats is not None:
            d.gf = torch.tensor(np.nan_to_num(
                np.asarray(graph_feats[i], dtype=np.float32),
                nan=0.0, posinf=0.0, neginf=0.0)).view(1, -1)
        d.smiles = s
        data.append(d)
        kept.append(i)
    return data, np.array(kept, dtype=int)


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

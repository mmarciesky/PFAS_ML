"""
Data_Features_VAE.py
====================
Raw numeric atom and bond features for the VAE encoder (Module 4).

Why different from Data_Features.py?
--------------------------------------
Data_Features.py uses one-hot encoding for the diffusion modules.
One-hot works well for diffusion because Gaussian noise on bounded
[0,1] values is mathematically clean.

The VAE encoder is a GCN that learns chemical rules from the data.
Raw numeric features work better here because:

    degree=1        for F  →  GCN directly sees "F has 1 bond"
    degree=4        for C  →  GCN directly sees "C can have 4 bonds"
    hybridization=2 (sp3)  →  meaningful as a continuous value

One-hot buries this information in 8 dimensions the GCN has to
decode before it can learn valence rules. Raw numbers give it
direct access to the chemical constraints.

This is faithful to the original working VAE — the 8-feature
encoding that implicitly taught the encoder valence constraints
through degree and hybridization.

Atom features (8 total)
------------------------
    0  atomic_num       raw integer   C=6, F=9, O=8, N=7...
    1  degree           raw integer   number of bonds (0-6)
    2  formal_charge    raw integer   -2 to +2
    3  num_implicit_H   raw integer   0-4
    4  is_aromatic      binary        0 or 1
    5  is_in_ring       binary        0 or 1
    6  hybridization    real value    sp=2, sp2=3, sp3=4, sp3d=5, sp3d2=6
    7  atomic_mass      float         C=12.0, F=19.0, O=16.0...

Bond features (4 total)
------------------------
    0  bond_type_double  float        1.0=single, 1.5=aromatic, 2.0=double, 3.0=triple
    1  is_in_ring        binary       0 or 1
    2  is_conjugated     binary       0 or 1
    3  stereo            integer      0=none, 1=Z, 2=E, ...

Note: AddHs is called before featurization so the encoder sees
explicit hydrogens. This is important — H has degree=1 which
teaches the encoder that H-bonded atoms are at valence capacity.
"""

import torch
from rdkit import Chem
from torch_geometric.data import Data

NUM_ATOM_FEATURES = 8
NUM_BOND_FEATURES = 4

# ── Atom vocabulary for decoder targets ───────────────────────────────────────
# Simple symbol-based vocabulary — matches your original working VAE exactly.
# Index 0 = <empty> (padding / stop token)
# Index 1-8 = real atom types

ATOM_TYPES  = ['<empty>', 'C', 'Cl', 'F', 'N', 'O', 'P', 'S', 'H']
N_ATOM_TYPES = len(ATOM_TYPES)   # 9

ATOM2IDX = {a: i for i, a in enumerate(ATOM_TYPES)}
IDX2ATOM  = {i: a for i, a in enumerate(ATOM_TYPES)}

# ── Bond vocabulary for decoder targets ───────────────────────────────────────
BOND_TYPES = [
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
]
N_BOND_TYPES = 5                               # 4 types + no bond (0)
BOND2IDX     = {b: i + 1 for i, b in enumerate(BOND_TYPES)}  # 0 = no bond

MAX_ATOMS = 30   # your original used 50


# ── Atom features ──────────────────────────────────────────────────────────────

def atom_features(atom) -> list:
    """
    8 raw numeric features per atom.

    Using raw numbers instead of one-hot means the GCN directly
    sees that F has degree=1 and H has degree=1, while C can have
    degree up to 4. This implicitly teaches valence rules.
    """
    return [
        atom.GetAtomicNum(),                  # 0: atomic number
        atom.GetDegree(),                     # 1: number of bonds ← key for valence
        atom.GetFormalCharge(),               # 2: formal charge
        atom.GetNumImplicitHs(),              # 3: implicit H count ← key for valence
        int(atom.GetIsAromatic()),            # 4: aromatic
        int(atom.IsInRing()),                 # 5: in ring
        atom.GetHybridization().real,         # 6: sp=2, sp2=3, sp3=4
        atom.GetMass(),                       # 7: atomic mass
    ]


# ── Bond features ──────────────────────────────────────────────────────────────

def bond_features(bond) -> list:
    """4 raw bond features."""
    return [
        bond.GetBondTypeAsDouble(),           # 0: 1.0, 1.5, 2.0, 3.0
        int(bond.IsInRing()),                 # 1: in ring
        int(bond.GetIsConjugated()),          # 2: conjugated
        int(bond.GetStereo()),                # 3: stereo
    ]


# ── Molecule → PyG graph (for encoder) ────────────────────────────────────────

def smiles_to_encoder_graph(smiles: str, max_atoms: int = MAX_ATOMS):
    """
    Convert SMILES to a PyG Data object for the VAE encoder.

    Calls AddHs so the encoder sees explicit hydrogens.
    This is important — H has degree=1 which teaches the encoder
    that atoms bonded to H are partially at valence capacity.

    Returns None if SMILES is invalid or molecule exceeds max_atoms.

    Output
    ------
    data.x          : (N_atoms, 8)   float32   raw numeric atom features
    data.edge_index : (2, 2*bonds)   long      bidirectional edges
    data.edge_attr  : (2*bonds, 4)   float32   bond features
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    mol = Chem.AddHs(mol)   # explicit Hs — key for valence learning
    n   = mol.GetNumAtoms()

    if n > max_atoms:
        return None

    # ── atom features ─────────────────────────────────────────────────────────
    x = torch.tensor(
        [atom_features(atom) for atom in mol.GetAtoms()],
        dtype=torch.float,
    )

    # ── bond features ─────────────────────────────────────────────────────────
    edge_index = []
    edge_attr  = []

    for bond in mol.GetBonds():
        i    = bond.GetBeginAtomIdx()
        j    = bond.GetEndAtomIdx()
        feat = bond_features(bond)

        edge_index += [[i, j], [j, i]]
        edge_attr  += [feat, feat]

    if edge_index:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr  = torch.tensor(edge_attr,  dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr  = torch.empty((0, NUM_BOND_FEATURES), dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


# ── Molecule → decoder targets ────────────────────────────────────────────────

def smiles_to_targets(smiles: str, max_atoms: int = MAX_ATOMS):
    """
    Convert SMILES to atom and bond index targets for the decoder loss.

    Calls AddHs so targets match the encoder graph exactly —
    the decoder must predict Hs too since the encoder sees them.

    Returns
    -------
    node_targets : (max_atoms,)           long   atom type indices
    adj_targets  : (max_atoms, max_atoms) long   bond type indices
    None, None if invalid or too large.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None

    mol = Chem.AddHs(mol)
    n   = mol.GetNumAtoms()
    if n > max_atoms:
        return None, None

    # node targets — atom type index, 0 = <empty> for padding
    node_targets = torch.zeros(max_atoms, dtype=torch.long)
    for i, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol()
        node_targets[i] = ATOM2IDX.get(sym, 0)

    # adj targets — bond type index, 0 = no bond
    adj_targets = torch.zeros(max_atoms, max_atoms, dtype=torch.long)
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        if i < max_atoms and j < max_atoms:
            bt = BOND2IDX.get(bond.GetBondType(), 0)
            adj_targets[i][j] = bt
            adj_targets[j][i] = bt

    return node_targets, adj_targets


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_smiles = [
        "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F",   # PFBA
        "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F", # PFBS
        "CCO",                                        # ethanol
    ]

    print("Encoder graph shapes:")
    for smi in test_smiles:
        g = smiles_to_encoder_graph(smi)
        if g:
            print(f"  {smi[:40]:40s}  x={g.x.shape}  edges={g.edge_index.shape}")
        else:
            print(f"  {smi[:40]:40s}  SKIPPED")

    print("\nDecoder target shapes:")
    for smi in test_smiles:
        nt, at = smiles_to_targets(smi)
        if nt is not None:
            print(f"  {smi[:40]:40s}  node={nt.shape}  adj={at.shape}")
            # verify F atoms have correct index
            f_positions = (nt == ATOM2IDX['F']).nonzero().flatten()
            print(f"    F positions: {f_positions.tolist()}")
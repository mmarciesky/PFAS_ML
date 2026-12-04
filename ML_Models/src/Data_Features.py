import torch
from rdkit import Chem
from rdkit.Chem.rdchem import (
    HybridizationType,
    BondType,
    ChiralType,
    BondStereo,
)
from torch_geometric.data import Data

##############################
# One-hot helper
##############################

def one_hot_encoding(value, choices):
    """One-hot encoding with an extra 'unknown' category."""
    encoding = [0] * (len(choices) + 1)
    if value in choices:
        encoding[choices.index(value)] = 1
    else:
        encoding[-1] = 1
    return encoding


##############################
# Feature vocabularies
##############################

ATOM_TYPES = [
    1,   # H
    5,   # B
    6,   # C
    7,   # N
    8,   # O
    9,   # F
    14,  # Si
    15,  # P
    16,  # S
    17,  # Cl
    35,  # Br
    53,  # I
]

HYBRIDIZATIONS = [
    HybridizationType.SP,
    HybridizationType.SP2,
    HybridizationType.SP3,
    HybridizationType.SP3D,
    HybridizationType.SP3D2,
]

CHIRALITY = [
    ChiralType.CHI_UNSPECIFIED,
    ChiralType.CHI_TETRAHEDRAL_CW,
    ChiralType.CHI_TETRAHEDRAL_CCW,
]

BOND_TYPES = [
    BondType.SINGLE,
    BondType.DOUBLE,
    BondType.TRIPLE,
    BondType.AROMATIC,
]

STEREO = [
    BondStereo.STEREONONE,
    BondStereo.STEREOZ,
    BondStereo.STEREOE,
]

# ---------- Vocabularies for previously-numeric features ----------
#
# Dropped features vs original:
#   GetNumImplicitHs()  — RDKit infers implicit H at sanitization;
#                         the network doesn't need to predict it
#   GetTotalNumHs()     — redundant: implicit H + explicit bonds = total H
#   GetValence(IMPLICIT)— redundant: already implied by atom type + bonds
#
# Kept:
#   FORMAL_CHARGE  : -2..+2  covers >99.9% of drug-like molecules
#   DEGREE         : 0..6    standard valences (C=4, S=6, etc.)
#   TOTAL_DEGREE   : 0..6
#   EXPLICIT_VAL   : 0..6    actual bonding state
#   TOTAL_VAL      : 0..6    useful summary
#   RADICAL_E      : 0..2    rare; 2 covers carbenes

FORMAL_CHARGE = [-2, -1, 0, 1, 2]
DEGREE        = [0, 1, 2, 3, 4, 5, 6]
TOTAL_DEGREE  = [0, 1, 2, 3, 4, 5, 6]
EXPLICIT_VAL  = [0, 1, 2, 3, 4, 5, 6]
TOTAL_VAL     = [0, 1, 2, 3, 4, 5, 6]
RADICAL_E     = [0, 1, 2]

# Booleans stay as single 0/1 — already binary, no one-hot needed
NUM_BOOL_FEATURES = 2


##############################
# Feature dimensions
##############################

NUM_ATOM_FEATURES = (
    len(ATOM_TYPES)     + 1 +   # 13  atomic number
    len(HYBRIDIZATIONS) + 1 +   #  6  hybridization
    len(CHIRALITY)      + 1 +   #  4  chirality
    len(FORMAL_CHARGE)  + 1 +   #  6  formal charge
    len(DEGREE)         + 1 +   #  8  degree
    len(TOTAL_DEGREE)   + 1 +   #  8  total degree
    len(EXPLICIT_VAL)   + 1 +   #  8  explicit valence
    len(TOTAL_VAL)      + 1 +   #  8  total valence
    len(RADICAL_E)      + 1 +   #  4  radical electrons
    NUM_BOOL_FEATURES           #  2  aromatic, in_ring
)
# Total: 13+6+4+6+8+8+8+8+4+2 = 67

NUM_BOND_FEATURES = (
    len(BOND_TYPES) + 1 +   #  5  bond type
    len(STEREO)     + 1 +   #  4  stereo
    3                       #  3  conjugated, aromatic, ring
)
# Total: 5+4+3 = 12

# ---------- MASK token ----------
#
# The MASK token is a special "atom" appended to the atom vocabulary.
# It serves two purposes:
#
#   1. Padding — molecules shorter than MAX_ATOMS=39 are padded with MASK
#      rows so every graph in a batch has the same shape. The training loss
#      ignores all MASK positions so they never affect learning.
#
#   2. D3PM absorbing state (Module 3) — in discrete diffusion atoms do not
#      receive Gaussian noise. Instead they randomly transition to MASK with
#      increasing probability over timesteps. By t=T every atom is MASK.
#      The reverse process learns to recover real atom types from MASK.
#      This is why MASK must be defined at the data level, not inside
#      the diffusion model: all three modules share the same graphs.
#
# Representation: a one-hot vector of length NUM_ATOM_FEATURES_WITH_MASK
# with the final position set to 1 and all others 0.

ATOM_MASK_IDX               = NUM_ATOM_FEATURES       # index 67  — D3PM absorbing state
ATOM_EMPTY_IDX              = NUM_ATOM_FEATURES + 1   # index 68  — padding / "no atom here"
NUM_ATOM_FEATURES_WITH_MASK = NUM_ATOM_FEATURES + 2   # 69 total  (67 real + MASK + EMPTY)


##############################
# Atom features
##############################

def atom_features(atom):
    """
    Returns a list of length NUM_ATOM_FEATURES (67).
    Every feature is either one-hot or binary — no raw integers.
    """
    features = []

    # ---------- Categorical (one-hot) ----------
    features += one_hot_encoding(atom.GetAtomicNum(),     ATOM_TYPES)
    features += one_hot_encoding(atom.GetHybridization(), HYBRIDIZATIONS)
    features += one_hot_encoding(atom.GetChiralTag(),     CHIRALITY)

    # ---------- Numeric → one-hot ----------
    features += one_hot_encoding(atom.GetFormalCharge(),                     FORMAL_CHARGE)
    features += one_hot_encoding(atom.GetDegree(),                           DEGREE)
    features += one_hot_encoding(atom.GetTotalDegree(),                      TOTAL_DEGREE)
    features += one_hot_encoding(atom.GetValence(Chem.ValenceType.EXPLICIT), EXPLICIT_VAL)
    features += one_hot_encoding(atom.GetTotalValence(),                     TOTAL_VAL)
    features += one_hot_encoding(atom.GetNumRadicalElectrons(),              RADICAL_E)

    # ---------- Boolean ----------
    features.extend([
        int(atom.GetIsAromatic()),
        int(atom.IsInRing()),
    ])

    assert len(features) == NUM_ATOM_FEATURES, \
        f"Expected {NUM_ATOM_FEATURES} atom features, got {len(features)}"

    return features


def mask_token_features():
    """
    Returns a list of length NUM_ATOM_FEATURES_WITH_MASK (69).
    MASK token: index 67 = 1, all others = 0.
    Used by D3PM as the absorbing state during diffusion.
    """
    features = [0] * NUM_ATOM_FEATURES_WITH_MASK
    features[ATOM_MASK_IDX] = 1
    return features


def empty_token_features():
    """
    Returns a list of length NUM_ATOM_FEATURES_WITH_MASK (69).
    EMPTY token: index 68 = 1, all others = 0.
    Used for padding — means "this position has no atom."
    D3PM learns to predict EMPTY for padding positions so generated
    molecules stop at the right size instead of filling all 39 slots.
    """
    features = [0] * NUM_ATOM_FEATURES_WITH_MASK
    features[ATOM_EMPTY_IDX] = 1
    return features


##############################
# Bond features
##############################

def bond_features(bond):
    """
    Returns a list of length NUM_BOND_FEATURES (12).
    Bond type and stereo are one-hot; conjugated/aromatic/ring are binary.
    """
    features = []

    features += one_hot_encoding(bond.GetBondType(), BOND_TYPES)
    features += one_hot_encoding(bond.GetStereo(),   STEREO)

    features.extend([
        int(bond.GetIsConjugated()),
        int(bond.GetIsAromatic()),
        int(bond.IsInRing()),
    ])

    assert len(features) == NUM_BOND_FEATURES, \
        f"Expected {NUM_BOND_FEATURES} bond features, got {len(features)}"

    return features


##############################
# Molecule -> Graph
##############################

MAX_ATOMS = 39

def mol_to_graph(smiles, max_atoms=MAX_ATOMS):
    """
    Convert a SMILES string to a padded PyG Data object.

    Node features  x          : (max_atoms, NUM_ATOM_FEATURES_WITH_MASK=68)
                                 Real atoms: atom_features() + [0] at MASK dim
                                 Padding rows: mask_token_features()

    Edge features  edge_index : (2, 2*num_bonds)   bidirectional
                   edge_attr  : (2*num_bonds, NUM_BOND_FEATURES=12)
                                 Only real bonds — no padding edges.

    Padding mask   pad_mask   : (max_atoms,) bool
                                 True where the atom is a MASK (padding) token.
                                 Used by loss and message passing to ignore
                                 padding positions.

    num_atoms                 : scalar int — actual heavy atom count

    Returns None if SMILES is invalid or molecule exceeds max_atoms.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    n = mol.GetNumAtoms()
    if n > max_atoms:
        return None

    ##############################
    # Node features (padded)
    ##############################

    node_features = []

    # real atoms: atom_features (67) + 0 at MASK position + 0 at EMPTY position
    for atom in mol.GetAtoms():
        node_features.append(atom_features(atom) + [0, 0])

    # padding: EMPTY token — means "no atom here"
    # D3PM learns to predict EMPTY for these positions
    for _ in range(max_atoms - n):
        node_features.append(empty_token_features())

    x = torch.tensor(node_features, dtype=torch.float)   # (max_atoms, 69)

    ##############################
    # Padding mask
    ##############################

    pad_mask = torch.zeros(max_atoms, dtype=torch.bool)
    pad_mask[n:] = True   # True where EMPTY token (padding positions)

    ##############################
    # Edge features (real bonds only, bidirectional)
    ##############################

    edge_index = []
    edge_attr  = []

    for bond in mol.GetBonds():
        i    = bond.GetBeginAtomIdx()
        j    = bond.GetEndAtomIdx()
        feat = bond_features(bond)

        edge_index.append([i, j]);  edge_attr.append(feat)
        edge_index.append([j, i]);  edge_attr.append(feat)

    if edge_index:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr  = torch.tensor(edge_attr,  dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr  = torch.empty((0, NUM_BOND_FEATURES), dtype=torch.float)

    ##############################
    # Sanity checks
    ##############################

    assert x.shape          == (max_atoms, NUM_ATOM_FEATURES_WITH_MASK), \
        f"Expected ({max_atoms}, {NUM_ATOM_FEATURES_WITH_MASK}), got {x.shape}"
    assert edge_index.shape[0] == 2
    assert edge_attr.shape[1]  == NUM_BOND_FEATURES
    assert pad_mask.shape      == (max_atoms,)

    ##############################
    # Return
    ##############################

    return Data(
        x          = x,
        edge_index = edge_index,
        edge_attr  = edge_attr,
        pad_mask   = pad_mask,
        num_atoms  = torch.tensor(n),
    )
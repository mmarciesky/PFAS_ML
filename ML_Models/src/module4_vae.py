"""
Module 4 (Original): Graph VAE for PFAS Generation
====================================================
Your original working VAE, turned into a standalone module.
No modifications to the logic — same featurization, same loss,
same training loop, same generation code that was getting
19/100 valid, 15 unique.

SMILES in, SMILES out. No 3D coordinates.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem, rdmolops, Draw
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader

DEVICE = torch.device("cuda")

# ── Vocabulary ─────────────────────────────────────────────────────────────────
ATOM_TYPES   = ['<empty>', 'C', 'Cl', 'F', 'N', 'O', 'P', 'S', 'H']
N_ATOM_TYPES = len(ATOM_TYPES)
MAX_ATOMS    = 50

ATOM2IDX = {a: i for i, a in enumerate(ATOM_TYPES)}
IDX2ATOM = {i: a for i, a in enumerate(ATOM_TYPES)}

BOND_TYPES = [
    Chem.BondType.SINGLE,
    Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE,
    Chem.BondType.AROMATIC,
]
N_BOND_TYPES = 5   # 4 bond types + no bond
BOND2IDX     = {b: i + 1 for i, b in enumerate(BOND_TYPES)}   # 0 = no bond

# ── PFAS class weights ────────────────────────────────────────────────────────
CLASS_WEIGHTS = torch.tensor([
    0.1,   # <empty>
    1.0,   # C
    2.0,   # Cl
    6.0,   # F  ← prioritize F
    0.5,   # N  ← reduce
    1.0,   # O
    0.5,   # P  ← reduce
    1.0,   # S  ← reduce
    1.5,   # H
], dtype=torch.float).to(DEVICE)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Featurization
# ══════════════════════════════════════════════════════════════════════════════

def smiles_to_graph(smiles):
    """SMILES -> PyG Data object with 8 raw numeric atom features."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = Chem.AddHs(mol)

    atom_features = []
    for atom in mol.GetAtoms():
        features = [
            atom.GetAtomicNum(),
            atom.GetDegree(),
            atom.GetFormalCharge(),
            atom.GetNumImplicitHs(),
            int(atom.GetIsAromatic()),
            int(atom.IsInRing()),
            atom.GetHybridization().real,
            atom.GetMass(),
        ]
        atom_features.append(features)

    x = torch.tensor(atom_features, dtype=torch.float).to(DEVICE)

    edge_index = []
    edge_attr  = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_index += [[i, j], [j, i]]
        features = [
            bond.GetBondTypeAsDouble(),
            int(bond.IsInRing()),
            int(bond.GetIsConjugated()),
            int(bond.GetStereo()),
        ]
        edge_attr += [features, features]

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous().to(DEVICE)
    edge_attr  = torch.tensor(edge_attr, dtype=torch.float).to(DEVICE)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr).to(DEVICE)


def mol_to_targets(mol, max_atoms=MAX_ATOMS):
    """Mol (already AddHs'd) -> node and adjacency target tensors."""
    node_targets = torch.zeros(max_atoms, dtype=torch.long)
    for i, atom in enumerate(mol.GetAtoms()):
        if i < max_atoms:
            node_targets[i] = ATOM2IDX[atom.GetSymbol()]

    adj_targets = torch.zeros(max_atoms, max_atoms, dtype=torch.long)
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        if i < max_atoms and j < max_atoms:
            bond_idx = BOND2IDX.get(bond.GetBondType(), 0)
            adj_targets[i][j] = bond_idx
            adj_targets[j][i] = bond_idx

    return node_targets, adj_targets


def build_dataset_and_targets(smiles_list, max_atoms=MAX_ATOMS):
    """
    Build the PyG dataset and stacked target tensors.

    Returns
    -------
    dataset          : list of PyG Data objects
    all_node_targets : (N, max_atoms) long tensor on DEVICE
    all_adj_targets  : (N, max_atoms, max_atoms) long tensor on DEVICE
    """
    dataset          = []
    all_node_targets = []
    all_adj_targets  = []

    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        mol = Chem.AddHs(mol)

        graph = smiles_to_graph(smiles)
        if graph is None:
            continue

        nt, at = mol_to_targets(mol, max_atoms)

        dataset.append(graph)
        all_node_targets.append(nt)
        all_adj_targets.append(at)

    all_node_targets = torch.stack(all_node_targets).to(DEVICE)
    all_adj_targets  = torch.stack(all_adj_targets).to(DEVICE)

    print(f"Successfully converted: {len(dataset)} molecules")
    print(f"Node targets shape: {all_node_targets.shape}")
    print(f"Adjacency targets shape: {all_adj_targets.shape}")

    return dataset, all_node_targets, all_adj_targets


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Encoder
# ══════════════════════════════════════════════════════════════════════════════

class GraphEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, hidden_dim)
        self.conv4 = GCNConv(hidden_dim, hidden_dim)
        self.mu    = nn.Linear(hidden_dim, latent_dim)
        self.sigma = nn.Linear(hidden_dim, latent_dim)

    def reparameterize(self, mu, sigma):
        eps = torch.randn_like(sigma)
        return mu + sigma * eps

    def forward(self, x, edge_index, batch):
        x = torch.relu(self.conv1(x, edge_index))
        x = torch.relu(self.conv2(x, edge_index))
        x = torch.relu(self.conv3(x, edge_index))
        x = torch.relu(self.conv4(x, edge_index))
        x = global_mean_pool(x, batch)

        mu    = self.mu(x)
        sigma = self.sigma(x)
        z     = self.reparameterize(mu, sigma)
        return z, mu, sigma


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Decoder
# ══════════════════════════════════════════════════════════════════════════════

class GraphDecoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim, max_atoms, n_atom_types):
        super().__init__()
        self.max_atoms    = max_atoms
        self.n_atom_types = n_atom_types
        self.n_bond_types = N_BOND_TYPES

        self.fc         = nn.Linear(latent_dim, hidden_dim)
        self.node_layer = nn.Linear(hidden_dim, max_atoms * n_atom_types)
        self.adj_layer  = nn.Linear(hidden_dim, max_atoms * max_atoms * N_BOND_TYPES)

    def forward(self, z):
        h = torch.relu(self.fc(z))

        node_logits = self.node_layer(h).view(-1, self.max_atoms, self.n_atom_types)
        adj_logits  = self.adj_layer(h).view(-1, self.max_atoms, self.max_atoms, self.n_bond_types)

        return node_logits, adj_logits


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Loss
# ══════════════════════════════════════════════════════════════════════════════

def structural_penalty(node_logits, adj_logits, min_atoms=25):
    node_preds   = torch.argmax(node_logits, dim=-1)
    n_atoms_pred = (node_preds != 0).sum(dim=-1).float()
    size_loss    = torch.relu(min_atoms - n_atoms_pred).mean()

    adj_probs = torch.sigmoid(adj_logits)
    adj_probs = adj_probs.max(dim=-1).values

    atom_mask         = (node_preds != 0).float()
    atom_connectivity = adj_probs.sum(dim=-1)
    connectivity_loss = (torch.relu(1.0 - atom_connectivity) * atom_mask).mean()

    return size_loss + connectivity_loss


def vae_loss(node_logits, adj_logits, node_targets, adj_targets, mu, sigma, kl_weight):
    node_loss = F.cross_entropy(
        node_logits.view(-1, N_ATOM_TYPES),
        node_targets.view(-1),
        weight=CLASS_WEIGHTS,
        ignore_index=0,
    )

    adj_loss = F.cross_entropy(
        adj_logits.view(-1, N_BOND_TYPES),
        adj_targets.view(-1),
    )

    kl_loss = -0.5 * torch.mean(
        1 + torch.log(sigma.pow(2)) - mu.pow(2) - sigma.pow(2)
    )

    structural_loss = structural_penalty(node_logits, adj_logits, min_atoms=25)
    total_loss = node_loss + adj_loss + kl_weight * kl_loss + structural_loss

    return total_loss, node_loss, adj_loss, kl_loss


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Training
# ══════════════════════════════════════════════════════════════════════════════

def train(
    smiles_list,
    n_epochs:    int   = 500,
    batch_size:  int   = 32,
    lr:          float = 1e-3,
    hidden_dim:  int   = 128,
    latent_dim:  int   = 128,
    max_atoms:   int   = MAX_ATOMS,
    log_every:   int   = 10,
):
    # ── data ──────────────────────────────────────────────────────────────────
    dataset, all_node_targets, all_adj_targets = build_dataset_and_targets(
        smiles_list, max_atoms
    )

    dataset_with_idx = list(enumerate(dataset))

    def collate_fn(batch):
        indices, data_list = zip(*batch)
        batched_data = Batch.from_data_list(list(data_list))
        return list(indices), batched_data

    train_loader = DataLoader(
        dataset_with_idx,
        batch_size = batch_size,
        shuffle    = True,
        collate_fn = collate_fn,
    )

    # ── models ────────────────────────────────────────────────────────────────
    encoder = GraphEncoder(
        input_dim  = 8,
        hidden_dim = hidden_dim,
        latent_dim = latent_dim,
    ).to(DEVICE)

    decoder = GraphDecoder(
        latent_dim   = latent_dim,
        hidden_dim   = hidden_dim * 2,
        max_atoms    = max_atoms,
        n_atom_types = N_ATOM_TYPES,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(decoder.parameters()),
        lr=lr,
    )

    # ── training loop ────────────────────────────────────────────────────────
    for epoch in range(n_epochs):
        encoder.train()
        decoder.train()

        epoch_loss      = 0
        epoch_node_loss = 0
        epoch_adj_loss  = 0
        epoch_kl_loss   = 0

        kl_weight = min(epoch / 50, 1.0)

        for indices, batch in train_loader:
            batch = batch.to(DEVICE)

            idx_tensor   = torch.tensor(list(indices), dtype=torch.long)
            node_targets = all_node_targets[idx_tensor].to(DEVICE)
            adj_targets  = all_adj_targets[idx_tensor].to(DEVICE)

            z, mu, sigma             = encoder(batch.x, batch.edge_index, batch.batch)
            node_logits, adj_logits  = decoder(z)

            loss, node_loss, adj_loss, kl_loss = vae_loss(
                node_logits, adj_logits,
                node_targets, adj_targets,
                mu, sigma, kl_weight,
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss      += loss.item()
            epoch_node_loss += node_loss.item()
            epoch_adj_loss  += adj_loss.item()
            epoch_kl_loss   += kl_loss.item()

        if epoch % log_every == 0:
            print(f"Epoch {epoch:3d} | "
                  f"Loss: {epoch_loss:.4f} | "
                  f"Node: {epoch_node_loss:.4f} | "
                  f"Adj: {epoch_adj_loss:.4f} | "
                  f"KL: {epoch_kl_loss:.4f} | "
                  f"KL weight: {kl_weight:.2f}")

    return encoder, decoder


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Generation
# ══════════════════════════════════════════════════════════════════════════════

def keep_largest_fragment(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    fragments = rdmolops.GetMolFrags(mol, asMols=True)
    if len(fragments) == 0:
        return None
    largest = max(fragments, key=lambda m: m.GetNumAtoms())
    return Chem.MolToSmiles(largest)


def generate_molecules(decoder, n_molecules=20, latent_dim=128, device=DEVICE):
    decoder.eval()
    generated_smiles = []

    with torch.no_grad():
        z = torch.randn(n_molecules, latent_dim).to(device)
        node_logits, adj_logits = decoder(z)

        node_preds = torch.argmax(node_logits, dim=-1)
        adj_preds  = torch.argmax(adj_logits, dim=-1)

        for i in range(n_molecules):
            atoms = node_preds[i].cpu().numpy()
            mol   = Chem.RWMol()

            atom_indices = []
            for atom_idx in atoms:
                atom_symbol = IDX2ATOM[atom_idx]
                if atom_symbol == '<empty>':
                    break
                mol.AddAtom(Chem.Atom(atom_symbol))
                atom_indices.append(atom_idx)

            n_atoms = len(atom_indices)
            if n_atoms == 0:
                continue

            for a in range(n_atoms):
                for b in range(a + 1, n_atoms):
                    bond_idx = adj_preds[i][a][b].item()
                    if bond_idx > 0:
                        mol.AddBond(a, b, BOND_TYPES[bond_idx - 1])

            try:
                Chem.SanitizeMol(mol)
                mol    = Chem.RWMol(Chem.AddHs(mol))
                AllChem.EmbedMolecule(mol)
                smiles = Chem.MolToSmiles(Chem.RemoveHs(mol))
                generated_smiles.append(smiles)
            except Exception:
                continue

    return generated_smiles


# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 — Visualisation & Evaluation
# ══════════════════════════════════════════════════════════════════════════════

def draw_molecules(smiles_list, n=10, mols_per_row=5):
    from IPython.display import display

    mols         = []
    valid_smiles = []

    for smi in smiles_list[:n]:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            mols.append(mol)
            valid_smiles.append(smi)

    if len(mols) == 0:
        print("No valid molecules to draw")
        return

    img = Draw.MolsToGridImage(
        mols,
        molsPerRow = mols_per_row,
        subImgSize = (300, 300),
        legends    = valid_smiles,
    )
    display(img)


def evaluate(smiles_generated, smiles_train):
    """Validity, uniqueness, novelty — consistent with other modules."""

    def canon(smi):
        mol = Chem.MolFromSmiles(smi)
        return Chem.MolToSmiles(mol) if mol else None

    valid  = [s for s in smiles_generated if s is not None]
    canon_ = [canon(s) for s in valid]
    canon_ = [s for s in canon_ if s is not None]

    n_total  = len(smiles_generated)
    n_valid  = len(canon_)
    unique   = set(canon_)
    n_unique = len(unique)
    novel    = [s for s in unique if s not in smiles_train]
    n_novel  = len(novel)

    validity   = n_valid  / n_total  if n_total  > 0 else 0.0
    uniqueness = n_unique / n_valid  if n_valid  > 0 else 0.0
    novelty    = n_novel  / n_unique if n_unique > 0 else 0.0

    print(f"\nEvaluation over {n_total} generated molecules:")
    print(f"  Validity   : {validity:.1%}  ({n_valid}/{n_total})")
    print(f"  Uniqueness : {uniqueness:.1%}  ({n_unique}/{n_valid})")
    print(f"  Novelty    : {novelty:.1%}  ({n_novel}/{n_unique})")

    return {
        "validity":   validity,
        "uniqueness": uniqueness,
        "novelty":    novelty,
        "examples":   list(unique)[:10],
    }


def get_train_set(smiles_list):
    canonical = set()
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol:
            canonical.add(Chem.MolToSmiles(mol))
    return canonical
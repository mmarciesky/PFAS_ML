"""
Dataset_VAE.py
==============
Dataset and DataLoader for Module 4 (VAE).

Separate from Dataset.py (diffusion modules) because the VAE needs:
    1. PyG sparse graphs for the GCN encoder (edge_index format)
    2. Dense integer target tensors for the decoder loss
    3. Raw numeric features (8) not one-hot (69)

The diffusion Dataset.py returns dense padded tensors (B, N, F).
This returns PyG Batch objects for the encoder and integer
target tensors for the decoder — two completely different formats.
"""

import torch
from torch.utils.data import Dataset
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader as PyGDataLoader

from src.Data_Features_VAE import (
    smiles_to_encoder_graph,
    smiles_to_targets,
    MAX_ATOMS,
)

DEVICE = torch.device("cuda")


class MoleculeDatasetVAE(Dataset):
    """
    Loads SMILES and builds:
        - PyG graphs for the GCN encoder
        - Node and adjacency target tensors for the decoder loss

    Parameters
    ----------
    smiles_list : list of SMILES strings
    max_atoms   : molecules with more heavy atoms (after AddHs) are skipped

    Usage
    -----
        ds = MoleculeDatasetVAE(smiles_list)
        print(len(ds))           # number of valid molecules
        graph, nt, at = ds[0]    # PyG Data, node targets, adj targets
    """

    def __init__(self, smiles_list: list, max_atoms: int = MAX_ATOMS):
        self.graphs       = []
        self.node_targets = []
        self.adj_targets  = []
        self.valid_smiles = []

        skipped = 0
        for smi in smiles_list:
            graph    = smiles_to_encoder_graph(smi, max_atoms)
            nt, at   = smiles_to_targets(smi, max_atoms)

            if graph is None or nt is None:
                skipped += 1
                continue

            self.graphs.append(graph)
            self.node_targets.append(nt)
            self.adj_targets.append(at)
            self.valid_smiles.append(smi)

        # stack targets into single tensors on CUDA for fast lookup
        self.node_targets = torch.stack(self.node_targets).to(DEVICE)
        self.adj_targets  = torch.stack(self.adj_targets).to(DEVICE)

        print(f"[MoleculeDatasetVAE] {len(self.graphs)} molecules loaded "
              f"({skipped} skipped)")

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return idx, self.graphs[idx]


def collate_fn(batch):
    """
    Custom collate for the VAE dataloader.

    Returns indices separately so the training loop can look up
    the correct node and adjacency targets for each molecule.

    Parameters
    ----------
    batch : list of (idx, PyG Data) tuples

    Returns
    -------
    indices    : list of int
    pyg_batch  : PyG Batch object (sparse, for GCN encoder)
    """
    indices, graphs = zip(*batch)
    pyg_batch       = Batch.from_data_list(list(graphs))
    return list(indices), pyg_batch


def get_vae_dataloader(
    smiles_list: list,
    batch_size:  int  = 32,
    shuffle:     bool = True,
    max_atoms:   int  = MAX_ATOMS,
) -> tuple:
    """
    Build dataset and dataloader in one call.

    Returns
    -------
    loader  : PyG DataLoader — yields (indices, pyg_batch)
    dataset : MoleculeDatasetVAE — for target lookup

    Usage
    -----
        loader, dataset = get_vae_dataloader(smiles_list, batch_size=32)

        for indices, batch in loader:
            batch = batch.to(DEVICE)
            nt    = dataset.node_targets[indices]
            at    = dataset.adj_targets[indices]
            z, mu, sigma = encoder(batch.x, batch.edge_index, batch.batch)
            ...
    """
    dataset = MoleculeDatasetVAE(smiles_list, max_atoms=max_atoms)
    loader  = PyGDataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = shuffle,
        collate_fn  = collate_fn,
        drop_last   = True,
        num_workers = 0,
    )
    return loader, dataset
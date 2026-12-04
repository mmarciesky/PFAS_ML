import torch
from torch.utils.data import Dataset, DataLoader
from src.Data_Features import mol_to_graph, NUM_ATOM_FEATURES_WITH_MASK, NUM_BOND_FEATURES, MAX_ATOMS

DEVICE = torch.device("cuda")


class MoleculeDataset(Dataset):

    def __init__(self, smiles_list):
        super().__init__()

        self.graphs = []

        for smiles in smiles_list:
            graph = mol_to_graph(smiles)
            if graph is not None:
                self.graphs.append(graph)

        print(f"[MoleculeDataset] {len(self.graphs)} molecules loaded "
              f"({len(smiles_list) - len(self.graphs)} skipped)")

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]


def collate_fn(batch):
    """
    Converts a list of PyG Data objects into dense padded tensors on CUDA.

    Every molecule is already padded to MAX_ATOMS=39 by mol_to_graph, so
    stacking is straightforward. The bond matrix is reconstructed from
    edge_index and edge_attr into a dense (N, N, F_bond) tensor — this
    is the format our diffusion models operate on.

    Parameters
    ----------
    batch : list of PyG Data objects

    Returns
    -------
    X        : (B, N, 68)      float32 CUDA   atom features
    A        : (B, N, N, 12)   float32 CUDA   bond features
    pad_mask : (B, N)          bool    CUDA   True where atom is padding
    """
    B = len(batch)
    N = MAX_ATOMS

    X        = torch.zeros(B, N, NUM_ATOM_FEATURES_WITH_MASK)
    A        = torch.zeros(B, N, N, NUM_BOND_FEATURES)
    pad_mask = torch.zeros(B, N, dtype=torch.bool)

    # no-bond token: first feature = 1, rest = 0
    # applied everywhere first; real bonds overwrite below
    A[:, :, :, 0] = 1.0

    for i, data in enumerate(batch):

        # ── atom features ────────────────────────────────────────────────────
        X[i] = data.x                              # (N, 68) already padded

        # ── padding mask ─────────────────────────────────────────────────────
        pad_mask[i] = data.pad_mask                # (N,)

        # ── bond features: sparse edge_index -> dense (N, N, F_bond) ─────────
        if data.edge_index.shape[1] > 0:
            src = data.edge_index[0]               # (num_edges,)
            dst = data.edge_index[1]               # (num_edges,)
            A[i, src, dst, 0]  = 0.0              # clear no-bond flag
            A[i, src, dst, 1:] = data.edge_attr[:, 1:]  # set bond features
            # Note: edge_attr[:,0] is the NONE bond type from one_hot_encoding
            # which is always 0 for real bonds — we keep the full vector
            A[i, src, dst] = data.edge_attr        # overwrite entire feature

    return (
        X.to(DEVICE),
        A.to(DEVICE),
        pad_mask.to(DEVICE),
    )


def get_dataloader(smiles_list, batch_size=32, shuffle=True):
    """
    Convenience function: dataset + dataloader in one call.

    Usage
    -----
        loader = get_dataloader(smiles_list, batch_size=32)
        for X, A, pad_mask in loader:
            # X        : (32, 39, 68)
            # A        : (32, 39, 39, 12)
            # pad_mask : (32, 39)
            ...
    """
    dataset = MoleculeDataset(smiles_list)
    loader  = DataLoader(
        dataset,
        batch_size  = batch_size,
        shuffle     = shuffle,
        collate_fn  = collate_fn,
        drop_last   = True,
        pin_memory  = False,   # already going to CUDA in collate_fn
        num_workers = 0,       # 0 = main process; safe with CUDA tensors
    )
    return loader
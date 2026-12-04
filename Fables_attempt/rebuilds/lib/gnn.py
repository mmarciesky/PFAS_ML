"""Edge-conditioned message-passing network for the PFAS endpoint rebuilds.

Why a custom conv rather than an off-the-shelf one: the whole hypothesis is that
the per-bond BDE matters, so the edge feature must enter the message directly.
NNConv would do it but builds an [in x out] weight matrix per edge (65k values
per edge at hidden=256). Concatenating [x_i || x_j || e_ij] into an MLP is far
cheaper and lets the BDE modulate every message it participates in.

The encoder and the head are separate modules so a pretrained encoder can be
reloaded under a fresh head for transfer learning.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool


class EdgeConv(MessagePassing):
    """message(x_i, x_j, e_ij) = MLP([x_i || x_j || e_ij])"""

    def __init__(self, dim, edge_dim, dropout=0.0):
        super().__init__(aggr="add")
        self.msg = nn.Sequential(
            nn.Linear(2 * dim + edge_dim, dim), nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.upd = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr):
        m = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        h = self.upd(torch.cat([x, m], dim=-1))
        return self.norm(x + self.drop(h))          # residual

    def message(self, x_i, x_j, edge_attr):
        return self.msg(torch.cat([x_i, x_j, edge_attr], dim=-1))


class Encoder(nn.Module):
    """Graph -> fixed-length embedding. Target-agnostic, so it transfers."""

    def __init__(self, node_dim, edge_dim, hidden=128, layers=4, dropout=0.1):
        super().__init__()
        self.lin_in = nn.Linear(node_dim, hidden)
        self.lin_e = nn.Linear(edge_dim, hidden // 2)
        self.convs = nn.ModuleList([
            EdgeConv(hidden, hidden // 2, dropout) for _ in range(layers)
        ])
        self.out_dim = hidden * 3                   # add + mean + max pooling

    def node_embed(self, data):
        """Per-atom embeddings, before pooling. Needed by edge-level heads."""
        x = self.lin_in(data.x)
        e = self.lin_e(data.edge_attr)
        for c in self.convs:
            x = c(x, data.edge_index, e)
        return x, e

    def forward(self, data):
        x, _ = self.node_embed(data)
        b = data.batch
        return torch.cat([global_add_pool(x, b),
                          global_mean_pool(x, b),
                          global_max_pool(x, b)], dim=-1)


class Net(nn.Module):
    def __init__(self, node_dim, edge_dim, hidden=128, layers=4,
                 gf_dim=0, dropout=0.1):
        super().__init__()
        self.enc = Encoder(node_dim, edge_dim, hidden, layers, dropout)
        self.gf_dim = gf_dim
        d = self.enc.out_dim + gf_dim
        self.head = nn.Sequential(
            nn.Linear(d, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, data):
        h = self.enc(data)
        if self.gf_dim:
            h = torch.cat([h, data.gf.view(h.shape[0], -1)], dim=-1)
        return self.head(h).view(-1)


# ------------------------------------------------------------------ training

def train_model(train_data, val_data, node_dim, edge_dim, gf_dim=0,
                hidden=128, layers=4, dropout=0.1, lr=1e-3, wd=1e-5,
                epochs=300, patience=40, batch=64, device=None, seed=0,
                init_encoder=None, freeze_encoder=False, verbose=False):
    """Fit one model. Returns (model, y_mu, y_sd, best_val_rmse, epochs_run).

    init_encoder   - state_dict for the encoder (transfer learning)
    freeze_encoder - train the head only
    """
    from torch_geometric.loader import DataLoader

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    ytr = np.array([float(d.y) for d in train_data])
    y_mu, y_sd = float(ytr.mean()), float(ytr.std()) or 1.0

    model = Net(node_dim, edge_dim, hidden, layers, gf_dim, dropout).to(device)
    if init_encoder is not None:
        model.enc.load_state_dict(init_encoder)
    if freeze_encoder:
        for p in model.enc.parameters():
            p.requires_grad = False

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=12)

    tl = DataLoader(train_data, batch_size=batch, shuffle=True)
    vl = DataLoader(val_data, batch_size=256, shuffle=False)

    best, best_state, bad, ran = np.inf, None, 0, 0
    for ep in range(epochs):
        ran = ep + 1
        model.train()
        for bt in tl:
            bt = bt.to(device)
            opt.zero_grad()
            pred = model(bt)
            loss = F.huber_loss(pred, (bt.y - y_mu) / y_sd, delta=1.0)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()

        model.eval()
        se, n = 0.0, 0
        with torch.no_grad():
            for bt in vl:
                bt = bt.to(device)
                p = model(bt) * y_sd + y_mu
                se += float(((p - bt.y) ** 2).sum())
                n += bt.num_graphs
        rmse = (se / max(n, 1)) ** 0.5
        sched.step(rmse)

        if rmse < best - 1e-9:
            best, bad = rmse, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
        if verbose and ep % 25 == 0:
            print(f"    ep {ep:3d}  val_rmse {rmse:.4f}  best {best:.4f}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, y_mu, y_sd, best, ran


@torch.no_grad()
def predict(model, data, y_mu, y_sd, device=None, batch=256):
    from torch_geometric.loader import DataLoader
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval()
    out = []
    for bt in DataLoader(data, batch_size=batch, shuffle=False):
        bt = bt.to(device)
        out.append((model(bt) * y_sd + y_mu).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


class EdgeNet(nn.Module):
    """Predict a value per BOND (used to pretrain the encoder on BDE itself).

    The BDE must not be in the edge features here - it is the label. So this
    trains the encoder to infer bond strength from structure alone, which makes
    the resulting encoder bond-aware with no XGBoost call at inference time.
    """

    def __init__(self, node_dim, edge_dim, hidden=128, layers=4, dropout=0.1):
        super().__init__()
        self.enc = Encoder(node_dim, edge_dim, hidden, layers, dropout)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + hidden // 2, hidden), nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, data):
        x, e = self.enc.node_embed(data)
        i, j = data.edge_index
        # symmetric in the two endpoints: sum and absolute difference
        hi, hj = x[i], x[j]
        feat = torch.cat([hi + hj, (hi - hj).abs(), e], dim=-1)
        return self.head(feat).view(-1)

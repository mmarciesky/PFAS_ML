"""Pretrain ONE shared graph encoder on all reachable endpoints at once.

Why this is a transfer-learning route worth testing: the three encoders already
on disk were pretrained on OTHER data (USPTO patent melting points, and
XGBoost-distilled BDE). Nothing had ever asked whether the 14 endpoints help
each other -- 11 of them are small (n_train < 2,500) and they share chemistry.

Architecture: lib/gnn.py Encoder, shared, plus a trunk MLP and ONE output
column per task. Each graph carries its task index and its own standardised
target, so a task's scale cannot dominate the loss.

The leakage rule, which matters more here than anywhere else
------------------------------------------------------------
A molecule in endpoint A's TRAINING set can also sit in endpoint B's TEST set.
Pretraining on it would let the encoder see B's test chemistry WITH a label.
So every molecule whose InChIKey appears in ANY endpoint's test set is removed
from the pretraining corpus entirely -- not just from its own endpoint. The
count removed is printed and written into the sidecar JSON, so the exclusion is
auditable rather than asserted.

Writes search27/pretrained/multitask_encoder.pt (+ .json).
"""
import os
import sys
import json
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib27 as L
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import protocol as P
import graph_features as gfx
import gnn as G

OUT = os.path.join(HERE, "pretrained")
os.makedirs(OUT, exist_ok=True)
HIDDEN, LAYERS, EPOCHS, PATIENCE, BATCH = 128, 4, 80, 15, 64


class MultiNet(nn.Module):
    """Shared encoder + shared trunk + one output column per task."""

    def __init__(self, node_dim, edge_dim, n_tasks, hidden=HIDDEN,
                 layers=LAYERS, dropout=0.1):
        super().__init__()
        self.enc = G.Encoder(node_dim, edge_dim, hidden, layers, dropout)
        self.trunk = nn.Sequential(
            nn.Linear(self.enc.out_dim, hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.SiLU())
        self.out = nn.Linear(hidden // 2, n_tasks)

    def forward(self, data):
        h = self.out(self.trunk(self.enc(data)))
        t = data.task.view(-1).long()
        return h.gather(1, t.view(-1, 1)).view(-1)


def main():
    t00 = time.time()
    # 1. every endpoint's test InChIKeys, pooled -- the exclusion set
    test_keys, sides = set(), {}
    for k in L.KEYS:
        try:
            tr, te, _ = L.load_split(k)
        except Exception as e:
            print("skip %s (%s)" % (k, type(e).__name__), flush=True)
            continue
        sides[k] = (tr, te)
        for s in te.smiles:
            ik = P.inchikey(s)
            if ik:
                test_keys.add(ik)
    print("pooled test InChIKeys to exclude: %d" % len(test_keys), flush=True)

    tasks = sorted(sides)
    data, excluded, kept_per_task = [], 0, {}
    for ti, k in enumerate(tasks):
        tr, _ = sides[k]
        smi, y = list(tr.smiles), tr.y.to_numpy(float)
        keep = []
        for i, s in enumerate(smi):
            ik = P.inchikey(s)
            if ik is not None and ik in test_keys:
                excluded += 1
                continue
            keep.append(i)
        yk = y[keep]
        mu, sd = float(yk.mean()), float(yk.std()) or 1.0
        g, kept = gfx.build_graphs([smi[i] for i in keep], (yk - mu) / sd,
                                   with_bde=False)
        for d in g:
            d.task = torch.tensor([ti], dtype=torch.long)
        data += g
        kept_per_task[k] = len(g)
        print("  %-22s task %2d  kept %5d of %5d graphs"
              % (k, ti, len(g), len(smi)), flush=True)
    print("corpus %d graphs over %d tasks; %d rows dropped for test-set overlap"
          % (len(data), len(tasks), excluded), flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    node_dim = data[0].x.shape[1]
    edge_dim = data[0].edge_attr.shape[1]
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(data))
    nval = max(200, int(0.08 * len(data)))
    va = [data[i] for i in perm[:nval]]
    tr_ = [data[i] for i in perm[nval:]]

    from torch_geometric.loader import DataLoader
    torch.manual_seed(L.SELECT[0])
    model = MultiNet(node_dim, edge_dim, len(tasks)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min",
                                                       factor=0.5, patience=6)
    tl = DataLoader(tr_, batch_size=BATCH, shuffle=True)
    vl = DataLoader(va, batch_size=256, shuffle=False)
    best, best_state, bad, ran = np.inf, None, 0, 0
    for ep in range(EPOCHS):
        ran = ep + 1
        model.train()
        for bt in tl:
            bt = bt.to(dev)
            opt.zero_grad()
            loss = F.huber_loss(model(bt), bt.y, delta=1.0)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        se, n = 0.0, 0
        with torch.no_grad():
            for bt in vl:
                bt = bt.to(dev)
                se += float(((model(bt) - bt.y) ** 2).sum())
                n += bt.num_graphs
        v = (se / max(n, 1)) ** 0.5
        sched.step(v)
        if v < best - 1e-9:
            best, bad = v, 0
            best_state = {kk: vv.detach().clone()
                          for kk, vv in model.enc.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
        if ep % 5 == 0:
            print("  ep %3d  val_rmse(standardised) %.4f  best %.4f"
                  % (ep, v, best), flush=True)
    torch.save(best_state, os.path.join(OUT, "multitask_encoder.pt"))
    meta = dict(corpus="all reachable Tier-1 endpoint TRAIN sets, multi-task",
                tasks=tasks, kept_per_task=kept_per_task,
                n_graphs=len(data), rows_dropped_test_overlap=excluded,
                pooled_test_inchikeys_excluded=len(test_keys),
                hidden=HIDDEN, layers=LAYERS, epochs_run=ran,
                val_rmse_standardised=best, node_dim=node_dim,
                edge_dim=edge_dim, with_bde=False, device=dev,
                secs=round(time.time() - t00, 1))
    with open(os.path.join(OUT, "multitask_encoder.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print("wrote multitask_encoder.pt  val_rmse=%.4f in %.0fs"
          % (best, time.time() - t00), flush=True)


if __name__ == "__main__":
    main()

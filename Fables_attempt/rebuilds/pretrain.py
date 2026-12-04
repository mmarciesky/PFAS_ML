"""Pretrain an encoder, then save its weights for transfer into the endpoints.

Two corpora, testing different ideas about what transfers:

  --corpus patents
      228k melting points from the USPTO patent corpus (CC0, already on disk).
      Generic structure-to-property pretraining on a lot of molecules.

  --corpus bde
      Per-bond BDE as an EDGE-LEVEL task. The BDE is the label, so it is kept
      out of the edge features; the encoder has to infer bond strength from
      structure. An encoder pretrained this way is bond-aware without any
      XGBoost call at inference, which matters for the screening platform.

Both write lib/../pretrained/<corpus>_encoder.pt plus a json of the run.
"""
import os, sys, json, time, argparse, re
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
os.environ.setdefault("PFAS_MODELS", r"C:\Users\nateb\Documents\ML\ML_Models")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import graph_features as gfx
import gnn as G

OUT = os.path.join(HERE, "pretrained")
os.makedirs(OUT, exist_ok=True)
PATENTS = os.path.join(r"C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data",
                       "T1_phys_melting_point", "data", "PATENTS_mp_slim.csv")
BDE_TABLE_CANDIDATES = [
    r"C:\Users\nateb\Documents\ML\BDE_Table.csv",
    r"C:\Users\nateb\Documents\ML\ML_Models\BDE_Table.csv",
    r"C:\Users\nateb\Documents\ML\Toxicology_Model\BDE_Table.csv",
]

_num = re.compile(r"-?\d+\.?\d*")


def parse_value(v):
    """PATENTS values look like '112', '69 to 69.5', '>300'. Midpoint of a range."""
    if not isinstance(v, str):
        return float(v) if v == v else np.nan
    nums = [float(x) for x in _num.findall(v)]
    if not nums:
        return np.nan
    if any(c in v for c in "><~"):
        return np.nan                   # censored - unusable as a regression target
    return float(np.mean(nums[:2])) if " to " in v else nums[0]


# --------------------------------------------------------------- graph-level

def pretrain_patents(n_max, epochs, hidden, layers, batch, lr, with_bde, seed):
    df = pd.read_csv(PATENTS)
    df["yv"] = [parse_value(v) for v in df["value"]]
    df = df[df.yv.notna() & df.smiles.notna()]
    # keep the tails: melting point is long-tailed and the extremes matter
    df = df[(df.yv > -150) & (df.yv < 500)].reset_index(drop=True)
    print(f"  PATENTS usable rows: {len(df)}  (F-containing: {int(df.has_F.sum())})",
          flush=True)
    if n_max and len(df) > n_max:
        rng = np.random.RandomState(seed)
        # keep every fluorinated molecule, subsample the rest
        fidx = np.where(df.has_F.values > 0)[0]
        oidx = np.where(df.has_F.values == 0)[0]
        take = max(0, n_max - len(fidx))
        oidx = rng.choice(oidx, size=min(take, len(oidx)), replace=False)
        keep = np.sort(np.concatenate([fidx, oidx]))
        df = df.iloc[keep].reset_index(drop=True)
        print(f"  subsampled to {len(df)} (all {len(fidx)} fluorinated kept)", flush=True)

    t0 = time.time()
    data, kept = gfx.build_graphs(list(df.smiles), df.yv.values,
                                  with_bde=with_bde, verbose=True)
    print(f"  featurised {len(data)} graphs in {time.time()-t0:.0f}s", flush=True)

    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(data))
    nval = max(200, int(0.05 * len(data)))
    va = [data[i] for i in perm[:nval]]
    tr = [data[i] for i in perm[nval:]]

    node_dim, edge_dim = data[0].x.shape[1], data[0].edge_attr.shape[1]
    model, ymu, ysd, best, ran = G.train_model(
        tr, va, node_dim, edge_dim, gf_dim=0, hidden=hidden, layers=layers,
        epochs=epochs, patience=15, batch=batch, lr=lr, seed=seed, verbose=True)
    tag = "patents_bde" if with_bde else "patents"
    torch.save(model.enc.state_dict(), os.path.join(OUT, f"{tag}_encoder.pt"))
    meta = dict(corpus="patents", n=len(data), with_bde=bool(with_bde),
                hidden=hidden, layers=layers, epochs_run=ran,
                val_rmse_degC=best, node_dim=node_dim, edge_dim=edge_dim,
                source="USPTO PATENTS melting point (CC0)")
    json.dump(meta, open(os.path.join(OUT, f"{tag}_encoder.json"), "w"), indent=2)
    print(f"  saved {tag}_encoder.pt   val RMSE {best:.2f} degC over {len(va)}", flush=True)
    return meta


# ---------------------------------------------------------------- edge-level

def pretrain_bde(n_max, epochs, hidden, layers, batch, lr, seed):
    """Train the encoder to predict per-bond BDE from structure alone."""
    from torch_geometric.loader import DataLoader
    from torch_geometric.data import Data

    src = next((p for p in BDE_TABLE_CANDIDATES if os.path.exists(p)), None)
    if src is None:
        # fall back to the PATENTS structures: labels come from the XGBoost model,
        # which is distillation rather than ground truth - recorded in the meta.
        print("  BDE_Table.csv not found; distilling from the XGBoost model "
              "over PATENTS structures", flush=True)
        df = pd.read_csv(PATENTS)
        df = df[df.smiles.notna()].reset_index(drop=True)
        rng = np.random.RandomState(seed)
        fidx = np.where(df.has_F.values > 0)[0]
        oidx = np.where(df.has_F.values == 0)[0]
        take = max(0, (n_max or 20000) - len(fidx))
        oidx = rng.choice(oidx, size=min(take, len(oidx)), replace=False)
        smiles = list(df.smiles.iloc[np.sort(np.concatenate([fidx, oidx]))])
        label_source = "xgboost_distillation_over_PATENTS"
    else:
        t = pd.read_csv(src)
        print(f"  BDE table: {src}  rows={len(t)}  cols={list(t.columns)[:10]}",
              flush=True)
        col = next((c for c in t.columns
                    if c.lower() in ("smiles", "parent_smiles", "molecule")), None)
        smiles = list(pd.unique(t[col].dropna())) if col else []
        label_source = f"measured/DFT table {os.path.basename(src)}"
        if not smiles:
            print("  no SMILES column found; aborting", flush=True)
            return None
    if n_max:
        smiles = smiles[:n_max]
    print(f"  {len(smiles)} parent molecules; labels from {label_source}", flush=True)

    maps = gfx.per_bond_bde(smiles, verbose=True)
    data = []
    for s, bm in zip(smiles, maps):
        if not bm:
            continue
        g = gfx.mol_graph(s, bde_map=None, with_bde=False)   # BDE excluded from inputs
        if g is None:
            continue
        X, ei, E = g
        molH = gfx._canon_with_H(s)
        if molH is None:
            continue
        # label + mask per directed edge, in the same order mol_graph emitted them
        lab, msk = [], []
        for b in molH.GetBonds():
            v = bm.get(b.GetIdx())
            for _ in range(2):
                lab.append(0.0 if v is None else float(v))
                msk.append(0.0 if v is None else 1.0)
        if not any(msk):
            continue
        d = Data(x=torch.from_numpy(X), edge_index=torch.from_numpy(ei),
                 edge_attr=torch.from_numpy(E))
        d.elab = torch.tensor(lab, dtype=torch.float32)
        d.emask = torch.tensor(msk, dtype=torch.float32)
        data.append(d)
    print(f"  {len(data)} graphs, "
          f"{int(sum(float(d.emask.sum()) for d in data)/2)} scored bonds", flush=True)
    if len(data) < 50:
        print("  too few graphs; aborting", flush=True)
        return None

    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(data))
    nval = max(50, int(0.05 * len(data)))
    va = [data[i] for i in perm[:nval]]
    tr = [data[i] for i in perm[nval:]]

    allv = np.concatenate([d.elab[d.emask > 0].numpy() for d in tr])
    ymu, ysd = float(allv.mean()), float(allv.std()) or 1.0
    print(f"  label stats: mean={ymu:.1f} sd={ysd:.1f} kcal/mol", flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    node_dim, edge_dim = data[0].x.shape[1], data[0].edge_attr.shape[1]
    model = G.EdgeNet(node_dim, edge_dim, hidden, layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=0.5, patience=6)
    tl = DataLoader(tr, batch_size=batch, shuffle=True)
    vl = DataLoader(va, batch_size=256, shuffle=False)

    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        model.train()
        for bt in tl:
            bt = bt.to(dev)
            opt.zero_grad()
            p = model(bt)
            m = bt.emask
            loss = (F.huber_loss(p, (bt.elab - ymu) / ysd, reduction="none") * m).sum() \
                / m.sum().clamp(min=1)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        se, n = 0.0, 0.0
        with torch.no_grad():
            for bt in vl:
                bt = bt.to(dev)
                p = model(bt) * ysd + ymu
                m = bt.emask
                se += float((((p - bt.elab) ** 2) * m).sum())
                n += float(m.sum())
        rmse = (se / max(n, 1)) ** 0.5
        sched.step(rmse)
        if rmse < best - 1e-9:
            best, bad = rmse, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 15:
                break
        if ep % 10 == 0:
            print(f"    ep {ep:3d}  val bond RMSE {rmse:.3f} kcal/mol "
                  f"(best {best:.3f})", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.enc.state_dict(), os.path.join(OUT, "bde_encoder.pt"))
    meta = dict(corpus="bde_edge_level", n_graphs=len(data), label_source=label_source,
                hidden=hidden, layers=layers, val_bond_rmse_kcal=best,
                node_dim=node_dim, edge_dim=edge_dim,
                note="BDE held out of edge features; it is the label")
    json.dump(meta, open(os.path.join(OUT, "bde_encoder.json"), "w"), indent=2)
    print(f"  saved bde_encoder.pt   val bond RMSE {best:.3f} kcal/mol", flush=True)
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", choices=["patents", "bde"], required=True)
    ap.add_argument("--n-max", type=int, default=60000)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--with-bde", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(f"=== pretrain corpus={a.corpus} ===", flush=True)
    if a.corpus == "patents":
        pretrain_patents(a.n_max, a.epochs, a.hidden, a.layers, a.batch,
                         a.lr, a.with_bde, a.seed)
    else:
        pretrain_bde(a.n_max, a.epochs, a.hidden, a.layers, a.batch, a.lr, a.seed)

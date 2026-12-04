"""The remaining routes, each designed to answer one question conclusively.

  nodebde   Does a PER-ATOM encoding of BDE help where per-bond did not?
            (Completes the original ask: BDE as edge AND node features.)

  perfeat   Which single model output helps, inside the GNN? Round 24 did this
            for tree models on scalars; never done inside the graph network.

  noise     Is the BDE model's ACCURACY the limiting factor? Corrupt the edge
            values at 0/1/2/5/10 kcal/mol. The model's real error is ~1, so if
            the curve is flat out to 5 then accuracy is not the bottleneck and
            more BDE training data would not change the downstream answer.
            If it degrades steeply, accuracy IS the bottleneck.

  curve     Do the features substitute for endpoint training data? Subsample
            train at 10/25/50/100% and measure the feature gap at each size.
            A gap that closes as n grows means the features are standing in for
            data we could simply collect; a constant gap means they carry
            orthogonal information.

Usage: python probe_routes.py <mode> <endpoint> [--seeds N]
"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "lib"))

import numpy as np
import pandas as pd
import torch

import gnn_run as GR           # reuses its env setup, loaders and feature plumbing
import endpoints as EP
import datasets as DS
import evaluate as EV
import graph_features as gfx
import gnn as G

RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)

DFT_SINGLE = ["logKow", "logKaw", "dipole", "gap_neutral", "gap_anionic",
              "oxidation", "reduction"]
NOISE_LEVELS = [0.0, 1.0, 2.0, 5.0, 10.0]
FRACTIONS = [0.10, 0.25, 0.50, 1.00]


def load_split(key):
    spec = EP.ENDPOINTS[key]
    df = DS.load(key, spec)
    origin = "shipped"
    if (df.split == "train").sum() == 0:
        from sklearn.model_selection import train_test_split as _tts
        from sklearn.model_selection import GroupShuffleSplit
        if "family" in df.columns and df.family.nunique() > 3:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
            itr, ite = next(gss.split(df, groups=df.family))
            origin = f"OURS: leave-family-out ({df.family.nunique()} families)"
        else:
            itr, ite = _tts(np.arange(len(df)), test_size=0.25, random_state=0)
            origin = "OURS: random 75/25 seed 0"
        df.loc[df.index[itr], "split"] = "train"
        df.loc[df.index[ite], "split"] = "test"
    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    leak = set(tr.smiles) & set(te.smiles)
    if leak:
        te = te[~te.smiles.isin(leak)].reset_index(drop=True)
    return spec, tr, te, origin


def fit_eval(dtr, dte, te_smiles, obs, gf_dim, seeds, epochs, label,
             hidden=128, layers=4, batch=64):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.RandomState(1234)
    perm = rng.permutation(len(dtr))
    nval = max(10, int(0.1 * len(dtr)))
    sub_tr = [dtr[i] for i in perm[nval:]]
    sub_va = [dtr[i] for i in perm[:nval]]
    node_dim = dtr[0].x.shape[1]
    edge_dim = dtr[0].edge_attr.shape[1]
    preds = []
    for sd in range(seeds):
        model, ymu, ysd, bval, ran = G.train_model(
            sub_tr, sub_va, node_dim, edge_dim, gf_dim=gf_dim, hidden=hidden,
            layers=layers, epochs=epochs, batch=batch, device=dev, seed=sd)
        preds.append(G.predict(model, dte, ymu, ysd, device=dev))
    P = np.mean(preds, axis=0)
    t = EV.three_tier(obs, P, te_smiles, label=label)
    print(f"  {label:34s} all_rmse={t[t.subset=='all'].rmse.iloc[0]:9.4f}",
          flush=True)
    return t, P


def gf_block(cols, tr_smiles, te_smiles, key):
    """Standardised molecule-level block from a named column list."""
    import featcache
    Ftr = featcache.get(list(tr_smiles), f"{key}_train")
    Fte = featcache.get(list(te_smiles), f"{key}_test")
    use = [c for c in cols if c in Ftr.columns]
    if not use:
        return None, None, 0
    A = np.clip(np.nan_to_num(Ftr[use].to_numpy(float), nan=0.0,
                              posinf=0.0, neginf=0.0), -1e12, 1e12)
    B = np.clip(np.nan_to_num(Fte[use].to_numpy(float), nan=0.0,
                              posinf=0.0, neginf=0.0), -1e12, 1e12)
    mu, sd = A.mean(0), A.std(0)
    sd[sd < 1e-12] = 1.0
    return (A - mu) / sd, np.clip((B - mu) / sd, -20, 20), len(use)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["nodebde", "perfeat", "noise", "curve"])
    ap.add_argument("key")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=300)
    a = ap.parse_args()
    key, seeds, epochs = a.key, a.seeds, a.epochs

    spec, tr, te, origin = load_split(key)
    if len(te) < 10:
        print(f"{key}: split unusable; skipping"); return
    print(f"=== {a.mode}  {key}  train={len(tr)} test={len(te)}  split={origin}",
          flush=True)

    bm_tr = GR.bond_maps_cached(list(tr.smiles), f"{key}_train")
    bm_te = GR.bond_maps_cached(list(te.smiles), f"{key}_test")
    frames = []

    if a.mode == "nodebde":
        for label, wb, wn in [("gnn", False, False),
                              ("gnn+bde", True, False),
                              ("gnn+bdenode", False, True),
                              ("gnn+bde+bdenode", True, True)]:
            dtr, ktr = gfx.build_graphs(list(tr.smiles), tr.y.values,
                                        with_bde=wb, with_node_bde=wn,
                                        bde_maps=bm_tr)
            dte, kte = gfx.build_graphs(list(te.smiles), te.y.values,
                                        with_bde=wb, with_node_bde=wn,
                                        bde_maps=bm_te)
            t, _ = fit_eval(dtr, dte, list(te.smiles.values[kte]),
                            te.y.values[kte], 0, seeds, epochs, label)
            frames.append(t)

    elif a.mode == "perfeat":
        combos = [("gnn", [])] + [(f"gnn+{c}", [c]) for c in DFT_SINGLE]
        for label, cols in combos:
            A = B = None; gfd = 0
            if cols:
                A, B, gfd = gf_block(cols, tr.smiles, te.smiles, key)
                if gfd == 0:
                    print(f"  {label}: column missing, skipped"); continue
            dtr, ktr = gfx.build_graphs(list(tr.smiles), tr.y.values,
                                        with_bde=False, graph_feats=A)
            dte, kte = gfx.build_graphs(list(te.smiles), te.y.values,
                                        with_bde=False, graph_feats=B)
            t, _ = fit_eval(dtr, dte, list(te.smiles.values[kte]),
                            te.y.values[kte], gfd, seeds, epochs, label)
            frames.append(t)

    elif a.mode == "noise":
        for nz in NOISE_LEVELS:
            dtr, ktr = gfx.build_graphs(list(tr.smiles), tr.y.values,
                                        with_bde=True, bde_maps=bm_tr,
                                        bde_noise=nz, noise_seed=7)
            dte, kte = gfx.build_graphs(list(te.smiles), te.y.values,
                                        with_bde=True, bde_maps=bm_te,
                                        bde_noise=nz, noise_seed=8)
            t, _ = fit_eval(dtr, dte, list(te.smiles.values[kte]),
                            te.y.values[kte], 0, seeds, epochs,
                            f"gnn+bde noise={nz:g}")
            t["noise_kcal"] = nz
            frames.append(t)

    elif a.mode == "curve":
        rng = np.random.RandomState(0)
        order = rng.permutation(len(tr))
        for frac in FRACTIONS:
            take = order[:max(40, int(frac * len(tr)))]
            sub = tr.iloc[take].reset_index(drop=True)
            sub_bm = [bm_tr[i] for i in take]
            for label, wb in [("gnn", False), ("gnn+bde", True)]:
                dtr, ktr = gfx.build_graphs(list(sub.smiles), sub.y.values,
                                            with_bde=wb, bde_maps=sub_bm)
                dte, kte = gfx.build_graphs(list(te.smiles), te.y.values,
                                            with_bde=wb, bde_maps=bm_te)
                t, _ = fit_eval(dtr, dte, list(te.smiles.values[kte]),
                                te.y.values[kte], 0, seeds, epochs,
                                f"{label} frac={frac:g}")
                t["train_frac"] = frac
                t["train_n"] = len(sub)
                frames.append(t)

    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "endpoint", key)
    out["split_origin"] = origin
    p = os.path.join(RES, f"{key}_{a.mode}.csv")
    out.to_csv(p, index=False)
    print("\n" + out.round(4).to_string(index=False))
    print("wrote", os.path.basename(p))


if __name__ == "__main__":
    main()

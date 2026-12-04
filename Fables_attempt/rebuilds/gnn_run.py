"""GNN arm matrix for one endpoint.

The question being tested: does the per-bond BDE, carried on the graph edge,
beat the same information compressed into molecule-level scalars?

Five arms, all the SAME architecture and the SAME shipped split, so the only
thing that changes is what the model is told:

  gnn             structure only - no BDE anywhere
  gnn+dft         + the 7 DFT scalars at readout
  gnn+bdescalars  + the 75 aggregated BDE scalars at readout  <- the old way
  gnn+bde         + per-bond BDE on each edge                 <- the new way
  gnn+bde+dft     both, the full picture

Comparing arm 3 against arm 4 is the controlled test: identical information
content, different representation. If per-bond wins, the aggregation was the
bottleneck and not the BDE model.

Usage:  python gnn_run.py <endpoint_key> [--arms a,b] [--seeds 3] [--epochs 300]
"""
import os, sys, json, time, argparse, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "lib"))
os.environ.setdefault("PFAS_MODELS", r"C:\Users\nateb\Documents\ML\ML_Models")
os.environ.setdefault("OPERA_DIR", r"C:\Users\nateb\Documents\ML\Fables_attempt\stage\opera")
os.environ.setdefault("FANG_DIR", r"C:\Users\nateb\Documents\ML\Fables_attempt\stage\adme")
_ED = r"C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data"
os.environ.setdefault("NICEATM_DIR", os.path.join(_ED, "T1_bio_acute_oral_LD50", "data"))
os.environ.setdefault("THYROID_DIR", os.path.join(_ED, "T1_bio_thyroid_in_vitro", "data"))
os.environ.setdefault("HODNE_DIR", os.path.join(_ED, "T1_env_radiative_efficiency_GWP", "data"))

import numpy as np
import pandas as pd
import torch

# Leave cores free so ComfyUI and interactive work stay comfortable. The GPU
# side is handled by gpu_watchdog.ps1, which suspends these jobs outright while
# a generation is running.
_THREADS = int(os.environ.get("PFAS_THREADS", "4"))
try:
    torch.set_num_threads(_THREADS)
except Exception:
    pass
os.environ.setdefault("OMP_NUM_THREADS", str(_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(_THREADS))

import endpoints as EP
import datasets as DS
import evaluate as EV
import graph_features as gfx
import gnn as G
import pfas_dft_features as PD

RES = os.path.join(HERE, "results")
CACHE = os.path.join(HERE, "cache", "graphs")
os.makedirs(RES, exist_ok=True)
os.makedirs(CACHE, exist_ok=True)

ARMS = ["gnn", "gnn+dft", "gnn+bdescalars", "gnn+bde", "gnn+bde+dft"]

# These must match the column names all_features() actually emits. An earlier
# run used display names (dipole_moment, oxidation_potential,
# reduction_potential) that do not exist, so only 4 of 7 features reached the
# model. Verified against the cached parquet before fixing.
DFT_COLS = ["logKow", "logKaw", "dipole", "gap_neutral",
            "gap_anionic", "oxidation", "reduction"]


def _h(smiles):
    return hashlib.sha1("\n".join(map(str, smiles)).encode()).hexdigest()[:16]


def bond_maps_cached(smiles, tag):
    """per_bond_bde is the expensive step; cache it to parquet by content hash."""
    p = os.path.join(CACHE, f"bde_{tag}_{_h(smiles)}.parquet")
    if os.path.exists(p):
        df = pd.read_parquet(p)
    else:
        t0 = time.time()
        maps = gfx.per_bond_bde(smiles, verbose=True)
        rows = [(i, b, v) for i, m in enumerate(maps) for b, v in m.items()]
        df = pd.DataFrame(rows, columns=["ID", "bond", "bde"])
        df.to_parquet(p, index=False)
        print(f"  per-bond BDE: {len(df)} bonds over {len(smiles)} molecules "
              f"in {time.time()-t0:.0f}s -> cached", flush=True)
    out = [dict() for _ in smiles]
    for i, b, v in df.itertuples(index=False):
        out[int(i)][int(b)] = float(v)
    return out


def dft_cached(smiles, tag):
    import featcache
    return featcache.get(list(smiles), tag)


def graph_feats_for(arm, smiles, tag):
    """Which molecule-level block (if any) gets concatenated at readout."""
    if arm in ("gnn", "gnn+bde"):
        return None, []
    F = dft_cached(smiles, tag)
    if arm == "gnn+bdescalars":
        cols = [c for c in F.columns
                if c.startswith("bde") or c.startswith("CF") or c.startswith("CH")
                or c.startswith("CC") or c.startswith("n_") or c.startswith("frac")]
        cols = [c for c in cols if not c.endswith(("_adsim", "_indomain"))]
    else:
        cols = [c for c in DFT_COLS if c in F.columns]
        missing = [c for c in DFT_COLS if c not in F.columns]
        if missing:
            raise KeyError(
                f"DFT feature columns absent from the feature frame: {missing}. "
                f"Present: {sorted(F.columns)[:40]}")
    if not cols:
        return None, []
    M = F[cols].to_numpy(dtype=np.float64)
    M = np.nan_to_num(M, nan=0.0, posinf=0.0, neginf=0.0)
    M = np.clip(M, -1e12, 1e12)
    return M, cols


def standardise(train_M, M):
    mu, sd = train_M.mean(0), train_M.std(0)
    sd[sd < 1e-12] = 1.0
    return (M - mu) / sd, mu, sd


def run(key, arms, seeds, epochs, hidden, layers, batch,
        init=None, freeze=False, suffix=""):
    spec = EP.ENDPOINTS[key]
    print(f"\n=== {key} === {spec.get('citation','')[:90]}")
    df = DS.load(key, spec)
    split_origin = "shipped"
    if (df.split == "train").sum() == 0:
        # No split ships with this dataset. Make one and SAY SO - the numbers are
        # ours and are not comparable to any published figure. Same logic as the
        # notebooks' Section A.
        from sklearn.model_selection import train_test_split as _tts
        from sklearn.model_selection import GroupShuffleSplit
        if "family" in df.columns and df.family.nunique() > 3:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
            itr, ite = next(gss.split(df, groups=df.family))
            split_origin = f"OURS: leave-family-out over {df.family.nunique()} families"
        else:
            itr, ite = _tts(np.arange(len(df)), test_size=0.25, random_state=0)
            split_origin = "OURS: random 75/25, seed 0"
        df.loc[df.index[itr], "split"] = "train"
        df.loc[df.index[ite], "split"] = "test"
        print(f"  NO SHIPPED SPLIT -> {split_origin}")

    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)

    # exact-SMILES leakage check, as the notebooks do
    _leak = set(tr.smiles) & set(te.smiles)
    if _leak:
        print(f"  dropping {len(_leak)} leaked SMILES from TEST before scoring")
        te = te[~te.smiles.isin(_leak)].reset_index(drop=True)

    if len(te) < 10:
        print(f"  split unusable (train={len(tr)} test={len(te)}); skipping")
        return None
    print(f"  train={len(tr)} test={len(te)}  published R2={spec.get('pub_r2')} "
          f"RMSE={spec.get('pub_rmse')}")

    # one BDE pass per split, shared by every arm that needs it
    bm_tr = bond_maps_cached(list(tr.smiles), f"{key}_train")
    bm_te = bond_maps_cached(list(te.smiles), f"{key}_test")

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  device={dev}")

    enc_sd = None
    if init:
        enc_sd = torch.load(init, map_location=dev)
        print(f"  encoder initialised from {os.path.basename(init)}"
              f"{' (frozen)' if freeze else ' (fine-tuned)'}", flush=True)
    out_rows, pred_store = [], {}

    for arm in arms:
        with_bde = "bde" in arm and arm != "gnn+bdescalars"
        GFtr, cols = graph_feats_for(arm, list(tr.smiles), f"{key}_train")
        GFte, _ = graph_feats_for(arm, list(te.smiles), f"{key}_test")
        if GFtr is not None:
            GFtr_s, mu, sd = standardise(GFtr, GFtr)
            GFte_s = np.clip((GFte - mu) / sd, -20, 20)
        else:
            GFtr_s = GFte_s = None

        dtr, ktr = gfx.build_graphs(
            list(tr.smiles), tr.y.values, with_bde=with_bde,
            graph_feats=GFtr_s, verbose=False,
            bde_maps=bm_tr if with_bde else None)
        dte, kte = gfx.build_graphs(
            list(te.smiles), te.y.values, with_bde=with_bde,
            graph_feats=GFte_s, verbose=False,
            bde_maps=bm_te if with_bde else None)

        gf_dim = GFtr_s.shape[1] if GFtr_s is not None else 0
        node_dim = dtr[0].x.shape[1]
        edge_dim = dtr[0].edge_attr.shape[1]

        # validation carve-out from train, fixed across arms
        rng = np.random.RandomState(1234)
        perm = rng.permutation(len(dtr))
        nval = max(10, int(0.1 * len(dtr)))
        vidx, tidx = perm[:nval], perm[nval:]
        sub_tr = [dtr[i] for i in tidx]
        sub_va = [dtr[i] for i in vidx]

        preds = []
        for s in range(seeds):
            t0 = time.time()
            model, ymu, ysd, bval, ran = G.train_model(
                sub_tr, sub_va, node_dim, edge_dim, gf_dim=gf_dim,
                hidden=hidden, layers=layers, epochs=epochs, batch=batch,
                device=dev, seed=s, init_encoder=enc_sd, freeze_encoder=freeze)
            p = G.predict(model, dte, ymu, ysd, device=dev)
            preds.append(p)
            mem = (torch.cuda.max_memory_allocated() / 1024**3) if dev == "cuda" else 0
            print(f"  {arm:16s} seed{s}  val_rmse={bval:.4f}  "
                  f"{ran} ep in {time.time()-t0:.0f}s  peakVRAM={mem:.2f}GB", flush=True)
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
        P = np.mean(preds, axis=0)
        pred_store[arm] = P
        obs = te.y.values[kte]
        t = EV.three_tier(obs, P, list(te.smiles.values[kte]), label=arm + suffix)
        t["gf_cols"] = len(cols)
        out_rows.append(t)

    allt = pd.concat(out_rows, ignore_index=True)
    allt.insert(0, "endpoint", key)
    allt["split_origin"] = split_origin
    sfx = suffix.replace("+", "_").replace("(", "").replace(")", "")
    allt.to_csv(os.path.join(RES, f"{key}_gnn{sfx}.csv"), index=False)
    print("\n" + allt.round(4).to_string(index=False))
    np.savez(os.path.join(RES, f"{key}_gnn{sfx}_preds.npz"),
             obs=te.y.values[kte], smiles=np.array(te.smiles.values[kte], dtype=object),
             **{a: p for a, p in pred_store.items()})
    return allt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--init", default=None,
                    help="path to a pretrained encoder .pt (transfer learning)")
    ap.add_argument("--freeze", action="store_true",
                    help="train the head only, leaving the encoder fixed")
    ap.add_argument("--suffix", default="",
                    help="label suffix, e.g. +pre(patents)")
    a = ap.parse_args()
    sfx = a.suffix
    if a.init and not sfx:
        stem = os.path.basename(a.init).replace("_encoder.pt", "")
        sfx = f"+pre({stem}{',frozen' if a.freeze else ''})"
    run(a.key, a.arms.split(","), a.seeds, a.epochs, a.hidden, a.layers,
        a.batch, init=a.init, freeze=a.freeze, suffix=sfx)

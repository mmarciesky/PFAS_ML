"""Search 27 Stage 1, graph / transfer-learning axis.

What round 25 already covers, and is therefore NOT re-run here
--------------------------------------------------------------
rebuilds/results/GNN_ALL.csv holds 14 arms x 14 endpoints on this same shipped
split, at 3 seeds each: gnn, gnn+dft, gnn+bdescalars, gnn+bde, gnn+bde+dft,
gnn+pre(bde), gnn+pre(patents), gnn+pre(patents_bde), and the five
gnn+bde+pre(...) / gnn+bde+pre(...,frozen) variants. Re-running those at ONE
seed would be strictly worse evidence than what is already on disk, so
merge_gnn.py folds them into STAGE1_SCREEN.csv instead and this script spends
its GPU time on the gaps.

The gaps this script fills
--------------------------
  gnn+pre(bde,frozen)          frozen encoder WITHOUT per-bond BDE on the edges
  gnn+pre(patents,frozen)      -- the three frozen arms on disk all carry
  gnn+pre(patents_bde,frozen)     +bde, so "frozen hurts" had never been tested
                                  against the plain structure-only encoder
  gnn+pre(multitask)           encoder pretrained on all 14 endpoints at once
  gnn+bde+pre(multitask)       (pretrain_multitask.py writes the encoder)

Cheap settings: ONE seed, 150 epochs, patience 25, so this is a ranking pass.
Anything that survives goes to Stage 2 at more seeds.

Usage
-----
    python search27/stage1_gnn.py --endpoint ppb_rat
    python search27/stage1_gnn.py                 # every endpoint, cheapest first
"""
import os
import sys
import time
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib27 as L
import numpy as np
import pandas as pd
import protocol as P
import torch

_T = int(os.environ.get("PFAS_THREADS", "3"))
try:
    torch.set_num_threads(_T)
except Exception:
    pass

import graph_features as gfx
import gnn as G

PRE = os.path.join(L.ROOT, "pretrained")
MYPRE = os.path.join(HERE, "pretrained")
os.makedirs(MYPRE, exist_ok=True)

# (arm label, encoder .pt or None, freeze, per-bond BDE on the edges)
ARMS = [
    ("gnn",                          None, False, False),
    ("gnn+bde",                      None, False, True),
    ("gnn+pre(bde,frozen)",          os.path.join(PRE, "bde_encoder.pt"), True, False),
    ("gnn+pre(patents,frozen)",      os.path.join(PRE, "patents_encoder.pt"), True, False),
    ("gnn+pre(patents_bde,frozen)",  os.path.join(PRE, "patents_bde_encoder.pt"), True, False),
    ("gnn+pre(multitask)",           os.path.join(MYPRE, "multitask_encoder.pt"), False, False),
    ("gnn+pre(multitask,frozen)",    os.path.join(MYPRE, "multitask_encoder.pt"), True, False),
    ("gnn+bde+pre(multitask)",       os.path.join(MYPRE, "multitask_encoder.pt"), False, True),
]


def graphs_for(key, with_bde, side_cache={}):
    """Graphs for one endpoint, per-bond BDE maps computed at most once per side."""
    tr, te, origin = L.load_split(key)
    out = []
    for side, d in (("train", tr), ("test", te)):
        ck = (key, side, with_bde)
        if ck not in side_cache:
            bm = None
            if with_bde:
                mk = (key, side)
                if mk not in side_cache:
                    side_cache[mk] = gfx.per_bond_bde(list(d.smiles))
                bm = side_cache[mk]
            data, kept = gfx.build_graphs(list(d.smiles), d.y.values,
                                          with_bde=with_bde, bde_maps=bm)
            side_cache[ck] = (data, kept)
        out.append(side_cache[ck])
    return out[0], out[1], tr, te, origin


def run_endpoint(key, arms=None, seeds=1, epochs=150, patience=25,
                 hidden=128, layers=4, batch=64, force=False, tag="stage1gnn"):
    out_csv = os.path.join(L.RES, "%s__%s.csv" % (key, tag))
    if os.path.exists(out_csv) and not force:
        print("-- skip %s (done)" % key, flush=True)
        return
    arms = arms or ARMS
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    frames, store, t00 = [], {}, time.time()
    cache = {}
    for label, init, freeze, with_bde in arms:
        if init and not os.path.exists(init):
            print("   %s: encoder missing (%s) -- skipped"
                  % (label, os.path.basename(init)), flush=True)
            continue
        (dtr, ktr), (dte, kte), tr, te, origin = graphs_for(key, with_bde, cache)
        if len(dte) < 5 or len(dtr) < 30:
            print("   %s: too small" % key, flush=True)
            return
        node_dim = dtr[0].x.shape[1]
        edge_dim = dtr[0].edge_attr.shape[1]
        # validation carve-out from train, FIXED across arms (seed 1234), same
        # construction gnn_run.py uses, so an arm cannot win by a luckier split
        rng = np.random.RandomState(1234)
        perm = rng.permutation(len(dtr))
        nval = max(10, int(0.1 * len(dtr)))
        sub_va = [dtr[i] for i in perm[:nval]]
        sub_tr = [dtr[i] for i in perm[nval:]]
        enc_sd = torch.load(init, map_location=dev) if init else None
        preds = []
        for s in range(seeds):
            ts = time.time()
            model, ymu, ysd, bval, ran = G.train_model(
                sub_tr, sub_va, node_dim, edge_dim, gf_dim=0, hidden=hidden,
                layers=layers, epochs=epochs, patience=patience, batch=batch,
                device=dev, seed=L.SELECT[0] + s, init_encoder=enc_sd,
                freeze_encoder=freeze)
            preds.append(G.predict(model, dte, ymu, ysd, device=dev))
            print("   %-28s seed%d val_rmse=%.4f %dep %.0fs"
                  % (label, L.SELECT[0] + s, bval, ran, time.time() - ts), flush=True)
        Pm = np.mean(preds, axis=0)
        obs = te.y.values[kte]
        smi = list(te.smiles.values[kte])
        leaked = P.leak_mask(list(tr.smiles), smi, how="inchikey")
        frames.append(L.score26(obs, Pm, smi, leaked, label=label,
                                extra=dict(stage=1, feature_set="graph",
                                           model=label, seed=L.SELECT[0],
                                           seed_group="select", n_seeds=seeds,
                                           epochs=epochs, device=dev,
                                           frozen=bool(freeze),
                                           edge_bde=bool(with_bde))))
        store[label] = Pm
    if not frames:
        return
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "endpoint", key)
    out["split_mode"] = "shipped"
    out["split_origin"] = origin
    out["unit"] = L.EP.ENDPOINTS[key].get("unit")
    out["total_secs"] = round(time.time() - t00, 1)
    out.to_csv(out_csv, index=False)
    np.savez(os.path.join(L.RES, "%s__%s_preds.npz" % (key, tag)),
             obs=obs, smiles=np.array(smi, dtype=object), leaked=leaked, **store)
    print("   wrote %s (%.0fs)" % (os.path.basename(out_csv), time.time() - t00),
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default=None)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tag", default="stage1gnn")
    # SEMICOLON separated, not comma: arm labels themselves contain commas
    # ("gnn+pre(multitask,frozen)"), so a comma split silently selects nothing.
    ap.add_argument("--arms", default=None,
                    help="semicolon-separated arm labels from ARMS; default "
                         "all. Used by the Stage-2 graph confirmation, which "
                         "re-runs the control and the multi-task arms at five "
                         "seeds.")
    a = ap.parse_args()
    arms = None
    if a.arms:
        want = [s.strip() for s in a.arms.split(";") if s.strip()]
        arms = [t for t in ARMS if t[0] in want]
        missing = [w for w in want if w not in [t[0] for t in ARMS]]
        if missing:
            raise SystemExit("unknown arm(s): %s\nknown: %s"
                             % (missing, [t[0] for t in ARMS]))
    keys = [a.endpoint] if a.endpoint else L.KEYS
    if not a.endpoint:
        cost = {}
        for k in keys:
            try:
                tr, _, _ = L.load_split(k)
                cost[k] = len(tr)
            except Exception:
                cost[k] = 10 ** 9
        keys = sorted(keys, key=lambda k: cost[k])
    for k in keys:
        try:
            run_endpoint(k, arms=arms, seeds=a.seeds, epochs=a.epochs,
                         force=a.force, tag=a.tag)
        except NotImplementedError as e:
            print("-- %s: DATA NOT AVAILABLE -- %s" % (k, str(e)[:90]), flush=True)
        except Exception as e:
            import traceback
            print("-- %s FAILED %s: %s" % (k, type(e).__name__, e), flush=True)
            traceback.print_exc()
    print("stage1_gnn finished", flush=True)


if __name__ == "__main__":
    main()

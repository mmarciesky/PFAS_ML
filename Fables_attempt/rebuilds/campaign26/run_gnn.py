"""Campaign 26, graph tier: the same GNN arms as the baseline, on the hard splits.

Arms are chosen by baseline/run_baseline.pick_arms(key, k=1), which returns the
control `gnn` plus that endpoint's best arm on the fluorinated tier. That is
deliberately the baseline's own arm selection, not a fresh one: campaign 26 is
asking whether the baseline's ranking survives a harder split, and re-picking
arms here would change two things at once.

Every claim about a feature or a pretrained encoder is a claim relative to
plain `gnn`, so the control is always in.

Reduced seed set, stated plainly: 42,43,44 to select on and 47,48,49 held back,
three of each rather than five. A GNN fit is 60-160 s and campaign 26 has 21
graph units x 2 arms; ten seeds each would be ~14 GPU-hours. Three gives a
usable sd, not a good one. Treat the graph-tier spread as coarser than the
classical tier's, and never read a gap smaller than it.

GPU. Script name is covered by gpu_watchdog.ps1's $pats list.

Usage:
    python campaign26/run_gnn.py --maxprio 3
    python campaign26/run_gnn.py --uid melting_point__loso__FTS
"""
import os
import sys
import time
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lib26 as L            # first: puts ROOT and lib on the path
sys.path.insert(0, os.path.join(L.ROOT, "baseline"))

import gnn_run as GR
import numpy as np
import pandas as pd
import torch

import endpoints as EP
import graph_features as gfx
import gnn as G
import protocol as P
import run_baseline as RB

SEEDS = [42, 43, 44, 47, 48, 49]


def run_unit(job, seeds=None, epochs=300, hidden=128, layers=4, batch=64,
             force=False):
    key, mode, param = job["endpoint"], job["mode"], job["param"]
    uid = job["uid"]
    out_csv = os.path.join(L.RES, "%s__gnn.csv" % uid)
    if os.path.exists(out_csv) and not force:
        print("-- skip %s (done)" % uid, flush=True)
        return None
    seeds = seeds or SEEDS
    spec = EP.ENDPOINTS[key]
    df = L.load_pooled(key, spec)
    tr_i, te_i, desc = L.build_split(key, spec, mode, param)
    if len(te_i) < 8 or len(tr_i) < 60:
        print("-- %s: too small (train=%d test=%d)" % (uid, len(tr_i), len(te_i)),
              flush=True)
        return None

    smi_all = list(df.smiles)
    y_all = df.y.to_numpy(float)
    smi_tr = [smi_all[i] for i in tr_i]
    smi_te = [smi_all[i] for i in te_i]
    leaked = P.leak_mask(smi_tr, smi_te, how="inchikey")
    arms = RB.pick_arms(key, k=1)
    print("== %s\n   %s\n   train=%d test=%d leaked=%d arms=%s"
          % (uid, desc, len(tr_i), len(te_i), int(leaked.sum()), arms), flush=True)

    # Cached on the pooled molecule list once per endpoint, then indexed, so the
    # per-bond BDE prediction is not repeated for every fold and every family.
    bm_all = GR.bond_maps_cached(smi_all, "%s_c26pool" % key)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dom = P.domain_similarity(smi_tr, smi_te)

    frames, store = [], {}
    for label in arms:
        base, init, freeze = RB.parse_arm(label)
        if base is None:
            print("   %s: pretrained encoder absent; skipped" % label, flush=True)
            continue
        with_bde = "bde" in base and base != "gnn+bdescalars"

        GF_all, cols = GR.graph_feats_for(base, smi_all, "%s_c26pool" % key)
        if GF_all is not None:
            _, mu, sd = GR.standardise(GF_all[tr_i], GF_all[tr_i])
            GFtr_s = np.clip((GF_all[tr_i] - mu) / sd, -20, 20)
            GFte_s = np.clip((GF_all[te_i] - mu) / sd, -20, 20)
        else:
            GFtr_s = GFte_s = None

        dtr, ktr = gfx.build_graphs(
            smi_tr, y_all[tr_i], with_bde=with_bde, graph_feats=GFtr_s,
            verbose=False,
            bde_maps=[bm_all[i] for i in tr_i] if with_bde else None)
        dte, kte = gfx.build_graphs(
            smi_te, y_all[te_i], with_bde=with_bde, graph_feats=GFte_s,
            verbose=False,
            bde_maps=[bm_all[i] for i in te_i] if with_bde else None)
        if len(dte) < 8 or len(dtr) < 60:
            print("   %s: graphs too few (train=%d test=%d)"
                  % (label, len(dtr), len(dte)), flush=True)
            continue

        gf_dim = GFtr_s.shape[1] if GFtr_s is not None else 0
        node_dim, edge_dim = dtr[0].x.shape[1], dtr[0].edge_attr.shape[1]

        # Same fixed validation carve-out as run_baseline.py, so the arms differ
        # only in what the model is told. It is carved out of TRAIN, never test.
        rng = np.random.RandomState(1234)
        perm = rng.permutation(len(dtr))
        nval = max(10, int(0.1 * len(dtr)))
        sub_va = [dtr[i] for i in perm[:nval]]
        sub_tr = [dtr[i] for i in perm[nval:]]

        enc_sd = torch.load(init, map_location=dev) if init else None
        obs = y_all[te_i][kte]
        smi_k = [smi_te[i] for i in kte]
        lk = leaked[kte]
        preds = []
        for s in seeds:
            t0 = time.time()
            model, ymu, ysd, bval, ran = G.train_model(
                sub_tr, sub_va, node_dim, edge_dim, gf_dim=gf_dim,
                hidden=hidden, layers=layers, epochs=epochs, batch=batch,
                device=dev, seed=s, init_encoder=enc_sd, freeze_encoder=freeze)
            p = G.predict(model, dte, ymu, ysd, device=dev)
            preds.append(p)
            frames.append(L.score26(obs, p, smi_k, lk, label=label,
                                    extra=dict(seed=s,
                                               seed_group=L.seed_group(s),
                                               tier="GNN", gf_cols=len(cols))))
            store["%s|seed%d" % (label, s)] = p
            print("   %-30s seed%d val_rmse=%.4f %dep %.0fs"
                  % (label, s, bval, ran, time.time() - t0), flush=True)
        store["%s|ensemble" % label] = np.mean(preds, axis=0)
        store["_kte"] = np.asarray(kte)

    if not frames:
        print("   nothing scored", flush=True)
        return None
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "endpoint", key)
    out.insert(1, "split_mode", mode)
    out.insert(2, "split_param", param)
    out["split_desc"] = desc
    out["unit"] = spec.get("unit")
    out.to_csv(out_csv, index=False)
    np.savez(os.path.join(L.RES, "%s__gnn_preds.npz" % uid),
             obs=y_all[te_i], smiles=np.array(smi_te, dtype=object),
             leaked=leaked, domain_sim=dom,
             family=df.head_group.to_numpy()[te_i], **store)
    print("   wrote %s" % os.path.basename(out_csv), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maxprio", type=int, default=3)
    ap.add_argument("--minprio", type=int, default=2)
    ap.add_argument("--uid", default=None)
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else None
    jobs = L.split_instances()
    if a.uid:
        jobs = [j for j in jobs if j["uid"] == a.uid]
    else:
        jobs = [j for j in jobs
                if a.minprio <= j["prio"] <= a.maxprio]
    # Cheapest first within each priority band, same reasoning as the classical
    # worker: an interrupted campaign should have covered many endpoints rather
    # than the two most expensive ones.
    size = {}
    sc = os.path.join(HERE, "SPLIT_CHECK.csv")
    if os.path.exists(sc):
        t = pd.read_csv(sc)
        size = {r.uid: (int(r.n_train) if r.n_train > 0 else 10 ** 9)
                for _, r in t.iterrows()}
    jobs = sorted(jobs, key=lambda j: (j["run_order"],
                                       size.get(j["uid"], 10 ** 6), j["uid"]))
    print("gnn worker: %d units, seeds=%s\n  order: %s"
          % (len(jobs), seeds or SEEDS, ", ".join(j["uid"] for j in jobs)),
          flush=True)
    for j in jobs:
        try:
            run_unit(j, seeds=seeds, epochs=a.epochs, force=a.force)
        except NotImplementedError as e:
            print("-- %s: DATA NOT AVAILABLE -- %s" % (j["uid"], str(e)[:120]),
                  flush=True)
        except Exception as e:
            import traceback
            print("-- %s FAILED: %s: %s" % (j["uid"], type(e).__name__, e), flush=True)
            traceback.print_exc()
    print("gnn worker finished", flush=True)


if __name__ == "__main__":
    main()

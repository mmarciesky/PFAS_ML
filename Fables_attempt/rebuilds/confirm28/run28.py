"""Confirmation round 28: cluster-out, explicit arm set, many seeds, resumable.

Why this is not just `campaign26/run_gnn.py --uid ...`
-----------------------------------------------------
run_gnn.run_unit does two things round 28 cannot live with:

  * it takes its arms from run_baseline.pick_arms(key, k=1), i.e. the control
    plus the ONE arm that ranked best on the shipped fluorinated tier. Round 28
    has to compare a fixed BDE/DFT arm set across endpoints, so the arms are an
    argument here.
  * it writes one CSV per unit after every arm and seed has finished, and skips
    on that file's existence. A unit is 30-60 GNN fits at round 28's seed count;
    an interruption loses all of them.

Everything else is lib26's and run_gnn's: the split comes from
lib26.build_split (same Butina partition, same fold dealing), the scoring from
lib26.score26, the graph/feature construction from gnn_run.graph_feats_for and
graph_features.build_graphs, the arm grammar from run_baseline.parse_arm, and
the validation carve-out is the same fixed RandomState(1234) 10% of TRAIN. The
only structural change is the loop boundary: one CSV per (unit, arm, seed), so
a restart loses at most one fit.

Seeds: 42-46 select, 47-51 held back, per lib26.SELECT / lib26.HELD_BACK.

Usage:
    python confirm28/run28.py --endpoint solubility_ph68 \
        --arms "gnn,gnn+bde,gnn+bdescalars,gnn+dft,gnn+pre(bde),gnn+bde+pre(bde)" \
        --seeds 42,43,44,45,46
"""
import argparse
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# lib/datasets.py defaults to Linux data paths and is only correct because
# gnn_run sets the env vars it reads as an import side effect. campaign26's
# workers rely on the same thing; importing lib26 first puts ROOT and lib on
# sys.path, importing gnn_run second fixes the paths.
sys.path.insert(0, os.path.join(ROOT, "campaign26"))
import lib26 as L                                             # noqa: E402

sys.path.insert(0, os.path.join(L.ROOT, "baseline"))
os.environ.setdefault("PFAS_MODELS", r"C:\Users\nateb\Documents\ML\ML_Models")

import gnn_run as GR                                          # noqa: E402
import numpy as np                                            # noqa: E402
import pandas as pd                                           # noqa: E402
import torch                                                  # noqa: E402

import endpoints as EP                                        # noqa: E402
import gnn as G                                               # noqa: E402
import graph_features as gfx                                  # noqa: E402
import protocol as P                                          # noqa: E402
import run_baseline as RB                                     # noqa: E402

RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)

ALL_SEEDS = L.SELECT + L.HELD_BACK


def slug(label):
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def unit_rows(key, mode, param, arms, seeds, epochs=300, hidden=128, layers=4,
              batch=64):
    """Fit every (arm, seed) not already on disk. One CSV per fit."""
    uid = "%s__%s__%s" % (key, mode, param)
    spec = EP.ENDPOINTS[key]
    df = L.load_pooled(key, spec)
    tr_i, te_i, desc = L.build_split(key, spec, mode, param)
    if len(te_i) < 8 or len(tr_i) < 60:
        print("-- %s too small (train=%d test=%d)" % (uid, len(tr_i), len(te_i)),
              flush=True)
        return

    smi_all = list(df.smiles)
    y_all = df.y.to_numpy(float)
    smi_tr = [smi_all[i] for i in tr_i]
    smi_te = [smi_all[i] for i in te_i]
    leaked = P.leak_mask(smi_tr, smi_te, how="inchikey")
    print("== %s\n   %s\n   train=%d test=%d leaked=%d\n   arms=%s seeds=%s"
          % (uid, desc, len(tr_i), len(te_i), int(leaked.sum()), arms, seeds),
          flush=True)

    # Same pooled-molecule BDE cache tag campaign 26 used, so the per-bond BDE
    # predictions are read from disk rather than recomputed.
    bm_all = GR.bond_maps_cached(smi_all, "%s_c26pool" % key)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    for label in arms:
        todo = [s for s in seeds
                if not os.path.exists(os.path.join(
                    RES, "%s__%s__seed%d.csv" % (uid, slug(label), s)))]
        if not todo:
            print("   -- %s: all seeds on disk" % label, flush=True)
            continue
        base, init, freeze = RB.parse_arm(label)
        if base is None:
            print("   -- %s: pretrained encoder absent on disk" % label, flush=True)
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
            print("   -- %s: graphs too few (train=%d test=%d)"
                  % (label, len(dtr), len(dte)), flush=True)
            continue

        gf_dim = GFtr_s.shape[1] if GFtr_s is not None else 0
        node_dim, edge_dim = dtr[0].x.shape[1], dtr[0].edge_attr.shape[1]

        # Fixed carve-out from TRAIN, identical to run_baseline / run_gnn, so
        # arms differ only in what the model is told.
        rng = np.random.RandomState(1234)
        perm = rng.permutation(len(dtr))
        nval = max(10, int(0.1 * len(dtr)))
        sub_va = [dtr[i] for i in perm[:nval]]
        sub_tr = [dtr[i] for i in perm[nval:]]

        enc_sd = torch.load(init, map_location=dev) if init else None
        obs = y_all[te_i][kte]
        smi_k = [smi_te[i] for i in kte]
        lk = leaked[kte]

        for s in todo:
            t0 = time.time()
            model, ymu, ysd, bval, ran = G.train_model(
                sub_tr, sub_va, node_dim, edge_dim, gf_dim=gf_dim,
                hidden=hidden, layers=layers, epochs=epochs, batch=batch,
                device=dev, seed=s, init_encoder=enc_sd, freeze_encoder=freeze)
            p = G.predict(model, dte, ymu, ysd, device=dev)
            out = L.score26(obs, p, smi_k, lk, label=label,
                            extra=dict(seed=s, seed_group=L.seed_group(s),
                                       tier="GNN", gf_cols=len(cols),
                                       round="confirm28"))
            out.insert(0, "endpoint", key)
            out.insert(1, "split_mode", mode)
            out.insert(2, "split_param", param)
            out["split_desc"] = desc
            out["unit"] = spec.get("unit")
            stem = os.path.join(RES, "%s__%s__seed%d" % (uid, slug(label), s))
            out.to_csv(stem + ".csv", index=False)
            np.savez_compressed(stem + "_preds.npz", obs=obs, pred=p,
                                smiles=np.array(smi_k, dtype=object), leaked=lk,
                                family=df.head_group.to_numpy()[te_i][kte])
            print("   %-26s seed%-3d val_rmse=%.4f %3dep %4.0fs"
                  % (label, s, bval, ran, time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--mode", default="cluster_out")
    ap.add_argument("--param", default="fold0")
    ap.add_argument("--arms", required=True,
                    help="comma-separated arm labels, e.g. 'gnn,gnn+bde'")
    ap.add_argument("--seeds", default=",".join(str(s) for s in ALL_SEEDS))
    ap.add_argument("--epochs", type=int, default=300)
    a = ap.parse_args()
    arms = [x.strip() for x in a.arms.split(",@,")] if ",@," in a.arms else None
    if arms is None:
        # arm labels contain commas only inside pre(...,frozen); split on commas
        # that are not inside parentheses.
        arms, depth, cur = [], 0, ""
        for ch in a.arms:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if ch == "," and depth == 0:
                arms.append(cur.strip())
                cur = ""
            else:
                cur += ch
        if cur.strip():
            arms.append(cur.strip())
    seeds = [int(x) for x in a.seeds.split(",")]
    unit_rows(a.endpoint, a.mode, a.param, arms, seeds, epochs=a.epochs)
    print("run28 finished: %s" % a.endpoint, flush=True)


if __name__ == "__main__":
    main()

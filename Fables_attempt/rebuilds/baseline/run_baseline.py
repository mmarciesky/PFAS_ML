"""Re-run the best arms on the shipped split, scored so they can be compared.

Why this exists rather than reusing gnn_run.py unchanged
--------------------------------------------------------
The original campaign did two things that make its numbers hard to compare
against anything new.

First, it averaged each arm's 3-5 seed predictions into one ensemble vector and
scored that once. The seeds bought accuracy but left no spread, so a 3% gap
between two arms could not be told apart from run-to-run noise. Here every seed
is scored on its own, and the ensemble is scored as well, so you get both: a
mean with a standard deviation, and the ensemble number that the earlier
campaign reported.

Second, it dropped train/test duplicate molecules from the test set before
predicting, so the predictions it saved cover only the clean rows. That is the
honest thing to score, but it means we cannot reproduce the published
comparison, which was measured over the whole test set. Here the model predicts
every test row, and the duplicate filter is applied when scoring rather than
when predicting. One fit, both numbers.

gnn_run.py is deliberately left alone, so the completed campaign stays
reproducible. This file imports its helpers and runs its own loop.

Usage
-----
    python baseline/run_baseline.py <endpoint> [--seeds N] [--arms a,b,c]

With no --arms it picks the control plus the two best arms for that endpoint,
read from results/GNN_ALL.csv on the fluorinated tier.

Writes, per endpoint:
    baseline/results/<key>_baseline.csv        every seed, every track, every tier
    baseline/results/<key>_baseline_preds.npz  per-seed predictions over the FULL test set
"""
import os
import re
import sys
import time
import json
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "lib"))

import gnn_run as GR          # also sets the data-directory env vars
import numpy as np
import pandas as pd
import torch

import endpoints as EP
import datasets as DS
import graph_features as gfx
import gnn as G
import protocol as P

RES = os.path.join(HERE, "results")
PRE = os.path.join(ROOT, "pretrained")
os.makedirs(RES, exist_ok=True)

# How many seeds each endpoint gets. Mirrors run_all_gnn.ORDER so the baseline
# is not quietly better-sampled than the campaign it replaces.
SEEDS = {
    "boiling_point": 5, "vapour_pressure": 5, "melting_point": 3,
    "water_solubility": 3, "thyroid_in_vitro": 5, "radiative_efficiency": 5,
    "acute_oral_ld50": 3, "fraction_unbound": 5, "hlm_clearance": 3,
    "rlm_clearance": 3, "ppb_human": 3, "ppb_rat": 3, "mdr1_efflux": 3,
    "solubility_ph68": 3,
}

_PRE_RE = re.compile(r"\+pre\(([a-z_]+)(,frozen)?\)$")


def parse_arm(label):
    """Turn an arm label back into the three things a run needs.

    'gnn+bde+pre(patents,frozen)' -> ('gnn+bde', <patents encoder path>, True)
    'gnn'                         -> ('gnn', None, False)
    """
    m = _PRE_RE.search(label)
    if not m:
        return label, None, False
    stem, frozen = m.group(1), bool(m.group(2))
    base = label[:m.start()]
    path = os.path.join(PRE, "%s_encoder.pt" % stem)
    if not os.path.exists(path):
        return None, None, False
    return base, path, frozen


def pick_arms(key, k=2):
    """Control plus the k best arms for this endpoint, by fluorinated RMSE.

    The control is plain `gnn`: graph only, no DFT block, no pretraining. Every
    claim about the DFT features is a claim relative to it, so it is always in.
    """
    arms = ["gnn"]
    f = os.path.join(ROOT, "results", "GNN_ALL.csv")
    if not os.path.exists(f):
        return arms + ["gnn+bde"]
    t = pd.read_csv(f)
    t = t[(t.endpoint == key) & (t.subset == "fluorinated")].dropna(subset=["rmse"])
    if t.empty:
        return arms + ["gnn+bde"]
    for lab in t.sort_values("rmse").model.tolist():
        if len(arms) >= k + 1:
            break
        if lab in arms:
            continue
        if parse_arm(lab)[0] is None:   # pretrained encoder missing on disk
            continue
        arms.append(lab)
    return arms


THYROID_CSV = os.path.join(HERE, "thyroid_published.csv")


def shipped_split(key, spec):
    """The authors' split where one ships, otherwise ours, labelled as ours."""
    # thyroid_in_vitro ships no split with its Zenodo deposit, so earlier runs
    # fell back to a random 75/25 of 39 molecules and a 10-compound test set.
    # The authors do publish their assignment, in Table S2 of their
    # supplementary file; baseline/make_thyroid_split.py recovers it. Using it
    # makes the comparison like-for-like against their reported R2 and takes the
    # dataset from 39 molecules to 63.
    if key == "thyroid_in_vitro" and os.path.exists(THYROID_CSV):
        df = pd.read_csv(THYROID_CSV)
        return df, ("published: Evangelista 2025 Table S2 "
                    "(%d train / %d test)" % ((df.split == "train").sum(),
                                              (df.split == "test").sum()))

    df = DS.load(key, spec)
    origin = "shipped"
    if (df.split == "train").sum() == 0:
        from sklearn.model_selection import train_test_split as _tts
        from sklearn.model_selection import GroupShuffleSplit
        if "family" in df.columns and df.family.nunique() > 3:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
            itr, ite = next(gss.split(df, groups=df.family))
            origin = "OURS: leave-family-out over %d families" % df.family.nunique()
        else:
            itr, ite = _tts(np.arange(len(df)), test_size=0.25, random_state=0)
            origin = "OURS: random 75/25, seed 0"
        df.loc[df.index[itr], "split"] = "train"
        df.loc[df.index[ite], "split"] = "test"
    return df, origin


def run_endpoint(key, arms=None, seeds=None, epochs=300, hidden=128,
                 layers=4, batch=64):
    spec = EP.ENDPOINTS[key]
    seeds = seeds or SEEDS.get(key, 3)
    arms = arms or pick_arms(key)
    print("\n=== %s   arms=%s   seeds=%d" % (key, arms, seeds), flush=True)

    df, origin = shipped_split(key, spec)
    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    if len(te) < 10:
        print("  test set too small (%d); skipping" % len(te), flush=True)
        return None

    # NOTE: no leak filtering here. The model predicts every test row and the
    # filter is applied at scoring time, which is what lets one fit produce
    # both the as-published and the leak-free number.
    leaked = P.manifest_leak_mask(key, list(te.smiles), how="inchikey")
    if leaked is None:
        leaked = P.leak_mask(list(tr.smiles), list(te.smiles), how="inchikey")
        src = "computed"
    else:
        src = "manifest"
    print("  train=%d  test=%d  leaked=%d (%s)  split=%s"
          % (len(tr), len(te), int(leaked.sum()), src, origin), flush=True)

    bm_tr = GR.bond_maps_cached(list(tr.smiles), "%s_train" % key)
    bm_te = GR.bond_maps_cached(list(te.smiles), "%s_test" % key)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # Applicability domain for every test molecule: how close is it to the
    # chemistry the model actually trained on. Saved alongside the predictions
    # so any later analysis can split results by domain distance.
    dom = P.domain_similarity(list(tr.smiles), list(te.smiles))

    frames, store = [], {}
    for label in arms:
        base, init, freeze = parse_arm(label)
        if base is None:
            print("  %s: pretrained encoder absent; skipped" % label, flush=True)
            continue
        with_bde = "bde" in base and base != "gnn+bdescalars"

        GFtr, cols = GR.graph_feats_for(base, list(tr.smiles), "%s_train" % key)
        GFte, _ = GR.graph_feats_for(base, list(te.smiles), "%s_test" % key)
        if GFtr is not None:
            GFtr_s, mu, sd = GR.standardise(GFtr, GFtr)
            GFte_s = np.clip((GFte - mu) / sd, -20, 20)
        else:
            GFtr_s = GFte_s = None

        dtr, ktr = gfx.build_graphs(list(tr.smiles), tr.y.values, with_bde=with_bde,
                                    graph_feats=GFtr_s, verbose=False,
                                    bde_maps=bm_tr if with_bde else None)
        dte, kte = gfx.build_graphs(list(te.smiles), te.y.values, with_bde=with_bde,
                                    graph_feats=GFte_s, verbose=False,
                                    bde_maps=bm_te if with_bde else None)

        gf_dim = GFtr_s.shape[1] if GFtr_s is not None else 0
        node_dim, edge_dim = dtr[0].x.shape[1], dtr[0].edge_attr.shape[1]

        # Same validation carve-out as the campaign, fixed across arms so the
        # arms differ only in what the model is told.
        rng = np.random.RandomState(1234)
        perm = rng.permutation(len(dtr))
        nval = max(10, int(0.1 * len(dtr)))
        sub_va = [dtr[i] for i in perm[:nval]]
        sub_tr = [dtr[i] for i in perm[nval:]]

        enc_sd = torch.load(init, map_location=dev) if init else None
        obs = te.y.values[kte]
        smi = list(te.smiles.values[kte])
        lk = leaked[kte]
        preds = []

        for s in range(seeds):
            t0 = time.time()
            model, ymu, ysd, bval, ran = G.train_model(
                sub_tr, sub_va, node_dim, edge_dim, gf_dim=gf_dim,
                hidden=hidden, layers=layers, epochs=epochs, batch=batch,
                device=dev, seed=s, init_encoder=enc_sd, freeze_encoder=freeze)
            p = G.predict(model, dte, ymu, ysd, device=dev)
            preds.append(p)
            t = P.score_dual(obs, p, smi, lk, label=label,
                             extra=dict(seed=s, agg="single", gf_cols=len(cols)))
            if t is not None:
                frames.append(t)
            mem = (torch.cuda.max_memory_allocated() / 1024**3) if dev == "cuda" else 0
            print("  %-32s seed%d val_rmse=%.4f %d ep %.0fs peakVRAM=%.2fGB"
                  % (label, s, bval, ran, time.time() - t0, mem), flush=True)
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()

        # The ensemble, so the earlier campaign's numbers remain comparable.
        Pm = np.mean(preds, axis=0)
        t = P.score_dual(obs, Pm, smi, lk, label=label,
                         extra=dict(seed=-1, agg="ensemble", gf_cols=len(cols)))
        if t is not None:
            frames.append(t)
        for s, p in enumerate(preds):
            store["%s|seed%d" % (label, s)] = p
        store["%s|ensemble" % label] = Pm

    if not frames:
        print("  nothing scored", flush=True)
        return None

    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "endpoint", key)
    out["split_origin"] = origin
    out["seeds_run"] = seeds
    out.to_csv(os.path.join(RES, "%s_baseline.csv" % key), index=False)

    kte_mask = np.zeros(len(te), bool)
    kte_mask[kte] = True
    np.savez(os.path.join(RES, "%s_baseline_preds.npz" % key),
             obs=te.y.values[kte],
             smiles=np.array(te.smiles.values[kte], dtype=object),
             leaked=leaked[kte],
             domain_sim=dom[kte],
             family=P.family_labels(list(te.smiles.values[kte])),
             **store)

    # Console summary: the fluorinated tier, leak-free, mean over seeds.
    agg = P.aggregate([out[out["agg"] == "single"]])
    show = agg[(agg.track == "leak_free") & (agg.subset == "fluorinated")]
    print("\n" + show.round(4).to_string(index=False), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("--arms", default=None)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=300)
    a = ap.parse_args()
    arms = a.arms.split(",") if a.arms else None
    run_endpoint(a.key, arms=arms, seeds=a.seeds, epochs=a.epochs)


if __name__ == "__main__":
    main()

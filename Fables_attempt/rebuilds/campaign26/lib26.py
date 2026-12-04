"""Campaign 26 shared machinery: the two hard splits, and scale-relative scoring.

What this adds to lib/protocol.py
---------------------------------
protocol.py already defines Butina clustering (Tanimoto, ECFP4 2048, cutoff
0.6) and the head-group classifier. Nothing had ever been FITTED against either
split; campaign 26 does that. This module only adds the parts protocol.py does
not have:

  fast_butina      The same Butina partition, computed from a thresholded
                   neighbour list instead of a full flattened distance matrix.
                   protocol.butina_clusters materialises n(n-1)/2 Python floats,
                   which is 40 million of them on acute_oral_ld50 (n=8908) and
                   melting_point (n=8698) -- that is why split_feasibility.py
                   characterised only the fluorinated subset of the big
                   endpoints. Butina only ever looks at neighbours inside the
                   threshold, so the partition is identical and the memory is
                   not. verify_butina() checks that claim against
                   protocol.butina_clusters on the small endpoints; do not trust
                   this function without running it.

  deal_folds       Identical dealing rule to protocol.butina_folds (largest
                   cluster first, always into the currently smallest fold), kept
                   here so it can take a precomputed cluster id array.

  score26          protocol.score_dual plus the two things Nate asked for that
                   lib/evaluate.py does not compute: MAE expressed as a fraction
                   of the observed interquartile range, and the IQR itself.
                   R2 is kept but it is the least trustworthy column on a
                   narrow-range holdout -- a leave-one-subclass-out test set is
                   narrow BY CONSTRUCTION, because a chemical family has a
                   narrower property range than the whole dataset, so R2 can be
                   negative while MAE is good. Read MAE/IQR first.

Seed protocol
-------------
SELECT = 42-46, held for anything we choose on. HELD_BACK = 47-51, never
selected on, reported separately as the honest check. Nothing in this module
picks an arm; the aggregation step does, and it may only see SELECT.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
for _p in (os.path.join(ROOT, "lib"), os.path.join(ROOT, "claude_overnight")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
from rdkit import DataStructs

RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)

SELECT = [42, 43, 44, 45, 46]
HELD_BACK = [47, 48, 49, 50, 51]

CUTOFF = 0.6
N_FOLDS = 5
FOLD_SEED = 0

# thyroid_in_vitro cannot support cluster-out: BUTINA_SUMMARY.csv records its
# largest Butina cluster at 41% of its 39 molecules, so a cluster-out fold is
# either most of the dataset or nothing. It has no feasible family holdout
# either (SPLIT_FEASIBILITY.csv: every family False). It is therefore absent
# from campaign 26 by design, not by omission.
NO_CLUSTER_OUT = ("thyroid_in_vitro",)


# --------------------------------------------------------------- the partition

def fast_butina(smiles, cutoff=CUTOFF, radius=2, nbits=2048):
    """Butina clusters from a thresholded neighbour list. O(n^2) time, O(n*k) memory.

    Same three steps as RDKit's Butina.ClusterData: build each point's
    neighbourhood inside the distance threshold, sort points by neighbourhood
    size (descending), then sweep: an unclaimed point becomes a centroid and
    claims every still-unclaimed neighbour.

    Molecules RDKit cannot parse become their own singleton cluster, exactly as
    protocol.butina_clusters does, so they are never silently merged.
    """
    import protocol as P
    fps = P.morgan(list(smiles), radius, nbits)
    ok = [i for i, f in enumerate(fps) if f is not None]
    cid = np.full(len(fps), -1, dtype=int)
    if not ok:
        return cid
    # RDKit's Butina counts j as a neighbour of i when dij <= distThresh, i.e.
    # at distThresh = 1 - cutoff, when Tanimoto similarity >= cutoff. The
    # inclusive comparison is not cosmetic: with `>` instead of `>=`, this
    # function returned 366 clusters on radiative_efficiency where
    # protocol.butina_clusters returns 362.
    sub = [fps[i] for i in ok]
    nbrs = []
    for i in range(len(sub)):
        sims = np.asarray(DataStructs.BulkTanimotoSimilarity(sub[i], sub))
        j = np.where(sims >= cutoff)[0]
        nbrs.append(j[j != i])
    # Tie-break exactly as RDKit does: it sorts (len(nbrs), idx) descending, so
    # among points with equally many neighbours the HIGHEST index becomes the
    # centroid first.
    order = sorted(range(len(sub)), key=lambda i: (-len(nbrs[i]), -i))
    claimed = np.zeros(len(sub), dtype=bool)
    c = 0
    local = np.full(len(sub), -1, dtype=int)
    for i in order:
        if claimed[i]:
            continue
        local[i] = c
        claimed[i] = True
        for j in nbrs[i]:
            if not claimed[j]:
                local[j] = c
                claimed[j] = True
        c += 1
    for k, i in enumerate(ok):
        cid[i] = local[k]
    nxt = c
    for i in range(len(cid)):
        if cid[i] < 0:
            cid[i] = nxt
            nxt += 1
    return cid


_CLU = {}


def clusters_for(key, smiles, cutoff=CUTOFF):
    """fast_butina with a memo and a disk cache, keyed on endpoint and row count.

    Clustering acute_oral_ld50 (8908 molecules) is ~40 million similarity
    comparisons. Every cluster-out unit of an endpoint needs the same partition,
    and so does the blend's fold grouping, so it is computed once.
    """
    ck = "%s_%d_%s" % (key, len(smiles), cutoff)
    if ck in _CLU:
        return _CLU[ck]
    p = os.path.join(RES, "_clusters_%s.npz" % ck)
    if os.path.exists(p):
        cid = np.load(p)["cid"]
    else:
        cid = fast_butina(smiles, cutoff)
        np.savez_compressed(p, cid=cid)
    _CLU[ck] = cid
    return cid


def _partition_key(cid):
    """A canonical, label-independent description of a partition, for comparing."""
    groups = {}
    for i, c in enumerate(cid):
        groups.setdefault(c, []).append(i)
    return sorted(tuple(v) for v in groups.values())


def verify_butina(smiles, cutoff=CUTOFF):
    """True when fast_butina gives the same partition as protocol.butina_clusters."""
    import protocol as P
    a = _partition_key(fast_butina(smiles, cutoff))
    b = _partition_key(P.butina_clusters(list(smiles), cutoff=cutoff))
    return a == b


def deal_folds(cid, n_folds=N_FOLDS, seed=FOLD_SEED):
    """Deal whole clusters to folds. Identical rule to protocol.butina_folds."""
    groups = {}
    for i, c in enumerate(cid):
        groups.setdefault(int(c), []).append(i)
    order = list(groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(order)
    order.sort(key=lambda c: -len(groups[c]))
    fold = np.full(len(cid), -1, dtype=int)
    sizes = np.zeros(n_folds, dtype=int)
    for c in order:
        f = int(np.argmin(sizes))
        for i in groups[c]:
            fold[i] = f
        sizes[f] += len(groups[c])
    return fold


# ------------------------------------------------------------------- the data

_POOL = {}


def load_pooled(key, spec):
    """Every usable row of an endpoint, shipped split IGNORED.

    Cluster-out and family holdout define their own test sets, so the authors'
    split is irrelevant here and pooling it back in is the whole point: a
    family holdout needs every member of that family on one side.
    """
    if key in _POOL:
        return _POOL[key]
    import datasets as DS
    import protocol as P
    df = DS.load(key, spec)
    ycol = "y" if "y" in df.columns else df.columns[1]
    df = df[df[ycol].notna() & df["smiles"].notna()].copy()
    df = df.rename(columns={ycol: "y"}) if ycol != "y" else df
    df = df.reset_index(drop=True)
    df["head_group"] = P.family_labels(list(df.smiles))
    _POOL[key] = df
    return df


def split_instances(include_shipped=True):
    """Every (endpoint, split) unit campaign 26 can run, in priority order.

    Priority, cheapest-and-most-decisive first:
      1 shipped        job 2: the multi-seeded independent tier on the split the
                       baseline table already reports, so the two are comparable
      2 loso-family    a real PFAS subclass held out -- the claim Nate needs
      3 cluster-out    fold 0, every feasible endpoint
      4 loso-other     'fluorinated_other' held out: a grab-bag, not a subclass,
                       but it is the only feasible holdout for 6 endpoints
      5 cluster-out    folds 1-4, partition variance
    """
    import endpoints as EP
    # Prefer campaign 26's own census. baseline/SPLIT_FEASIBILITY.csv was built
    # with the pre-2026-12-04 head_group patterns, whose FTS SMARTS matched any
    # alkanesulfonic acid: all 39 molecules it called FTS contain zero fluorine.
    # feasibility26.py recomputes the counts with the fixed classifier and
    # rejects any "PFAS subclass" with non-fluorinated members.
    own = os.path.join(HERE, "CAMPAIGN26_FEASIBILITY.csv")
    src = own if os.path.exists(own) else os.path.join(
        ROOT, "baseline", "SPLIT_FEASIBILITY.csv")
    feas = pd.read_csv(src)
    feas = feas[feas.feasible]
    if src != own:
        # Last-resort guard so a stale census cannot reintroduce the bug.
        feas = feas[feas.family != "FTS"]
    out = []
    order = sorted(EP.ENDPOINTS.items(), key=lambda kv: kv[1].get("order", 99))
    keys = [k for k, _ in order]

    if include_shipped:
        for k in keys:
            out.append(dict(prio=1, endpoint=k, mode="shipped", param="shipped"))
    for _, r in feas.iterrows():
        if r.family == "fluorinated_other":
            continue
        out.append(dict(prio=2, endpoint=r.endpoint, mode="loso", param=r.family))
    for k in keys:
        if k in NO_CLUSTER_OUT:
            continue
        out.append(dict(prio=3, endpoint=k, mode="cluster_out", param="fold0"))
    for _, r in feas[feas.family == "fluorinated_other"].iterrows():
        out.append(dict(prio=4, endpoint=r.endpoint, mode="loso", param=r.family))
    for f in range(1, N_FOLDS):
        for k in keys:
            if k in NO_CLUSTER_OUT:
                continue
            out.append(dict(prio=5, endpoint=k, mode="cluster_out", param="fold%d" % f))

    # keep only endpoints whose data actually loads / is registered
    out = [j for j in out if j["endpoint"] in EP.ENDPOINTS]
    for i, j in enumerate(out):
        j["uid"] = "%s__%s__%s" % (j["endpoint"], j["mode"], j["param"])
        j["idx"] = i
        j["run_order"] = RUN_ORDER[j["prio"]]
    return out


# The order the WORKERS take the bands in, which is not the order the bands are
# numbered in. The campaign's stated priority is cluster-out first, then the
# family holdouts, then the multi-seeded shipped-split tier -- and by the time
# this was set, 9 of the 13 shipped units were already on disk, so finishing the
# four remaining giants (boiling_point, melting_point, water_solubility,
# acute_oral_ld50) ahead of any cluster-out unit would have spent hours on the
# lowest-priority band.
RUN_ORDER = {3: 0, 2: 1, 1: 2, 4: 3, 5: 4}


def build_split(key, spec, mode, param):
    """Row indices for train and test under one split, plus a description.

    shipped      the authors' split, or ours where none ships, exactly as
                 best_models.ensure_split draws it -- so job 2 lands on the same
                 rows as baseline/run_tiers.py
    cluster_out  Butina fold `param` is the test set; the other four train
    loso         head group `param` is the test set; everything else trains,
                 with 'unknown' structures dropped from both sides
    """
    df = load_pooled(key, spec)
    n = len(df)
    if mode == "shipped":
        import best_models as BM
        d2 = df.copy()
        if "split" not in d2.columns:
            d2["split"] = ""
        d2, origin = BM.ensure_split(d2)
        tr = np.where((d2["split"] == "train").to_numpy())[0]
        te = np.where((d2["split"] == "test").to_numpy())[0]
        return tr, te, "shipped: %s" % origin
    if mode == "cluster_out":
        f = int(str(param).replace("fold", ""))
        cid = clusters_for(key, list(df.smiles))
        fold = deal_folds(cid)
        te = np.where(fold == f)[0]
        tr = np.where(fold != f)[0]
        desc = ("cluster-out: Butina cutoff %.2f ECFP4 2048, %d folds, "
                "fold %d held out (%d clusters total)"
                % (CUTOFF, N_FOLDS, f, len(set(cid.tolist()))))
        return tr, te, desc
    if mode == "loso":
        hg = df.head_group.to_numpy()
        keep = hg != "unknown"
        te = np.where(keep & (hg == param))[0]
        tr = np.where(keep & (hg != param))[0]
        desc = ("leave-one-subclass-out: %s held out (%d of %d rows), "
                "trained on the other %d" % (param, len(te), n, len(tr)))
        return tr, te, desc
    raise ValueError("unknown split mode %r" % mode)


# ---------------------------------------------------------------------- scoring

def _iqr(v):
    v = np.asarray(v, float)
    if len(v) < 4:
        return np.nan
    q1, q3 = np.percentile(v, [25, 75])
    return float(q3 - q1)


def _metrics(obs, pred):
    obs = np.asarray(obs, float)
    pred = np.asarray(pred, float)
    n = len(obs)
    if n < 2:
        return None
    ssr = float(((obs - pred) ** 2).sum())
    sst = float(((obs - obs.mean()) ** 2).sum())
    mae = float(np.abs(obs - pred).mean())
    iqr = _iqr(obs)
    r = (float(np.corrcoef(obs, pred)[0, 1])
         if n > 2 and obs.std() > 0 and pred.std() > 0 else np.nan)
    return dict(n=n,
                r2=(1 - ssr / sst) if sst > 0 else np.nan,
                pearson_r2=(r * r if r == r else np.nan),
                rmse=float(np.sqrt(ssr / n)),
                mae=mae,
                mae_over_iqr=(mae / iqr if (iqr and iqr == iqr and iqr > 0) else np.nan),
                obs_iqr=iqr,
                obs_sd=float(obs.std()),
                obs_range=float(obs.max() - obs.min()))


def score26(obs, pred, smiles, leaked=None, label="", extra=None):
    """Score one prediction vector. Subsets x tracks, with MAE/IQR attached.

    Subsets are the project's standard three (all / fluorinated / run>=4 PFAS)
    so these rows sit beside every other CSV in the project. Tracks are
    as_shipped and leak_free, as protocol.score_dual defines them; on a
    cluster-out or family holdout the two are normally identical, because a
    duplicate molecule has Tanimoto 1.0 to itself and so cannot land on the
    other side of a cluster or a head group. Reported anyway rather than
    assumed.
    """
    import evaluate as EV
    obs = np.asarray(obs, float)
    pred = np.asarray(pred, float)
    smiles = list(smiles)
    leaked = (np.zeros(len(obs), bool) if leaked is None
              else np.asarray(leaked, bool))
    nF = np.array([EV.n_fluorine(s) for s in smiles])
    r4 = np.array([(EV.longest_pf_run(s) >= 4) if nF[i] else False
                   for i, s in enumerate(smiles)])
    rows = []
    for track, tmask in (("as_shipped", np.ones(len(obs), bool)),
                         ("leak_free", ~leaked)):
        for tag, smask in (("all", np.ones(len(obs), bool)),
                           ("fluorinated", nF > 0),
                           ("non-fluorinated", nF == 0),
                           ("run>=4 (PFAS)", r4)):
            m = tmask & smask
            if m.sum() < 2:
                rows.append(dict(model=label, track=track, subset=tag,
                                 n=int(m.sum())))
                continue
            d = _metrics(obs[m], pred[m])
            d.update(model=label, track=track, subset=tag)
            rows.append(d)
    out = pd.DataFrame(rows)
    out["n_leaked_removed"] = int(leaked.sum())
    if extra:
        for k, v in extra.items():
            out[k] = v
    front = [c for c in ("model", "track", "subset", "n") if c in out.columns]
    return out[front + [c for c in out.columns if c not in front]]


def agg26(df, by=("model", "track", "subset", "seed_group")):
    """Mean and sd over seeds, keeping n. The sd is what makes a gap readable."""
    by = [c for c in by if c in df.columns]
    num = [c for c in ("r2", "pearson_r2", "rmse", "mae", "mae_over_iqr")
           if c in df.columns]
    g = df.groupby(by, dropna=False)
    out = g[num].agg(["mean", "std"])
    out.columns = ["%s_%s" % (a, b) for a, b in out.columns]
    out["n"] = g["n"].median().astype("Int64")
    out["seeds"] = g.size()
    return out.reset_index()


def seed_group(seed):
    return "select" if int(seed) in SELECT else "held_back"

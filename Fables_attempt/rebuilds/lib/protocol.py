"""The evaluation protocol. One place that decides how every model is judged.

The problem this solves
-----------------------
Until now each tier of models made its own test set. The GNN dropped exact
train/test duplicates before scoring; the classical and independent tiers did
not. So when two tiers were compared, they were sometimes answering slightly
different questions, and nobody could see it from the result files.

From here on, no model decides its own test set. This module owns that, and
every runner asks it. That is the whole point: a baseline is only a baseline if
the next model is measured the same way.

What a model is scored on
-------------------------
Three tracks, because they answer three different questions.

  shipped    The split the dataset's authors published. This is the only basis
             on which we can say we beat a published number, so we keep it
             exactly as they drew it. Reported twice: once over the whole test
             set, as the authors did, and once with train/test duplicates
             removed. The difference is the size of their leakage, not ours.

  butina     Tanimoto-Butina cluster-out folds. Molecules that resemble each
             other go in the same fold, so a model cannot score well by
             recognising a near-copy of something it trained on. Repeated over
             several regenerated partitions, because the partition itself is a
             source of variance.

  family     Whole head-group classes held out at once: train on everything
             except the PFSAs, then predict the PFSAs. This simulates a new
             replacement chemistry arriving, which is what the platform is for.
             The published PFAS literature calls this the most rigorous test,
             and it is the one where an added feature has to earn its keep.

A note on why we do not use scaffold splitting, the usual default: most PFAS
are linear perfluoroalkyl chains with no ring system, so their Murcko scaffold
is the empty string and a scaffold split cannot separate them at all.

Reporting
---------
Every score carries its n. Every aggregate over seeds or folds carries a
standard deviation. A single number with no spread is not a result, because the
differences we care about are a few percent and the run-to-run variation is of
the same size.
"""
import os
import json

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit import DataStructs
from rdkit.ML.Cluster import Butina

RDLogger.DisableLog("rdApp.*")

import evaluate as EV

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASELINE = os.path.join(ROOT, "baseline")
MANIFEST = os.path.join(BASELINE, "TESTSET_MANIFEST.json")

# ----------------------------------------------------------------- identity


def canonical(s):
    if not isinstance(s, str):
        return None
    m = Chem.MolFromSmiles(s)
    return None if m is None else Chem.MolToSmiles(m)


def inchikey(s):
    if not isinstance(s, str):
        return None
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        k = Chem.MolToInchiKey(m)
    except Exception:
        return None
    return k or None


def leak_mask(train_smiles, test_smiles, how="inchikey"):
    """True where a test molecule also appears in training.

    `how` is one of exact / canonical / inchikey, loosest to strictest. The
    strict tests catch the same molecule written two different ways, which does
    happen: on acute_oral_ld50, exact matching finds 155 duplicate records and
    InChIKey finds 189.
    """
    if how == "exact":
        seen = set(train_smiles)
        return np.array([s in seen for s in test_smiles], dtype=bool)
    fn = canonical if how == "canonical" else inchikey
    seen = set(x for x in (fn(s) for s in train_smiles) if x)
    keys = [fn(s) for s in test_smiles]
    return np.array([(k is not None and k in seen) for k in keys], dtype=bool)


def load_manifest():
    """The frozen census, or None if leakage_census.py has not been run."""
    if not os.path.exists(MANIFEST):
        return None
    with open(MANIFEST) as fh:
        return json.load(fh)


def manifest_leak_mask(key, test_smiles, how="inchikey"):
    """Leak flags for this endpoint from the frozen census, aligned by SMILES.

    Preferring the manifest over a fresh computation means every runner uses
    one agreed answer rather than recomputing and possibly disagreeing.
    Returns None when the endpoint is absent or the test set no longer matches,
    so the caller can fall back to computing it.
    """
    man = load_manifest()
    if not man or key not in man:
        return None
    e = man[key]
    flags = {"exact": "leak_exact", "canonical": "leak_canonical",
             "inchikey": "leak_inchikey"}[how]
    lut = dict(zip(e["smiles"], e[flags]))
    if any(s not in lut for s in test_smiles):
        return None
    return np.array([lut[s] for s in test_smiles], dtype=bool)


# ------------------------------------------------------------- fingerprints


def morgan(smiles, radius=2, nbits=2048):
    """ECFP4 as a bit vector, or None for a molecule RDKit cannot read."""
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        out.append(None if m is None
                   else AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits))
    return out


def butina_clusters(smiles, cutoff=0.6, radius=2, nbits=2048):
    """Group molecules by Tanimoto similarity. Returns a cluster id per molecule.

    Molecules RDKit cannot parse each become their own cluster, so they are
    never silently merged with something else.
    """
    fps = morgan(smiles, radius, nbits)
    ok = [i for i, f in enumerate(fps) if f is not None]
    n = len(ok)
    cid = np.full(len(smiles), -1, dtype=int)
    if n == 0:
        return cid
    # Butina wants the lower triangle of a distance matrix, flattened.
    dists = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[ok[i]], [fps[ok[j]] for j in range(i)])
        dists.extend(1.0 - s for s in sims)
    clusters = Butina.ClusterData(dists, n, 1.0 - cutoff, isDistData=True)
    for c, members in enumerate(clusters):
        for m in members:
            cid[ok[m]] = c
    nxt = len(clusters)
    for i in range(len(smiles)):
        if cid[i] < 0:
            cid[i] = nxt
            nxt += 1
    return cid


def butina_folds(smiles, n_folds=5, cutoff=0.6, seed=0):
    """Assign each molecule a fold so that a whole cluster shares one fold.

    Clusters are shuffled and dealt to whichever fold is currently smallest,
    which keeps the folds close in size without ever splitting a cluster.
    """
    cid = butina_clusters(smiles, cutoff=cutoff)
    groups = {}
    for i, c in enumerate(cid):
        groups.setdefault(c, []).append(i)
    order = list(groups)
    rng = np.random.RandomState(seed)
    rng.shuffle(order)
    # Largest clusters first makes the dealing less lumpy.
    order.sort(key=lambda c: -len(groups[c]))
    fold = np.full(len(smiles), -1, dtype=int)
    sizes = np.zeros(n_folds, dtype=int)
    for c in order:
        f = int(np.argmin(sizes))
        for i in groups[c]:
            fold[i] = f
        sizes[f] += len(groups[c])
    return fold, cid


# ------------------------------------------------------------ head-group class

# Order matters: the first pattern that matches wins, so the more specific
# classes are tested before the general ones. These follow the subclass names
# used in the PFAS literature (PFCA, PFSA, PFECA, FTOH, FTS, FOSA).
_PATTERNS = [
    ("FOSA",  "[#6;!$([#6](F)(F))]~[NX3][SX4](=O)(=O)[CX4](F)(F)"),
    ("FOSA",  "[NX3][SX4](=O)(=O)[CX4](F)(F)"),
    # n:2 fluorotelomer sulfonate is Rf-CH2-CH2-SO3H, so the pattern MUST anchor
    # on the perfluorinated carbon. Without that leading [CX4](F)(F) this matched
    # any alkanesulfonic acid - CHES buffer, taurine, ethanesulfonic acid - and
    # because FTS is tested first those were all labelled FTS. Fixed 2026-12-04.
    ("FTS",   "[CX4](F)(F)[CX4;!$([CX4](F))][CX4;!$([CX4](F))][SX4](=O)(=O)[OX1,OX2H1]"),
    ("FTOH",  "[CX4](F)(F)[CX4;!$([CX4](F))][CX4;!$([CX4](F))][OX2H1]"),
    ("PFECA", "[CX4](F)[OX2][CX4](F)"),
    ("PFSA",  "[CX4](F)(F)[SX4](=O)(=O)[OX1,OX2H1]"),
    ("PFCA",  "[CX4](F)(F)[CX3](=O)[OX1,OX2H1]"),
]
_COMPILED = [(name, Chem.MolFromSmarts(sma)) for name, sma in _PATTERNS]


def head_group(smiles):
    """A coarse structural class for leave-one-family-out.

    Returns a PFAS subclass name where one of the patterns matches, otherwise
    'fluorinated_other' for anything containing fluorine and 'non_fluorinated'
    for the rest. Unparseable structures return 'unknown' and are excluded from
    family holdouts rather than lumped anywhere.
    """
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return "unknown"
    for name, patt in _COMPILED:
        if patt is not None and m.HasSubstructMatch(patt):
            return name
    nF = sum(1 for a in m.GetAtoms() if a.GetSymbol() == "F")
    if nF == 0:
        return "non_fluorinated"
    return "fluorinated_other"


def family_labels(smiles):
    return np.array([head_group(s) for s in smiles], dtype=object)


# -------------------------------------------------------- applicability domain


def domain_similarity(train_smiles, test_smiles, k=5, radius=2, nbits=2048):
    """Mean Tanimoto to the k nearest training molecules, one value per test row.

    This is the applicability-domain measure used in the recent PFAS
    foundation-model benchmark. Low values mean the molecule sits outside the
    chemistry the model has actually seen, and its prediction should carry a
    warning rather than a number. Published guidance treats a mean top-5
    similarity below roughly 0.3 to 0.4 as outside the evaluated domain.
    """
    ftr = [f for f in morgan(train_smiles, radius, nbits) if f is not None]
    fte = morgan(test_smiles, radius, nbits)
    out = np.full(len(test_smiles), np.nan)
    if not ftr:
        return out
    for i, f in enumerate(fte):
        if f is None:
            continue
        sims = np.array(DataStructs.BulkTanimotoSimilarity(f, ftr))
        kk = min(k, len(sims))
        out[i] = float(np.sort(sims)[-kk:].mean())
    return out


# --------------------------------------------------------------------- scoring


def score_dual(obs, pred, smiles, leaked, label="", extra=None):
    """Score the same predictions twice: whole test set, then leak-free subset.

    `leaked` is a boolean mask over the test rows. The 'as_shipped' rows are
    what a published comparison needs; the 'leak_free' rows are what the model
    can actually do. When an endpoint has no leakage the two are identical, and
    that is worth seeing rather than hiding.
    """
    obs = np.asarray(obs, float)
    pred = np.asarray(pred, float)
    smiles = list(smiles)
    leaked = np.asarray(leaked, bool)

    frames = []
    for track, mask in [("as_shipped", np.ones(len(obs), bool)),
                        ("leak_free", ~leaked)]:
        if mask.sum() < 2:
            continue
        t = EV.three_tier(obs[mask], pred[mask],
                          [s for s, m in zip(smiles, mask) if m], label=label)
        t.insert(1, "track", track)
        frames.append(t)
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    out["n_leaked_removed"] = int(leaked.sum())
    if extra:
        for k, v in extra.items():
            out[k] = v
    return out


def aggregate(frames, by=("model", "track", "subset")):
    """Collapse several scored frames into mean and sd, keeping n.

    Use this over seeds, over folds, or over regenerated partitions. The sd is
    the point: it is what makes a small difference between two arms
    interpretable rather than decorative.
    """
    df = pd.concat(frames, ignore_index=True)
    by = [c for c in by if c in df.columns]
    num = [c for c in ("r2", "pearson_r2", "rmse", "mae") if c in df.columns]
    g = df.groupby(by, dropna=False)
    out = g[num].agg(["mean", "std"])
    out.columns = ["%s_%s" % (a, b) for a, b in out.columns]
    out["n"] = g["n"].median().astype("Int64")
    out["reps"] = g.size()
    return out.reset_index()

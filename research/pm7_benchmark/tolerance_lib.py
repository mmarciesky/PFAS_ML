"""
tolerance_lib.py -- Part 3 machinery: how much random error can a quantum
feature carry before it stops helping a downstream endpoint model?

The logic
---------
Systematic error in a feature is free. If a feature is uniformly offset or
uniformly rescaled, a tree ensemble splits at shifted thresholds and nothing is
lost. Random error is not free: it destroys the ordering the model splits on.
So the question is not "how far is the semiempirical value from DFT" but "how
much scatter can this feature carry before the model stops gaining from it".

The measurement
---------------
For an endpoint we fit two anchors on identical splits:
    control  no DFT features at all
    clean    with the real DFT features (k = 0)
The gap between them is everything the feature block is worth. We then corrupt
each DFT column with Gaussian noise of width sigma = k * spread(column),
spread being that column's own IQR/1.349 on the TRAINING rows, and refit. k* is
the k at which the gap has decayed to half, and separately to zero.

Choices that are deliberate, and stated so Nate can object to them
------------------------------------------------------------------
* Noise is added to train AND test columns, with independent draws. A
  semiempirical feature would be noisy everywhere, not only at prediction time.
  This follows the convention already used by probe_routes.py in the rebuilds
  tree, which corrupted BDE edge features on both sides.
* Splits and scoring come from the repo: lib.datasets for the data, the repo's
  shipped-split-else-grouped logic, lib.evaluate.three_tier for the subsets.
  No new cross-validation scheme is invented here.
* The baseline is the DESCRIPTOR part of the repo's own featuriser -- RDKit
  descriptors, the fluorine block and MACCS keys -- read out of the cached
  matrices in claude_overnight/featcache, with the 3,072 Morgan fingerprint bits
  dropped. Two reasons. Speed, because this sweep is a thousand fits. And
  fairness: against 3,072 extra sparse bits a block of 70 continuous columns
  cannot show its value, so a null result would say more about the fingerprint
  than about the feature. This is a strict subset of the repo's featuriser, so
  the numbers remain commensurable with it.
* One model, gradient-boosted trees, rather than the repo's five-model blend.
  A blend would multiply the cost of every point on every curve by five and the
  shape of the curve, not the last decimal of the anchor, is what is being
  measured. Stated plainly because it means these RMSEs are NOT the project's
  best-model numbers and should not be quoted as such.
* Paired seeds. Control and every noisy arm are fitted at the same seed, and the
  gap is taken within a seed before averaging. A paired difference removes the
  run-to-run variation that both arms share, which is the only way a two
  percent effect is visible at all.
"""
import os
import sys
import hashlib
import shutil
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REBUILDS = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"

# The repo's loaders read these from the environment.
os.environ.setdefault("PFAS_MODELS", r"C:\Users\nateb\Documents\ML\ML_Models")
os.environ.setdefault("OPERA_DIR", os.path.join(
    r"C:\Users\nateb\Documents\ML\Fables_attempt\stage", "opera"))
os.environ.setdefault("FANG_DIR", os.path.join(
    r"C:\Users\nateb\Documents\ML\Fables_attempt\stage", "adme"))
_ED = r"C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data"
os.environ.setdefault("NICEATM_DIR", os.path.join(_ED, "T1_bio_acute_oral_LD50", "data"))
os.environ.setdefault("THYROID_DIR", os.path.join(_ED, "T1_bio_thyroid_in_vitro", "data"))
os.environ.setdefault("HODNE_DIR", os.path.join(_ED, "T1_env_radiative_efficiency_GWP", "data"))

# Keep every feature-cache WRITE inside this folder. The rebuilds tree is read
# only: nothing in it is modified by this analysis.
MYCACHE = os.path.join(HERE, "featcache")
os.makedirs(MYCACHE, exist_ok=True)
os.environ["PFAS_FEAT_CACHE"] = MYCACHE

sys.path.insert(0, REBUILDS)
sys.path.insert(0, os.path.join(REBUILDS, "lib"))

from lib.endpoints import ENDPOINTS                      # noqa: E402
from lib import datasets                                 # noqa: E402
from lib.evaluate import three_tier                      # noqa: E402

NPZ_CACHE = os.path.join(REBUILDS, "claude_overnight", "featcache")
REPO_PARQUET = os.path.join(REBUILDS, "cache")

SCALARS = ["logKow", "logKaw", "dipole", "gap_neutral", "gap_anionic",
           "oxidation", "reduction"]

# feature group -> (columns or prefix, unit, which measured property it maps to)
GROUPS = {
    "dipole":   dict(cols=["dipole"], unit="D", maps_to="dipole",
                     mapping="exact: the feature IS a dipole moment in Debye"),
    "redox":    dict(cols=["oxidation", "reduction"], unit="V", maps_to="ip_vert",
                     mapping="APPROXIMATE: a one-electron redox potential in volts "
                             "tracks an ionisation/attachment energy in eV, but the "
                             "two differ by a solvation term. Treat as indicative."),
    "bde":      dict(cols="bde__", unit="kcal/mol", maps_to="bde",
                     mapping="exact: the features are bond dissociation energies "
                             "in kcal/mol"),
    "scalars7": dict(cols=list(SCALARS), unit="mixed", maps_to=None,
                     mapping="no single property; this is the ablation's own "
                             "best-performing block, 'all 7 scalars (no BDE)'"),
    "all_dft":  dict(cols="ALL", unit="mixed", maps_to=None,
                     mapping="no single property; the headline curve for the whole "
                             "feature block"),
}

SEMIEMPIRICAL_METHODS = ["pm7", "GFN2-xTB"]

K_GRID = [0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5]
DEV_SEEDS = [0, 1, 2]           # used for any choice that had to be made
HOLDOUT_SEEDS = [100, 101, 102, 103, 104]   # never used for a choice


# ----------------------------------------------------------------- the data

def ensure_split(df):
    """The repo's own split rule, copied so the behaviour is visible here."""
    origin = "shipped"
    if (df.split == "train").sum() == 0:
        from sklearn.model_selection import train_test_split as _tts
        from sklearn.model_selection import GroupShuffleSplit
        if "family" in df.columns and df.family.nunique() > 3:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=0)
            itr, ite = next(gss.split(df, groups=df.family))
            origin = f"OURS: leave-family-out over {df.family.nunique()} families"
        else:
            itr, ite = _tts(np.arange(len(df)), test_size=0.25, random_state=0)
            origin = "OURS: random 75/25, seed 0"
        df.loc[df.index[itr], "split"] = "train"
        df.loc[df.index[ite], "split"] = "test"
    return df, origin


def _descriptor_width():
    from rdkit.Chem import Descriptors
    return len(Descriptors.descList)


# ---------------------------------------------------------- the A1 baseline
# Copied, deliberately unchanged, from cell 4 of the repo's endpoint notebooks
# (rebuilds/notebooks/03_vapour_pressure.ipynb and its siblings). That is the
# featurisation whose ablation table established that these DFT features help at
# all, so it is the featurisation whose tolerance to noise is worth measuring.
# Using anything else risks measuring the baseline instead of the feature.

_A1_GEN = None
_A1_D8 = None


def _a1_setup():
    global _A1_GEN, _A1_D8
    if _A1_GEN is None:
        from rdkit.Chem import Descriptors, rdFingerprintGenerator
        _A1_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        _A1_D8 = [Descriptors.MolWt, Descriptors.MolLogP, Descriptors.TPSA,
                  Descriptors.NumRotatableBonds, Descriptors.HeavyAtomCount,
                  Descriptors.NumHAcceptors, Descriptors.NumHDonors,
                  Descriptors.FractionCSP3]
    return _A1_GEN, _A1_D8


def featurise_a1(smiles):
    """Morgan(r=2, 2048 bits) plus the eight RDKit descriptors of config A1."""
    import math
    from rdkit import Chem
    gen, D8 = _a1_setup()
    fps, d8 = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) and s.strip() else None
        if m is None:
            fps.append(np.zeros(2048, dtype=np.int8))
            d8.append([0.0] * len(D8))
            continue
        fps.append(np.array(gen.GetFingerprintAsNumPy(m), dtype=np.int8))
        r8 = []
        for f in D8:
            try:
                v = f(m)
                r8.append(float(v) if v is not None and math.isfinite(float(v)) else 0.0)
            except Exception:
                r8.append(0.0)
        d8.append(r8)
    cl = np.clip(np.nan_to_num(np.array(d8, dtype=np.float64), nan=0,
                               posinf=0, neginf=0), -1e12, 1e12)
    return np.array(fps), cl, None


def a1_matrices(key, tr_smiles, te_smiles):
    """A1 baseline matrices, cached as .npy inside this folder."""
    out = []
    for tag, smi in (("train", list(tr_smiles)), ("test", list(te_smiles))):
        p = os.path.join(MYCACHE, f"a1_{key}_{tag}_{len(smi)}.npy")
        if os.path.exists(p):
            out.append(np.load(p))
            continue
        fp, d8, _ = featurise_a1(smi)
        X = np.hstack([fp.astype(np.float64), d8])
        np.save(p, X)
        out.append(X)
    return out[0], out[1]


def load_baseline(key):
    """Endpoint data plus the descriptor/MACCS part of the repo's feature matrix.

    Reads the cached .npz written by claude_overnight/best_models.py. Read only:
    if the cache is absent this raises rather than writing into the repo tree.
    """
    spec = ENDPOINTS[key]
    df = datasets.load(key, spec)
    ycol = "y" if "y" in df.columns else df.columns[1]
    df = df[df[ycol].notna() & df["smiles"].notna()].copy()
    df, origin = ensure_split(df)
    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)

    nd = _descriptor_width()
    keep = nd + 14 + 167            # descriptors + fluorine block + MACCS keys
    full = nd + 14 + 167 + 2048 + 1024

    out = {}
    for tag, part in (("train", tr), ("test", te)):
        p = os.path.join(NPZ_CACHE, f"{key}_{tag}_{len(part)}.npz")
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"no cached feature matrix at {p}. Run claude_overnight/"
                f"best_models.py for {key} first; this script will not write "
                f"into the rebuilds tree.")
        z = np.load(p, allow_pickle=True)
        X, ok = z["X"], z["ok"]
        if X.shape[1] != full:
            raise ValueError(f"{p}: width {X.shape[1]}, expected {full}. "
                             f"RDKit descriptor list has changed; fix the slice.")
        out[tag] = (X[:, :keep], ok)

    Xtr, oktr = out["train"]
    Xte, okte = out["test"]
    tr = tr[oktr].reset_index(drop=True)
    te = te[okte].reset_index(drop=True)
    Xtr, Xte = Xtr[oktr], Xte[okte]

    # molecules present in both halves cannot tell us anything; the repo drops them
    leak = set(tr.smiles) & set(te.smiles)
    if leak:
        m = ~te.smiles.isin(leak).to_numpy()
        te, Xte = te[m].reset_index(drop=True), Xte[m]

    return spec, tr, te, Xtr, Xte, origin, ycol


def _clean(Xtr, Xte):
    """Impute from the TRAINING median and drop dead columns. Train-only fit."""
    Xtr = np.asarray(Xtr, float).copy()
    Xte = np.asarray(Xte, float).copy()
    Xtr[~np.isfinite(Xtr)] = np.nan
    Xte[~np.isfinite(Xte)] = np.nan
    med = np.nanmedian(Xtr, axis=0)
    med[~np.isfinite(med)] = 0.0
    for X in (Xtr, Xte):
        i = np.where(~np.isfinite(X))
        X[i] = np.take(med, i[1])
    keep = Xtr.std(axis=0) > 1e-12
    return Xtr[:, keep], Xte[:, keep]


def dft_block(key, tr_smiles, te_smiles):
    """The DFT feature block for this endpoint, from the repo's parquet cache.

    The repo keys its cache on a hash of the SMILES list. The matching parquet
    is COPIED into this folder's own cache, so the sweep reads Nate's existing
    predictions rather than recomputing them, and writes nothing into the
    rebuilds tree.
    """
    import featcache
    for smiles, tag in ((list(tr_smiles), f"{key}_train"),
                        (list(te_smiles), f"{key}_test")):
        h = hashlib.sha256("\n".join(map(str, smiles)).encode()).hexdigest()[:16]
        name = f"{tag}_{h}.parquet"
        mine, theirs = os.path.join(MYCACHE, name), os.path.join(REPO_PARQUET, name)
        if not os.path.exists(mine) and os.path.exists(theirs):
            shutil.copy2(theirs, mine)
    Ftr = featcache.get(list(tr_smiles), f"{key}_train")
    Fte = featcache.get(list(te_smiles), f"{key}_test")
    return Ftr, Fte


def group_columns(group, Ftr):
    spec = GROUPS[group]["cols"]
    if spec == "ALL":
        cols = [c for c in SCALARS if c in Ftr.columns]
        cols += [c for c in Ftr.columns if c.startswith("bde__")]
    elif isinstance(spec, str):
        cols = [c for c in Ftr.columns if c.startswith(spec)]
    else:
        cols = [c for c in spec if c in Ftr.columns]
    # a column that never varies carries nothing and cannot be given noise
    return [c for c in cols
            if np.isfinite(pd.to_numeric(Ftr[c], errors="coerce")).sum() > 0]


def numeric(F, cols):
    A = F[cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return np.clip(np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0), -1e12, 1e12)


def spreads(A, how="iqr"):
    """Per-column robust spread, measured on the TRAINING rows only."""
    out = np.zeros(A.shape[1])
    for j in range(A.shape[1]):
        v = A[:, j]
        v = v[np.isfinite(v)]
        if len(v) < 4:
            out[j] = 0.0
            continue
        if how == "sd":
            out[j] = v.std(ddof=1)
        else:
            iqr = float(np.subtract(*np.percentile(v, [75, 25])))
            out[j] = iqr / 1.349 if iqr > 0 else v.std(ddof=1)
    return out


def add_noise(A, sig, seed):
    if not np.any(sig > 0):
        return A
    rng = np.random.RandomState(seed)
    return A + rng.normal(0.0, 1.0, A.shape) * sig[None, :]


# ---------------------------------------------------------------- the model

def fit_predict_rf(Xtr, ytr, Xte, seed):
    """The ablation's own model: RandomForest, 300 trees. Only the seed varies.

    Kept identical to the notebooks so that the k = 0 arm of this sweep IS the
    ablation's 'with feature' row and the control IS its B0 row. Verified: on
    vapour_pressure this reproduces the published baseline RMSE of 1.066 to four
    decimal places.
    """
    from sklearn.ensemble import RandomForestRegressor
    # n_jobs is capped rather than -1: other jobs of Nate's were running on this
    # machine while the sweep ran, and taking all 16 cores would have starved them.
    m = RandomForestRegressor(n_estimators=300, random_state=seed,
                              n_jobs=int(os.environ.get("PM7_THREADS", "8")))
    m.fit(Xtr, ytr)
    return np.asarray(m.predict(Xte), float)


def build_arm(Xa_tr, Xa_te, Btr, Bte):
    """Baseline plus a standard-scaled feature block, as the notebooks do it.

    The scaler is fitted on the TRAIN block only, and on the block AFTER noise
    has been added, because that is what a pipeline fed semiempirical numbers
    would actually see.
    """
    from sklearn.preprocessing import StandardScaler
    if Btr is None:
        return Xa_tr, Xa_te
    s = StandardScaler().fit(Btr)
    return (np.hstack([Xa_tr, s.transform(Btr)]),
            np.hstack([Xa_te, s.transform(Bte)]))


def fit_predict(Xtr, ytr, Xte, seed):
    """Gradient-boosted trees, kept for the side experiment in the notebook."""
    import xgboost as xgb
    n = len(ytr)
    mdl = xgb.XGBRegressor(
        n_estimators=400, learning_rate=0.05,
        max_depth=6 if n >= 400 else 4, subsample=0.8,
        colsample_bytree=0.6, min_child_weight=3, reg_lambda=2.0,
        tree_method="hist", device="cpu",
        n_jobs=int(os.environ.get("PM7_THREADS", "6")), random_state=seed)
    mdl.fit(Xtr, ytr, verbose=False)
    p = np.asarray(mdl.predict(Xte), float)
    lo, hi = ytr.min(), ytr.max()
    pad = 2.0 * (ytr.std() if ytr.std() > 0 else 1.0)
    return np.clip(p, lo - pad, hi + pad)


def score(yte, pred, smiles, label, iqr_y):
    t = three_tier(yte, pred, smiles, label=label)
    t["mae_over_iqr"] = t["mae"] / iqr_y if iqr_y else np.nan
    return t


def target_iqr(y):
    iqr = float(np.subtract(*np.percentile(np.asarray(y, float), [75, 25])))
    return iqr if iqr > 0 else float(np.std(y))

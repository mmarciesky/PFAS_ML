"""Search 27 shared machinery: feature-set blocks, a wider model zoo, one scorer.

Why this module exists
----------------------
Round 25 / campaign 26 answered "which model and which split" with ONE
featurisation: claude_overnight/best_models.build_matrix, which is already a
rich block (full RDKit descList + a fluorine block + MACCS + Morgan r2 + Morgan
r3). The DFT-feature arms, however, were always compared against the WEAK
featurisation (Morgan r=2/2048 + 8 RDKit descriptors) that lib/make_notebook.py
writes into the notebooks. A separate analysis found that the DFT block's
apparent value is baseline-dependent: ~15-20% MAE gain against the weak
baseline, nothing at all against the rich one, and a loss on boiling point.

So this module makes the FEATURE SET a first-class axis with named, sliceable
blocks, and requires every DFT arm to be scored against BOTH controls.

Blocks
------
    MG2    Morgan r=2, 2048 bits                      (2048 cols)
    D8     the 8 RDKit descriptors the notebooks use  (8 cols)
    RD     the FULL RDKit 2D descriptor list          (~210 cols)
    MACCS  MACCS keys                                 (167 cols)
    DFT    Nate's 7 predicted DFT scalars + the ~75
           aggregated BDE scalars from
           lib/pfas_dft_features.all_features         (~82 cols)

Feature sets (the axis Nate asked to be covered properly):
    morgan            MG2                     structure-only control
    morgan_d8         MG2+D8                  the WEAK control
    rich              MG2+RD+MACCS            the RICH control
    morgan_dft        MG2+DFT
    morgan_d8_dft     MG2+D8+DFT              DFT vs weak control
    rich_dft          MG2+RD+MACCS+DFT        DFT vs rich control  <- the test
    dft               DFT                     DFT block alone

Deliberately NOT in `rich`: best_models' hand-built fluorine block and its
Morgan r=3 block. `rich` is meant to be the "cheap descriptors nobody had
added" control exactly as the brief defines it, so it must not smuggle in
fluorine-specific domain knowledge. The best_models featurisation is reported
separately as `bestmodels` where it is run, so the two are never confused.

Split
-----
The SHIPPED split (or the project's standard substitute, via
best_models.ensure_split) for every arm, so every number here is directly
comparable to baseline/BASELINE_TABLE.csv and to campaign26's job-2 tier. Seeds
vary the MODEL fit, not the split -- same convention as campaign26/run_classical.
SELECT = 42-46, HELD_BACK = 47-51, imported from campaign26/lib26.py.

FIXED_XGB_PARAMS / the best_models zoo are imported unchanged. A 40-trial Optuna
study lost to them across five split seeds (claude_overnight cell 32); nothing
here re-tunes them.
"""
import os
import sys
import warnings

_THREADS = int(os.environ.get("CLAUDE_THREADS", "3"))
os.environ.setdefault("OMP_NUM_THREADS", str(_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(_THREADS))

# pfas_dft_features.py defaults PFAS_MODELS to a Linux path; without this the
# DFT block cannot load at all.
os.environ.setdefault("PFAS_MODELS", r"C:\Users\nateb\Documents\ML\ML_Models")
os.environ.setdefault("OPERA_DIR", r"C:\Users\nateb\Documents\ML\Fables_attempt\stage\opera")
os.environ.setdefault("FANG_DIR", r"C:\Users\nateb\Documents\ML\Fables_attempt\stage\adme")
_ED = r"C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data"
os.environ.setdefault("NICEATM_DIR", os.path.join(_ED, "T1_bio_acute_oral_LD50", "data"))
os.environ.setdefault("THYROID_DIR", os.path.join(_ED, "T1_bio_thyroid_in_vitro", "data"))
os.environ.setdefault("HODNE_DIR", os.path.join(_ED, "T1_env_radiative_efficiency_GWP", "data"))

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, os.path.join(ROOT, "lib"), os.path.join(ROOT, "claude_overnight"),
           os.path.join(ROOT, "campaign26")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

RES = os.path.join(HERE, "results")
FC = os.path.join(HERE, "featcache")
os.makedirs(RES, exist_ok=True)
os.makedirs(FC, exist_ok=True)

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")

import endpoints as EP
import datasets as DS
import protocol as P
import best_models as BM
import lib26 as L26

SELECT = L26.SELECT
HELD_BACK = L26.HELD_BACK
score26 = L26.score26
agg26 = L26.agg26
seed_group = L26.seed_group


# --------------------------------------------------------------- the endpoints

# atmospheric_oh_rate raises NotImplementedError in lib/datasets.py: the Vreact
# Zenodo deposit is not downloaded, and downloading it is Nate's to authorise.
# So 14 of the 15 Tier-1 endpoints are reachable and that is stated rather than
# quietly skipped.
UNAVAILABLE = {"atmospheric_oh_rate": "Vreact Zenodo deposit not downloaded"}
KEYS = [k for k, _ in sorted(EP.ENDPOINTS.items(), key=lambda kv: kv[1].get("order", 99))
        if k not in UNAVAILABLE]


# ------------------------------------------------------------- feature blocks

_DESC = [(n, f) for n, f in Descriptors.descList]
_MG2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048,
                                                 countSimulation=False)
# The 8 descriptors lib/make_notebook.py puts in every notebook's baseline.
_D8 = [("MolWt", Descriptors.MolWt), ("MolLogP", Descriptors.MolLogP),
       ("TPSA", Descriptors.TPSA), ("NumRotatableBonds", Descriptors.NumRotatableBonds),
       ("HeavyAtomCount", Descriptors.HeavyAtomCount),
       ("NumHAcceptors", Descriptors.NumHAcceptors),
       ("NumHDonors", Descriptors.NumHDonors),
       ("FractionCSP3", Descriptors.FractionCSP3)]

BLOCKS = ("MG2", "D8", "RD", "MACCS")


def _row(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi.strip() else None
    if m is None:
        return None
    out = {}
    out["MG2"] = np.asarray(_MG2.GetFingerprintAsNumPy(m), dtype=np.float32)
    d8 = []
    for _, f in _D8:
        try:
            v = float(f(m))
        except Exception:
            v = np.nan
        d8.append(v)
    out["D8"] = np.asarray(d8, dtype=np.float32)
    rd = []
    for _, f in _DESC:
        try:
            v = f(m)
            v = float(v) if v is not None else np.nan
        except Exception:
            v = np.nan
        rd.append(v)
    out["RD"] = np.asarray(rd, dtype=np.float32)
    out["MACCS"] = np.asarray(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.float32)
    return out


def block_names():
    return {"MG2": ["mg2_%d" % i for i in range(2048)],
            "D8": [n for n, _ in _D8],
            "RD": ["rd_%s" % n for n, _ in _DESC],
            "MACCS": ["maccs_%d" % i for i in range(167)]}


def structural_blocks(smiles, tag):
    """{block: [n, k] array} for MG2/D8/RD/MACCS, cached to npz by tag+count.

    Rows RDKit cannot parse are all-NaN and flagged in `ok`; they are dropped by
    the caller rather than zero-filled, because a zero Morgan vector is a
    perfectly valid molecule to a tree and would be learned as one.
    """
    smiles = list(smiles)
    p = os.path.join(FC, "struct_%s_%d.npz" % (tag, len(smiles)))
    if os.path.exists(p):
        z = np.load(p)
        return {b: z[b] for b in BLOCKS}, z["ok"]
    rows = [_row(s) for s in smiles]
    ok = np.array([r is not None for r in rows])
    widths = {"MG2": 2048, "D8": len(_D8), "RD": len(_DESC), "MACCS": 167}
    out = {}
    for b in BLOCKS:
        M = np.full((len(rows), widths[b]), np.nan, dtype=np.float32)
        for i, r in enumerate(rows):
            if r is not None:
                M[i] = r[b]
        out[b] = M
    np.savez_compressed(p, ok=ok, **out)
    return out, ok


# The DFT block: 7 predicted scalars plus the aggregated per-bond BDE scalars.
# The *_adsim / *_indomain columns are applicability-domain metadata, not
# features, and are excluded -- feeding a model its own similarity-to-training
# measure is a leak of split structure, not chemistry.
DFT_SCALARS = ["logKow", "logKaw", "dipole", "gap_neutral", "gap_anionic",
               "oxidation", "reduction"]


def dft_block(smiles, tag):
    """[n, k] DFT+BDE feature matrix and its column names, via lib/featcache.

    featcache keys on the sha256 of the SMILES list, so where round 25 already
    computed this block for the same rows (rebuilds/cache/<tag>_<hash>.parquet)
    it is read from disk and no XGBoost BDE pass is run.
    """
    import featcache
    F = featcache.get(list(smiles), tag)
    cols = [c for c in F.columns
            if c != "smiles" and not c.endswith(("_adsim", "_indomain"))]
    # keep a stable, auditable order: the 7 scalars first, then every bde__ col
    first = [c for c in DFT_SCALARS if c in cols]
    rest = sorted(c for c in cols if c not in first)
    cols = first + rest
    M = F[cols].to_numpy(dtype=np.float64)
    M = np.nan_to_num(np.clip(M, -1e12, 1e12), nan=np.nan)
    return M.astype(np.float32), cols


FEATURE_SETS = {
    "morgan":        ("MG2",),
    "morgan_d8":     ("MG2", "D8"),
    "rich":          ("MG2", "RD", "MACCS"),
    "morgan_dft":    ("MG2", "DFT"),
    "morgan_d8_dft": ("MG2", "D8", "DFT"),
    "rich_dft":      ("MG2", "RD", "MACCS", "DFT"),
    "dft":           ("DFT",),
}
# The two controls every DFT arm must be read against.
WEAK_CONTROL = "morgan_d8"
RICH_CONTROL = "rich"
STRUCT_CONTROL = "morgan"


# ------------------------------------------------------------------- the data

_D = {}


def load_split(key):
    """(train_df, test_df, split_origin) on the SHIPPED split.

    Exactly best_models.run_endpoint's own preparation, so the rows are the same
    rows baseline/BASELINE_TABLE.csv and campaign26's job 2 were scored on. The
    `f"{key}_train"` / `f"{key}_test"` tags below are therefore the same tags
    round 25 cached its DFT block under, which is why that cache hits.
    """
    if key in _D:
        return _D[key]
    spec = EP.ENDPOINTS[key]
    df = DS.load(key, spec)
    ycol = "y" if "y" in df.columns else df.columns[1]
    df = df[df[ycol].notna() & df["smiles"].notna()].copy()
    df, origin = BM.ensure_split(df)
    tr = df[df["split"] == "train"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    _D[key] = (tr, te, origin)
    return _D[key]


def matrices(key, fs, need_dft_cache_only=False):
    """Assemble (Xtr, Xte, ytr, yte, smi_tr, smi_te, colnames, meta) for one set.

    Rows RDKit cannot featurise are dropped from both sides. Imputation and the
    zero-variance drop are best_models.clean, fitted on TRAIN only.
    """
    tr, te, origin = load_split(key)
    smi_tr, smi_te = list(tr.smiles), list(te.smiles)
    btr, ok_tr = structural_blocks(smi_tr, "%s_train" % key)
    bte, ok_te = structural_blocks(smi_te, "%s_test" % key)
    names = block_names()
    parts_tr, parts_te, cols = [], [], []
    for b in FEATURE_SETS[fs]:
        if b == "DFT":
            Mtr, dcols = dft_block(smi_tr, "%s_train" % key)
            Mte, _ = dft_block(smi_te, "%s_test" % key)
            parts_tr.append(Mtr); parts_te.append(Mte)
            cols += ["dft__%s" % c for c in dcols]
        else:
            parts_tr.append(btr[b]); parts_te.append(bte[b])
            cols += names[b]
    Xtr = np.hstack(parts_tr)[ok_tr]
    Xte = np.hstack(parts_te)[ok_te]
    ytr = tr.y.to_numpy(float)[ok_tr]
    yte = te.y.to_numpy(float)[ok_te]
    smi_tr = [s for s, k in zip(smi_tr, ok_tr) if k]
    smi_te = [s for s, k in zip(smi_te, ok_te) if k]
    Xtr, Xte, keep = BM.clean(Xtr, Xte)
    cols = [c for c, k in zip(cols, keep) if k]
    meta = dict(split_origin=origin, n_feats=Xtr.shape[1],
                n_feats_before_clean=len(keep),
                head_group_te=P.family_labels(smi_te))
    return Xtr, Xte, ytr, yte, smi_tr, smi_te, cols, meta


# ------------------------------------------------------------------ the models

from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              HistGradientBoostingRegressor)
from sklearn.linear_model import RidgeCV, ElasticNetCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import xgboost as xgb

HAVE_LGBM = HAVE_CAT = False
try:
    import lightgbm as lgb
    HAVE_LGBM = True
except Exception:
    pass
try:
    import catboost as cb
    HAVE_CAT = True
except Exception:
    pass


def zoo(n_train, seed=0, budget="screen"):
    """The model zoo. `budget='screen'` is the cheap Stage-1 setting.

    The xgb entry is best_models' FIXED_XGB_PARAMS unchanged at budget='full'.
    Stage 1 only shrinks the tree/iteration counts -- it never changes a
    learning rate, depth or regularisation term, so a Stage-1 ranking is a
    ranking of the same models, run smaller.
    """
    small = n_train < 400
    if budget == "screen":
        nest = 150 if not small else 200
        xgb_n, hgb_n = 600, 300
    else:
        nest = 400 if small else 800
        xgb_n, hgb_n = 1500, 600
    z = {
        "ridge": make_pipeline(StandardScaler(),
                               RidgeCV(alphas=np.logspace(-3, 4, 40))),
        "enet": make_pipeline(StandardScaler(),
                              ElasticNetCV(l1_ratio=[0.5, 0.9, 1.0],
                                           alphas=np.logspace(-3, 1, 10),
                                           cv=3, max_iter=2000, tol=1e-3,
                                           selection="random",
                                           random_state=seed, n_jobs=1)),
        "rf": RandomForestRegressor(n_estimators=nest, min_samples_leaf=1,
                                    max_features=0.3, n_jobs=_THREADS,
                                    random_state=seed),
        "et": ExtraTreesRegressor(n_estimators=nest, min_samples_leaf=1,
                                  max_features=0.5, n_jobs=_THREADS,
                                  random_state=seed),
        "hgb": HistGradientBoostingRegressor(
            max_iter=hgb_n, learning_rate=0.05,
            max_leaf_nodes=31 if not small else 15, min_samples_leaf=5,
            l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=40, random_state=seed),
        "xgb": xgb.XGBRegressor(
            n_estimators=xgb_n, learning_rate=0.03,
            max_depth=6 if not small else 4, subsample=0.8,
            colsample_bytree=0.5, min_child_weight=3, reg_lambda=2.0,
            tree_method="hist", device="cpu", n_jobs=_THREADS,
            random_state=seed, early_stopping_rounds=60, eval_metric="rmse"),
    }
    if n_train <= 3000:
        z["svr"] = make_pipeline(StandardScaler(),
                                 SVR(C=10.0, epsilon=0.05, gamma="scale"))
    if HAVE_LGBM:
        z["lgbm"] = lgb.LGBMRegressor(
            n_estimators=xgb_n, learning_rate=0.03,
            num_leaves=31 if not small else 15, min_child_samples=5,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
            reg_lambda=2.0, n_jobs=_THREADS, random_state=seed, verbose=-1)
    if HAVE_CAT:
        z["cat"] = cb.CatBoostRegressor(
            iterations=xgb_n, learning_rate=0.05,
            depth=6 if not small else 4, l2_leaf_reg=3.0,
            random_seed=seed, verbose=0, thread_count=_THREADS,
            allow_writing_files=False)
    return z


def _valsplit(n, seed):
    cut = max(int(n * 0.85), n - 400) if n > 60 else n
    idx = np.random.RandomState(seed).permutation(n)
    return idx[:cut], idx[cut:]


def fit_predict(name, mdl, Xtr, ytr, Xte, seed=0):
    """Fit one model and return clipped test predictions.

    xgb goes through best_models.fit_predict unchanged. lgbm and cat get the
    same 85/15 early-stopping carve-out so the three boosters are treated
    alike; everything else is a plain fit. The clip is best_models._clip, which
    exists because RidgeCV extrapolates wildly on these wide sparse matrices.
    """
    if name == "xgb":
        return BM.fit_predict("xgb", mdl, Xtr, ytr, Xte, seed=seed)
    if name in ("lgbm", "cat"):
        n = len(ytr)
        tr, va = _valsplit(n, seed)
        if len(va) < 10:
            mdl.fit(Xtr, ytr)
        elif name == "lgbm":
            import lightgbm as _lgb
            mdl.fit(Xtr[tr], ytr[tr], eval_set=[(Xtr[va], ytr[va])],
                    eval_metric="rmse",
                    callbacks=[_lgb.early_stopping(60, verbose=False)])
        else:
            mdl.fit(Xtr[tr], ytr[tr], eval_set=(Xtr[va], ytr[va]),
                    early_stopping_rounds=60, verbose=0)
        return BM._clip(mdl.predict(Xte), ytr)
    mdl.fit(Xtr, ytr)
    return BM._clip(mdl.predict(Xte), ytr)


def stack(Xtr, ytr, Xte, seed=0, folds=3, budget="screen", names=None):
    """NNLS stack over out-of-fold predictions. best_models.oof_blend, widened.

    Returns (blend_pred, per_model_full_pred, weights, oof_rmse, blend_oof).
    Folds are ungrouped here because the shipped split is an interpolation task;
    campaign26 handles the grouped case for its extrapolation splits.
    """
    from scipy.optimize import nnls
    z0 = zoo(len(ytr), seed=seed, budget=budget)
    names = [n for n in (names or list(z0)) if n in z0]
    n = len(ytr)
    folds = max(2, min(folds, n // 20)) if n >= 60 else 2
    oof = np.zeros((n, len(names)))
    for tr, va in KFold(n_splits=folds, shuffle=True, random_state=seed).split(Xtr):
        zz = zoo(len(tr), seed=seed, budget=budget)
        for j, nm in enumerate(names):
            try:
                oof[va, j] = fit_predict(nm, zz[nm], Xtr[tr], ytr[tr], Xtr[va], seed)
            except Exception:
                oof[va, j] = ytr[tr].mean()
    full = {}
    for nm in names:
        try:
            full[nm] = fit_predict(nm, zoo(n, seed=seed, budget=budget)[nm],
                                   Xtr, ytr, Xte, seed)
        except Exception:
            full[nm] = np.full(len(Xte), ytr.mean())
    w, _ = nnls(oof, ytr)
    w = np.ones(len(names)) / len(names) if w.sum() <= 1e-9 else w / w.sum()
    blend = np.column_stack([full[nm] for nm in names]) @ w
    oof_rmse = {nm: float(np.sqrt(((oof[:, j] - ytr) ** 2).mean()))
                for j, nm in enumerate(names)}
    return (blend, full, dict(zip(names, np.round(w, 4))), oof_rmse,
            float(np.sqrt(((oof @ w - ytr) ** 2).mean())))


def iqr(v):
    return L26._iqr(v)


# ------------------------------------------- pooled rows and SPLIT-seed splits

# Why Stage 2 changes the split basis, stated here because it is a real
# limitation and not a detail.
#
# Stage 1 uses the SHIPPED split, which is what makes it comparable to
# baseline/BASELINE_TABLE.csv. But a fixed split cannot produce a seed spread
# for a DETERMINISTIC model: RidgeCV, ElasticNetCV and SVR give bit-identical
# predictions at every seed, so their sd is exactly 0 and "the gap must exceed
# the seed spread" becomes vacuous -- and ridge is frequently the best arm on
# these wide sparse matrices. The spread that matters is the spread over
# SPLITS, which is what Nate asked for ("10 split seeds, 5 for selection and
# 5 held back"). So Stage 2 pools the endpoint's rows and draws a fresh random
# 80/20 split per seed, the same ten splits for every arm.
#
# Consequences, carried into the summary rather than buried:
#   * a Stage-2 number is NOT comparable to a published figure or to
#     BASELINE_TABLE.csv, because it is not the authors' split;
#   * a random split is an easier task than a structure-supervised one, so
#     Stage-2 MAE will generally be better than Stage 1's;
#   * what Stage 2 IS good for is the only thing it is used for here: ranking
#     arms against each other with an honest spread.
#
# No recomputation is needed: the pooled DFT block is the cached train block
# stacked on the cached test block, in that row order.

_POOL = {}


def load_pool(key):
    """(pooled df, {block: array}, ok, dft matrix, dft cols) for one endpoint.

    Rows are the shipped train rows followed by the shipped test rows, so the
    cached per-side feature blocks stack directly.
    """
    if key in _POOL:
        return _POOL[key]
    tr, te, origin = load_split(key)
    df = pd.concat([tr.assign(shipped_side="train"),
                    te.assign(shipped_side="test")], ignore_index=True)
    btr, ok_tr = structural_blocks(list(tr.smiles), "%s_train" % key)
    bte, ok_te = structural_blocks(list(te.smiles), "%s_test" % key)
    blocks = {b: np.vstack([btr[b], bte[b]]) for b in BLOCKS}
    ok = np.concatenate([ok_tr, ok_te])
    Dtr, dcols = dft_block(list(tr.smiles), "%s_train" % key)
    Dte, _ = dft_block(list(te.smiles), "%s_test" % key)
    blocks["DFT"] = np.vstack([Dtr, Dte])
    _POOL[key] = (df, blocks, ok, dcols, origin)
    return _POOL[key]


def matrices_pooled(key, fs, seed, test_size=0.2):
    """Same as matrices(), but on the pooled rows with a seed-drawn 80/20 split."""
    df, blocks, ok, dcols, origin = load_pool(key)
    names = block_names()
    parts, cols = [], []
    for b in FEATURE_SETS[fs]:
        parts.append(blocks[b])
        cols += (["dft__%s" % c for c in dcols] if b == "DFT" else names[b])
    X = np.hstack(parts)[ok]
    y = df.y.to_numpy(float)[ok]
    smi = [s for s, k in zip(list(df.smiles), ok) if k]
    from sklearn.model_selection import train_test_split
    idx = np.arange(len(y))
    itr, ite = train_test_split(idx, test_size=test_size, random_state=seed)
    Xtr, Xte, keep = BM.clean(X[itr], X[ite])
    cols = [c for c, k in zip(cols, keep) if k]
    meta = dict(split_origin="search27 pooled random %d/%d, split seed %d "
                             "(shipped split was: %s)"
                             % (round(100 * (1 - test_size)),
                                round(100 * test_size), seed, origin),
                n_feats=Xtr.shape[1])
    return (Xtr, Xte, y[itr], y[ite], [smi[i] for i in itr],
            [smi[i] for i in ite], cols, meta)


def stack_weights(Xtr, ytr, seed=0, folds=3, budget="screen", names=None):
    """NNLS stack weights from an out-of-fold pass over the TRAINING rows only.

    Separated from stack() so a caller that has already fitted the members on
    the full training set does not fit them a second time. Returns
    (weights dict, per-member OOF rmse, blend OOF rmse).
    """
    from scipy.optimize import nnls
    z0 = zoo(len(ytr), seed=seed, budget=budget)
    names = [n for n in (names or list(z0)) if n in z0]
    n = len(ytr)
    folds = max(2, min(folds, n // 20)) if n >= 60 else 2
    oof = np.zeros((n, len(names)))
    for tr, va in KFold(n_splits=folds, shuffle=True, random_state=seed).split(Xtr):
        zz = zoo(len(tr), seed=seed, budget=budget)
        for j, nm in enumerate(names):
            try:
                oof[va, j] = fit_predict(nm, zz[nm], Xtr[tr], ytr[tr], Xtr[va], seed)
            except Exception:
                oof[va, j] = ytr[tr].mean()
    w, _ = nnls(oof, ytr)
    w = np.ones(len(names)) / len(names) if w.sum() <= 1e-9 else w / w.sum()
    oof_rmse = {nm: float(np.sqrt(((oof[:, j] - ytr) ** 2).mean()))
                for j, nm in enumerate(names)}
    return (dict(zip(names, [float(x) for x in w])), oof_rmse,
            float(np.sqrt(((oof @ w - ytr) ** 2).mean())))


# The four members of the search-27 stack, in both stages: one linear, one
# bagged, two boosted. The whole zoo would cost four times as much for a blend
# whose NNLS weights put almost nothing on the rest.
STACK_MEMBERS = ("ridge", "et", "hgb", "xgb")

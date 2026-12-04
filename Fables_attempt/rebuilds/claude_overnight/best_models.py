"""Claude overnight 2026-12-03: best-effort open-source model per endpoint.

Independent of Nate's DFT ML features by design -- the point is a clean
open-source-only ceiling to compare his DFT-feature arms against.

CPU ONLY. Never imports torch, never touches the GPU. The round-25 GNN campaign
is running on the card concurrently and must not be disturbed.

Scored with lib.evaluate.three_tier so numbers are directly comparable to
every other CSV in results/: all / fluorinated / non-fluorinated / run>=4 PFAS.
"""
import os, sys, json, time, argparse, warnings

_THREADS = int(os.environ.get("CLAUDE_THREADS", "6"))
os.environ.setdefault("OMP_NUM_THREADS", str(_THREADS))
os.environ.setdefault("MKL_NUM_THREADS", str(_THREADS))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(_THREADS))

os.environ.setdefault("PFAS_MODELS", r"C:\Users\nateb\Documents\ML\ML_Models")
os.environ.setdefault("OPERA_DIR", r"C:\Users\nateb\Documents\ML\Fables_attempt\stage\opera")
os.environ.setdefault("FANG_DIR", r"C:\Users\nateb\Documents\ML\Fables_attempt\stage\adme")
_ED = r"C:\Users\nateb\Documents\ML\Fables_attempt\endpoint_data"
os.environ.setdefault("NICEATM_DIR", os.path.join(_ED, "T1_bio_acute_oral_LD50", "data"))
os.environ.setdefault("THYROID_DIR", os.path.join(_ED, "T1_bio_thyroid_in_vitro", "data"))
os.environ.setdefault("HODNE_DIR", os.path.join(_ED, "T1_env_radiative_efficiency_GWP", "data"))

ROOT = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
sys.path.insert(0, ROOT)
HERE = os.path.join(ROOT, "claude_overnight")
OUT = os.path.join(HERE, "results")
FCACHE = os.path.join(HERE, "featcache")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FCACHE, exist_ok=True)

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors, MACCSkeys, Crippen
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")

from lib.endpoints import ENDPOINTS
from lib import datasets
from lib.evaluate import three_tier, longest_pf_run, n_fluorine

# ----------------------------------------------------------------- featurisers

_DESC = [(n, f) for n, f in Descriptors.descList]
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048,
                                                    countSimulation=False)
_MORGAN3 = rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=1024,
                                                     countSimulation=False)


def fluorine_block(m, smi):
    """Fluorine-aware engineered features. This is the one place I am deliberately
    adding domain knowledge, because the target is fluorinated chemistry."""
    nF = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 9)
    nC = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 6)
    heavy = m.GetNumHeavyAtoms() or 1
    nCF3 = len(m.GetSubstructMatches(Chem.MolFromSmarts("[CX4](F)(F)F")))
    nCF2 = len(m.GetSubstructMatches(Chem.MolFromSmarts("[CX4](F)(F)")))
    nCF = len(m.GetSubstructMatches(Chem.MolFromSmarts("[CX4]F")))
    nSO3 = len(m.GetSubstructMatches(Chem.MolFromSmarts("S(=O)(=O)[OX2H1,OX1-]")))
    nCOOH = len(m.GetSubstructMatches(Chem.MolFromSmarts("C(=O)[OX2H1,OX1-]")))
    nEther = len(m.GetSubstructMatches(Chem.MolFromSmarts("[CX4][OX2][CX4]")))
    run = longest_pf_run(smi)
    return [nF, nF / heavy, nF / max(nC, 1), nCF3, nCF2, nCF, nSO3, nCOOH,
            nEther, run, float(run >= 4), float(run >= 6), float(nF > 0),
            nF - 2 * nCF2 - 3 * nCF3]


FLUOR_NAMES = ["nF", "fracF_heavy", "F_per_C", "nCF3", "nCF2", "nCF", "nSO3H",
               "nCOOH", "nEtherCC", "pf_run", "is_run4", "is_run6", "has_F",
               "F_unaccounted"]


def featurise_one(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    row = []
    for _, f in _DESC:
        try:
            v = f(m)
        except Exception:
            v = np.nan
        row.append(v)
    row += fluorine_block(m, smi)
    row += list(MACCSkeys.GenMACCSKeys(m))
    row += list(_MORGAN.GetFingerprintAsNumPy(m))
    row += list(_MORGAN3.GetFingerprintAsNumPy(m))
    return row


def feature_names():
    return ([n for n, _ in _DESC] + FLUOR_NAMES
            + [f"maccs_{i}" for i in range(167)]
            + [f"mg2_{i}" for i in range(2048)]
            + [f"mg3_{i}" for i in range(1024)])


def build_matrix(smiles, tag):
    """Featurise with a disk cache keyed on endpoint tag + row count."""
    cp = os.path.join(FCACHE, f"{tag}_{len(smiles)}.npz")
    if os.path.exists(cp):
        z = np.load(cp, allow_pickle=True)
        return z["X"], z["ok"]
    rows, ok = [], []
    for s in smiles:
        r = featurise_one(s)
        ok.append(r is not None)
        rows.append(r if r is not None else [])
    width = max((len(r) for r in rows if r), default=0)
    X = np.full((len(rows), width), np.nan, dtype=np.float32)
    for i, r in enumerate(rows):
        if r:
            X[i, :len(r)] = np.asarray(r, dtype=np.float32)
    ok = np.asarray(ok)
    np.savez_compressed(cp, X=X, ok=ok)
    return X, ok


def clean(Xtr, Xte):
    """Impute, drop zero-variance and non-finite columns. Fit on train only."""
    Xtr = np.asarray(Xtr, dtype=np.float64).copy()
    Xte = np.asarray(Xte, dtype=np.float64).copy()
    Xtr[~np.isfinite(Xtr)] = np.nan
    Xte[~np.isfinite(Xte)] = np.nan
    med = np.nanmedian(Xtr, axis=0)
    med[~np.isfinite(med)] = 0.0
    for X in (Xtr, Xte):
        idx = np.where(~np.isfinite(X))
        X[idx] = np.take(med, idx[1])
    keep = Xtr.std(axis=0) > 1e-12
    return Xtr[:, keep], Xte[:, keep], keep


# --------------------------------------------------------------------- models

from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              HistGradientBoostingRegressor)
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import xgboost as xgb


def model_zoo(n_train, seed=0):
    """Hyperparameters scaled to dataset size. Kept deliberately modest: the goal
    is a credible ceiling, not a Kaggle-grade tuning exercise."""
    small = n_train < 400
    nest = 400 if small else 800
    zoo = {
        "ridge": make_pipeline(StandardScaler(),
                               RidgeCV(alphas=np.logspace(-3, 4, 40))),
        "rf": RandomForestRegressor(n_estimators=nest, min_samples_leaf=1,
                                    max_features=0.3, n_jobs=_THREADS,
                                    random_state=seed),
        "et": ExtraTreesRegressor(n_estimators=nest, min_samples_leaf=1,
                                  max_features=0.5, n_jobs=_THREADS,
                                  random_state=seed),
        "hgb": HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.05,
            max_leaf_nodes=31 if not small else 15,
            min_samples_leaf=5, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=40, random_state=seed),
        "xgb": xgb.XGBRegressor(
            n_estimators=1500, learning_rate=0.03,
            max_depth=6 if not small else 4, subsample=0.8,
            colsample_bytree=0.5, min_child_weight=3,
            reg_lambda=2.0, tree_method="hist", device="cpu",
            n_jobs=_THREADS, random_state=seed,
            early_stopping_rounds=60, eval_metric="rmse"),
    }
    if n_train <= 3000:
        zoo["svr"] = make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.05,
                                                         gamma="scale"))
    return zoo


def _clip(p, ytr):
    """Clip predictions to a generous envelope around the training range.

    Needed because RidgeCV on these wide sparse matrices extrapolates wildly on
    a handful of test molecules -- measured: it drove the fraction_unbound
    all-tier blend to RMSE 417.97 and the vapour_pressure blend to 156.58
    against target scales of 0.49 and 0.91. The per-model metrics were fine;
    only the blend was contaminated, via a non-zero nnls weight on ridge.
    Trees are unaffected by this clip (they cannot extrapolate anyway).
    """
    lo, hi = ytr.min(), ytr.max()
    pad = 2.0 * (ytr.std() if ytr.std() > 0 else 1.0)
    return np.clip(np.asarray(p, float), lo - pad, hi + pad)


def fit_predict(name, mdl, Xtr, ytr, Xte, seed=0):
    """Fit one model, return test predictions. Handles the early-stopping models."""
    if name == "xgb":
        n = len(ytr)
        cut = max(int(n * 0.85), n - 400) if n > 60 else n
        idx = np.random.RandomState(seed).permutation(n)
        tr, va = idx[:cut], idx[cut:]
        if len(va) < 10:
            mdl = xgb.XGBRegressor(**{**mdl.get_params(),
                                      "early_stopping_rounds": None,
                                      "n_estimators": 600})
            mdl.fit(Xtr, ytr, verbose=False)
        else:
            mdl.fit(Xtr[tr], ytr[tr], eval_set=[(Xtr[va], ytr[va])], verbose=False)
        return _clip(mdl.predict(Xte), ytr)
    mdl.fit(Xtr, ytr)
    return _clip(mdl.predict(Xte), ytr)


def oof_blend(zoo, Xtr, ytr, Xte, folds=5, seed=0, groups=None):
    """OOF predictions -> non-negative least-squares blend over model outputs.

    If `groups` is given (endpoints whose test split is leave-family-out), the
    OOF folds are GROUPED too. Otherwise the blend is tuned on an interpolation
    task and then applied to an extrapolation task, which mis-weights it --
    measured on radiative_efficiency, where random-fold weighting produced a
    blend (0.150 fluorinated RMSE) worse than its own best member (0.138).
    """
    names = list(zoo)
    n = len(ytr)
    folds = max(2, min(folds, n // 20)) if n >= 60 else 2
    if groups is not None and pd.Series(groups).nunique() >= folds:
        from sklearn.model_selection import GroupKFold
        splitter = GroupKFold(n_splits=folds).split(Xtr, ytr, groups=groups)
    else:
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed).split(Xtr)
    oof = np.zeros((n, len(names)))
    for tr, va in splitter:
        for j, nm in enumerate(names):
            z = model_zoo(len(tr), seed=seed)[nm]
            try:
                oof[va, j] = fit_predict(nm, z, Xtr[tr], ytr[tr], Xtr[va], seed)
            except Exception:
                oof[va, j] = ytr[tr].mean()
    full = {}
    for nm in names:
        z = model_zoo(n, seed=seed)[nm]
        try:
            full[nm] = fit_predict(nm, z, Xtr, ytr, Xte, seed)
        except Exception as e:
            print(f"    [{nm}] failed on full fit: {e}", flush=True)
            full[nm] = np.full(len(Xte), ytr.mean())
    # non-negative least squares on OOF, then renormalise
    from scipy.optimize import nnls
    w, _ = nnls(oof, ytr)
    if w.sum() <= 1e-9:
        w = np.ones(len(names)) / len(names)
    else:
        w = w / w.sum()
    P = np.column_stack([full[nm] for nm in names])
    oof_rmse = {nm: float(np.sqrt(((oof[:, j] - ytr) ** 2).mean()))
                for j, nm in enumerate(names)}
    blend_oof = float(np.sqrt(((oof @ w - ytr) ** 2).mean()))
    return P @ w, full, dict(zip(names, w.round(4))), oof_rmse, blend_oof


# ----------------------------------------------------------------------- main

def ensure_split(df):
    """Replicate the project's split logic exactly, so these numbers sit beside
    the GNN numbers. Same as gnn_run: shipped split if present, else
    leave-family-out (GroupShuffleSplit 0.25, seed 0) when a usable family
    column exists, else random 75/25 seed 0."""
    split_origin = "shipped"
    if (df.split == "train").sum() == 0:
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
        print(f"    NO SHIPPED SPLIT -> {split_origin}", flush=True)
    return df, split_origin


def run_endpoint(key, spec, seed=0):
    t0 = time.time()
    df = datasets.load(key, spec)
    ycol = "y" if "y" in df.columns else df.columns[1]
    df = df[df[ycol].notna() & df["smiles"].notna()].copy()
    df, split_origin = ensure_split(df)
    tr = df[df["split"] == "train"]
    te = df[df["split"] == "test"]
    if len(te) < 5 or len(tr) < 30:
        print(f"  {key}: too small (train={len(tr)} test={len(te)}), skipped")
        return None
    Xtr_raw, ok_tr = build_matrix(tr["smiles"].tolist(), f"{key}_train")
    Xte_raw, ok_te = build_matrix(te["smiles"].tolist(), f"{key}_test")
    tr = tr[ok_tr]; te = te[ok_te]
    Xtr_raw = Xtr_raw[ok_tr]; Xte_raw = Xte_raw[ok_te]
    Xtr, Xte, _ = clean(Xtr_raw, Xte_raw)
    ytr = tr[ycol].to_numpy(float)
    yte = te[ycol].to_numpy(float)
    print(f"  {key}: train={len(ytr)} test={len(yte)} feats={Xtr.shape[1]}", flush=True)

    groups = (tr["family"].to_numpy()
              if ("family" in tr.columns and "leave-family-out" in split_origin)
              else None)
    zoo = model_zoo(len(ytr), seed=seed)
    blend, full, w, oof_rmse, blend_oof = oof_blend(zoo, Xtr, ytr, Xte,
                                                    seed=seed, groups=groups)
    print(f"    oof rmse: " + "  ".join(f"{k}={v:.4f}" for k, v in oof_rmse.items())
          + f"  | blend={blend_oof:.4f}", flush=True)
    print(f"    weights: {w}", flush=True)

    frames = []
    for nm, p in full.items():
        frames.append(three_tier(yte, p, te["smiles"].tolist(), label=f"claude_{nm}"))
    frames.append(three_tier(yte, blend, te["smiles"].tolist(), label="claude_blend"))
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "endpoint", key)
    out["unit"] = spec.get("unit")
    out["split_origin"] = split_origin
    out["blend_weights"] = json.dumps(w)
    out["secs"] = round(time.time() - t0, 1)
    out.to_csv(os.path.join(OUT, f"{key}_claude.csv"), index=False)
    print(f"    wrote {key}_claude.csv  ({time.time()-t0:.0f}s)", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("endpoints", nargs="*", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    keys = a.endpoints if a.endpoints else list(ENDPOINTS)
    alls = []
    for k in keys:
        if k not in ENDPOINTS:
            print(f"  unknown endpoint {k}"); continue
        try:
            r = run_endpoint(k, ENDPOINTS[k], seed=a.seed)
            if r is not None:
                alls.append(r)
        except NotImplementedError as e:
            print(f"  {k}: DATA NOT AVAILABLE -- {str(e)[:120]}", flush=True)
        except Exception as e:
            import traceback
            print(f"  {k}: ERROR {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
    if alls:
        allr = pd.concat(alls, ignore_index=True)
        allr.to_csv(os.path.join(OUT, "CLAUDE_ALL.csv"), index=False)
        print(f"\nwrote CLAUDE_ALL.csv  ({len(allr)} rows)")


if __name__ == "__main__":
    main()

"""
lib_repeated_holdout.py
Shared scoring machinery for the improve/ scripts.

ONE rule, and it is the whole point of this module: a candidate is scored by the
MEAN over SEVERAL repeated grouped holdouts, never by CV MAE on a single dev split.
The documented failure in section 5b was selecting hyperparameters on one dev split;
this module makes the five-seed mean the only thing you can select on.

Grouping is always on InChIKey, so a molecule never spans train and holdout.
Descriptor imputation is per-split, from dev medians only.
"""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor

HOLDOUT_FRAC = 0.15
SEEDS_SELECT = [42, 43, 44, 45, 46]   # the seeds section 5b used
SEEDS_CHECK = [47, 48, 49, 50, 51]    # held back: never selected on

FIXED_XGB_PARAMS = dict(n_estimators=600, max_depth=6, learning_rate=0.05,
                        subsample=0.85, colsample_bytree=0.7, min_child_weight=2,
                        reg_alpha=0.1, reg_lambda=2.0)


def split_for_seed(y, groups, seed, holdout_frac=HOLDOUT_FRAC):
    gss = GroupShuffleSplit(n_splits=1, test_size=holdout_frac, random_state=seed)
    dev, hold = next(gss.split(np.zeros(len(y)), y, groups=groups))
    assert not (set(groups[dev]) & set(groups[hold])), "molecule in both dev and holdout"
    return dev, hold


def impute_from_dev(X, dev_idx, first_desc_col):
    """Fill non-finite descriptor entries with DEV-row medians only. Returns a copy."""
    X = X.copy()
    if first_desc_col >= X.shape[1]:
        return X
    med = np.nanmedian(X[dev_idx, first_desc_col:], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    block = X[:, first_desc_col:]
    bad = ~np.isfinite(block)
    if bad.any():
        block[bad] = np.take(med, np.where(bad)[1])
        X[:, first_desc_col:] = block
    return X


def score_params(X, y, groups, params, seeds, n_cat, charge=None,
                 sample_weight_fn=None, random_state=42, extra_fit_kw=None):
    """Fit one XGBRegressor per seed on that seed's dev rows, score its holdout.

    Returns dict with per-seed lists and mean/sd of MAE, RMSE, R2 -- plus per-charge
    class MAE when `charge` is given. `sample_weight_fn(y_dev, charge_dev)` lets a
    caller try class-weighted training without changing anything else.
    """
    maes, rmses, r2s = [], [], []
    by_class = {}
    for seed in seeds:
        dev, hold = split_for_seed(y, groups, seed)
        Xi = impute_from_dev(X, dev, n_cat)
        model = XGBRegressor(**params, eval_metric="mae", random_state=random_state,
                             n_jobs=-1, verbosity=0, tree_method="hist", device="cpu")
        fit_kw = dict(extra_fit_kw or {})
        if sample_weight_fn is not None:
            fit_kw["sample_weight"] = sample_weight_fn(
                y[dev], None if charge is None else charge[dev])
        model.fit(Xi[dev], y[dev], **fit_kw)
        pred = model.predict(Xi[hold])
        maes.append(mean_absolute_error(y[hold], pred))
        rmses.append(float(np.sqrt(mean_squared_error(y[hold], pred))))
        r2s.append(r2_score(y[hold], pred))
        if charge is not None:
            for cls in np.unique(charge):
                sel = charge[hold] == cls
                if sel.sum() >= 3:
                    by_class.setdefault(cls, {"mae": [], "r2": [], "n": []})
                    by_class[cls]["mae"].append(mean_absolute_error(y[hold][sel], pred[sel]))
                    by_class[cls]["r2"].append(r2_score(y[hold][sel], pred[sel]))
                    by_class[cls]["n"].append(int(sel.sum()))
    out = {
        "seeds": list(seeds),
        "mae_per_seed": [float(v) for v in maes],
        "rmse_per_seed": rmses,
        "r2_per_seed": [float(v) for v in r2s],
        "mae_mean": float(np.mean(maes)), "mae_sd": float(np.std(maes, ddof=1)),
        "rmse_mean": float(np.mean(rmses)), "rmse_sd": float(np.std(rmses, ddof=1)),
        "r2_mean": float(np.mean(r2s)), "r2_sd": float(np.std(r2s, ddof=1)),
    }
    if by_class:
        out["by_class"] = {
            str(k): {"mae_mean": float(np.mean(v["mae"])),
                     "mae_sd": float(np.std(v["mae"], ddof=1)),
                     "r2_mean": float(np.mean(v["r2"])),
                     "r2_sd": float(np.std(v["r2"], ddof=1)),
                     "n_mean": float(np.mean(v["n"]))}
            for k, v in by_class.items()}
    return out


def fmt(res, label=""):
    s = (f"{label:<34s} MAE {res['mae_mean']:.4f} +/- {res['mae_sd']:.4f}   "
         f"RMSE {res['rmse_mean']:.4f} +/- {res['rmse_sd']:.4f}   "
         f"R2 {res['r2_mean']:.4f} +/- {res['r2_sd']:.4f}")
    if "by_class" in res:
        parts = [f"{k} MAE {v['mae_mean']:.4f}+/-{v['mae_sd']:.4f} R2 {v['r2_mean']:.3f}"
                 for k, v in sorted(res["by_class"].items())]
        s += "\n" + " " * 34 + " | ".join(parts)
    return s

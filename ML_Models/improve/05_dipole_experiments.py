"""
05_dipole_experiments.py
TASK 3 -- improve dipole_moment: the whole model, and the anionic subset in
particular (deployed holdout: overall MAE ~0.93 D, Anionic MAE 1.50 D / R2 0.886).

Judged by MAE against where the data lives, dipole is the second-weakest of the six
(MAE 1.21 D on an IQR of 6.17 -> 0.20), so this is not only an anion problem. But the
anions are the worse half: their dipoles average 3.6x a neutral's and spread 3x as
wide, so a single squared-error fit on the pooled data spends its capacity there.

ALREADY SETTLED IN 5c -- not redone here:
  * full RDKit 2D descriptors help (MAE 1.164 -> 1.030 D)
  * ONE JOINT model with charge_class as a feature beats one model per charge class
    (1.081 vs 1.123 without descriptors; 0.987 vs 0.983 with them -- a wash)
  * splitting by solvent is worse
  * the real interval defect was a pooled q90 covering 82% of anions; per-class
    conformal quantiles fixed it with no change to the predictions
  * 35 Optuna trials scored on ONE dev split lost to FIXED_XGB_PARAMS

WHAT IS NEW HERE (none of it tested in 5c):
  A  class-weighted training -- sample_weight on anionic rows, several weights
  B  charge x descriptor interaction block (descriptors * anionic indicator)
  C  log1p target, to stop the 48 D anions dominating a squared-error fit
  D  B+C combined, and class weights on top of the best of A-C
  E  hyperparameters retuned with the FIVE-SEED mean as the objective (5c's failed
     study used single-split CV MAE, so this is a different experiment)

Every number is the mean +/- sd over five repeated 15% grouped holdouts
(GroupShuffleSplit, seeds 42-46, grouped on InChIKey). Seeds 47-51 are held back and
never selected on, so a gain that only shows up on 42-46 can be caught.

No deployed file is touched. Output: improve/_out/05_dipole_experiments.txt / .json
"""
import json
import os
import sys
import time

import numpy as np
import optuna
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_repeated_holdout import (FIXED_XGB_PARAMS, SEEDS_CHECK, SEEDS_SELECT,  # noqa: E402
                                  impute_from_dev, split_for_seed)

optuna.logging.set_verbosity(optuna.logging.WARNING)
OUT_DIR = os.path.join(HERE, "_out")
CACHE = os.path.join(HERE, "_cache")
os.makedirs(OUT_DIR, exist_ok=True)

N_TRIALS = int(os.environ.get("N_TRIALS_DIP", "30"))
RUN_OPTUNA = os.environ.get("RUN_OPTUNA_DIP", "1") == "1"

d = np.load(os.path.join(CACHE, "dipole_5c.npz"), allow_pickle=True)
X0, y0 = d["X"], d["y"]
groups, charge, solvent = d["groups"].astype(str), d["charge"].astype(str), d["solvent"].astype(str)
meta = json.load(open(os.path.join(CACHE, "dipole_5c_meta.json")))
N_CAT = meta["n_cat"]

REPORT = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    REPORT.append(line)


ANION = (charge == "Anionic")


def add_interaction(X):
    """Descriptor block repeated, zeroed on neutral rows. Gives the trees a split
    that is explicitly 'this descriptor, but only for anions' instead of having to
    reconstruct it from the one-hot bit at every node."""
    desc = X[:, N_CAT:]
    inter = desc * ANION[:, None]
    return np.hstack([X, inter])


def evaluate(params, seeds, X=None, log_target=False, anion_weight=1.0,
             n_cat=None, label=""):
    """Five (or more) repeated grouped holdouts. Returns means, sds, per-seed values
    and per-charge-class MAE/R2. Scoring is ALWAYS on the original D scale, so a
    log-target model is directly comparable with the others."""
    X = X0 if X is None else X
    n_cat = N_CAT if n_cat is None else n_cat
    maes, rmses, r2s = [], [], []
    cls = {c: {"mae": [], "r2": [], "n": []} for c in np.unique(charge)}
    solv_mae = {s: [] for s in np.unique(solvent)}
    for seed in seeds:
        dev, hold = split_for_seed(y0, groups, seed)
        Xi = impute_from_dev(X, dev, n_cat)
        y_fit = np.log1p(y0[dev]) if log_target else y0[dev]
        w = np.where(ANION[dev], anion_weight, 1.0) if anion_weight != 1.0 else None
        model = XGBRegressor(**params, eval_metric="mae", random_state=42, n_jobs=-1,
                             verbosity=0, tree_method="hist", device="cpu")
        model.fit(Xi[dev], y_fit, sample_weight=w)
        pred = model.predict(Xi[hold])
        if log_target:
            pred = np.expm1(pred)
        pred = np.clip(pred, 0.0, None)          # a dipole magnitude cannot be negative
        maes.append(mean_absolute_error(y0[hold], pred))
        rmses.append(float(np.sqrt(mean_squared_error(y0[hold], pred))))
        r2s.append(r2_score(y0[hold], pred))
        for c in cls:
            sel = charge[hold] == c
            if sel.sum() >= 3:
                cls[c]["mae"].append(mean_absolute_error(y0[hold][sel], pred[sel]))
                cls[c]["r2"].append(r2_score(y0[hold][sel], pred[sel]))
                cls[c]["n"].append(int(sel.sum()))
        for s in solv_mae:
            sel = solvent[hold] == s
            if sel.sum() >= 3:
                solv_mae[s].append(mean_absolute_error(y0[hold][sel], pred[sel]))
    res = {
        "label": label, "seeds": list(seeds),
        "mae_per_seed": [float(v) for v in maes],
        "mae_mean": float(np.mean(maes)), "mae_sd": float(np.std(maes, ddof=1)),
        "rmse_mean": float(np.mean(rmses)), "rmse_sd": float(np.std(rmses, ddof=1)),
        "r2_mean": float(np.mean(r2s)), "r2_sd": float(np.std(r2s, ddof=1)),
        "by_class": {c: {"mae_mean": float(np.mean(v["mae"])),
                         "mae_sd": float(np.std(v["mae"], ddof=1)),
                         "r2_mean": float(np.mean(v["r2"])),
                         "n_mean": float(np.mean(v["n"]))}
                     for c, v in cls.items() if v["mae"]},
        "by_solvent": {s: float(np.mean(v)) for s, v in solv_mae.items() if v},
    }
    return res


def line(res):
    s = (f"{res['label']:<40s} MAE {res['mae_mean']:.4f} +/- {res['mae_sd']:.4f}   "
         f"RMSE {res['rmse_mean']:.3f} +/- {res['rmse_sd']:.3f}   "
         f"R2 {res['r2_mean']:.4f} +/- {res['r2_sd']:.4f}")
    bc = res["by_class"]
    if bc:
        s += "\n" + " " * 40 + " | ".join(
            f"{c} MAE {v['mae_mean']:.4f}+/-{v['mae_sd']:.4f} R2 {v['r2_mean']:.3f} (n~{v['n_mean']:.0f})"
            for c, v in sorted(bc.items()))
    return s


t0 = time.time()
say(f"X {X0.shape}  N_CAT {N_CAT}  rows {len(y0):,}  molecules {len(np.unique(groups))}")
say(f"rows by charge class: " + str({c: int((charge == c).sum()) for c in np.unique(charge)}))
say(f"selection seeds {SEEDS_SELECT}   held-back check seeds {SEEDS_CHECK}")
say("")

Xi_inter = add_interaction(X0)
N_CAT_INTER = N_CAT   # the interaction block sits after the descriptors; both get imputed

results = {}

say("=" * 110)
say("SELECTION SEEDS 42-46")
say("=" * 110)

variants = [
    ("baseline: 5c config, FIXED params", dict()),
    ("A1 class weight anion x1.5", dict(anion_weight=1.5)),
    ("A2 class weight anion x2.13 (inv freq)", dict(anion_weight=2.13)),
    ("A3 class weight anion x3.0", dict(anion_weight=3.0)),
    ("B  charge x descriptor interaction", dict(X=Xi_inter)),
    ("C  log1p target", dict(log_target=True)),
    ("D1 log1p + interaction", dict(X=Xi_inter, log_target=True)),
    ("D2 log1p + anion x2.13", dict(log_target=True, anion_weight=2.13)),
]
for label, kw in variants:
    r = evaluate(FIXED_XGB_PARAMS, SEEDS_SELECT, label=label, **kw)
    results[label] = r
    say(line(r))
say(f"\n({time.time() - t0:.0f}s so far)")

# ---------------------------------------------------------------- E: retune, 5-seed objective
best_params = dict(FIXED_XGB_PARAMS)
if RUN_OPTUNA:
    say("")
    say("=" * 110)
    say(f"E  retune on the FIVE-SEED mean ({N_TRIALS} trials) -- 5c's study used "
        f"single-split CV MAE and lost")
    say("=" * 110)
    trial_log = []

    def objective(trial):
        params = {
            "n_estimators":     trial.suggest_int("n_estimators", 200, 1200),
            "max_depth":        trial.suggest_int("max_depth", 3, 10),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "gamma":            trial.suggest_float("gamma", 0.0, 0.3),
            "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 0.5),
            "reg_lambda":       trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
        }
        r = evaluate(params, SEEDS_SELECT, label=f"trial {trial.number}")
        trial_log.append({"number": trial.number, "params": params,
                          "mae_mean": r["mae_mean"], "mae_sd": r["mae_sd"]})
        if trial.number % 5 == 0:
            print(f"  trial {trial.number:>3d}  5-seed MAE {r['mae_mean']:.4f} "
                  f"+/- {r['mae_sd']:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        return r["mae_mean"]

    study = optuna.create_study(
        direction="minimize", study_name="dipole_v4_repeated_holdout",
        storage=f"sqlite:///{os.path.join(CACHE, 'dipole_v4_repeated_holdout.db')}",
        load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    best_params = dict(study.best_params)
    say(f"best 5-seed objective {study.best_value:.4f}")
    say(f"best params {json.dumps(best_params)}")
    r = evaluate(best_params, SEEDS_SELECT, label="E  retuned (5-seed objective)")
    results["E  retuned (5-seed objective)"] = r
    say(line(r))
    results["_optuna_trials"] = trial_log

# ---------------------------------------------------------------- held-back check
say("")
say("=" * 110)
say("HELD-BACK CHECK SEEDS 47-51 -- baseline vs every variant that looked better")
say("=" * 110)
base_sel = results["baseline: 5c config, FIXED params"]
to_check = [("baseline: 5c config, FIXED params", dict(), FIXED_XGB_PARAMS)]
for label, kw in variants[1:]:
    if results[label]["mae_mean"] < base_sel["mae_mean"] or \
       results[label]["by_class"].get("Anionic", {}).get("mae_mean", 9e9) < \
       base_sel["by_class"]["Anionic"]["mae_mean"]:
        to_check.append((label, kw, FIXED_XGB_PARAMS))
if RUN_OPTUNA and results.get("E  retuned (5-seed objective)", {}).get("mae_mean", 9e9) \
        < base_sel["mae_mean"]:
    to_check.append(("E  retuned (5-seed objective)", dict(), best_params))

check = {}
for label, kw, params in to_check:
    r = evaluate(params, SEEDS_CHECK, label=label + "  [check]", **kw)
    check[label] = r
    say(line(r))

# ---------------------------------------------------------------- verdict
say("")
say("=" * 110)
say("VERDICT")
say("=" * 110)
b = base_sel
say(f"baseline [select]: overall MAE {b['mae_mean']:.4f} +/- {b['mae_sd']:.4f}, "
    f"Anionic {b['by_class']['Anionic']['mae_mean']:.4f} "
    f"+/- {b['by_class']['Anionic']['mae_sd']:.4f}")
say("")
say(f"{'variant':<42s} {'dMAE sel':>9s} {'spread':>8s} {'dAnion sel':>11s} "
    f"{'dMAE chk':>9s} {'inside noise?':>14s}")
for label in [v[0] for v in variants[1:]] + (
        ["E  retuned (5-seed objective)"] if RUN_OPTUNA else []):
    r = results.get(label)
    if r is None:
        continue
    dm = r["mae_mean"] - b["mae_mean"]
    da = r["by_class"]["Anionic"]["mae_mean"] - b["by_class"]["Anionic"]["mae_mean"]
    spread = max(b["mae_sd"], r["mae_sd"])
    dchk = (check[label]["mae_mean"] - check["baseline: 5c config, FIXED params"]["mae_mean"]
            if label in check else float("nan"))
    inside = "yes" if abs(dm) <= spread else "NO"
    say(f"{label:<42s} {dm:>+9.4f} {spread:>8.4f} {da:>+11.4f} {dchk:>+9.4f} {inside:>14s}")
say("")
say("A negative dMAE is an improvement. 'inside noise? yes' means the change is "
    "smaller than the split-to-split spread and is NOT a claimable win, whatever "
    "its sign. dMAE chk is the same comparison on the held-back seeds.")

results["_check"] = check
results["_meta"] = {"n_rows": int(len(y0)), "n_features": int(X0.shape[1]),
                    "seeds_select": SEEDS_SELECT, "seeds_check": SEEDS_CHECK,
                    "best_params": best_params}
json.dump(results, open(os.path.join(OUT_DIR, "05_dipole_experiments.json"), "w"), indent=2)
open(os.path.join(OUT_DIR, "05_dipole_experiments.txt"), "w", encoding="utf-8").write(
    "\n".join(REPORT))
print("\ndone in", round(time.time() - t0), "s")

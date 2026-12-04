"""
03_reduction_tune.py
TASK 2 -- tune reduction_potential the correct way.

The documented 5b failure was selecting hyperparameters by 5-fold CV MAE on ONE dev
split: the winner (CV MAE 0.287) scored 0.263 holdout against 0.257 for
FIXED_XGB_PARAMS. So here the objective IS the five-seed repeated grouped holdout
mean, which is also the number we report.

Features: the settled 5b winner (fingerprint + charge + full RDKit 2D, 186 cols).
The feature question is CLOSED and this script does not touch it.

Honest-selection guard: seeds 42-46 are used for SELECTION (as briefed), and seeds
47-51 are held back and never selected on. Selecting on the same five holdouts we
report makes the reported mean optimistic, so the 47-51 numbers are what say whether
a gain is real rather than fitted to those five splits.

No deployed file is written. A winning parameter set is written only as JSON under a
new prefix; promotion is Nate's call.

Output: improve/_out/03_reduction_tune.txt / .json, and
        reduction_potential_v4_tuned_params.json (params only, no model file)
"""
import json
import os
import sys
import time

import numpy as np
import optuna

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_repeated_holdout import (FIXED_XGB_PARAMS, SEEDS_CHECK, SEEDS_SELECT,  # noqa: E402
                                  fmt, score_params)

optuna.logging.set_verbosity(optuna.logging.WARNING)

CACHE = os.path.join(HERE, "_cache")
OUT_DIR = os.path.join(HERE, "_out")
os.makedirs(OUT_DIR, exist_ok=True)

N_TRIALS = int(os.environ.get("N_TRIALS", "40"))

d = np.load(os.path.join(CACHE, "reduction_5b.npz"), allow_pickle=True)
X, y, groups, charge = d["X"], d["y"], d["groups"].astype(str), d["charge"].astype(str)
meta = json.load(open(os.path.join(CACHE, "reduction_5b_meta.json")))
N_CAT = meta["n_cat"]

REPORT = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    REPORT.append(line)


say(f"X {X.shape}  N_CAT {N_CAT}  molecules {len(np.unique(groups))}")
say(f"selection seeds {SEEDS_SELECT}   held-back check seeds {SEEDS_CHECK}")
say(f"optuna trials: {N_TRIALS}  (objective = mean holdout MAE over the selection seeds)")
say("")

t0 = time.time()
fixed_sel = score_params(X, y, groups, FIXED_XGB_PARAMS, SEEDS_SELECT, N_CAT, charge)
say(f"one 5-seed evaluation takes {time.time() - t0:.1f}s")
say(fmt(fixed_sel, "FIXED_XGB_PARAMS [select]"))
say("")

results = {"fixed_select": fixed_sel, "n_trials": N_TRIALS,
           "seeds_select": SEEDS_SELECT, "seeds_check": SEEDS_CHECK,
           "features": {"n_features": int(X.shape[1]), "n_cat": int(N_CAT),
                        "n_descriptors": len(meta["descriptor_cols"])}}

trial_log = []


def objective(trial):
    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 200, 1200),
        "max_depth":        trial.suggest_int("max_depth", 2, 9),
        "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma":            trial.suggest_float("gamma", 0.0, 0.3),
        "reg_alpha":        trial.suggest_float("reg_alpha", 0.0, 0.5),
        "reg_lambda":       trial.suggest_float("reg_lambda", 0.5, 20.0, log=True),
    }
    res = score_params(X, y, groups, params, SEEDS_SELECT, N_CAT)
    trial_log.append({"number": trial.number, "params": params,
                      "mae_mean": res["mae_mean"], "mae_sd": res["mae_sd"],
                      "r2_mean": res["r2_mean"]})
    if trial.number % 5 == 0:
        print(f"  trial {trial.number:>3d}  5-seed MAE {res['mae_mean']:.4f} "
              f"+/- {res['mae_sd']:.4f}  ({time.time() - t0:.0f}s elapsed)", flush=True)
    return res["mae_mean"]


study = optuna.create_study(
    direction="minimize",
    study_name="reduction_v4_repeated_holdout",
    storage=f"sqlite:///{os.path.join(CACHE, 'reduction_v4_repeated_holdout.db')}",
    load_if_exists=True,
    sampler=optuna.samplers.TPESampler(seed=42))
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

best = dict(study.best_params)
say("")
say(f"best 5-seed objective: {study.best_value:.4f}")
say(f"best params: {json.dumps(best)}")
say("")

# ---------------------------------------------------------------- head-to-head
say("=" * 100)
say("HEAD TO HEAD -- identical splits")
say("=" * 100)
best_sel = score_params(X, y, groups, best, SEEDS_SELECT, N_CAT, charge)
say(fmt(fixed_sel, "FIXED_XGB_PARAMS [select 42-46]"))
say(fmt(best_sel, "optuna winner    [select 42-46]"))
say("")
fixed_chk = score_params(X, y, groups, FIXED_XGB_PARAMS, SEEDS_CHECK, N_CAT, charge)
best_chk = score_params(X, y, groups, best, SEEDS_CHECK, N_CAT, charge)
say(fmt(fixed_chk, "FIXED_XGB_PARAMS [check 47-51]"))
say(fmt(best_chk, "optuna winner    [check 47-51]"))
say("")

say("per-seed holdout MAE (selection seeds):")
say(f"  {'seed':>6s} {'fixed':>9s} {'optuna':>9s} {'delta':>9s}")
for s, a, b in zip(SEEDS_SELECT, fixed_sel["mae_per_seed"], best_sel["mae_per_seed"]):
    say(f"  {s:>6d} {a:>9.4f} {b:>9.4f} {b - a:>+9.4f}")
say("per-seed holdout MAE (held-back check seeds):")
for s, a, b in zip(SEEDS_CHECK, fixed_chk["mae_per_seed"], best_chk["mae_per_seed"]):
    say(f"  {s:>6d} {a:>9.4f} {b:>9.4f} {b - a:>+9.4f}")
say("")

d_sel = best_sel["mae_mean"] - fixed_sel["mae_mean"]
d_chk = best_chk["mae_mean"] - fixed_chk["mae_mean"]
spread = max(fixed_sel["mae_sd"], best_sel["mae_sd"])
say(f"delta mean MAE, selection seeds : {d_sel:+.4f} V   (split-to-split sd {spread:.4f})")
say(f"delta mean MAE, check seeds     : {d_chk:+.4f} V   "
    f"(sd {max(fixed_chk['mae_sd'], best_chk['mae_sd']):.4f})")
say("")
if d_sel < 0 and abs(d_sel) > spread and d_chk < 0:
    say("VERDICT: tuned params beat fixed by more than the split-to-split spread on the "
        "selection seeds AND the gain reproduces on the held-back seeds.")
elif d_sel < 0 and abs(d_sel) <= spread:
    say("VERDICT: tuned params are nominally better but the gain is INSIDE the "
        "split-to-split spread. Not a win. FIXED_XGB_PARAMS stand.")
elif d_sel < 0 and d_chk >= 0:
    say("VERDICT: the gain on the selection seeds does NOT reproduce on the held-back "
        "seeds -- it was fitted to those five splits. FIXED_XGB_PARAMS stand.")
else:
    say("VERDICT: FIXED_XGB_PARAMS win outright. Retuning on repeated grouped holdouts "
        "does not improve this model either.")

results.update({"best_params": best, "best_select": best_sel, "best_check": best_chk,
                "fixed_check": fixed_chk, "delta_select": d_sel, "delta_check": d_chk,
                "trials": trial_log})
json.dump(results, open(os.path.join(OUT_DIR, "03_reduction_tune.json"), "w"), indent=2)
json.dump({"params": best, "selected_by": "mean holdout MAE over GroupShuffleSplit "
                                          "seeds 42-46, 15% grouped holdout",
           "mae_select_mean": best_sel["mae_mean"], "mae_select_sd": best_sel["mae_sd"],
           "mae_check_mean": best_chk["mae_mean"], "mae_check_sd": best_chk["mae_sd"],
           "fixed_mae_select_mean": fixed_sel["mae_mean"],
           "fixed_mae_check_mean": fixed_chk["mae_mean"],
           "note": "params only -- no model file written, nothing promoted"},
          open(os.path.join(os.path.dirname(HERE),
                            "reduction_potential_v4_tuned_params.json"), "w"), indent=2)
open(os.path.join(OUT_DIR, "03_reduction_tune.txt"), "w", encoding="utf-8").write(
    "\n".join(REPORT))
print("\ndone in", round(time.time() - t0), "s")

"""03_run_arms.py -- does the cheap 3D block buy anything?

Arms, on IDENTICAL grouped splits (GroupShuffleSplit on InChIKey, seeds 42-46 for
selection, 47-51 held back) and with the DEPLOYED hyperparameters untouched:

  baseline      the deployed configuration exactly, straight from improve/_cache
  +3D core      deployed + 11 shape/inertia terms
  +3D full      deployed + 912-column 3D block (core + AUTOCORR3D/RDF/MORSE/WHIM/GETAWAY)
  3D only core  fingerprint + categorical + 11 shape terms, NO 2D descriptors
  3D only full  fingerprint + categorical + 912-column 3D block, NO 2D descriptors

Nothing about features-vs-2D, hyperparameters or charge-class splitting is
re-litigated; those were settled in sections 5b/5c.

Writes _out/03_arms.txt and _out/03_arms.json
"""
import os, sys, json, time
import numpy as np
import pandas as pd

ML = r"C:\Users\nateb\Documents\ML"
sys.path.insert(0, os.path.join(ML, "ML_Models", "improve"))
from lib_repeated_holdout import (FIXED_XGB_PARAMS, SEEDS_SELECT, SEEDS_CHECK,
                                  score_params, split_for_seed, impute_from_dev, fmt)
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "_cache")
OUT = os.path.join(HERE, "_out")
OLD_CACHE = os.path.join(ML, "ML_Models", "improve", "_cache")
log = open(os.path.join(OUT, "03_arms.txt"), "w", encoding="utf-8")


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log.write(s + "\n")
    log.flush()


desc3d = pd.read_parquet(os.path.join(CACHE, "desc3d.parquet"))
# same hygiene the 2D pipeline applied: finite in >95% of rows, non-constant
fin = np.isfinite(desc3d.values.astype(float)).mean(axis=0)
sd = desc3d.std(axis=0, skipna=True).fillna(0.0).values
keep = (fin > 0.95) & (sd > 1e-8)
desc3d = desc3d.loc[:, keep]
CORE_COLS = [c for c in desc3d.columns if c.startswith("D3_")]
FULL_COLS = list(desc3d.columns)
p(f"3D block after hygiene filter: {len(FULL_COLS)} columns "
  f"(of {len(keep)}), of which core = {len(CORE_COLS)}")
p("core columns:", CORE_COLS)


def block_of(col):
    return col.split("_")[0] if not col.startswith("D3_") else "core"


def load(name, npz, rows_csv, target):
    z = np.load(os.path.join(OLD_CACHE, npz), allow_pickle=True)
    meta = json.load(open(os.path.join(OLD_CACHE, npz.replace(".npz", "_meta.json"))))
    rows = pd.read_csv(os.path.join(CACHE, rows_csv))
    X, y = z["X"].astype(float), z["y"].astype(float)
    assert len(rows) == len(y)
    assert np.allclose(rows[target].values.astype(float), y)
    assert (rows["Inchikey"].values.astype(str) == z["groups"].astype(str)).all()
    smi = rows["canonical_smiles"].values
    missing = [s for s in pd.unique(smi) if s not in desc3d.index]
    p(f"\n{name}: X {X.shape}  n_cat {meta['n_cat']}  "
      f"2D descriptors {X.shape[1]-meta['n_cat']}  rows without a conformer {len(missing)}")
    A = desc3d.reindex(smi)               # rows with no conformer stay NaN -> imputed
    return dict(name=name, X=X, y=y, groups=z["groups"].astype(str),
                charge=z["charge"].astype(str), n_cat=int(meta["n_cat"]),
                A=A, n2d=X.shape[1] - int(meta["n_cat"]))


def arms_for(d):
    X, n_cat = d["X"], d["n_cat"]
    core = d["A"][CORE_COLS].values.astype(float)
    full = d["A"][FULL_COLS].values.astype(float)
    cat = X[:, :n_cat]
    return {
        "baseline":      (X, n_cat),
        "+3D core":      (np.hstack([X, core]), n_cat),
        "+3D full":      (np.hstack([X, full]), n_cat),
        "3D only core":  (np.hstack([cat, core]), n_cat),
        "3D only full":  (np.hstack([cat, full]), n_cat),
    }


def col_labels(d, arm):
    n_cat, n2d = d["n_cat"], d["n2d"]
    cat = ["cat"] * n_cat
    two = ["2D"] * n2d
    if arm == "baseline":
        return cat + two
    if arm == "+3D core":
        return cat + two + [block_of(c) for c in CORE_COLS]
    if arm == "+3D full":
        return cat + two + [block_of(c) for c in FULL_COLS]
    if arm == "3D only core":
        return cat + [block_of(c) for c in CORE_COLS]
    return cat + [block_of(c) for c in FULL_COLS]


def importance_by_block(d, Xa, n_cat, labels, seed=42):
    dev, hold = split_for_seed(d["y"], d["groups"], seed)
    Xi = impute_from_dev(Xa, dev, n_cat)
    m = XGBRegressor(**FIXED_XGB_PARAMS, eval_metric="mae", random_state=42,
                     n_jobs=-1, verbosity=0, tree_method="hist", device="cpu")
    m.fit(Xi[dev], d["y"][dev])
    g = m.get_booster().get_score(importance_type="gain")
    tot = {}
    for k, v in g.items():
        j = int(k[1:])
        tot[labels[j]] = tot.get(labels[j], 0.0) + v
    s = sum(tot.values()) or 1.0
    return {k: v / s for k, v in sorted(tot.items(), key=lambda kv: -kv[1])}, g, labels


RESULTS = {}
DATASETS = [
    load("reduction", "reduction_5b.npz", "rows_reduction.csv",
         "reduction_potential_V_vs_SHE"),
    load("dipole", "dipole_5c.npz", "rows_dipole.csv", "dipole_moment_debye"),
]

for d in DATASETS:
    p("\n" + "=" * 100)
    p(f"{d['name'].upper()}  --  selection seeds {SEEDS_SELECT}")
    p("=" * 100)
    arms = arms_for(d)
    RESULTS[d["name"]] = {"select": {}, "check": {}, "importance": {}, "shapes": {}}
    for arm, (Xa, n_cat) in arms.items():
        t0 = time.perf_counter()
        r = score_params(Xa, d["y"], d["groups"], FIXED_XGB_PARAMS, SEEDS_SELECT,
                         n_cat, charge=d["charge"])
        p(fmt(r, arm) + f"   [{Xa.shape[1]} cols, {time.perf_counter()-t0:.1f}s]")
        RESULTS[d["name"]]["select"][arm] = r
        RESULTS[d["name"]]["shapes"][arm] = list(Xa.shape)

    base = RESULTS[d["name"]]["select"]["baseline"]
    p(f"\n  baseline MAE {base['mae_mean']:.4f} +/- {base['mae_sd']:.4f}   "
      f"(sd is the spread a gain has to beat)")
    for arm in arms:
        if arm == "baseline":
            continue
        r = RESULTS[d["name"]]["select"][arm]
        delta = r["mae_mean"] - base["mae_mean"]
        pooled = float(np.hypot(base["mae_sd"], r["mae_sd"]))
        # paired across seeds -- same splits, so the per-seed difference is the test
        dif = np.array(r["mae_per_seed"]) - np.array(base["mae_per_seed"])
        p(f"  {arm:<14s} delta {delta:+.4f}  paired mean {dif.mean():+.4f} "
          f"+/- {dif.std(ddof=1):.4f}  (wins {int((dif<0).sum())}/5 seeds)  "
          f"|delta| > pooled sd ({pooled:.4f}): {abs(delta) > pooled}")

    # which 3D columns get any gain at all, on seed 42 of the +3D full arm
    for arm in ["+3D core", "+3D full"]:
        Xa, n_cat = arms[arm]
        share, raw, labels = importance_by_block(d, Xa, n_cat, col_labels(d, arm))
        p(f"\n  gain share by block, {arm} (seed 42): "
          + "  ".join(f"{k} {100*v:.1f}%" for k, v in share.items()))
        RESULTS[d["name"]]["importance"][arm] = share
        if arm == "+3D full":
            # top individual 3D features by gain
            lab3 = {j: labels[j] for j in range(len(labels))
                    if labels[j] not in ("cat", "2D")}
            names = ([None] * (n_cat + d["n2d"])) + FULL_COLS
            top = sorted(((v, int(k[1:])) for k, v in raw.items()
                          if int(k[1:]) in lab3), reverse=True)[:15]
            p("  top 3D features by gain: "
              + ", ".join(f"{names[j]} {v:.0f}" for v, j in top))

# -------------------------------------------------------- held-back seeds 47-51
p("\n" + "=" * 100)
p(f"HELD-BACK SEEDS {SEEDS_CHECK} -- baseline vs the best-looking 3D arm, not selected on")
p("=" * 100)
for d in DATASETS:
    arms = arms_for(d)
    sel = RESULTS[d["name"]]["select"]
    cands = {k: v["mae_mean"] for k, v in sel.items() if k != "baseline"}
    best = min(cands, key=cands.get)
    p(f"\n{d['name']}: best 3D arm on selection seeds = {best} "
      f"(MAE {cands[best]:.4f} vs baseline {sel['baseline']['mae_mean']:.4f})")
    for arm in ["baseline", best]:
        Xa, n_cat = arms[arm]
        r = score_params(Xa, d["y"], d["groups"], FIXED_XGB_PARAMS, SEEDS_CHECK,
                         n_cat, charge=d["charge"])
        p("  " + fmt(r, arm))
        RESULTS[d["name"]]["check"][arm] = r
    b, c = RESULTS[d["name"]]["check"]["baseline"], RESULTS[d["name"]]["check"][best]
    dif = np.array(c["mae_per_seed"]) - np.array(b["mae_per_seed"])
    p(f"  held-back paired delta {dif.mean():+.4f} +/- {dif.std(ddof=1):.4f}  "
      f"(wins {int((dif<0).sum())}/5 seeds)")
    RESULTS[d["name"]]["check_best"] = best

json.dump(RESULTS, open(os.path.join(OUT, "03_arms.json"), "w"), indent=2, default=float)
p("\nwrote " + os.path.join(OUT, "03_arms.json"))
log.close()

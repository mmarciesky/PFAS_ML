"""
06_mde.py  --  How small an improvement could this experiment even see?

Three models get fitted on the same molecules, the same folds, the same seeds:

  baseline    RDKit descriptors only
  treatment   baseline + your six predicted DFT properties
  null        baseline + those same six columns, SHUFFLED between molecules

The null is the trick. Shuffled columns carry no information, so a null model
and a baseline model differ only by noise. Measure the spread of that noise
and you have measured the detection floor directly -- no assumptions about
distributions, no formula to misapply. The floor is:

    MDE = 2.8 x SE(null - baseline)

where SE comes from resampling CLUSTERS, not molecules, because a homologous
series is one piece of evidence and not twenty.

The null also audits the pipeline. If shuffled features "help", something
leaks, and every other number in this folder would be worthless.

Then the same machinery reports the real effect, so the answer arrives in the
same units as the floor and you can read powered-or-not off one line.

Writes reports/06_mde.txt and mde/ per-set CSVs.
"""

import json, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

HERE = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt")
(HERE / "reports").mkdir(parents=True, exist_ok=True)
(HERE / "mde").mkdir(parents=True, exist_ok=True)

N_FOLDS, N_SEEDS, N_BOOT = 5, 5, 2000
HP = dict(n_estimators=400, max_depth=6, learning_rate=0.05,
          subsample=0.8, colsample_bytree=0.8, min_child_weight=3)
LABEL_NOISE_MAE = 0.243          # from 04_label_noise.py

LINES = []
def say(s=""):
    print(s, flush=True)
    LINES.append(str(s))

M = pd.read_csv(HERE / "matrix" / "modeling_matrix.csv", low_memory=False)
COLS = json.loads((HERE / "matrix" / "columns.json").read_text())
BASE, DFT = COLS["baseline_cols"], COLS["dft_cols"]
IND = COLS["indomain_cols"]

say(f"matrix              {M.shape}")
say(f"baseline features   {len(BASE)}")
say(f"DFT features        {DFT}")
say(f"label noise MAE     {LABEL_NOISE_MAE}  (irreducible; from step 04)")
say()

all_ind = M[IND].all(axis=1)
SETS = {
    "A_all":                 np.ones(len(M), dtype=bool),
    "B_fluorinated":         M["has_F"].to_numpy(dtype=bool),
    "C_indomain_all_six":    all_ind.to_numpy(),
    "D_indomain_partition":  (M["indomain__logKow"] & M["indomain__logKaw"]).to_numpy(),
}

say("EVALUATION SETS")
for name, mask in SETS.items():
    say(f"  {name:22s} molecules {int(mask.sum()):>6}   "
        f"clusters {M.loc[mask, 'cluster'].nunique():>5}")
say()


def oof_abs_errors(X, y, groups, seed_list):
    """Per-molecule absolute error, averaged over seeds. Folds are fixed, so
    every config sees identical splits and the comparison stays paired."""
    folds = list(GroupKFold(n_splits=N_FOLDS).split(X, y, groups))
    acc = np.zeros((len(seed_list), len(y)))
    for si, seed in enumerate(seed_list):
        pred = np.empty(len(y))
        for tr, te in folds:
            m = XGBRegressor(**HP, objective="reg:squarederror", tree_method="hist",
                             device=DEVICE, random_state=seed, n_jobs=-1)
            m.fit(X[tr], y[tr], verbose=False)
            pred[te] = m.predict(X[te])
        acc[si] = np.abs(y - pred)
    return acc.mean(axis=0)


def cluster_bootstrap(delta, clusters, rng, n=N_BOOT):
    """Resample clusters with replacement; return the distribution of the mean
    paired difference."""
    uniq = np.unique(clusters)
    by = {c: np.where(clusters == c)[0] for c in uniq}
    out = np.empty(n)
    for b in range(n):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[c] for c in pick])
        out[b] = delta[idx].mean()
    return out


def sanitize(frame):
    """Make a feature block safe for XGBoost.

    RDKit's Ipc descriptor returns a number around 1e100 for medium molecules.
    Cast that to float32 and it becomes inf, and XGBoost refuses the matrix.
    So: work in float64, kill infinities, clip to a range float32 can hold,
    fill gaps with the column median, then cast.
    """
    a = frame.astype(np.float64).replace([np.inf, -np.inf], np.nan)
    a = a.clip(lower=-1e18, upper=1e18)
    a = a.fillna(a.median(numeric_only=True)).fillna(0.0)
    out = a.to_numpy(dtype=np.float32)
    assert np.isfinite(out).all(), "sanitize left non-finite values"
    return out


def probe_device():
    """Ask once whether cuda works, with clean data, so a data error cannot be
    mistaken for a missing GPU."""
    xs = np.zeros((64, 4), dtype=np.float32)
    ys = np.arange(64, dtype=np.float64)
    for dev in ("cuda", "cpu"):
        try:
            XGBRegressor(n_estimators=4, tree_method="hist", device=dev).fit(xs, ys)
            return dev
        except Exception as e:
            say(f"  device '{dev}' unavailable: {type(e).__name__}")
    raise SystemExit("no usable xgboost device")


DEVICE = probe_device()
say(f"device              {DEVICE}")
say()
results = []
for name, mask in SETS.items():
    sub = M.loc[mask].reset_index(drop=True)
    if sub["cluster"].nunique() < N_FOLDS * 2:
        say(f"{name}: only {sub['cluster'].nunique()} clusters -- skipping")
        continue

    y = sub["y"].to_numpy(dtype=np.float64)
    groups = sub["cluster"].to_numpy()
    clusters = groups
    Xb = sanitize(sub[BASE])
    Xd = sanitize(sub[DFT])

    rng = np.random.default_rng(12345)
    perm = rng.permutation(len(sub))            # the null: break the pairing
    Xn = Xd[perm]

    seeds = list(range(1, N_SEEDS + 1))
    t0 = time.time()
    ae_base = oof_abs_errors(Xb, y, groups, seeds)
    ae_treat = oof_abs_errors(np.hstack([Xb, Xd]), y, groups, seeds)
    ae_null  = oof_abs_errors(np.hstack([Xb, Xn]), y, groups, seeds)
    secs = time.time() - t0

    d_null  = ae_null  - ae_base      # positive = null is worse
    d_treat = ae_treat - ae_base      # negative = your features help

    boot_null  = cluster_bootstrap(d_null,  clusters, np.random.default_rng(7))
    boot_treat = cluster_bootstrap(d_treat, clusters, np.random.default_rng(7))

    se_null = float(boot_null.std(ddof=1))
    mde = 2.8 * se_null

    lo, hi = np.percentile(boot_treat, [2.5, 97.5])
    p_better = float((boot_treat < 0).mean())

    say("=" * 74)
    say(f"{name}    n={len(sub)}  clusters={sub['cluster'].nunique()}  "
        f"[{secs:.0f}s, {DEVICE}]")
    say("=" * 74)
    say(f"  MAE baseline                      {ae_base.mean():.4f}")
    say(f"  MAE + your DFT features           {ae_treat.mean():.4f}")
    say(f"  MAE + shuffled (null) features    {ae_null.mean():.4f}")
    say(f"  irreducible floor (label noise)   {LABEL_NOISE_MAE:.4f}")
    say()
    say(f"  NULL CHECK   mean delta {d_null.mean():+.4f}   "
        f"SE {se_null:.4f}   95% CI [{np.percentile(boot_null,2.5):+.4f}, "
        f"{np.percentile(boot_null,97.5):+.4f}]")
    say(f"               leak test: {'PASS' if abs(d_null.mean()) < mde else 'FAIL -- null helps/hurts beyond noise'}")
    say()
    say(f"  >>> MINIMUM DETECTABLE EFFECT     {mde:.4f} MAE units")
    say(f"      as % of baseline MAE          {100*mde/ae_base.mean():.1f}%")
    say()
    say(f"  OBSERVED EFFECT of your features  {d_treat.mean():+.4f} MAE units")
    say(f"      95% CI (cluster bootstrap)    [{lo:+.4f}, {hi:+.4f}]")
    say(f"      P(features help)              {p_better:.3f}")
    verdict = ("DETECTABLE and helps" if (d_treat.mean() < 0 and abs(d_treat.mean()) > mde)
               else "DETECTABLE and hurts" if (d_treat.mean() > 0 and d_treat.mean() > mde)
               else "BELOW THE FLOOR -- this set cannot answer the question")
    say(f"      verdict                       {verdict}")
    say()

    results.append(dict(set=name, n=len(sub), clusters=int(sub["cluster"].nunique()),
                        mae_base=ae_base.mean(), mae_treat=ae_treat.mean(),
                        mae_null=ae_null.mean(), se_null=se_null, mde=mde,
                        observed=d_treat.mean(), ci_lo=lo, ci_hi=hi,
                        p_better=p_better, verdict=verdict))
    pd.DataFrame({"smiles": sub["canonical_smiles"], "cluster": clusters, "y": y,
                  "ae_base": ae_base, "ae_treat": ae_treat, "ae_null": ae_null}) \
      .to_csv(HERE / "mde" / f"per_molecule_{name}.csv", index=False)

pd.DataFrame(results).to_csv(HERE / "mde" / "summary.csv", index=False)
say("SUMMARY")
say(f"  {'set':22s} {'n':>6} {'clus':>5} {'MAE_base':>9} {'MDE':>8} {'observed':>9}  verdict")
for r in results:
    say(f"  {r['set']:22s} {r['n']:>6} {r['clusters']:>5} {r['mae_base']:>9.4f} "
        f"{r['mde']:>8.4f} {r['observed']:>+9.4f}  {r['verdict']}")
say()
(HERE / "reports" / "06_mde.txt").write_text("\n".join(LINES), encoding="utf-8")
say(f"wrote {HERE / 'reports' / '06_mde.txt'}")

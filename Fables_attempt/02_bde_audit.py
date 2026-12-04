"""
02_bde_audit.py  --  Three questions about the BDE model, answered from scratch.

1. Can I reproduce cv_mae = 1.145 kcal/mol with your own hyperparameters and a
   split I control? If I can, the number is real.

2. What is `baseline_cv_mae = 1.389`? A baseline that low cannot be
   "predict the mean", because BDE here spans ~15 kcal/mol of spread. So I
   measure the obvious baselines and see which one the number matches. If none
   do, it came from somewhere else -- probably an untuned model -- and the
   headline R2 stands on its own.

3. Does the model pick the SAME WEAKEST BOND as DFT? Absolute accuracy is not
   what the platform needs. It needs the right answer to "which bond breaks
   first", out of sample. Nobody has measured that yet.

Trains 5 folds, grouped by parent molecule so no parent appears in both train
and test. Writes out-of-fold predictions for every bond -- a reusable asset.

Writes reports/02_bde_audit.txt and oof/bde_oof_predictions.csv.
"""

import json, pickle, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import spearmanr
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

ML   = Path(r"C:\Users\nateb\Documents\ML")
HERE = ML / "Fables_attempt"
(HERE / "reports").mkdir(parents=True, exist_ok=True)
(HERE / "oof").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ML / "src"))
from bde_utils import smiles_to_fp

MODELS = ML / "ML_Models" / "ML_Models"      # the Oct-01 model, per 01_verify_assets
N_FOLDS, SEED = 5, 42

LINES = []
def say(s=""):
    print(s, flush=True)
    LINES.append(str(s))

# ------------------------------------------------------------------ inputs
with open(MODELS / "model_metadata.json") as f:
    META = json.load(f)
HP = dict(META["hyperparameters"])
with open(MODELS / "solvent_encoder.pkl", "rb") as f:
    SOLV = pickle.load(f)

df = pd.read_csv(ML / "Data" / "BDE_Table.csv")
df = df.dropna(subset=["Parent_SMILES", "Frag1_SMILES", "Frag2_SMILES",
                       "BDE_wB97X-V", "Solvent"]).reset_index(drop=True)

say("INPUTS")
say(f"  BDE rows                {len(df)}")
say(f"  unique parents          {df['Parent_SMILES'].nunique()}")
say(f"  solvents                {sorted(df['Solvent'].unique())}")
say(f"  bond types              {df['bond_type'].value_counts().to_dict()}")
say(f"  BDE mean / sd           {df['BDE_wB97X-V'].mean():.2f} / {df['BDE_wB97X-V'].std():.2f}")
say(f"  hyperparameters         {HP}")
say()

# ---------------------------------------------------------------- features
t0 = time.time()
cache = {}
def fp(s):
    if s not in cache:
        cache[s] = smiles_to_fp(s).astype(np.uint8)
    return cache[s]

X = np.empty((len(df), 6147), dtype=np.float32)
for i, r in enumerate(df.itertuples(index=False)):
    X[i, :2048]     = fp(r.Parent_SMILES)
    X[i, 2048:4096] = fp(r.Frag1_SMILES)
    X[i, 4096:6144] = fp(r.Frag2_SMILES)
    X[i, 6144:]     = SOLV.transform([[r.Solvent]]).flatten()
y      = df["BDE_wB97X-V"].to_numpy(dtype=np.float64)
groups = df["Parent_SMILES"].to_numpy()
say(f"features built  {X.shape}  in {time.time()-t0:.0f}s  "
    f"({len(cache)} unique structures fingerprinted)")
say()

# -------------------------------------------------------------------- folds
oof        = np.full(len(df), np.nan)
oof_mean   = np.full(len(df), np.nan)   # baseline: train-fold global mean
oof_btype  = np.full(len(df), np.nan)   # baseline: train-fold mean per bond_type
oof_bts    = np.full(len(df), np.nan)   # baseline: per bond_type x solvent
fold_id    = np.full(len(df), -1, dtype=int)

device = "cuda"
for k, (tr, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(X, y, groups)):
    fold_id[te] = k
    gm = y[tr].mean()
    oof_mean[te] = gm

    bt = pd.Series(y[tr]).groupby(df["bond_type"].to_numpy()[tr]).mean()
    oof_btype[te] = pd.Series(df["bond_type"].to_numpy()[te]).map(bt).fillna(gm).to_numpy()

    key_tr = df["bond_type"].to_numpy()[tr] + "|" + df["Solvent"].to_numpy()[tr]
    key_te = df["bond_type"].to_numpy()[te] + "|" + df["Solvent"].to_numpy()[te]
    bts = pd.Series(y[tr]).groupby(key_tr).mean()
    oof_bts[te] = pd.Series(key_te).map(bts).fillna(
        pd.Series(key_te).map(bt.rename(None)).fillna(gm)).to_numpy()

    t1 = time.time()
    try:
        m = XGBRegressor(**HP, objective="reg:squarederror", eval_metric="mae",
                         tree_method="hist", device=device, random_state=SEED, n_jobs=-1)
        m.fit(X[tr], y[tr], verbose=False)
    except Exception as e:
        device = "cpu"
        say(f"  (cuda unavailable: {type(e).__name__}; falling back to cpu)")
        m = XGBRegressor(**HP, objective="reg:squarederror", eval_metric="mae",
                         tree_method="hist", device=device, random_state=SEED, n_jobs=-1)
        m.fit(X[tr], y[tr], verbose=False)
    oof[te] = m.predict(X[te])
    say(f"  fold {k}: train {len(tr):>6} / test {len(te):>6} | "
        f"MAE {mean_absolute_error(y[te], oof[te]):.4f} | {time.time()-t1:.0f}s [{device}]")
say()

# ------------------------------------------------------------------ metrics
def block(name, pred):
    say(f"  {name:34s} MAE {mean_absolute_error(y, pred):7.4f}   "
        f"RMSE {np.sqrt(((y-pred)**2).mean()):7.4f}   R2 {r2_score(y, pred):8.5f}")

say("OUT-OF-FOLD PERFORMANCE  (grouped by parent, 5 folds)")
block("XGBoost, your hyperparameters", oof)
block("baseline: train-fold mean", oof_mean)
block("baseline: mean per bond_type", oof_btype)
block("baseline: mean per bond_type x solvent", oof_bts)
say()
say(f"  metadata reports cv_mae         {META['performance']['cv_mae']:.4f}")
say(f"  metadata reports baseline_cv_mae {META['performance']['baseline_cv_mae']:.4f}")
say()

say("MAE BY BOND TYPE  (out-of-fold)")
tmp = pd.DataFrame({"bond_type": df["bond_type"], "ae": np.abs(y - oof)})
for bt_name, g in tmp.groupby("bond_type"):
    say(f"  {bt_name:10s} n={len(g):>6}   MAE {g['ae'].mean():.4f}")
say()

# ----------------------------------------------- weakest-bond ranking test
say("WEAKEST-BOND RANKING  (out-of-fold, per parent x solvent)")
work = pd.DataFrame({"parent": df["Parent_SMILES"], "solvent": df["Solvent"],
                     "bond_type": df["bond_type"], "true": y, "pred": oof})

def ranking(frame, label, min_bonds=2):
    hits = tot = 0; rhos = []; gap_when_wrong = []
    for _, g in frame.groupby(["parent", "solvent"]):
        if len(g) < min_bonds:
            continue
        tot += 1
        it, ip = g["true"].idxmin(), g["pred"].idxmin()
        if it == ip:
            hits += 1
        else:
            gap_when_wrong.append(g.loc[ip, "true"] - g.loc[it, "true"])
        if len(g) > 2:
            r = spearmanr(g["true"], g["pred"]).statistic
            if np.isfinite(r):
                rhos.append(r)
    if tot == 0:
        say(f"  {label}: no groups"); return
    say(f"  {label}")
    say(f"      groups                        {tot}")
    say(f"      top-1 weakest bond correct    {hits}/{tot} = {100*hits/tot:.1f}%")
    if rhos:
        say(f"      median within-molecule rho    {np.median(rhos):.3f}")
    if gap_when_wrong:
        say(f"      when wrong, median BDE gap    {np.median(gap_when_wrong):.2f} kcal/mol")
        say(f"      when wrong, 90th pct gap      {np.percentile(gap_when_wrong, 90):.2f} kcal/mol")

ranking(work, "all bonds")
ranking(work[work["bond_type"] == "C-F"], "C-F bonds only")
say()

out = df.copy()
out["pred_oof"] = oof
out["fold"] = fold_id
out["abs_err"] = np.abs(y - oof)
out.to_csv(HERE / "oof" / "bde_oof_predictions.csv", index=False)

(HERE / "reports" / "02_bde_audit.txt").write_text("\n".join(LINES), encoding="utf-8")
say(f"wrote {HERE / 'reports' / '02_bde_audit.txt'}")
say(f"wrote {HERE / 'oof' / 'bde_oof_predictions.csv'}")

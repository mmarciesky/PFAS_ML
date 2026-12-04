"""
A2 -- the control the original experiment is missing.

The six "DFT" features are PREDICTIONS from structure (Morgan FP + descriptors).
The baseline block is RDKit descriptors ONLY -- no fingerprint. So any gain the
six columns show could be (a) DFT physics, or (b) plain structural information
from the fingerprint, re-encoded through a property model. The shuffled null
cannot tell these apart: shuffling destroys BOTH.

So add a third comparator that carries structural information but no physics:
six principal components of the same Morgan fingerprint. Same column count,
same "derived from structure" status, zero DFT content.

  treat - null   = information of any kind in the 6 DFT columns  (what 07 measured)
  treat - fpc6   = information SPECIFIC to the DFT models
  fpc6  - null   = how much of it 6 cheap structural numbers reproduce

Read-only w.r.t. existing files. Writes audit/A2_out.txt
"""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import PCA
from xgboost import XGBRegressor
RDLogger.DisableLog("rdApp.*")

HERE = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt")
N_FOLDS, N_SEEDS, N_BOOT = 5, 5, 20000
HP = dict(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.8,
          colsample_bytree=0.8, min_child_weight=3)
OUT = []
def say(s=""):
    print(s, flush=True); OUT.append(str(s))

M = pd.read_csv(HERE / "matrix" / "modeling_matrix.csv", low_memory=False)
C = json.loads((HERE / "matrix" / "columns.json").read_text())
BASE, DFT, IND = C["baseline_cols"], C["dft_cols"], C["indomain_cols"]

def sanitize(fr):
    a = fr.astype(np.float64).replace([np.inf, -np.inf], np.nan).clip(-1e18, 1e18)
    a = a.fillna(a.median(numeric_only=True)).fillna(0.0)
    return a.to_numpy(np.float32)

def oof(X, y, g, seeds):
    folds = list(GroupKFold(n_splits=N_FOLDS).split(X, y, g))
    acc = np.zeros((len(seeds), len(y)))
    for si, sd in enumerate(seeds):
        pred = np.empty(len(y))
        for tr, te in folds:
            m = XGBRegressor(**HP, objective="reg:squarederror", tree_method="hist",
                             device="cuda", random_state=sd, n_jobs=-1)
            m.fit(X[tr], y[tr], verbose=False)
            pred[te] = m.predict(X[te])
        acc[si] = np.abs(y - pred)
    return acc.mean(axis=0)

def boot(delta, cl, seed=7, n=N_BOOT):
    rng = np.random.default_rng(seed)
    uniq = np.unique(cl)
    by = [np.where(cl == c)[0] for c in uniq]
    sizes = np.array([len(b) for b in by], float)
    sums = np.array([delta[b].sum() for b in by])
    pick = rng.integers(0, len(uniq), size=(n, len(uniq)))
    return sums[pick].sum(1) / sizes[pick].sum(1)

def rep(name, delta, cl):
    b = boot(delta, cl)
    lo, hi = np.percentile(b, [2.5, 97.5])
    se = b.std(ddof=1)
    say(f"  {name:34s} {delta.mean():+.4f}  CI [{lo:+.4f}, {hi:+.4f}]  "
        f"SE {se:.4f}  MDE(2.8SE) {2.8*se:.4f}  P(helps) {(b<0).mean():.3f}")
    return dict(contrast=name, mean=delta.mean(), ci_lo=lo, ci_hi=hi, se=se,
                mde=2.8*se, p_help=float((b < 0).mean()))

all_ind = M[IND].all(axis=1)
SETS = {
    "B_fluorinated":        M["has_F"].to_numpy(bool),
    "C_indomain_all_six":   all_ind.to_numpy(),
    "D_indomain_partition": (M["indomain__logKow"] & M["indomain__logKaw"]).to_numpy(),
    # new: the set step 09 CLAIMS set D represents
    "E_D_and_fluorinated":  ((M["indomain__logKow"] & M["indomain__logKaw"]) & M["has_F"]).to_numpy(),
}

rows = []
for name, mask in SETS.items():
    sub = M.loc[mask].reset_index(drop=True)
    nc = sub["cluster"].nunique()
    if nc < N_FOLDS * 2:
        say(f"{name}: {nc} clusters -- skip"); continue
    y = sub["y"].to_numpy(float)
    g = cl = sub["cluster"].to_numpy()
    Xb, Xd = sanitize(sub[BASE]), sanitize(sub[DFT])

    # six PCs of the Morgan fingerprint of the SAME molecules
    fps = np.array([np.asarray(AllChem.GetMorganFingerprintAsBitVect(
        Chem.MolFromSmiles(s), 2, nBits=2048), dtype=np.uint8) for s in sub["canonical_smiles"]],
        dtype=np.float32)
    Xp = PCA(n_components=6, random_state=0).fit_transform(fps).astype(np.float32)

    rng = np.random.default_rng(12345)          # same seed/scheme as 06_mde.py
    Xn = Xd[rng.permutation(len(sub))]

    seeds = list(range(1, N_SEEDS + 1))
    ae_b = oof(Xb, y, g, seeds)
    ae_t = oof(np.hstack([Xb, Xd]), y, g, seeds)
    ae_n = oof(np.hstack([Xb, Xn]), y, g, seeds)
    ae_p = oof(np.hstack([Xb, Xp]), y, g, seeds)

    say("=" * 78)
    say(f"{name}   n={len(sub)}  clusters={nc}  has_F={int(sub['has_F'].sum())} "
        f"({100*sub['has_F'].mean():.0f}%)")
    say("=" * 78)
    say(f"  MAE baseline {ae_b.mean():.4f}   +DFT {ae_t.mean():.4f}   "
        f"+shuffledDFT {ae_n.mean():.4f}   +6 FP PCs {ae_p.mean():.4f}")
    r = []
    r.append(rep("treat - null   (07's statistic)", ae_t - ae_n, cl))
    r.append(rep("fpc6  - null   (structure only)", ae_p - ae_n, cl))
    r.append(rep("treat - fpc6   (DFT-SPECIFIC)",   ae_t - ae_p, cl))
    r.append(rep("treat - baseline (deployable)",   ae_t - ae_b, cl))
    for d in r:
        rows.append(dict(set=name, n=len(sub), clusters=nc, mae_base=ae_b.mean(), **d))
    say()

pd.DataFrame(rows).to_csv(HERE / "audit" / "A2_contrasts.csv", index=False)
(HERE / "audit" / "A2_out.txt").write_text("\n".join(OUT), encoding="utf-8")
print("WROTE A2_out.txt")

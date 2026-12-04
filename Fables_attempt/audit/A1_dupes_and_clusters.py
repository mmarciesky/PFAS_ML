"""
A1 -- independent checks on the modeling matrix:
  (1) duplicate molecules hiding under different SMILES (salt / tautomer / stereo)
  (2) cross-cluster near-duplicates (leakage channel of leader-based sphere exclusion)
  (3) composition of the four evaluation sets (fluorinated vs not)
Read-only. Writes audit/A1_out.txt
"""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog("rdApp.*")

HERE = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt")
OUT = []
def say(s=""):
    print(s, flush=True); OUT.append(str(s))

M = pd.read_csv(HERE / "matrix" / "modeling_matrix.csv", low_memory=False)
COLS = json.loads((HERE / "matrix" / "columns.json").read_text())
say(f"matrix {M.shape}  clusters {M['cluster'].nunique()}")

smis = M["canonical_smiles"].tolist()
mols = [Chem.MolFromSmiles(s) for s in smis]
ok = [i for i, m in enumerate(mols) if m is not None]
say(f"parsed {len(ok)}/{len(mols)}")

# ---------------- (1) duplicates under different SMILES
lfc = rdMolStandardize.LargestFragmentChooser()
unch = rdMolStandardize.Uncharger()
te = rdMolStandardize.TautomerEnumerator()

def keys(m):
    """return (inchikey_full, inchikey_skeleton, parent_inchikey, parent_taut_key)"""
    try:
        ik = Chem.MolToInchiKey(m)
    except Exception:
        ik = None
    sk = ik.split("-")[0] if ik else None
    try:
        p = unch.uncharge(lfc.choose(Chem.Mol(m)))
        pik = Chem.MolToInchiKey(p)
        pflat = Chem.MolToSmiles(Chem.MolFromSmiles(Chem.MolToSmiles(p, isomericSmiles=False)))
        try:
            tk = Chem.MolToInchiKey(te.Canonicalize(p)).split("-")[0]
        except Exception:
            tk = None
    except Exception:
        pik, pflat, tk = None, None, None
    return ik, sk, pik, pflat, tk

rows = []
for i in ok:
    ik, sk, pik, pflat, tk = keys(mols[i])
    rows.append(dict(i=i, smiles=smis[i], y=M["y"].iloc[i], cluster=M["cluster"].iloc[i],
                     ik=ik, skel=sk, parent_ik=pik, parent_flat=pflat, parent_taut=tk,
                     n_frag=len(Chem.GetMolFrags(mols[i])),
                     n_F=M["n_F"].iloc[i]))
K = pd.DataFrame(rows)

say()
say("DUPLICATE STRUCTURES THAT SURVIVED canonical-SMILES DEDUP")
for name, col in [("full InChIKey", "ik"),
                  ("InChIKey skeleton (ignores stereo/protonation)", "skel"),
                  ("desalted+neutralised InChIKey", "parent_ik"),
                  ("desalted+neutralised+flat SMILES", "parent_flat"),
                  ("desalted+neutral+tautomer skeleton", "parent_taut")]:
    sub = K[K[col].notna()]
    vc = sub[col].value_counts()
    dup_keys = vc[vc > 1]
    extra = int((vc[vc > 1] - 1).sum())
    say(f"  {name:48s} distinct {len(vc):>6}  dup groups {len(dup_keys):>5}  redundant rows {extra:>5}")

say()
say(f"  multi-fragment (salt/mixture) SMILES in matrix: {int((K['n_frag']>1).sum())}")

# how bad is the label disagreement inside duplicate groups, and do dupes
# ever land in DIFFERENT clusters (= train/test leakage)?
for col in ["parent_ik", "parent_flat"]:
    g = K[K[col].notna()].groupby(col)
    multi = [grp for _, grp in g if len(grp) > 1]
    if not multi:
        continue
    split = [grp for grp in multi if grp["cluster"].nunique() > 1]
    dy = [grp["y"].max() - grp["y"].min() for grp in multi]
    say()
    say(f"  by {col}: {len(multi)} duplicate groups")
    say(f"      groups split across >1 cluster (LEAK): {len(split)}")
    say(f"      |y| spread within group: median {np.median(dy):.3f}  mean {np.mean(dy):.3f}  max {np.max(dy):.3f}")
    nF = [int(grp['n_F'].max()>0) for grp in multi]
    say(f"      duplicate groups containing a fluorinated molecule: {sum(nF)}")

# ---------------- (2) cross-cluster near duplicates
say()
say("CROSS-CLUSTER SIMILARITY  (does sphere exclusion leave near-twins in different folds?)")
fps = [AllChem.GetMorganFingerprintAsBitVect(mols[i], 2, nBits=2048) for i in ok]
cl = M["cluster"].to_numpy()[ok]
n = len(ok)
rng = np.random.default_rng(0)
samp = rng.choice(n, size=min(2500, n), replace=False)
maxcross = np.zeros(len(samp)); argcross = np.zeros(len(samp), dtype=int)
for a, i in enumerate(samp):
    sims = np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps))
    sims[cl == cl[i]] = -1.0
    j = int(np.argmax(sims))
    maxcross[a] = sims[j]; argcross[a] = j
for t in [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]:
    say(f"  molecules with a CROSS-cluster neighbour at Tanimoto >= {t:.1f} : "
        f"{int((maxcross>=t).sum())}/{len(samp)}  ({100*(maxcross>=t).mean():.1f}%)")
say(f"  median max cross-cluster Tanimoto {np.median(maxcross):.3f}")

# same, restricted to fluorinated molecules
fl = np.where(M['n_F'].to_numpy()[ok] > 0)[0]
if len(fl):
    mc = []
    for i in fl:
        sims = np.array(DataStructs.BulkTanimotoSimilarity(fps[i], fps))
        sims[cl == cl[i]] = -1.0
        mc.append(sims.max())
    mc = np.array(mc)
    say()
    say(f"  FLUORINATED subset (n={len(fl)}):")
    for t in [0.9, 0.8, 0.7, 0.6, 0.5]:
        say(f"    cross-cluster neighbour >= {t:.1f} : {int((mc>=t).sum())}  ({100*(mc>=t).mean():.1f}%)")
    say(f"    median max cross-cluster Tanimoto {np.median(mc):.3f}")

# ---------------- (3) composition of evaluation sets
say()
say("WHAT IS ACTUALLY IN EACH EVALUATION SET")
IND = COLS["indomain_cols"]
sets = {
    "A_all": np.ones(len(M), bool),
    "B_fluorinated": M["has_F"].to_numpy(bool),
    "C_indomain_all_six": M[IND].all(axis=1).to_numpy(),
    "D_indomain_partition": (M["indomain__logKow"] & M["indomain__logKaw"]).to_numpy(),
}
say(f"  {'set':24s} {'n':>6} {'clus':>5} {'has_F':>6} {'no_F':>6} {'%F':>6} {'nF>=4':>6} {'cations':>8}")
for k, m in sets.items():
    s = M.loc[m]
    say(f"  {k:24s} {len(s):>6} {s['cluster'].nunique():>5} {int(s['has_F'].sum()):>6} "
        f"{int((~s['has_F']).sum()):>6} {100*s['has_F'].mean():>5.1f}% "
        f"{int((s['n_F']>=4).sum()):>6} {int((s['formal_charge']>0).sum()):>8}")

say()
say("CHARGE CLASSES IN THE MATRIX")
say(M["formal_charge"].value_counts().head(10).to_string())

(HERE / "audit" / "A1_out.txt").write_text("\n".join(OUT), encoding="utf-8")
print("WROTE A1_out.txt")

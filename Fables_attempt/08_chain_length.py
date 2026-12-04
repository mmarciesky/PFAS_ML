"""
08_chain_length.py  --  Is chain length doing the work, and did I filter it away?

Chain length drives PFAS toxicity. That raises three worries about step 06-07,
and all three are measurable from the matrix already built.

1. Does the BASELINE already know chain length? RDKit hands over MolWt and
   HeavyAtomCount for free. If those alone score nearly as well as all 214
   descriptors, then the baseline already holds the dominant driver and your
   DFT features were only ever competing for the remainder.

2. Did the applicability-domain filter TRUNCATE chain length? Sets C and D
   were chosen by similarity to your DFT training molecules. If that training
   set leans short or leans long, the filter quietly deletes the tails -- and
   the long tail is where the toxicity is.

3. Do CLUSTERS swallow homologous series? At Tanimoto 0.35, PFOA and PFNA land
   together. Right for the bootstrap. Possibly too harsh for fold splitting.

Also replaces has_F with a real PFAS definition (OECD 2021): at least one
fully fluorinated methyl or methylene carbon.

Writes reports/08_chain_length.txt and matrix/chain_length.csv
"""

import json, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from rdkit import Chem, RDLogger
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
RDLogger.DisableLog("rdApp.*")

HERE = Path(r"C:\Users\nateb\Documents\ML\Fables_attempt")
(HERE / "reports").mkdir(parents=True, exist_ok=True)

LINES = []
def say(s=""):
    print(s, flush=True)
    LINES.append(str(s))

M = pd.read_csv(HERE / "matrix" / "modeling_matrix.csv", low_memory=False)
COLS = json.loads((HERE / "matrix" / "columns.json").read_text())
BASE, DFT, IND = COLS["baseline_cols"], COLS["dft_cols"], COLS["indomain_cols"]

HALOGENS = {"Cl", "Br", "I"}

def perfluoro_carbons(mol):
    """Carbons that are fully fluorinated: >=2 F, no H, no Cl/Br/I.
    These are the CF2 and CF3 units the OECD definition turns on."""
    out = []
    for a in mol.GetAtoms():
        if a.GetSymbol() != "C":
            continue
        if a.GetTotalNumHs() > 0:
            continue
        nb = [n.GetSymbol() for n in a.GetNeighbors()]
        nF = nb.count("F")
        if nF >= 2 and not (HALOGENS & set(nb)):
            out.append(a.GetIdx())
    return out


def longest_pf_chain(mol, idxs):
    """Longest run of connected perfluorinated carbons. These subgraphs are
    nearly always simple chains, so a depth-first walk from each end is both
    exact enough and fast."""
    if not idxs:
        return 0
    s = set(idxs)
    adj = {i: [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors()
               if n.GetIdx() in s] for i in idxs}
    best = 0
    for start in idxs:
        stack = [(start, {start}, 1)]
        while stack:
            node, seen, depth = stack.pop()
            best = max(best, depth)
            for nxt in adj[node]:
                if nxt not in seen:
                    stack.append((nxt, seen | {nxt}, depth + 1))
    return best


rows = []
for smi in M["canonical_smiles"]:
    m = Chem.MolFromSmiles(smi)
    idxs = perfluoro_carbons(m)
    nCF3 = sum(1 for i in idxs
               if [n.GetSymbol() for n in m.GetAtomWithIdx(i).GetNeighbors()].count("F") == 3)
    rows.append({"n_pf_carbons": len(idxs), "n_CF3": nCF3,
                 "pf_chain": longest_pf_chain(m, idxs),
                 "is_pfas_oecd": len(idxs) >= 1})
C = pd.DataFrame(rows)
M = pd.concat([M.reset_index(drop=True), C], axis=1)
C.to_csv(HERE / "matrix" / "chain_length.csv", index=False)

say("PFAS DEFINITIONS COMPARED")
say(f"  has_F (what 06/07 used)          {int(M['has_F'].sum())}")
say(f"  OECD 2021 (>=1 CF2 or CF3)       {int(M['is_pfas_oecd'].sum())}")
say(f"  has_F but NOT PFAS by OECD       {int((M['has_F'] & ~M['is_pfas_oecd']).sum())}")
say(f"  longest perfluoro chain >= 4     {int((M['pf_chain'] >= 4).sum())}")
say()
say("  So the 'fluorinated' set in 06/07 was mostly NOT PFAS. That set is")
say("  retired; use is_pfas_oecd from here on.")
say()

all_ind = M[IND].all(axis=1)
SETS = {
    "A_all": np.ones(len(M), dtype=bool),
    "B_fluorinated_hasF": M["has_F"].to_numpy(dtype=bool),
    "C_indomain_all_six": all_ind.to_numpy(),
    "D_indomain_partition": (M["indomain__logKow"] & M["indomain__logKaw"]).to_numpy(),
    "E_pfas_oecd": M["is_pfas_oecd"].to_numpy(dtype=bool),
    "F_pfas_indomain_partition": (M["is_pfas_oecd"] & M["indomain__logKow"]
                                  & M["indomain__logKaw"]).to_numpy(),
}

say("CHAIN LENGTH ACROSS THE EVALUATION SETS")
say(f"  {'set':28s} {'n':>6} {'clus':>5} {'y_sd':>6} "
    f"{'chain: med':>10} {'p10':>5} {'p90':>5} {'max':>5}")
for name, mask in SETS.items():
    s = M.loc[mask]
    ch = s["pf_chain"]
    say(f"  {name:28s} {len(s):>6} {s['cluster'].nunique():>5} {s['y'].std():>6.3f} "
        f"{ch.median():>10.0f} {np.percentile(ch,10):>5.0f} "
        f"{np.percentile(ch,90):>5.0f} {ch.max():>5.0f}")
say()

say("DID THE DOMAIN FILTER TRUNCATE CHAIN LENGTH?  (PFAS only)")
pf = M[M["is_pfas_oecd"]]
ind = (pf["indomain__logKow"] & pf["indomain__logKaw"])
say(f"  PFAS molecules                   {len(pf)}")
say(f"  of those, in partition domain    {int(ind.sum())}")
for label, sub in [("in domain", pf[ind]), ("OUT of domain", pf[~ind])]:
    ch = sub["pf_chain"]
    say(f"  {label:16s} n={len(sub):>5}  chain median {ch.median():>4.0f}  "
        f"p10 {np.percentile(ch,10) if len(sub) else 0:>4.0f}  "
        f"p90 {np.percentile(ch,90) if len(sub) else 0:>4.0f}  "
        f"max {ch.max() if len(sub) else 0:>4.0f}   "
        f"y mean {sub['y'].mean():.3f}  y sd {sub['y'].std():.3f}")
say()
for lo, hi, lab in [(1, 3, "chain 1-3"), (4, 6, "chain 4-6"),
                    (7, 9, "chain 7-9"), (10, 99, "chain 10+")]:
    band = pf[(pf["pf_chain"] >= lo) & (pf["pf_chain"] <= hi)]
    if len(band) == 0:
        continue
    bi = (band["indomain__logKow"] & band["indomain__logKaw"])
    say(f"  {lab:10s} n={len(band):>5}   in domain {int(bi.sum()):>5} "
        f"({100*bi.mean():>5.1f}%)   y mean {band['y'].mean():.3f}")
say()

say("DOES TOXICITY TRACK CHAIN LENGTH?  (PFAS only)")
say(f"  Spearman(y, pf_chain)            {pf['y'].corr(pf['pf_chain'], method='spearman'):+.3f}")
say(f"  Spearman(y, n_F)                 {pf['y'].corr(pf['n_F'], method='spearman'):+.3f}")
say(f"  Spearman(y, MolWt)               "
    f"{pf['y'].corr(pf['desc__MolWt'], method='spearman'):+.3f}")
for lo, hi, lab in [(1, 3, "chain 1-3"), (4, 6, "chain 4-6"), (7, 99, "chain 7+")]:
    band = pf[(pf["pf_chain"] >= lo) & (pf["pf_chain"] <= hi)]
    if len(band) > 10:
        say(f"  mean y, {lab:10s} n={len(band):>5}   {band['y'].mean():.3f}")
say()

# ------------------------------------------------- how much is chain length?
say("HOW MUCH OF THE BASELINE IS JUST SIZE?")
say("  Fitting three feature sets on the same folds. If 'size only' nearly")
say("  matches 'all 214', the baseline's power is mostly molecular size.")
SIZE = [c for c in ["desc__MolWt", "desc__HeavyAtomCount", "desc__FractionCSP3",
                    "desc__NumValenceElectrons"] if c in M.columns]

def sanitize(frame):
    a = frame.astype(np.float64).replace([np.inf, -np.inf], np.nan)
    a = a.clip(-1e18, 1e18)
    return a.fillna(a.median(numeric_only=True)).fillna(0.0).to_numpy(dtype=np.float32)

def quick_mae(X, y, groups, seeds=(1, 2, 3)):
    folds = list(GroupKFold(n_splits=5).split(X, y, groups))
    acc = []
    for sd in seeds:
        p = np.empty(len(y))
        for tr, te in folds:
            m = XGBRegressor(n_estimators=400, max_depth=6, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                             tree_method="hist", device="cuda", random_state=sd, n_jobs=-1)
            m.fit(X[tr], y[tr], verbose=False)
            p[te] = m.predict(X[te])
        acc.append(np.abs(y - p))
    return np.mean(acc, axis=0).mean()

for name in ["E_pfas_oecd", "F_pfas_indomain_partition", "D_indomain_partition"]:
    sub = M.loc[SETS[name]].reset_index(drop=True)
    if sub["cluster"].nunique() < 10:
        say(f"  {name}: too few clusters"); continue
    y = sub["y"].to_numpy(float); g = sub["cluster"].to_numpy()
    size_plus_chain = SIZE + ["n_F", "pf_chain", "n_pf_carbons"]
    m_size = quick_mae(sanitize(sub[size_plus_chain]), y, g)
    m_full = quick_mae(sanitize(sub[BASE]), y, g)
    m_fdft = quick_mae(sanitize(sub[BASE + DFT]), y, g)
    say(f"  {name}  (n={len(sub)}, clusters={sub['cluster'].nunique()})")
    say(f"      size + chain only ({len(size_plus_chain)} cols)   MAE {m_size:.4f}")
    say(f"      all {len(BASE)} descriptors                MAE {m_full:.4f}")
    say(f"      all descriptors + your 6 DFT          MAE {m_fdft:.4f}")
    say(f"      -> size explains {100*(1 - (m_full-m_size)/m_size):.0f}% of what "
        f"the full baseline achieves")
say()

say("DO CLUSTERS SWALLOW HOMOLOGOUS SERIES?  (PFAS only)")
grp = pf.groupby("cluster")["pf_chain"]
multi = grp.size()[grp.size() >= 3].index
if len(multi):
    spread = (grp.max() - grp.min()).loc[multi]
    say(f"  PFAS clusters with >=3 members    {len(multi)}")
    say(f"  chain-length spread within them: median {spread.median():.0f}, "
        f"mean {spread.mean():.1f}, max {spread.max():.0f}")
    say(f"  clusters spanning >=3 chain lengths {int((spread >= 3).sum())}")
    say()
    say("  A cluster spanning several chain lengths means fold splitting holds")
    say("  out the whole homologous series at once. That measures extrapolation")
    say("  to a new family, not interpolation to the next chain length -- which")
    say("  is the task a screening platform actually performs.")
say()

(HERE / "reports" / "08_chain_length.txt").write_text("\n".join(LINES), encoding="utf-8")
say(f"wrote {HERE / 'reports' / '08_chain_length.txt'}")

"""Shared scoring. Every result is reported three ways: all / fluorinated / run>=4."""
import math
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")


def longest_pf_run(smiles):
    """Rule 16: longest contiguous perfluoroalkyl run. sp3 C, no H, >=2 F, connected."""
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None: return 0
    good = [a.GetIdx() for a in m.GetAtoms()
            if a.GetAtomicNum() == 6 and a.GetTotalNumHs() == 0
            and sum(1 for n in a.GetNeighbors() if n.GetAtomicNum() == 9) >= 2]
    if not good: return 0
    gs, seen, best = set(good), set(), 0
    for st in good:
        if st in seen: continue
        stack, comp = [st], set()
        while stack:
            k = stack.pop()
            if k in comp: continue
            comp.add(k)
            for nb in m.GetAtomWithIdx(k).GetNeighbors():
                if nb.GetIdx() in gs and nb.GetIdx() not in comp: stack.append(nb.GetIdx())
        seen |= comp; best = max(best, len(comp))
    return best


def n_fluorine(smiles):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return 0 if m is None else sum(1 for a in m.GetAtoms() if a.GetSymbol() == "F")


def metrics(obs, pred):
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    n = len(obs)
    if n < 2: return None
    ssr = float(((obs - pred) ** 2).sum()); sst = float(((obs - obs.mean()) ** 2).sum())
    r = float(np.corrcoef(obs, pred)[0, 1]) if n > 2 and obs.std() > 0 and pred.std() > 0 else np.nan
    return dict(n=n, r2=(1 - ssr / sst) if sst > 0 else np.nan, pearson_r=r,
                pearson_r2=r * r if r == r else np.nan,
                rmse=math.sqrt(ssr / n), mae=float(np.abs(obs - pred).mean()))


def three_tier(obs, pred, smiles, label=""):
    """The project's standard reporting: overall, fluorinated, and the run>=4 PFAS cell."""
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    nF = np.array([n_fluorine(s) for s in smiles])
    r4 = np.array([longest_pf_run(s) >= 4 if nF[i] else False for i, s in enumerate(smiles)])
    rows = []
    for tag, mask in [("all", np.ones(len(obs), bool)),
                      ("fluorinated", nF > 0),
                      ("non-fluorinated", nF == 0),
                      ("run>=4 (PFAS)", r4)]:
        if mask.sum() < 2:
            rows.append(dict(subset=tag, n=int(mask.sum()), r2=np.nan, pearson_r2=np.nan,
                             rmse=np.nan, mae=np.nan)); continue
        m = metrics(obs[mask], pred[mask]); m["subset"] = tag
        rows.append(m)
    df = pd.DataFrame(rows)[["subset", "n", "r2", "pearson_r2", "rmse", "mae"]]
    if label: df.insert(0, "model", label)
    return df


def compare(frames):
    """Stack several three_tier frames and show the PFAS-cell delta."""
    out = pd.concat(frames, ignore_index=True)
    return out.round(4)

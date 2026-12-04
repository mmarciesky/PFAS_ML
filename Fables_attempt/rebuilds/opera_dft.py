"""Add Nate's DFT features INSIDE OPERA's own model (PaDEL + GA + distance-weighted kNN).

Two tests:
  T1  take the GA-selected PaDEL set that reproduced the published number, append each DFT
      feature, re-fit the same kNN. Does it move?
  T2  let the GA choose freely from PaDEL AND the DFT features pooled together. If the features
      carry information a 1,444-descriptor set does not already have, a blind selector will pick
      them. This is the stronger test and it cannot be gamed.
"""
import sys, json, time, os
sys.path.insert(0,'/home/claude/rebuilds/lib')
import numpy as np, pandas as pd
from datasets import load
from endpoints import ENDPOINTS
import evaluate as ev
from opera_rebuild import prefilter, ga_select, fit_knn
from featcache import get as get_features

KEY = sys.argv[1]
spec = ENDPOINTS[KEY]
df = load(KEY, spec)
tr = df[df.split=="train"].reset_index(drop=True)
te = df[df.split=="test"].reset_index(drop=True)
Xtr = pd.read_parquet(f"cache/padel/{KEY}_train.parquet")
Xte = pd.read_parquet(f"cache/padel/{KEY}_test.parquet")
A, B, _ = prefilter(Xtr, Xte)

base = json.load(open(f"results/{KEY}_opera_model.json"))
SEL = base["selected"]
print(f"{spec['label']}  |  OPERA-method baseline: {len(SEL)} PaDEL descriptors, k={base['k']}")

# DFT features
Ftr = get_features(tr.smiles.tolist(), f"{KEY}_train")
Fte = get_features(te.smiles.tolist(), f"{KEY}_test")
SCAL = [c for c in ["logKow","logKaw","dipole","gap_neutral","gap_anionic","oxidation","reduction"] if c in Ftr.columns]
BDE  = [c for c in Ftr.columns if c.startswith("bde__")]
def clean(d, cols):
    return pd.DataFrame(np.nan_to_num(d[cols].to_numpy(float), nan=0, posinf=0, neginf=0),
                        columns=cols, index=d.index)
Dtr, Dte = clean(Ftr, SCAL+BDE), clean(Fte, SCAL+BDE)

# ---------------- T1: append to the reproducing descriptor set
rows=[]
p0,_,_ = fit_knn(A, tr.y.values, B, SEL)
m0 = ev.metrics(te.y.values, p0)
base_rmse = m0["rmse"]
print(f"  baseline RMSE {base_rmse:.4f}  (published {spec['pub_rmse']})\n")
blocks = {f"+ {c}": [c] for c in SCAL}
blocks["+ all 7 scalars"] = SCAL
blocks["+ BDE scalars"]   = BDE
blocks["+ everything"]    = SCAL+BDE
for name, cols in blocks.items():
    At = pd.concat([A[SEL].reset_index(drop=True), Dtr[cols].reset_index(drop=True)], axis=1)
    Bt = pd.concat([B[SEL].reset_index(drop=True), Dte[cols].reset_index(drop=True)], axis=1)
    p,_,_ = fit_knn(At, tr.y.values, Bt, list(At.columns))
    t = ev.three_tier(te.y.values, p, te.smiles, label=f"OPERA kNN {name}")
    for _,r in t.iterrows():
        rows.append(dict(test="T1 append to OPERA's selected set", config=name, subset=r.subset,
                         n=int(r.n), rmse=round(r.rmse,4) if pd.notna(r.rmse) else None))
    allr = t[t.subset=="all"].rmse.iloc[0]
    print(f"  {name:22s} RMSE {allr:8.4f}   {100*(allr-base_rmse)/base_rmse:+6.1f}%")

# ---------------- T2: let the GA choose from PaDEL + DFT pooled
print(f"\n  T2: GA chooses freely from {A.shape[1]} PaDEL + {len(SCAL+BDE)} DFT features")
POOL_tr = pd.concat([A.reset_index(drop=True), Dtr.reset_index(drop=True)], axis=1)
POOL_te = pd.concat([B.reset_index(drop=True), Dte.reset_index(drop=True)], axis=1)
t0=time.time()
sel2, q2 = ga_select(POOL_tr, tr.y.values, n_feat=len(SEL), pop=30, gens=20, seed=0, cv=3)
dft_picked = [c for c in sel2 if c in SCAL+BDE]
print(f"  GA picked {len(dft_picked)} DFT features out of {len(sel2)}: {dft_picked}")
p2,k2,_ = fit_knn(POOL_tr, tr.y.values, POOL_te, sel2)
t2 = ev.three_tier(te.y.values, p2, te.smiles, label=f"OPERA kNN, GA over PaDEL+DFT (k={k2})")
for _,r in t2.iterrows():
    rows.append(dict(test="T2 GA free choice over PaDEL+DFT", config=f"{len(dft_picked)} DFT of {len(sel2)}",
                     subset=r.subset, n=int(r.n), rmse=round(r.rmse,4) if pd.notna(r.rmse) else None))
print(f"\nPUBLISHED: {spec['published']}")
print(t2.round(4).to_string(index=False))
pd.DataFrame(rows).to_csv(f"results/{KEY}_opera_dft.csv", index=False)
json.dump({"ga_pool_selected":sel2,"dft_picked":dft_picked,"k":k2},
          open(f"results/{KEY}_opera_dft_model.json","w"), indent=1)

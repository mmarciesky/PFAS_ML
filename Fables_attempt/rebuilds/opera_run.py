import sys, time, json, os
sys.path.insert(0,'/home/claude/rebuilds/lib')
import numpy as np, pandas as pd
from datasets import load
from endpoints import ENDPOINTS
import evaluate as ev
from opera_rebuild import prefilter, ga_select, fit_knn

KEY = sys.argv[1]
NF  = int(sys.argv[2]) if len(sys.argv)>2 else 12
spec = ENDPOINTS[KEY]
df = load(KEY, spec)
tr = df[df.split=="train"].reset_index(drop=True)
te = df[df.split=="test"].reset_index(drop=True)
Xtr = pd.read_parquet(f"cache/padel/{KEY}_train.parquet")
Xte = pd.read_parquet(f"cache/padel/{KEY}_test.parquet")
print(f"{spec['label']}: train {len(tr)} test {len(te)} | PaDEL {Xtr.shape[1]} descriptors")

t=time.time()
A, B, cols = prefilter(Xtr, Xte)
print(f"  after OPERA-style prefilter: {len(cols)} descriptors  ({time.time()-t:.0f}s)")

t=time.time()
sel, q2 = ga_select(A, tr.y.values, n_feat=NF, pop=30, gens=20, seed=0, cv=3, verbose=True)
print(f"  GA selected {len(sel)} descriptors, CV Q2 {q2:.4f}  ({time.time()-t:.0f}s)")
print(f"  {sel}")

p, k, q = fit_knn(A, tr.y.values, B, sel)
print(f"  distance-weighted kNN, k={k} chosen by 5-fold CV (Q2 {q:.4f})")
res = ev.three_tier(te.y.values, p, te.smiles, label=f"OPERA-method rebuild (PaDEL+GA+wkNN, {len(sel)} desc, k={k})")
print()
print(f"PUBLISHED: {spec['published']}")
print(res.round(4).to_string(index=False))
os.makedirs("results", exist_ok=True)
res.to_csv(f"results/{KEY}_opera_rebuild.csv", index=False)
json.dump({"selected":sel,"k":k,"cv_q2":q,"ga_q2":q2}, open(f"results/{KEY}_opera_model.json","w"), indent=1)
np.save(f"results/{KEY}_opera_pred.npy", p)

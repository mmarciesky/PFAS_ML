import pandas as pd, numpy as np
d=pd.read_csv("tox_832.csv")
pc=[c for c in d.columns if c not in ("SMILES","pLD50","cluster")]
cc=d.index[d[pc].notna().all(1)].values
cl=d["cluster"].values
inside=set(cl[cc]); outside=set(cl[np.setdiff1d(np.arange(len(d)),cc)])
strad=inside&outside
n_leak=sum(1 for i in range(len(d)) if i not in set(cc) and cl[i] in strad)
print("total",len(d),"complete-case",len(cc))
print("clusters in cc:",len(inside)," clusters outside:",len(outside))
print("STRADDLING clusters:",len(strad))
print("non-cc molecules sharing a cluster with a cc molecule:",n_leak)
print("-> these are the potential leak rows")

"""Re-score every arm on the PFAS cell with in-sample-BDE molecules removed.

A molecule whose parent appears in BDE_Table.csv had its bonds fitted by the
XGBoost BDE model, so the edge values it receives are optimistic. Those
molecules cannot be used to argue that per-bond BDE generalises.
"""
import os, sys, glob
R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
sys.path.insert(0, R); sys.path.insert(0, os.path.join(R, "lib"))
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
import evaluate as EV

bt = pd.read_csv(r"C:\Users\nateb\Documents\ML\Data\BDE_Table.csv")

def ikey(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) and str(s).strip() else None
    return Chem.MolToInchiKey(m) if m is not None else None

TRAINED = set()
for s in bt.Parent_SMILES.dropna().unique():
    k = ikey(s)
    if k:
        TRAINED.add(k)
print(f"BDE model training parents: {len(TRAINED)} InChIKeys\n")

out = []
for p in sorted(glob.glob(os.path.join(R, "results", "*_gnn_preds.npz"))):
    ep = os.path.basename(p).replace("_gnn_preds.npz", "")
    z = np.load(p, allow_pickle=True)
    obs = z["obs"]
    smi = [str(x) for x in z["smiles"]]
    arms = [k for k in z.files if k not in ("obs", "smiles")]
    run4 = np.array([EV.longest_pf_run(s) >= 4 for s in smi])
    insample = np.array([ikey(s) in TRAINED for s in smi])
    for arm in arms:
        pred = z[arm]
        for tag, mask in [("PFAS all", run4),
                          ("PFAS out-of-sample", run4 & ~insample)]:
            if mask.sum() < 2:
                out.append(dict(endpoint=ep, arm=arm, cell=tag, n=int(mask.sum()),
                                rmse=np.nan)); continue
            m = EV.metrics(obs[mask], pred[mask])
            out.append(dict(endpoint=ep, arm=arm, cell=tag, n=m["n"],
                            rmse=m["rmse"], r2=m["r2"]))
D = pd.DataFrame(out)
D.to_csv(os.path.join(R, "results", "PFAS_CLEAN_RESCORE.csv"), index=False)

for ep in D.endpoint.unique():
    s = D[D.endpoint == ep]
    piv = s.pivot_table(index="arm", columns="cell", values="rmse")
    ns = s.groupby("cell")["n"].max().to_dict()
    print(f"=== {ep}   (PFAS all n={ns.get('PFAS all')}, "
          f"out-of-sample n={ns.get('PFAS out-of-sample')})")
    print(piv.round(4).to_string())
    for base, new in [("gnn+bdescalars", "gnn+bde"), ("gnn", "gnn+bde")]:
        if base in piv.index and new in piv.index:
            for cell in piv.columns:
                b, v = piv.loc[base, cell], piv.loc[new, cell]
                if pd.notna(b) and pd.notna(v) and b:
                    print(f"   {new} vs {base:16s} [{cell:20s}] {100*(v-b)/b:+6.1f}%")
    print()
print("wrote results/PFAS_CLEAN_RESCORE.csv")

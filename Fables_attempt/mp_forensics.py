"""Why does per-bond BDE make melting point so much worse on the PFAS cell?

Candidate explanations, in order of how boring they are:
  (a) one or two molecules with extreme MP dominate a 5-point RMSE
  (b) the BDE values themselves are pathological for these structures
  (c) the molecules are outside the BDE model's applicability domain
  (d) the +bde model is systematically biased on them, not just noisy
"""
import os, sys
R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
sys.path.insert(0, R); sys.path.insert(0, os.path.join(R, "lib"))
os.environ.setdefault("PFAS_MODELS", r"C:\Users\nateb\Documents\ML\ML_Models")
import numpy as np, pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
import evaluate as EV
import graph_features as gfx

z = np.load(os.path.join(R, "results", "melting_point_gnn_preds.npz"),
            allow_pickle=True)
obs = z["obs"]; smi = [str(x) for x in z["smiles"]]
arms = [k for k in z.files if k not in ("obs", "smiles")]
run4 = np.array([EV.longest_pf_run(s) >= 4 for s in smi])
idx = np.where(run4)[0]
print(f"melting point PFAS cell: {len(idx)} molecules\n")

rows = []
for i in idx:
    d = dict(smiles=smi[i][:60], obs=round(float(obs[i]), 1),
             pf_run=EV.longest_pf_run(smi[i]), nF=EV.n_fluorine(smi[i]))
    for a in arms:
        d[a] = round(float(z[a][i]), 1)
    d["err_gnn"] = round(float(z["gnn"][i] - obs[i]), 1)
    d["err_bde"] = round(float(z["gnn+bde"][i] - obs[i]), 1)
    rows.append(d)
D = pd.DataFrame(rows).sort_values("obs")
cols = ["smiles", "pf_run", "nF", "obs", "gnn", "gnn+bde",
        "err_gnn", "err_bde"]
print(D[cols].to_string(index=False))

print("\n--- (a) does one molecule dominate? leave-one-out RMSE ---")
for a in ["gnn", "gnn+bde", "gnn+bdescalars"]:
    if a not in z.files:
        continue
    p = z[a][idx]; o = obs[idx]
    full = np.sqrt(((p - o) ** 2).mean())
    loo = []
    for drop in range(len(idx)):
        m = np.ones(len(idx), bool); m[drop] = False
        loo.append(np.sqrt(((p[m] - o[m]) ** 2).mean()))
    print(f"  {a:16s} full={full:7.2f}  "
          f"drop-worst={min(loo):7.2f}  (dropping mol #{int(np.argmin(loo))})")

print("\n--- (b)/(c) BDE values and domain for these molecules ---")
sub = [smi[i] for i in idx]
maps = gfx.per_bond_bde(sub)
F = gfx.predict_dft_scalars(sub, with_ad=True)
for n, (s, bm) in enumerate(zip(sub, maps)):
    molH = gfx._canon_with_H(s)
    v = np.array(list(bm.values())) if bm else np.array([])
    nb = molH.GetNumBonds() if molH else 0
    ad = [c for c in F.columns if c.endswith("_adsim")]
    adv = {c.replace("_adsim", ""): round(float(F[c].iloc[n]), 3) for c in ad}
    print(f"  #{n} obs={obs[idx[n]]:7.1f}  bonds={nb} scored={len(v)}"
          f"  bde[{v.min():.0f}-{v.max():.0f}]" if len(v) else
          f"  #{n} obs={obs[idx[n]]:7.1f}  bonds={nb} scored=0")
    print(f"      AD similarity: {adv}")

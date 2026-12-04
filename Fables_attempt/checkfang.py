import os, sys
R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
sys.path.insert(0, R); sys.path.insert(0, os.path.join(R, "lib"))
import gnn_run  # sets the env vars
import datasets as DS, endpoints as EP, evaluate as EV
for k in ["hlm_clearance", "rlm_clearance", "ppb_human", "ppb_rat",
          "mdr1_efflux", "solubility_ph68"]:
    try:
        df = DS.load(k, EP.ENDPOINTS[k])
        tr = (df.split == "train").sum(); te = (df.split == "test").sum()
        r4 = sum(EV.longest_pf_run(s) >= 4 for s in df[df.split == "test"].smiles)
        print(f"  {k:18s} train={tr:5d} test={te:5d}  PFAS in test={r4}")
    except Exception as e:
        print(f"  {k:18s} FAILED {type(e).__name__}: {e}")

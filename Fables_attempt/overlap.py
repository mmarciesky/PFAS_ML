"""Two questions:
1. Do any endpoint TEST molecules appear in the BDE model's training parents?
   If so, their edge BDEs are in-sample and flatter the +bde arms.
2. Where real DFT exists, could we substitute it (an oracle arm)?
"""
import os, sys
R = r"C:\Users\nateb\Documents\ML\Fables_attempt\rebuilds"
sys.path.insert(0, R); sys.path.insert(0, os.path.join(R, "lib"))
os.environ.setdefault("PFAS_MODELS", r"C:\Users\nateb\Documents\ML\ML_Models")
_ED = r"C:\Users\nateb\Documents\ML\Fables_attempt"
os.environ.setdefault("OPERA_DIR", os.path.join(_ED, "stage", "opera"))
os.environ.setdefault("FANG_DIR", os.path.join(_ED, "stage", "adme"))
os.environ.setdefault("NICEATM_DIR", os.path.join(_ED, "endpoint_data", "T1_bio_acute_oral_LD50", "data"))
os.environ.setdefault("THYROID_DIR", os.path.join(_ED, "endpoint_data", "T1_bio_thyroid_in_vitro", "data"))
os.environ.setdefault("HODNE_DIR", os.path.join(_ED, "endpoint_data", "T1_env_radiative_efficiency_GWP", "data"))
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
import endpoints as EP, datasets as DS, evaluate as EV

def key_of(s):
    m = Chem.MolFromSmiles(s) if isinstance(s, str) and s.strip() else None
    return Chem.MolToInchiKey(m) if m is not None else None

bt = pd.read_csv(r"C:\Users\nateb\Documents\ML\Data\BDE_Table.csv")
parents = sorted(set(bt.Parent_SMILES.dropna()))
pk = {}
for s in parents:
    k = key_of(s)
    if k:
        pk.setdefault(k, s)
print(f"BDE table: {len(bt)} rows, {len(parents)} unique parents, "
      f"{len(pk)} resolvable InChIKeys")
print(f"  solvent x protonation cells: {bt.groupby(['Solvent','Protonation']).ngroups}")

rows = []
for key in ["boiling_point", "melting_point", "vapour_pressure",
            "water_solubility", "fraction_unbound"]:
    try:
        df = DS.load(key, EP.ENDPOINTS[key])
    except Exception as e:
        print(key, "load failed", e); continue
    te = df[df.split == "test"]
    tr = df[df.split == "train"]
    tek = {key_of(s) for s in te.smiles}
    trk = {key_of(s) for s in tr.smiles}
    tek.discard(None); trk.discard(None)
    ov_te = tek & set(pk)
    ov_tr = trk & set(pk)
    # of the overlapping test molecules, how many are PFAS?
    pfas_ov = 0
    for k in ov_te:
        s = pk[k]
        if EV.longest_pf_run(s) >= 4:
            pfas_ov += 1
    rows.append(dict(endpoint=key, n_test=len(te), test_in_bde_train=len(ov_te),
                     pct_test=round(100*len(ov_te)/max(len(tek),1), 2),
                     n_train=len(tr), train_in_bde_train=len(ov_tr),
                     pfas_overlap=pfas_ov))
print()
print(pd.DataFrame(rows).to_string(index=False))
print("\ntest_in_bde_train = endpoint test molecules whose BDE was an in-sample")
print("fit for the XGBoost BDE model. Those edge values are optimistic.")

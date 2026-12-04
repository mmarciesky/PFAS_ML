"""
02_build_reduction_data.py
Rebuild the SETTLED 5b feature matrix for reduction_potential and cache it, so the
tuning script never has to recompute descriptors.

This reproduces section 5b of 'Other_ML_Models (2).ipynb' exactly:
  gating        : parents only, q0 only, water only
  outlier screen: per-headgroup Tukey fence k=3.0, min headgroup 30, BEFORE any split
  features      : Morgan fp (r=2, 2048) | charge_class one-hot | full RDKit 2D ('all2d',
                  filtered to finite>95% and non-constant -> 186 cols)

The feature question is CLOSED (5b settled it); this script only reproduces the
winning feature set so hyperparameters can be scored on it.

Descriptors are cached WITH their NaNs. Imputation is per-split, from dev medians
only, inside the tuning script -- never globally, or the holdout would leak.

Writes improve/_cache/reduction_5b.npz and reduction_5b_meta.json
"""
import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.preprocessing import OneHotEncoder

RDLogger.DisableLog("rdApp.*")

ML = r"C:\Users\nateb\Documents\ML"
DATA_DIR = os.path.join(ML, "Data")
CACHE = os.path.join(ML, "ML_Models", "improve", "_cache")
OUT_DIR = os.path.join(ML, "ML_Models", "improve", "_out")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

N_BITS, FP_RADIUS = 2048, 2
TUKEY_K, MIN_HG_SIZE = 3.0, 30
TARGET = "reduction_potential_V_vs_SHE"

main_df = pd.read_csv(os.path.join(DATA_DIR, "main_table.csv"), low_memory=False)
print(f"main_df {len(main_df):,} rows")

smi_col = "canonical_smiles" if "canonical_smiles" in main_df.columns else "Smiles"


def _formal_charge(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return np.nan if m is None else Chem.GetFormalCharge(m)


def _is_radical(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return np.nan if m is None else bool(Descriptors.NumRadicalElectrons(m) > 0)


CHARGE_TO_EXCESS = {"q0": 0, "q-1": -1, "q+1": 1}
if "formal_charge" not in main_df.columns:
    main_df["formal_charge"] = main_df[smi_col].map(_formal_charge)
if "is_radical" not in main_df.columns:
    main_df["is_radical"] = main_df[smi_col].map(_is_radical)
if "excess_charge" not in main_df.columns:
    if "Charge" in main_df.columns:
        main_df["excess_charge"] = main_df["Charge"].map(CHARGE_TO_EXCESS)
    else:
        main_df["excess_charge"] = main_df["protonation_state"].map(
            {"neutral": 0, "anionic": -1, "cationic": 1})
main_df["is_radical"] = main_df["is_radical"].astype(bool)
main_df["charge_class"] = np.where(
    main_df["formal_charge"] < 0, "Anionic",
    np.where(main_df["formal_charge"] > 0, "Cationic", "Neutral"))

m = main_df[TARGET].notna() & (~main_df["is_radical"]) & (main_df["excess_charge"] == 0) \
    & (main_df["Solvent"] == "Water")
sub = main_df[m].copy()
print(f"{TARGET}: {len(sub):,} rows, {sub['Inchikey'].nunique():,} molecules (after gating)")


# ---------------------------------------------------------------- Tukey screen (5b)
def tukey_bounds(values, k=TUKEY_K):
    q1, q3 = np.nanpercentile(np.asarray(values, float), [25, 75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


hg = sub["headgroup"].fillna("None")
g_lo, g_hi = tukey_bounds(sub[TARGET].values)
keep = pd.Series(False, index=sub.index)
for name, part in sub.groupby(hg):
    lo, hi = tukey_bounds(part[TARGET].values) if len(part) >= MIN_HG_SIZE else (g_lo, g_hi)
    keep.loc[part.index] = (part[TARGET] >= lo) & (part[TARGET] <= hi)
dropped = sub[~keep]
sub = sub[keep].copy()
print(f"Tukey screen: kept {len(sub):,}, dropped {len(dropped):,}")
print(dropped[[TARGET, "headgroup", "charge_class"]].sort_values(TARGET).to_string())


# ---------------------------------------------------------------- features
def smiles_to_fp(s):
    mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if mol is None:
        return np.zeros(N_BITS)
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, N_BITS))


fp = np.vstack(sub["canonical_smiles"].apply(smiles_to_fp).values)

enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
chg = enc.fit_transform(sub[["charge_class"]])
print("charge_class categories:", list(enc.categories_[0]))

ALL_2D = list(Descriptors.CalcMolDescriptors(Chem.MolFromSmiles("CC(=O)[O-]")))
rows = []
for s in sub["canonical_smiles"]:
    mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if mol is None:
        rows.append({k: np.nan for k in ALL_2D})
        continue
    d = Descriptors.CalcMolDescriptors(mol)
    rows.append({k: d.get(k, np.nan) for k in ALL_2D})
desc = pd.DataFrame(rows, index=sub.index).apply(pd.to_numeric, errors="coerce")
desc = desc.replace([np.inf, -np.inf], np.nan)
keepc = (desc.notna().mean() > 0.95) & (desc.std(skipna=True).fillna(0.0) > 1e-8)
desc = desc.loc[:, keepc]
print(f"all2d: keeping {desc.shape[1]} of {len(keepc)} RDKit 2D descriptors")

N_CAT = fp.shape[1] + chg.shape[1]
X = np.hstack([fp, chg, desc.values]).astype(float)
y = sub[TARGET].values.astype(float)
groups = sub["Inchikey"].values.astype(str)
charge = sub["charge_class"].values.astype(str)

print(f"X {X.shape}  N_CAT {N_CAT}  y range [{y.min():.3f}, {y.max():.3f}]")
np.savez_compressed(os.path.join(CACHE, "reduction_5b.npz"),
                    X=X, y=y, groups=groups, charge=charge)
json.dump({"n_cat": int(N_CAT), "descriptor_cols": list(desc.columns),
           "target": TARGET, "n_rows": int(len(sub)),
           "n_molecules": int(sub["Inchikey"].nunique()),
           "n_dropped_tukey": int(len(dropped)),
           "charge_categories": list(enc.categories_[0])},
          open(os.path.join(CACHE, "reduction_5b_meta.json"), "w"), indent=2)
print("cached ->", os.path.join(CACHE, "reduction_5b.npz"))

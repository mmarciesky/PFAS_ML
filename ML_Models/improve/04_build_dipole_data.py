"""
04_build_dipole_data.py
Rebuild the SETTLED 5c feature matrix for dipole_moment and cache it.

Reproduces section 5c of 'Other_ML_Models (2).ipynb':
  gating        : parents only, q0 only, all four solvents
  outlier screen: per-headgroup Tukey fence k=3.0 STRATIFIED BY charge_class
                  (5c showed the unstratified fence drops only anions and flatters
                  every MAE measured on it), applied BEFORE any split
  features      : Morgan fp (r=2, 2048) | solvent one-hot | charge_class one-hot
                  | full RDKit 2D ('all2d' -> 186 cols)

5c settled: descriptors help; one JOINT model with charge_class as a feature beats
one model per charge class; splitting by solvent is worse; per-class conformal
quantiles fix the intervals. None of that is re-litigated here.

Descriptors cached WITH NaNs -- imputation is per-split from dev medians only.
Writes improve/_cache/dipole_5c.npz and dipole_5c_meta.json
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
HERE = os.path.join(ML, "ML_Models", "improve")
CACHE = os.path.join(HERE, "_cache")
os.makedirs(CACHE, exist_ok=True)

N_BITS, FP_RADIUS = 2048, 2
TUKEY_K, MIN_HG_SIZE = 3.0, 30
TARGET = "dipole_moment_debye"

main_df = pd.read_csv(os.path.join(ML, "Data", "main_table.csv"), low_memory=False)
smi_col = "canonical_smiles" if "canonical_smiles" in main_df.columns else "Smiles"


def _formal_charge(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return np.nan if m is None else Chem.GetFormalCharge(m)


def _is_radical(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return np.nan if m is None else bool(Descriptors.NumRadicalElectrons(m) > 0)


if "formal_charge" not in main_df.columns:
    main_df["formal_charge"] = main_df[smi_col].map(_formal_charge)
if "is_radical" not in main_df.columns:
    main_df["is_radical"] = main_df[smi_col].map(_is_radical)
if "excess_charge" not in main_df.columns:
    if "Charge" in main_df.columns:
        main_df["excess_charge"] = main_df["Charge"].map({"q0": 0, "q-1": -1, "q+1": 1})
    else:
        main_df["excess_charge"] = main_df["protonation_state"].map(
            {"neutral": 0, "anionic": -1, "cationic": 1})
main_df["is_radical"] = main_df["is_radical"].astype(bool)
main_df["charge_class"] = np.where(
    main_df["formal_charge"] < 0, "Anionic",
    np.where(main_df["formal_charge"] > 0, "Cationic", "Neutral"))

m = main_df[TARGET].notna() & (~main_df["is_radical"]) & (main_df["excess_charge"] == 0)
sub = main_df[m].copy()
print(f"{TARGET}: {len(sub):,} rows, {sub['Inchikey'].nunique():,} molecules (after gating)")
print(sub.groupby("charge_class")[TARGET].agg(["count", "mean", "std", "min", "max"]).round(3).to_string())


# ------------------------------------------------ stratified Tukey screen (5c)
def tukey_bounds(v, k=TUKEY_K):
    q1, q3 = np.nanpercentile(np.asarray(v, float), [25, 75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def screen(df, stratify_by="charge_class"):
    keeps, drops = [], []
    for val, part in df.groupby(df[stratify_by]):
        hg = part["headgroup"].fillna("None")
        g_lo, g_hi = tukey_bounds(part[TARGET].values)
        keep = pd.Series(False, index=part.index)
        for name, grp in part.groupby(hg):
            lo, hi = tukey_bounds(grp[TARGET].values) if len(grp) >= MIN_HG_SIZE else (g_lo, g_hi)
            keep.loc[grp.index] = (grp[TARGET] >= lo) & (grp[TARGET] <= hi)
        keeps.append(part[keep])
        drops.append(part[~keep])
    return pd.concat(keeps).sort_index(), pd.concat(drops).sort_index()


sub, dropped = screen(sub)
print(f"\nstratified Tukey screen: kept {len(sub):,}, dropped {len(dropped):,}")
if len(dropped):
    print(dropped.groupby("charge_class")[TARGET].agg(["count", "min", "max"]).round(3).to_string())


# ------------------------------------------------ features
def smiles_to_fp(s):
    mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if mol is None:
        return np.zeros(N_BITS)
    return np.array(AllChem.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, N_BITS))


fp = np.vstack(sub["canonical_smiles"].apply(smiles_to_fp).values)

enc_solv = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
solv = enc_solv.fit_transform(sub[["Solvent"]])
enc_chg = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
chg = enc_chg.fit_transform(sub[["charge_class"]])
print("solvent categories:", list(enc_solv.categories_[0]))
print("charge categories :", list(enc_chg.categories_[0]))

# Descriptors depend on the structure only, so compute once per unique SMILES.
ALL_2D = list(Descriptors.CalcMolDescriptors(Chem.MolFromSmiles("CC(=O)[O-]")))
uniq = sub["canonical_smiles"].drop_duplicates()
cache = {}
for s in uniq:
    mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    if mol is None:
        cache[s] = {k: np.nan for k in ALL_2D}
        continue
    vals = Descriptors.CalcMolDescriptors(mol)          # one call per molecule
    cache[s] = {k: vals.get(k, np.nan) for k in ALL_2D}
desc = pd.DataFrame([cache[s] for s in sub["canonical_smiles"]], index=sub.index)
desc = desc.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
keepc = (desc.notna().mean() > 0.95) & (desc.std(skipna=True).fillna(0.0) > 1e-8)
desc = desc.loc[:, keepc]
print(f"all2d: keeping {desc.shape[1]} of {len(keepc)} RDKit 2D descriptors")

N_CAT = fp.shape[1] + solv.shape[1] + chg.shape[1]
X = np.hstack([fp, solv, chg, desc.values]).astype(float)
y = sub[TARGET].values.astype(float)
groups = sub["Inchikey"].values.astype(str)
charge = sub["charge_class"].values.astype(str)
solvent = sub["Solvent"].values.astype(str)

print(f"X {X.shape}  N_CAT {N_CAT}  y range [{y.min():.3f}, {y.max():.3f}]")
np.savez_compressed(os.path.join(CACHE, "dipole_5c.npz"),
                    X=X, y=y, groups=groups, charge=charge, solvent=solvent)
json.dump({"n_cat": int(N_CAT), "n_fp": int(fp.shape[1]),
           "n_solvent": int(solv.shape[1]), "n_charge": int(chg.shape[1]),
           "descriptor_cols": list(desc.columns), "target": TARGET,
           "n_rows": int(len(sub)), "n_molecules": int(sub["Inchikey"].nunique()),
           "n_dropped_tukey": int(len(dropped)),
           "solvent_categories": list(enc_solv.categories_[0]),
           "charge_categories": list(enc_chg.categories_[0])},
          open(os.path.join(CACHE, "dipole_5c_meta.json"), "w"), indent=2)
print("cached ->", os.path.join(CACHE, "dipole_5c.npz"))

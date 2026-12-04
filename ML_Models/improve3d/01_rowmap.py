"""01_rowmap.py -- recover the per-row SMILES for the two CACHED feature matrices.

The cached matrices in improve/_cache/ hold X, y, groups, charge (and solvent for
dipole) but NOT the SMILES, and the 3D block has to line up with them row for row.
So the gating + Tukey screen of 02_build_reduction_data.py / 04_build_dipole_data.py
is replayed here, and the result is VERIFIED against the cached arrays element by
element (y, groups, charge, solvent). If any check fails the script stops: an
unverified row map would silently misalign every 3D feature.

Writes _cache/rows_reduction.csv, _cache/rows_dipole.csv
"""
import os, sys, json
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

ML = r"C:\Users\nateb\Documents\ML"
OLD_CACHE = os.path.join(ML, "ML_Models", "improve", "_cache")
HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "_cache")
OUT = os.path.join(HERE, "_out")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
log = open(os.path.join(OUT, "01_rowmap.txt"), "w", encoding="utf-8")


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log.write(s + "\n")
    log.flush()


TUKEY_K, MIN_HG_SIZE = 3.0, 30

main_df = pd.read_csv(os.path.join(ML, "Data", "main_table.csv"), low_memory=False)
main_df["is_radical"] = main_df["is_radical"].astype(bool)
main_df["charge_class"] = np.where(
    main_df["formal_charge"] < 0, "Anionic",
    np.where(main_df["formal_charge"] > 0, "Cationic", "Neutral"))


def tukey_bounds(v, k=TUKEY_K):
    q1, q3 = np.nanpercentile(np.asarray(v, float), [25, 75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def screen_plain(df, target):
    hg = df["headgroup"].fillna("None")
    g_lo, g_hi = tukey_bounds(df[target].values)
    keep = pd.Series(False, index=df.index)
    for name, part in df.groupby(hg):
        lo, hi = tukey_bounds(part[target].values) if len(part) >= MIN_HG_SIZE else (g_lo, g_hi)
        keep.loc[part.index] = (part[target] >= lo) & (part[target] <= hi)
    return df[keep].copy(), df[~keep]


def screen_stratified(df, target, stratify_by="charge_class"):
    keeps, drops = [], []
    for val, part in df.groupby(df[stratify_by]):
        hg = part["headgroup"].fillna("None")
        g_lo, g_hi = tukey_bounds(part[target].values)
        keep = pd.Series(False, index=part.index)
        for name, grp in part.groupby(hg):
            lo, hi = tukey_bounds(grp[target].values) if len(grp) >= MIN_HG_SIZE else (g_lo, g_hi)
            keep.loc[grp.index] = (grp[target] >= lo) & (grp[target] <= hi)
        keeps.append(part[keep])
        drops.append(part[~keep])
    return pd.concat(keeps).sort_index(), pd.concat(drops).sort_index()


def verify(name, sub, npz_path, target, has_solvent):
    z = np.load(npz_path, allow_pickle=True)
    ok = True
    if len(sub) != len(z["y"]):
        p(f"  !! {name}: row count {len(sub)} vs cached {len(z['y'])}")
        return False
    checks = [("y", sub[target].values.astype(float), z["y"].astype(float)),
              ("groups", sub["Inchikey"].values.astype(str), z["groups"].astype(str)),
              ("charge", sub["charge_class"].values.astype(str), z["charge"].astype(str))]
    if has_solvent:
        checks.append(("solvent", sub["Solvent"].values.astype(str), z["solvent"].astype(str)))
    for label, a, b in checks:
        if label == "y":
            same = np.allclose(a, b, rtol=0, atol=1e-12)
        else:
            same = bool((a == b).all())
        p(f"  {name} {label:<8s} identical: {same}")
        ok = ok and same
    return ok


# ------------------------------------------------------------------ reduction (5b)
T_RED = "reduction_potential_V_vs_SHE"
m = (main_df[T_RED].notna() & (~main_df["is_radical"])
     & (main_df["excess_charge"] == 0) & (main_df["Solvent"] == "Water"))
red = main_df[m].copy()
p(f"reduction gated: {len(red)} rows, {red['Inchikey'].nunique()} molecules")
red, red_drop = screen_plain(red, T_RED)
p(f"reduction after Tukey: kept {len(red)}, dropped {len(red_drop)}")
p("reduction charge classes:", red["charge_class"].value_counts().to_dict())
ok_red = verify("reduction", red, os.path.join(OLD_CACHE, "reduction_5b.npz"), T_RED, False)

# ------------------------------------------------------------------ dipole (5c)
T_DIP = "dipole_moment_debye"
m = (main_df[T_DIP].notna() & (~main_df["is_radical"]) & (main_df["excess_charge"] == 0))
dip = main_df[m].copy()
p(f"\ndipole gated: {len(dip)} rows, {dip['Inchikey'].nunique()} molecules")
dip, dip_drop = screen_stratified(dip, T_DIP)
p(f"dipole after stratified Tukey: kept {len(dip)}, dropped {len(dip_drop)}")
p("dipole charge classes:", dip["charge_class"].value_counts().to_dict())
ok_dip = verify("dipole", dip, os.path.join(OLD_CACHE, "dipole_5c.npz"), T_DIP, True)

if not (ok_red and ok_dip):
    p("\nABORT: row map does not reproduce the cached matrices. Nothing written.")
    log.close()
    sys.exit(1)

cols = ["canonical_smiles", "Inchikey", "charge_class", "Solvent"]
red[cols + [T_RED]].to_csv(os.path.join(CACHE, "rows_reduction.csv"), index=False)
dip[cols + [T_DIP]].to_csv(os.path.join(CACHE, "rows_dipole.csv"), index=False)
p("\nrow maps verified and written.")

# target-distribution context asked for in the brief
for nm, df_, t in [("reduction", red, T_RED), ("dipole", dip, T_DIP)]:
    v = df_[t].values.astype(float)
    q1, q3 = np.percentile(v, [25, 75])
    lo, hi = np.percentile(v, [20, 80])
    med = np.median(v)
    p(f"{nm}: n={len(v)} median {med:.3f} IQR {q3-q1:.3f} "
      f"middle60 [{lo:.3f},{hi:.3f}] frac within +/-0.25 of median "
      f"{np.mean(np.abs(v-med)<=0.25):.3f}")

allsmi = pd.unique(np.concatenate([red["canonical_smiles"].values,
                                   dip["canonical_smiles"].values]))
p(f"\nunique SMILES needing a conformer: {len(allsmi)}")
pd.Series(allsmi, name="canonical_smiles").to_csv(
    os.path.join(CACHE, "smiles_todo.csv"), index=False)
log.close()

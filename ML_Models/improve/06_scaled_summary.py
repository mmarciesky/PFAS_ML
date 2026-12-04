"""
06_scaled_summary.py
TASK 4 -- regenerate the model summary with SCALE-RELATIVE error columns.

Why: R2 is 1 - SSE/SST, so it is inflated by a wide target distribution. A model can
post R2 0.90 while its typical error is a fifth of the interquartile range, which is
what dipole does. Judging by MAE against where the data actually lives puts the six
models in a different order from the R2-driven 'verdict' column.

Writes a NEW file -- model_analysis_summary_scaled.csv -- and does NOT touch
model_analysis_summary.csv or partition_analysis_summary.csv. Every original column
from both files is carried through unchanged.

Added columns:
  prop_IQR, prop_SD, prop_p1, prop_p99, prop_p1_p99_range, prop_min, prop_max, prop_n
      the target's own spread, measured on the rows the model is allowed to train on
      (same gating the notebook uses: parents only, q0 only, water-only for redox)
  MAE_over_IQR     MAE / IQR                      <- the column the verdict uses
  MAE_over_SD      MAE / SD
  MAE_pct_p1_p99   100 * MAE / (p99 - p1)
  verdict_scaled   STRONG / USABLE / WEAK from MAE_over_IQR (thresholds below)
  verdict_original the existing R2-driven verdict, kept for comparison

THRESHOLD, and it is a judgement call, not a derived constant:
  STRONG  MAE/IQR <= 0.15   typical error under a seventh of the central spread, so
                            the model separates molecules well inside one quartile
  USABLE  0.15 < MAE/IQR <= 0.33
  WEAK    MAE/IQR > 0.33    typical error is a third or more of the IQR, so the model
                            cannot reliably tell a 1st-quartile molecule from a
                            3rd-quartile one -- fine for coarse ranking, not for a
                            number you would quote
0.33 is where the error reaches a third of the IQR; 0.15 is roughly where the six
models' MAE/IQR values themselves fall into two clusters (0.07-0.12 and 0.16-0.41),
so it separates the existing population rather than being imposed on it.
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

ML = r"C:\Users\nateb\Documents\ML"
MODEL_DIR = os.path.join(ML, "ML_Models")
HERE = os.path.join(MODEL_DIR, "improve")
OUT_DIR = os.path.join(HERE, "_out")
os.makedirs(OUT_DIR, exist_ok=True)

REPORT = []


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    REPORT.append(line)


# ---------------------------------------------------------------- property spreads
main_df = pd.read_csv(os.path.join(ML, "Data", "main_table.csv"), low_memory=False)
smi_col = "canonical_smiles" if "canonical_smiles" in main_df.columns else "Smiles"
if "formal_charge" not in main_df.columns:
    main_df["formal_charge"] = main_df[smi_col].map(
        lambda s: np.nan if Chem.MolFromSmiles(s) is None else Chem.GetFormalCharge(Chem.MolFromSmiles(s)))
if "is_radical" not in main_df.columns:
    main_df["is_radical"] = main_df[smi_col].map(
        lambda s: np.nan if Chem.MolFromSmiles(s) is None
        else bool(Descriptors.NumRadicalElectrons(Chem.MolFromSmiles(s)) > 0))
if "excess_charge" not in main_df.columns:
    main_df["excess_charge"] = main_df["Charge"].map({"q0": 0, "q-1": -1, "q+1": 1}) \
        if "Charge" in main_df.columns else \
        main_df["protonation_state"].map({"neutral": 0, "anionic": -1, "cationic": 1})
main_df["is_radical"] = main_df["is_radical"].astype(bool)

GATES = {
    "dipole_moment_debye":          dict(water_only=False),
    "homo_lumo_gap_eV":             dict(water_only=False),
    "oxidation_potential_V_vs_SHE": dict(water_only=True),
    "reduction_potential_V_vs_SHE": dict(water_only=True),
    "logKow":                       dict(water_only=False),
    "logKaw":                       dict(water_only=False),
}


def spread(target):
    if target not in main_df.columns:
        return None
    m = main_df[target].notna() & (~main_df["is_radical"]) & (main_df["excess_charge"] == 0)
    if GATES.get(target, {}).get("water_only"):
        m &= (main_df["Solvent"] == "Water")
    v = main_df.loc[m, target].astype(float).values
    q1, q3 = np.percentile(v, [25, 75])
    p1, p99 = np.percentile(v, [1, 99])
    return dict(prop_n=int(len(v)), prop_IQR=float(q3 - q1), prop_SD=float(np.std(v, ddof=1)),
                prop_p1=float(p1), prop_p99=float(p99), prop_p1_p99_range=float(p99 - p1),
                prop_min=float(v.min()), prop_max=float(v.max()),
                prop_source="Data/main_table.csv, gated rows")


# BDE lives in its own table, not main_table.
def bde_spread():
    for name in ["BDE_Table_outliers_removed.csv", "BDE_Table.csv"]:
        p = os.path.join(ML, "Data", name)
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p, low_memory=False)
        col = next((c for c in df.columns if c.lower().startswith("bde")), None)
        if col is None:
            continue
        v = pd.to_numeric(df[col], errors="coerce").dropna().values
        q1, q3 = np.percentile(v, [25, 75])
        p1, p99 = np.percentile(v, [1, 99])
        return dict(prop_n=int(len(v)), prop_IQR=float(q3 - q1), prop_SD=float(np.std(v, ddof=1)),
                    prop_p1=float(p1), prop_p99=float(p99), prop_p1_p99_range=float(p99 - p1),
                    prop_min=float(v.min()), prop_max=float(v.max()),
                    prop_source=f"Data/{name}:{col}")
    return None


# ---------------------------------------------------------------- assemble
elec = pd.read_csv(os.path.join(MODEL_DIR, "model_analysis_summary.csv"))
part = pd.read_csv(os.path.join(MODEL_DIR, "partition_analysis_summary.csv"))
elec["source_file"] = "model_analysis_summary.csv"
part["source_file"] = "partition_analysis_summary.csv"
df = pd.concat([elec, part], ignore_index=True)

# BDE: appended from its deployed metadata, clearly marked -- it is not in either CSV.
bde_meta = json.load(open(os.path.join(MODEL_DIR, "model_metadata.json")))
perf = bde_meta["performance"]
bde_rows = [{
    "model": "BDE (deployed, Oct 2026)", "target": bde_meta["training_info"]["target"],
    "unit": bde_meta["training_info"].get("units"),
    "molecules": bde_meta["training_info"].get("n_dev_parents"),
    "rows": bde_meta["training_info"].get("n_dev_samples"),
    "MAE": perf["cv_mae"], "RMSE": perf["cv_rmse"], "R2": perf["cv_r2"],
    "baseline_MAE": perf.get("baseline_cv_mae"),
    "holdout_MAE": perf.get("holdout_mae"), "holdout_R2": perf.get("holdout_r2"),
    "verdict": None, "source_file": "model_metadata.json (appended)"}]
arch = os.path.join(MODEL_DIR, "_archive_pre_october_2026", "model_metadata_parent_holdout.json")
if os.path.exists(arch):
    a = json.load(open(arch))["performance"]
    bde_rows.append({
        "model": "BDE (archived parent-holdout, Jun 2026)", "target": "BDE_wB97X-V",
        "unit": "kcal/mol", "MAE": a["cv_mae"], "RMSE": a["cv_rmse"], "R2": a["cv_r2"],
        "holdout_MAE": a["holdout_mae"], "holdout_R2": a["holdout_r2"], "verdict": None,
        "source_file": "_archive_pre_october_2026/model_metadata_parent_holdout.json (appended)"})
df = pd.concat([df, pd.DataFrame(bde_rows)], ignore_index=True)

stats = []
for _, r in df.iterrows():
    s = bde_spread() if str(r["target"]).startswith("BDE") else spread(r["target"])
    stats.append(s or {})
df = pd.concat([df, pd.DataFrame(stats)], axis=1)

# ------------------------------------------------------------------ deployed-model MAE
# model_analysis_summary.csv was written BEFORE sections 5b/5c were promoted, so its
# dipole and reduction MAEs belong to the retired v3 models. The deployed artifacts'
# own metadata, and the five-seed repeated-holdout means measured in scripts 03/05 of
# this folder, are both better estimates -- carry all three so the verdict can be read
# against each.
DEPLOYED = {"dipole_moment": "dipole_moment_metadata.json",
            "homo_lumo_gap": "homo_lumo_gap_metadata.json",
            "oxidation_potential": "oxidation_potential_metadata.json",
            "reduction_potential": "reduction_potential_metadata.json"}
FIVE_SEED = {}   # filled from this folder's own runs, if they exist
p = os.path.join(OUT_DIR, "03_reduction_tune.json")
if os.path.exists(p):
    r = json.load(open(p))["fixed_select"]
    FIVE_SEED["reduction_potential"] = (r["mae_mean"], r["mae_sd"], r["r2_mean"])
p = os.path.join(OUT_DIR, "05_dipole_experiments.json")
if os.path.exists(p):
    r = json.load(open(p))["baseline: 5c config, FIXED params"]
    FIVE_SEED["dipole_moment"] = (r["mae_mean"], r["mae_sd"], r["r2_mean"])

dep_mae, dep_r2, dep_date, fs_mae, fs_sd, fs_r2 = [], [], [], [], [], []
for _, r in df.iterrows():
    f = DEPLOYED.get(str(r["model"]))
    h, dt = {}, None
    if f and os.path.exists(os.path.join(MODEL_DIR, f)):
        m = json.load(open(os.path.join(MODEL_DIR, f)))
        h, dt = m.get("holdout") or {}, m.get("date_trained")
    dep_mae.append(h.get("mae")); dep_r2.append(h.get("r2")); dep_date.append(dt)
    v = FIVE_SEED.get(str(r["model"]), (None, None, None))
    fs_mae.append(v[0]); fs_sd.append(v[1]); fs_r2.append(v[2])
df["deployed_holdout_MAE"] = dep_mae
df["deployed_holdout_R2"] = dep_r2
df["deployed_date_trained"] = dep_date
df["five_seed_MAE_mean"] = fs_mae
df["five_seed_MAE_sd"] = fs_sd
df["five_seed_R2_mean"] = fs_r2

df["MAE_over_IQR"] = df["MAE"] / df["prop_IQR"]
df["MAE_over_SD"] = df["MAE"] / df["prop_SD"]
df["MAE_pct_p1_p99"] = 100.0 * df["MAE"] / df["prop_p1_p99_range"]

STRONG_MAX, USABLE_MAX = 0.15, 0.33


def verdict_scaled(x):
    if not np.isfinite(x):
        return None
    return "STRONG" if x <= STRONG_MAX else ("USABLE" if x <= USABLE_MAX else "WEAK")


df["deployed_MAE_over_IQR"] = df["deployed_holdout_MAE"] / df["prop_IQR"]
df["five_seed_MAE_over_IQR"] = df["five_seed_MAE_mean"] / df["prop_IQR"]

df["verdict_original"] = df["verdict"]
df["verdict_scaled"] = df["MAE_over_IQR"].map(verdict_scaled)
df["verdict_scaled_deployed"] = df["deployed_MAE_over_IQR"].map(
    lambda x: verdict_scaled(x) if x is not None and np.isfinite(x) else None)
df["verdict_scaled_five_seed"] = df["five_seed_MAE_over_IQR"].map(
    lambda x: verdict_scaled(x) if x is not None and np.isfinite(x) else None)
df["verdict_rule"] = (f"MAE/IQR <= {STRONG_MAX} STRONG; "
                      f"<= {USABLE_MAX} USABLE; else WEAK")
df = df.drop(columns=["verdict"]).sort_values("MAE_over_IQR")

out_csv = os.path.join(MODEL_DIR, "model_analysis_summary_scaled.csv")
df.to_csv(out_csv, index=False)

show = ["model", "unit", "MAE", "R2", "prop_IQR", "MAE_over_IQR", "MAE_over_SD",
        "MAE_pct_p1_p99", "verdict_original", "verdict_scaled"]
say("MAE judged against where the data lives (sorted by MAE/IQR):")
say(df[show].to_string(index=False,
                       float_format=lambda v: f"{v:.4f}" if abs(v) < 1000 else f"{v:.1f}"))
say("")
say(f"verdict rule: MAE/IQR <= {STRONG_MAX} -> STRONG; <= {USABLE_MAX} -> USABLE; "
    f"else WEAK  (a judgement threshold, see the docstring)")
say("")
changed = df[df["verdict_original"].notna() &
             (df["verdict_original"] != df["verdict_scaled"])]
if len(changed):
    say("verdict changes vs the R2-driven column:")
    for _, r in changed.iterrows():
        say(f"  {r['model']:<22s} {r['verdict_original']} -> {r['verdict_scaled']}  "
            f"(R2 {r['R2']:.3f} but MAE/IQR {r['MAE_over_IQR']:.3f})")
else:
    say("no verdict changes")
say("")
say("Caveat that matters: model_analysis_summary.csv predates the promotion of "
    "sections 5b/5c, so its dipole and reduction MAEs are the RETIRED v3 models'. "
    "Against the deployed artifacts and this folder's five-seed means:")
cols2 = ["model", "MAE", "MAE_over_IQR", "deployed_holdout_MAE", "deployed_MAE_over_IQR",
         "verdict_scaled_deployed", "five_seed_MAE_mean", "five_seed_MAE_sd",
         "five_seed_MAE_over_IQR", "verdict_scaled_five_seed", "deployed_date_trained"]
say(df[df["deployed_holdout_MAE"].notna()][cols2].to_string(
    index=False, float_format=lambda v: f"{v:.4f}"))
say("")
say("The deployed holdout MAE is ONE 15% grouped holdout (seed 42); the five-seed "
    "mean is the more honest figure and is what the verdict should rest on.")
say("")
say(f"wrote {out_csv}")
say("model_analysis_summary.csv and partition_analysis_summary.csv were NOT modified.")

open(os.path.join(OUT_DIR, "06_scaled_summary.txt"), "w", encoding="utf-8").write(
    "\n".join(REPORT))

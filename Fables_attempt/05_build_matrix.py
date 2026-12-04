"""
05_build_matrix.py  --  Assemble one table to test on.

Columns come in three kinds:

  label        NeglogLD50 from LDToxDB (rat acute oral, the standard benchmark)
  baseline     RDKit 2D descriptors -- what a competent model uses without you
  DFT          your six property models' predictions, plus their domain flags

Also assigns each molecule to a structural cluster. Clusters matter twice
over: folds must split on them, or PFOA trains while PFNA tests and the score
is a lie; and the bootstrap must resample them, or it will treat a homologous
series as independent evidence.

Speed note: every model here wants a Morgan fingerprint and some want RDKit
descriptors. Computing those once and reusing them is the difference between
a minute and an hour. But reusing them by hand risks drifting from your own
prediction code, so the script checks itself against predict_with_confidence
on a sample and refuses to continue if the two disagree.

Writes matrix/modeling_matrix.csv and reports/05_matrix.txt
"""

import json, pickle, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors
from rdkit.DataStructs import CreateFromBitString
RDLogger.DisableLog("rdApp.*")

ML   = Path(r"C:\Users\nateb\Documents\ML")
TOX  = ML / "Toxicology_Model" / "Data"
HERE = ML / "Fables_attempt"
MODELS = ML / "ML_Models"
for d in ["reports", "matrix"]:
    (HERE / d).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ML / "src"))
sys.path.insert(0, str(ML / "App"))
import property_utils as PU
import partition_utils as QU

SOLVENT_FOR_TOX = "Water"
CLUSTER_SIM = 0.35          # matches the in-domain cutoff used in your notes
FP_R, FP_B = 2, 2048

LINES = []
def say(s=""):
    print(s, flush=True)
    LINES.append(str(s))

# ------------------------------------------------------------------- labels
raw = pd.read_csv(TOX / "ldtoxdb-classified.csv", low_memory=False)
say(f"LDToxDB rows                 {len(raw)}")
df = raw[["SMI", "NeglogLD50"]].rename(columns={"SMI": "smiles", "NeglogLD50": "y"})
df = df.dropna()
df["y"] = pd.to_numeric(df["y"], errors="coerce")
df = df.dropna(subset=["y"])

mols, canon = [], []
for s in df["smiles"]:
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    mols.append(m)
    canon.append(Chem.MolToSmiles(m) if m is not None else None)
df["mol"] = mols
df["canonical_smiles"] = canon
df = df[df["mol"].notna()].copy()
say(f"parsed by RDKit              {len(df)}")

# One row per structure. Duplicated structures get averaged, and the count is
# kept because it scales how noisy that molecule's label is.
grp = df.groupby("canonical_smiles").agg(y=("y", "mean"), n_records=("y", "size")).reset_index()
df = grp.merge(df.drop_duplicates("canonical_smiles")[["canonical_smiles", "mol"]],
               on="canonical_smiles", how="left")
say(f"unique structures            {len(df)}")
say(f"y mean / sd                  {df['y'].mean():.3f} / {df['y'].std():.3f}")
say()

# --------------------------------------------- fingerprints and descriptors
t0 = time.time()
FPS, DESC = [], []
for m in df["mol"]:
    FPS.append(AllChem.GetMorganFingerprintAsBitVect(m, FP_R, nBits=FP_B))
    try:
        DESC.append(dict(Descriptors.CalcMolDescriptors(m)))
    except Exception:
        DESC.append({})
desc_df = pd.DataFrame(DESC).apply(pd.to_numeric, errors="coerce")
say(f"descriptors computed         {desc_df.shape} in {time.time()-t0:.0f}s")

# A descriptor that is constant, or missing for many molecules, adds nothing
# and can break a linear model. Drop it here rather than debugging it later.
keep = [c for c in desc_df.columns
        if desc_df[c].notna().mean() > 0.98 and desc_df[c].std(skipna=True) > 0]
desc_df = desc_df[keep]
desc_df = desc_df.fillna(desc_df.median(numeric_only=True))
desc_df = desc_df.replace([np.inf, -np.inf], np.nan)
desc_df = desc_df.fillna(desc_df.median(numeric_only=True))
BASE_COLS = [f"desc__{c}" for c in desc_df.columns]
desc_df.columns = BASE_COLS
say(f"baseline descriptor columns  {len(BASE_COLS)}")

df["n_F"] = [sum(1 for a in m.GetAtoms() if a.GetSymbol() == "F") for m in df["mol"]]
df["has_F"] = df["n_F"] > 0
df["formal_charge"] = [Chem.GetFormalCharge(m) for m in df["mol"]]
say(f"fluorinated molecules        {int(df['has_F'].sum())}")
say()

# ------------------------------------------------------- your DFT models
PROPERTY = {"dipole_moment": True, "homo_lumo_gap": True,
            "oxidation_potential": False, "reduction_potential": False}
PARTITION = ["logKow", "logKaw"]
fp_arr = np.array([np.asarray(f, dtype=np.uint8) for f in FPS], dtype=np.float32)

def charge_state(c):
    return "anionic" if c < 0 else ("cationic" if c > 0 else "neutral")
states = [charge_state(c) for c in df["formal_charge"]]

say("PREDICTING YOUR SIX PROPERTIES IN BULK")
dft = {}
for prefix, needs_solvent in PROPERTY.items():
    model, enc, tfps, md = PU.load_property_model(prefix, model_dir=MODELS)
    order = PU.get_feature_order(md)
    cenc = enc.get("charge_class") or enc.get("protonation")
    cvals = [PU.match_category(s, cenc) for s in states]
    unknown = sum(0 if PU.category_known(s, cenc) else 1 for s in states)
    conehot = cenc.transform(np.array(cvals).reshape(-1, 1))
    conehot = conehot.toarray() if hasattr(conehot, "toarray") else np.asarray(conehot)

    blocks = []
    for name in order:
        if name == "fingerprint":
            blocks.append(fp_arr)
        elif name == "solvent":
            sv = PU.match_category(SOLVENT_FOR_TOX, enc["solvent"])
            one = enc["solvent"].transform([[sv]])
            one = one.toarray() if hasattr(one, "toarray") else np.asarray(one)
            blocks.append(np.repeat(one.reshape(1, -1), len(df), axis=0))
        elif name in ("charge_class", "protonation"):
            blocks.append(conehot)
        elif name in ("descriptors", "scalars"):
            cols = enc.get("descriptor_cols") if name == "descriptors" else enc.get("scalar_cols")
            med = enc.get("descriptor_medians") or {}
            blocks.append(np.vstack([
                PU.build_descriptor_block(s, cols, med) for s in df["canonical_smiles"]]))
        else:
            raise ValueError(name)
    X = np.hstack([np.asarray(b, dtype=np.float32) for b in blocks])
    assert X.shape[1] == model.n_features_in_, (prefix, X.shape, model.n_features_in_)
    dft[f"dft__{prefix}"] = model.predict(X)

    thr = md["confidence"]["domain_threshold"]
    ad = np.empty(len(df))
    for i, (smi, crow) in enumerate(zip(df["canonical_smiles"], conehot)):
        flags = list(np.repeat(one.flatten(), 1)) + list(crow) if "solvent" in order else list(crow)
        q = QU.build_query_bitvector(smi) if not flags else PU.build_query_bitvector(smi, flags)
        sims = DataStructs.BulkTanimotoSimilarity(q, tfps)
        ad[i] = float(np.mean(sorted(sims, reverse=True)[:5]))
    dft[f"ad__{prefix}"] = ad
    dft[f"indomain__{prefix}"] = ad >= thr
    say(f"  {prefix:22s} unknown charge class {unknown:>5}   "
        f"in domain {int((ad>=thr).sum()):>6}/{len(df)}")

for prefix in PARTITION:
    model, enc, tfps, md = QU.load_partition_model(prefix, model_dir=MODELS)
    Xd = np.vstack([QU.compute_descriptors(s)[0] for s in df["canonical_smiles"]])
    X = np.hstack([fp_arr, Xd.astype(np.float32)])
    assert X.shape[1] == model.n_features_in_, (prefix, X.shape, model.n_features_in_)
    dft[f"dft__{prefix}"] = model.predict(X)
    thr = md["confidence"]["domain_threshold"]
    ad = np.array([float(np.mean(sorted(
        DataStructs.BulkTanimotoSimilarity(QU.build_query_bitvector(s), tfps),
        reverse=True)[:5])) for s in df["canonical_smiles"]])
    dft[f"ad__{prefix}"] = ad
    dft[f"indomain__{prefix}"] = ad >= thr
    say(f"  {prefix:22s} in domain {int((ad>=thr).sum()):>6}/{len(df)}")
say()

# --------------------------------------------------- self-check vs your code
say("SELF-CHECK  bulk assembly vs predict_with_confidence")
rng = np.random.default_rng(0)
idx = rng.choice(len(df), size=8, replace=False)
bad = 0
for prefix, needs_solvent in PROPERTY.items():
    model, enc, tfps, md = PU.load_property_model(prefix, model_dir=MODELS)
    for i in idx:
        one = PU.predict_with_confidence(
            df["canonical_smiles"].iloc[i], model, enc, tfps, md,
            solvent=SOLVENT_FOR_TOX if needs_solvent else None)["prediction"]
        mine = dft[f"dft__{prefix}"][i]
        if abs(one - mine) > 1e-3:
            bad += 1
            say(f"  MISMATCH {prefix} row {i}: yours {one:.5f} vs bulk {mine:.5f}")
for prefix in PARTITION:
    model, enc, tfps, md = QU.load_partition_model(prefix, model_dir=MODELS)
    for i in idx:
        one = QU.predict_with_confidence(df["canonical_smiles"].iloc[i],
                                         model, enc, tfps, md)["prediction"]
        mine = dft[f"dft__{prefix}"][i]
        if abs(one - mine) > 1e-3:
            bad += 1
            say(f"  MISMATCH {prefix} row {i}: yours {one:.5f} vs bulk {mine:.5f}")
if bad:
    raise SystemExit(f"ABORT: {bad} mismatches -- bulk assembly does not match your code")
say(f"  all 48 spot checks agree to 1e-3")
say()

# ------------------------------------------------------------- clustering
# Sphere exclusion: walk the molecules, join an existing cluster if close
# enough to its leader, otherwise become a new leader. Deterministic given
# the ordering, and linear in the number of leaders rather than quadratic in
# the number of molecules.
t0 = time.time()
order = np.argsort(-df["mol"].apply(lambda m: m.GetNumHeavyAtoms()).to_numpy())
leaders, leader_fps = [], []
cluster = np.full(len(df), -1, dtype=int)
for i in order:
    if leader_fps:
        sims = DataStructs.BulkTanimotoSimilarity(FPS[i], leader_fps)
        j = int(np.argmax(sims))
        if sims[j] >= CLUSTER_SIM:
            cluster[i] = j
            continue
    cluster[i] = len(leaders)
    leaders.append(i)
    leader_fps.append(FPS[i])
df["cluster"] = cluster
say(f"clusters at Tanimoto >= {CLUSTER_SIM}   {len(leaders)} for {len(df)} molecules "
    f"({time.time()-t0:.0f}s)")
sizes = pd.Series(cluster).value_counts()
say(f"  largest cluster {sizes.iloc[0]}   singletons {(sizes==1).sum()}   "
    f"median size {sizes.median():.0f}")
say()

# ------------------------------------------------------------------- write
out = pd.concat([
    df[["canonical_smiles", "y", "n_records", "n_F", "has_F", "formal_charge", "cluster"]]
      .reset_index(drop=True),
    pd.DataFrame(dft).reset_index(drop=True),
    desc_df.reset_index(drop=True),
], axis=1)
out.to_csv(HERE / "matrix" / "modeling_matrix.csv", index=False)

meta = {"baseline_cols": BASE_COLS,
        "dft_cols": [f"dft__{p}" for p in list(PROPERTY) + PARTITION],
        "indomain_cols": [f"indomain__{p}" for p in list(PROPERTY) + PARTITION],
        "solvent_used": SOLVENT_FOR_TOX, "cluster_sim": CLUSTER_SIM,
        "n_molecules": int(len(out)), "n_clusters": int(len(leaders))}
(HERE / "matrix" / "columns.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

say(f"wrote {HERE / 'matrix' / 'modeling_matrix.csv'}  {out.shape}")
(HERE / "reports" / "05_matrix.txt").write_text("\n".join(LINES), encoding="utf-8")
say(f"wrote {HERE / 'reports' / '05_matrix.txt'}")

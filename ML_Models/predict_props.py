"""Predict all six DFT properties for the 50 Sarkar rat molecules.

Protonation / solvent follow the lab's guidance:
  logKaw, logKow        -> neutral        (an anion does not partition into air or octanol)
  oxidation, reduction  -> anionic        (deprotonated in water; no solvent input exists)
  HOMO-LUMO gap         -> BOTH, water    (defined either way, so let the data decide)
  dipole                -> neutral, water (an anion's dipole is origin-dependent)
"""
import pickle, json, os, numpy as np, pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdFingerprintGenerator, Descriptors, Crippen, Lipinski
RDLogger.DisableLog("rdApp.*")

HERE  = os.path.dirname(os.path.abspath(__file__))
PAPER = r"C:\Users\nateb\Documents\ML\Toxicology_Model\DNN\papers\sarkar_qrasar"
NB    = 2048
M     = pd.read_csv(os.path.join(PAPER, "m1_molecules_50.csv"))
mols  = [Chem.MolFromSmiles(s) for s in M.SMILES]
gen   = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NB)

def morgan(m):
    a = np.zeros(NB, dtype=np.float64)
    DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), a)
    return a

FP = np.array([morgan(m) for m in mols])
DESC = {n: f for n, f in Descriptors._descList}      # name -> callable

def desc_block(cols, medians):
    out = np.zeros((len(mols), len(cols)))
    for j, c in enumerate(cols):
        f = DESC.get(c)
        for i, m in enumerate(mols):
            try:
                v = f(m) if f else np.nan
            except Exception:
                v = np.nan
            if v is None or not np.isfinite(v):
                v = (medians or {}).get(c, 0.0)
            out[i, j] = v
    return out

# --- the 12 descriptors the partition models use (order from their metadata) ---
PART12 = [lambda m: Crippen.MolLogP(m), lambda m: Crippen.MolMR(m), lambda m: Descriptors.TPSA(m),
          lambda m: Descriptors.MolWt(m), lambda m: m.GetNumHeavyAtoms(),
          lambda m: Lipinski.NumRotatableBonds(m), lambda m: Lipinski.NumHAcceptors(m),
          lambda m: Lipinski.NumHDonors(m), lambda m: Descriptors.RingCount(m),
          lambda m: Descriptors.FractionCSP3(m), lambda m: Descriptors.BalabanJ(m),
          lambda m: Descriptors.BertzCT(m)]
P12 = np.array([[f(m) for f in PART12] for m in mols])

def gap_scalars():
    rows = []
    for m in mols:
        nF   = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 9)
        nCF3 = len(m.GetSubstructMatches(Chem.MolFromSmarts("[CX4](F)(F)F")))
        nCF2 = len(m.GetSubstructMatches(Chem.MolFromSmarts("[CX4](F)(F)")))
        heavy = m.GetNumHeavyAtoms()
        rows.append([Descriptors.MolWt(m), nF/max(heavy,1), nF, nCF3, nCF2])
    return np.array(rows)

def onehot(cats, value, n):
    v = np.zeros(n)
    if value in list(cats): v[list(cats).index(value)] = 1.0
    return v

def run(target, build):
    mdl = pickle.load(open(os.path.join(HERE, target+"_model.pkl"), "rb"))
    enc = {}
    ep = os.path.join(HERE, target+"_encoders.pkl")
    if os.path.exists(ep): enc = pickle.load(open(ep, "rb"))
    X = build(enc)
    want = getattr(mdl, "n_features_in_", X.shape[1])
    assert X.shape[1] == want, f"{target}: built {X.shape[1]} features, model wants {want}"
    return mdl.predict(X)

out = M.copy()

out["logKaw_pred"] = run("logKaw", lambda e: np.hstack([FP, P12]))
out["logKow_pred"] = run("logKow", lambda e: np.hstack([FP, P12]))

def flags_from(enc, solvent=None, protonation=None):
    parts = []
    if solvent is not None and "solvent" in enc:
        parts.append(np.tile(onehot(enc["solvent"].categories_[0], solvent, 4), (len(mols),1)))
    if protonation is not None and "protonation" in enc:
        parts.append(np.tile(onehot(enc["protonation"].categories_[0], protonation, 2), (len(mols),1)))
    return np.hstack(parts) if parts else np.zeros((len(mols),0))

out["dipole_pred"] = run("dipole_moment", lambda e: np.hstack([
    FP, desc_block(e["descriptor_cols"], e.get("descriptor_medians")),
    flags_from(e, solvent="Water", protonation="Neutral")]))

GS = gap_scalars()
for state in ("Neutral", "Anionic"):
    out[f"gap_pred_{state.lower()}"] = run("homo_lumo_gap", lambda e, s=state: np.hstack([
        FP, GS, flags_from(e, solvent="Water", protonation=s)]))

out["oxidation_pred"] = run("oxidation_potential", lambda e: np.hstack([
    FP, flags_from(e, protonation="Anionic")]))

out["reduction_pred"] = run("reduction_potential", lambda e: np.hstack([
    FP, desc_block(e["descriptor_cols"], e.get("descriptor_medians")),
    flags_from(e, protonation="Anionic")]))

# attach the applicability-domain similarities computed by ad_gate_v3
for t, col in [("logKaw","logKaw"),("logKow","logKow"),("dipole_moment","dipole"),
               ("homo_lumo_gap","gap"),("oxidation_potential","oxidation"),
               ("reduction_potential","reduction")]:
    f = os.path.join(PAPER, f"ad_sarkar50_{t}.npy")
    if os.path.exists(f):
        out[f"{col}_adsim"] = np.load(f)
        out[f"{col}_indomain"] = out[f"{col}_adsim"] >= json.load(
            open(os.path.join(HERE, t+"_metadata.json")))["confidence"]["domain_threshold"]

out.to_csv(os.path.join(PAPER, "m1_predicted_properties.csv"), index=False)
pcols = [c for c in out.columns if c.endswith("_pred") or "_pred_" in c]
print(out[["ID","pLD50"]+pcols].round(3).to_string(index=False))
print("\nwrote m1_predicted_properties.csv")
print("\nspread of each predicted property:")
print(out[pcols].describe().loc[["mean","std","min","max"]].round(3).to_string())

"""Applicability-domain gate: the 50 Sarkar rat molecules vs each property model's training set."""
import pickle, json, os, numpy as np, pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = r"C:\Users\nateb\Documents\ML\Toxicology_Model\DNN\papers\sarkar_qrasar"
M = pd.read_csv(os.path.join(PAPER, "m1_molecules_50.csv"))
mols = [Chem.MolFromSmiles(s) for s in M.SMILES]
assert all(m is not None for m in mols), "unparseable SMILES"

TARGETS = ["logKaw", "logKow", "dipole_moment", "homo_lumo_gap",
           "oxidation_potential", "reduction_potential"]

def load_fps(path):
    tf = pickle.load(open(path, "rb"))
    if isinstance(tf, dict):
        for k in ("fps", "fingerprints", "training_fps"):
            if k in tf: tf = tf[k]; break
        else: tf = list(tf.values())[0]
    return list(tf)

rows, flagmat = [], {}
for t in TARGETS:
    fpf, mdf = os.path.join(HERE, t+"_training_fps.pkl"), os.path.join(HERE, t+"_metadata.json")
    if not (os.path.exists(fpf) and os.path.exists(mdf)):
        print(f"  {t}: files missing, skipped"); continue
    md = json.load(open(mdf)); conf = md.get("confidence", {})
    thr = conf.get("domain_threshold")
    tf = load_fps(fpf)
    nbits = tf[0].GetNumBits()
    r = md.get("training_info", {}).get("fp_radius", 2)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=r, fpSize=nbits)
    fps = [gen.GetFingerprint(m) for m in mols]
    sims = np.array([np.sort(np.array(DataStructs.BulkTanimotoSimilarity(f, tf)))[-5:].mean()
                     for f in fps])
    ind = sims >= thr
    flagmat[t] = ind
    rows.append(dict(model=t, n_train=len(tf), fp_bits=nbits, radius=r,
                     threshold=round(thr, 4), conformal90=conf.get("conformal_quantile_90"),
                     in_domain=int(ind.sum()), pct=round(100*ind.mean(), 1),
                     sim_min=round(sims.min(), 3), sim_med=round(float(np.median(sims)), 3),
                     sim_max=round(sims.max(), 3)))
    np.save(os.path.join(PAPER, f"ad_sarkar50_{t}.npy"), sims)

d = pd.DataFrame(rows)
print(d.to_string(index=False))
d.to_csv(os.path.join(PAPER, "ad_gate_sarkar50.csv"), index=False)

if flagmat:
    F = pd.DataFrame(flagmat, index=M.ID)
    cnt = F.sum(axis=1)
    print("\nhow many of the six models cover each molecule:")
    print(cnt.value_counts().sort_index().rename_axis("n_models").to_frame("n_molecules").to_string())
    print(f"\ncovered by all six: {(cnt==len(flagmat)).sum()} molecules")
    print(f"covered by none:    {(cnt==0).sum()} molecules")
    F.assign(n_models=cnt).to_csv(os.path.join(PAPER, "ad_per_molecule_sarkar50.csv"))
    te = M.set_index("ID").split.eq("test")
    print(f"\nof the 8 test molecules, mean models covering: {cnt[te.values].mean():.2f}")
    print(f"of the 42 train molecules, mean models covering: {cnt[~te.values].mean():.2f}")

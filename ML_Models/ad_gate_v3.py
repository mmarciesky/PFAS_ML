"""Applicability-domain gate, corrected: compare only the Morgan portion (first 2048 bits)
of each stored training vector, since the flag-taking models append one-hot columns."""
import pickle, json, os, numpy as np, pandas as pd
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")

HERE  = os.path.dirname(os.path.abspath(__file__))
PAPER = r"C:\Users\nateb\Documents\ML\Toxicology_Model\DNN\papers\sarkar_qrasar"
NBITS = 2048

M = pd.read_csv(os.path.join(PAPER, "m1_molecules_50.csv"))
mols = [Chem.MolFromSmiles(s) for s in M.SMILES]
gen  = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=NBITS)

def to_arr(bv, n):
    a = np.zeros(bv.GetNumBits(), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(bv, a)
    return a[:n]                                    # Morgan portion only

Q = np.array([to_arr(gen.GetFingerprint(m), NBITS) for m in mols], dtype=np.uint8)

def tanimoto_matrix(Q, T):
    inter = Q @ T.T
    qs, ts = Q.sum(1)[:, None], T.sum(1)[None, :]
    return inter / np.maximum(qs + ts - inter, 1)

TARGETS = ["logKaw","logKow","dipole_moment","homo_lumo_gap",
           "oxidation_potential","reduction_potential"]
rows, flags = [], {}
for t in TARGETS:
    fpf, mdf = os.path.join(HERE,t+"_training_fps.pkl"), os.path.join(HERE,t+"_metadata.json")
    if not (os.path.exists(fpf) and os.path.exists(mdf)): continue
    md = json.load(open(mdf)); conf = md.get("confidence",{}); thr = conf.get("domain_threshold")
    tf = pickle.load(open(fpf,"rb"))
    if isinstance(tf,dict): tf = list(tf.values())[0]
    stored_bits = tf[0].GetNumBits()
    T = np.array([to_arr(b, NBITS) for b in tf], dtype=np.uint8)
    S = tanimoto_matrix(Q, T)
    sims = np.sort(S, axis=1)[:, -5:].mean(1)       # mean top-5, as the models define it
    ind  = sims >= thr
    flags[t] = ind
    rows.append(dict(model=t, n_train=len(tf), stored_bits=stored_bits, morgan_bits=NBITS,
                     threshold=round(thr,4), conformal90=conf.get("conformal_quantile_90"),
                     in_domain=int(ind.sum()), pct=round(100*ind.mean(),1),
                     sim_min=round(sims.min(),3), sim_med=round(float(np.median(sims)),3),
                     sim_max=round(sims.max(),3)))
    np.save(os.path.join(PAPER, f"ad_sarkar50_{t}.npy"), sims)

d = pd.DataFrame(rows); print(d.to_string(index=False))
d.to_csv(os.path.join(PAPER,"ad_gate_sarkar50.csv"), index=False)

F = pd.DataFrame(flags, index=M.ID); cnt = F.sum(axis=1)
print("\nhow many of the six models cover each molecule:")
print(cnt.value_counts().sort_index().rename_axis("n_models").to_frame("n_molecules").to_string())
te = M.set_index("ID").split.eq("test").values
print(f"\ncovered by all six: {(cnt==len(flags)).sum()}   by none: {(cnt==0).sum()}")
print(f"test molecules  - mean models covering: {cnt[te].mean():.2f}")
print(f"train molecules - mean models covering: {cnt[~te].mean():.2f}")
F.assign(n_models=cnt).to_csv(os.path.join(PAPER,"ad_per_molecule_sarkar50.csv"))

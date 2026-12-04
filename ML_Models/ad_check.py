import pickle,numpy as np,pandas as pd,json
from rdkit import Chem,RDLogger,DataStructs
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
meta=json.load(open("logKaw_metadata.json"))
THR=meta["confidence"]["domain_threshold"]
tf=pickle.load(open("logKaw_training_fps.pkl","rb"))
print("training_fps type:",type(tf))
if isinstance(tf,dict): print("keys:",list(tf.keys())[:8]); tf=tf.get("fps",tf.get("fingerprints",list(tf.values())[0]))
print("n training fps:",len(tf),"| first:",type(tf[0]))
T=pd.read_csv(r"C:\Users\nateb\Documents\ML\Toxicology_Model\DNN\gpu_work\tox_832.csv")
DFTC=["dipole_moment_debye","oxidation_potential_V_vs_SHE","reduction_potential_V_vs_SHE","logKow","logKaw","homo_lumo_gap_eV"]
P=T[DFTC].values.astype(float); cc=set(np.where(np.isfinite(P).all(1))[0].tolist())
gen=rdFingerprintGenerator.GetMorganGenerator(radius=meta["training_info"]["fp_radius"],
                                              fpSize=meta["training_info"]["fp_bits"])
sims=[]; charged=0; bad=0
for i,s in enumerate(T.SMILES):
    m=Chem.MolFromSmiles(s)
    if m is None: sims.append(np.nan); bad+=1; continue
    if Chem.GetFormalCharge(m)!=0 or any(a.GetNumRadicalElectrons() for a in m.GetAtoms()): charged+=1
    fp=gen.GetFingerprint(m)
    sv=np.array(DataStructs.BulkTanimotoSimilarity(fp,tf))
    sims.append(np.sort(sv)[-5:].mean())
sims=np.array(sims)
ind=sims>=THR
print(f"\ndomain threshold (mean top-5 Tanimoto): {THR:.4f}")
print(f"unparseable SMILES: {bad}")
print(f"formally charged or radical (model trained on neutral q0 only): {charged} / {len(T)} = {100*charged/len(T):.1f}%")
print(f"\nIN DOMAIN, all 832:      {ind.sum():4d} / {len(T)} = {100*ind.mean():.1f}%")
ccm=np.array([i in cc for i in range(len(T))])
print(f"IN DOMAIN, the 216 w/DFT:{ (ind&ccm).sum():4d} / {ccm.sum()} = {100*(ind[ccm]).mean():.1f}%")
print(f"IN DOMAIN, the other 616:{ (ind&~ccm).sum():4d} / {(~ccm).sum()} = {100*(ind[~ccm]).mean():.1f}%")
print(f"\nsimilarity distribution: min {np.nanmin(sims):.3f} | 25% {np.nanpercentile(sims,25):.3f} | median {np.nanmedian(sims):.3f} | 75% {np.nanpercentile(sims,75):.3f} | max {np.nanmax(sims):.3f}")
np.save("ad_sims_832.npy",sims)

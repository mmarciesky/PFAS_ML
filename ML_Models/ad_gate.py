import pickle,json,os,numpy as np,pandas as pd
from rdkit import Chem,RDLogger,DataStructs
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
M=pd.read_csv(r"C:\Users\nateb\Documents\ML\Toxicology_Model\DNN\papers\sarkar_qrasar\m1_molecules_50.csv")
mols=[Chem.MolFromSmiles(s) for s in M.SMILES]
assert all(m is not None for m in mols)
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
fps=[gen.GetFingerprint(m) for m in mols]
TARGETS=["logKaw","logKow","dipole_moment","homo_lumo_gap","oxidation_potential","reduction_potential"]
rows=[]
for t in TARGETS:
    fpf=t+"_training_fps.pkl"; mdf=t+"_metadata.json"
    if not (os.path.exists(fpf) and os.path.exists(mdf)):
        print(f"{t}: missing files"); continue
    md=json.load(open(mdf)); thr=md.get("confidence",{}).get("domain_threshold")
    conf=md.get("confidence",{}).get("conformal_quantile_90")
    tf=pickle.load(open(fpf,"rb"))
    if isinstance(tf,dict): tf=tf.get("fps",tf.get("fingerprints",list(tf.values())[0]))
    sims=np.array([np.sort(np.array(DataStructs.BulkTanimotoSimilarity(f,tf)))[-5:].mean() for f in fps])
    ind=sims>=thr
    rows.append(dict(model=t,n_train_fps=len(tf),threshold=round(thr,4),conformal90=conf,
                     in_domain=int(ind.sum()),pct=round(100*ind.mean(),1),
                     sim_min=round(sims.min(),3),sim_med=round(np.median(sims),3),sim_max=round(sims.max(),3)))
    np.save(f"ad_sarkar50_{t}.npy",sims)
d=pd.DataFrame(rows)
print(d.to_string(index=False))
d.to_csv(r"C:\Users\nateb\Documents\ML\Toxicology_Model\DNN\papers\sarkar_qrasar\ad_gate_sarkar50.csv",index=False)
print("\n--- per-molecule in-domain count across the six models ---")
flags
for t in TARGETS:
    f=f"ad_sarkar50_{t}.npy"
    if os.path.exists(f):
        md=json.load(open(t+"_metadata.json"))
        flags.append(np.load(f)>=md["confidence"]["domain_threshold"])
cnt=np.sum(flags,axis=0)
print(pd.Series(cnt).value_counts().sort_index().rename_axis("models_in_domain").to_frame("n_molecules").to_string())


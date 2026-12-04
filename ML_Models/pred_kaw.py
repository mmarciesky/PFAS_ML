import pickle,json,numpy as np,pandas as pd
from rdkit import Chem,RDLogger
from rdkit.Chem import rdFingerprintGenerator,Descriptors,Crippen,Lipinski
RDLogger.DisableLog("rdApp.*")
from sklearn.metrics import mean_absolute_error,r2_score
meta=json.load(open("logKaw_metadata.json")); ti=meta["training_info"]
mdl=pickle.load(open("logKaw_model.pkl","rb"))
gen=rdFingerprintGenerator.GetMorganGenerator(radius=ti["fp_radius"],fpSize=ti["fp_bits"])
D=[lambda m:Crippen.MolLogP(m), lambda m:Crippen.MolMR(m), lambda m:Descriptors.TPSA(m),
   lambda m:Descriptors.MolWt(m), lambda m:m.GetNumHeavyAtoms(), lambda m:Lipinski.NumRotatableBonds(m),
   lambda m:Lipinski.NumHAcceptors(m), lambda m:Lipinski.NumHDonors(m), lambda m:Descriptors.RingCount(m),
   lambda m:Descriptors.FractionCSP3(m), lambda m:Descriptors.BalabanJ(m), lambda m:Descriptors.BertzCT(m)]
assert len(D)==len(ti["descriptors"])
T=pd.read_csv(r"C:\Users\nateb\Documents\ML\Toxicology_Model\DNN\gpu_work\tox_832.csv")
X=np.zeros((len(T),ti["fp_bits"]+len(D)),float)
for i,s in enumerate(T.SMILES):
    m=Chem.MolFromSmiles(s)
    fp=gen.GetFingerprint(m)
    arr=np.zeros((ti["fp_bits"],),np.int8)
    from rdkit import DataStructs; DataStructs.ConvertToNumpyArray(fp,arr)
    X[i,:ti["fp_bits"]]=arr
    X[i,ti["fp_bits"]:]=[f(m) for f in D]
assert X.shape[1]==mdl.n_features_in_, (X.shape, mdl.n_features_in_)
pred=mdl.predict(X)
truth=T["logKaw"].values.astype(float)
ok=np.isfinite(truth)
sims=np.load("ad_sims_832.npy"); ind=sims>=meta["confidence"]["domain_threshold"]
print(f"=== GATE: predicted vs DFT-truth logKaw on the {ok.sum()} molecules that have both ===")
print(f"  Pearson r : {np.corrcoef(pred[ok],truth[ok])[0,1]:+.4f}")
print(f"  R2        : {r2_score(truth[ok],pred[ok]):+.4f}")
print(f"  MAE       : {mean_absolute_error(truth[ok],pred[ok]):.4f} log units")
print(f"  conformal 90% half-width quoted in metadata: {meta['confidence']['conformal_quantile_90']:.3f}")
s=ok&ind
print(f"\n  in-domain only (n={s.sum()}): r {np.corrcoef(pred[s],truth[s])[0,1]:+.4f} | MAE {mean_absolute_error(truth[s],pred[s]):.4f}")
s2=ok&~ind
if s2.sum()>2: print(f"  out-of-domain  (n={s2.sum()}): r {np.corrcoef(pred[s2],truth[s2])[0,1]:+.4f} | MAE {mean_absolute_error(truth[s2],pred[s2]):.4f}")
print(f"\n  truth range {truth[ok].min():.2f} to {truth[ok].max():.2f} (sd {truth[ok].std():.2f})")
print(f"  pred  range {pred.min():.2f} to {pred.max():.2f}")
out=T[["SMILES","pLD50","cluster"]].copy()
out["logKaw_truth"]=truth; out["logKaw_pred"]=pred; out["ad_sim"]=sims; out["in_domain"]=ind
out.to_csv(r"C:\Users\nateb\Documents\ML\Toxicology_Model\DNN\gpu_work\logkaw_pred_832.csv",index=False)
print("\nwrote logkaw_pred_832.csv")

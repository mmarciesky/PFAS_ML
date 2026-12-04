import numpy as np,glob,os,pandas as pd
from sklearn.metrics import mean_absolute_error,r2_score
T=pd.read_csv("tox_832.csv")
DFTC=["dipole_moment_debye","oxidation_potential_V_vs_SHE","reduction_potential_V_vs_SHE","logKow","logKaw","homo_lumo_gap_eV"]
P=T[DFTC].values.astype(float); y=T.pLD50.values.astype(float)
cc=np.where(np.isfinite(P).all(1))[0]; Y=y[cc]
R={}
for f in sorted(glob.glob("prot_*.npy"))+sorted(glob.glob("prot2_*.npy")):
    R[os.path.basename(f)[:-4]]=np.load(f).mean(0)
for k in R: print("loaded",k)
def paired(a,b,n=8000,seed=0):
    rng=np.random.RandomState(seed); d=[]
    for _ in range(n):
        ix=rng.randint(0,len(Y),len(Y))
        d.append(mean_absolute_error(Y[ix],R[b][ix])-mean_absolute_error(Y[ix],R[a][ix]))
    d=np.array(d); return d.mean(),np.percentile(d,[2.5,97.5]),(d<0).mean()
def show(a,b,lbl):
    if a in R and b in R:
        m,ci,p=paired(a,b)
        print(f"{lbl:46} {m:+8.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] {p:7.3f}")
    else: print(f"{lbl:46} MISSING")
print(f'\n{"comparison (negative = second is better)":46} {"dMAE":>8} {"95% CI":>20} {"P(bet)":>7}')
b780="prot_structure_only_BDE_zeroed"; b170="prot2_structure_only_train_170"
show(b780,"prot_+_BDE_edge_features",        "780: + BDE edges vs structure only")
show(b780,"prot_+_BDE_multi-task_head",      "780: + BDE multi-task vs structure only")
show(b170,"prot2_p_BDE_edges_train_170",    "170: + BDE edges vs structure only")
show(b170,"prot2_p_logKaw",                  "170: + logKaw vs structure only")
show(b170,"prot2_p_BDE_edges_p_logKaw",      "170: + BDE + logKaw vs structure only")
show(b170,"prot2_p_all_6_DFT_props",         "170: + all 6 props vs structure only")
show(b170,"prot2_p_dipole_only",             "170: + dipole vs structure only")
show(b170,b780,                              "TRAINING SIZE: 780 vs 170 (structure only)")

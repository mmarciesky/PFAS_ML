# ONE PROTOCOL for every model. Leak-free. Identical folds + seeds across all configs.
import os,sys,time,numpy as np
SRC=open("gpu_run3.py").read().split("t0=time.time()")[0]
exec(SRC)                      # setup, mega, tox_mega, MPNN, train_one, run_cv, CACHE

PLOG=open(os.path.join(HERE,"protocol_results.log"),"a",buffering=1)
def pr(*a):
    s=" ".join(str(x) for x in a); print(s,flush=True); PLOG.write(s+"\n")

# ---- fixed protocol -------------------------------------------------------
FIXED=list(GroupKFold(5).split(cc,groups=clusters[cc]))
SEEDS=list(range(8))
NODE_BDE=slice(51,53); EDGE_BDE=slice(29,31)
ZB=[False]                      # zero the BDE channels?

_mega=mega
def tox_mega(idx,pcols):        # shadows the leaky/BDE-always version
    k=(tuple(idx),tuple(pcols),ZB[0])
    if k not in CACHE:
        p=None
        if pcols:
            p=np.zeros((len(idx),NPROP),np.float32)
            for r,i in enumerate(idx):
                for j in pcols: p[r,j]=(P[i,j]-np.nanmean(P[cc,j]))/(np.nanstd(P[cc,j])+1e-6)
        arrs=[]
        for i in idx:
            X,EI,EA=FL[i]
            if ZB[0]:
                X=X.copy(); EA=EA.copy(); X[:,NODE_BDE]=0.; EA[:,EDGE_BDE]=0.
            arrs.append((X,EI,EA))
        CACHE[k]=_mega(arrs,p)
    return CACHE[k]

def run_clean(use_bde=False,pcols=()):
    CACHE.clear(); torch.cuda.empty_cache()
    O=np.zeros((len(SEEDS),len(cc)),np.float32)
    for si,s in enumerate(SEEDS):
        for fi,(tr_i,te_i) in enumerate(FIXED):
            te=cc[te_i]
            bad=set(clusters[te].tolist())                       # WHOLE test clusters out
            tr=np.array([k for k in range(len(FL)) if clusters[k] not in bad])
            torch.manual_seed(50000+1000*s+fi); np.random.seed(50000+1000*s+fi)
            O[si,te_i]=train_one(tr,te,s,use_bde,pcols)
    return O

def boot(o,n=2000,seed=0):
    rng=np.random.RandomState(seed); m=[]
    for _ in range(n):
        ix=rng.randint(0,len(Y),len(Y)); m.append(mean_absolute_error(Y[ix],o[ix]))
    return np.percentile(m,[2.5,97.5])

# sanity: how much training data each fold actually keeps
sz=[]
for tr_i,te_i in FIXED:
    bad=set(clusters[cc[te_i]].tolist())
    sz.append(sum(1 for k in range(len(FL)) if clusters[k] not in bad))
pr(f'\n===== {time.strftime("%H:%M")} | ONE PROTOCOL, leak-free =====')
pr(f'test pool {len(cc)} molecules / {len(set(clusters[cc]))} clusters | 5 fixed GroupKFold folds | 8 seeds')
pr(f'train sizes per fold: {sz}  (was ~666 with the leak)')

CFG=[("structure only (BDE zeroed)",False,(),True),
     ("+ BDE edge features",       False,(),False),
     ("+ BDE multi-task head",     True ,(),True),
     ("+ logKaw",                  False,(4,),True),
     ("+ BDE edges + logKaw",      False,(4,),False),
     ("+ all 6 DFT props",         False,(0,1,2,3,4,5),True),
     ("+ dipole only",             False,(0,),True)]
pr(f'\n{"config":30} {"MAE":>7} {"95% CI":>16} {"R2":>8} {"perfold R2":>11}')
out={}
for lbl,ub,pc,zb in CFG:
    ZB[0]=zb; t=time.time(); O=run_clean(ub,pc); out[lbl]=O
    e=O.mean(0)
    mae=mean_absolute_error(Y,e); r2=r2_score(Y,e)
    pf=np.mean([r2_score(Y[te_i],e[te_i]) for _,te_i in FIXED])
    lo,hi=boot(e)
    pr(f'{lbl:30} {mae:7.4f} [{lo:.4f},{hi:.4f}] {r2:+8.4f} {pf:+11.4f}   [{(time.time()-t)/60:.1f} min]')
    np.save(os.path.join(HERE,"prot_"+lbl.replace(" ","_").replace("(","").replace(")","")+".npy"),O)
pr("\ndone "+time.strftime("%H:%M"))

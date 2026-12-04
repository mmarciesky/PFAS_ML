# Remaining configs. FIX: property configs must train on complete-case rows only (NaN otherwise).
import os,sys,time,numpy as np
SRC=open("gpu_run3.py").read().split("t0=time.time()")[0]
exec(SRC)
PLOG=open(os.path.join(HERE,"protocol_results.log"),"a",buffering=1)
def pr(*a):
    s=" ".join(str(x) for x in a); print(s,flush=True); PLOG.write(s+"\n")
FIXED=list(GroupKFold(5).split(cc,groups=clusters[cc]))
SEEDS=list(range(8))
NODE_BDE=slice(51,53); EDGE_BDE=slice(29,31); ZB=[False]
CCSET=set(cc.tolist())
_mega=mega
def tox_mega(idx,pcols):
    k=(tuple(idx),tuple(pcols),ZB[0])
    if k not in CACHE:
        p=None
        if pcols:
            p=np.zeros((len(idx),NPROP),np.float32)
            for r,i in enumerate(idx):
                for j in pcols: p[r,j]=(P[i,j]-np.nanmean(P[cc,j]))/(np.nanstd(P[cc,j])+1e-6)
            assert np.isfinite(p).all(), "NaN in property block"
        arrs=[]
        for i in idx:
            X,EI,EA=FL[i]
            if ZB[0]:
                X=X.copy(); EA=EA.copy(); X[:,NODE_BDE]=0.; EA[:,EDGE_BDE]=0.
            arrs.append((X,EI,EA))
        CACHE[k]=_mega(arrs,p)
    return CACHE[k]
def run_clean(use_bde=False,pcols=(),cc_only=False):
    CACHE.clear(); torch.cuda.empty_cache()
    O=np.zeros((len(SEEDS),len(cc)),np.float32)
    for si,s in enumerate(SEEDS):
        for fi,(tr_i,te_i) in enumerate(FIXED):
            te=cc[te_i]; bad=set(clusters[te].tolist())
            tr=[k for k in range(len(FL)) if clusters[k] not in bad]
            if pcols or cc_only: tr=[k for k in tr if k in CCSET]   # <-- the fix
            tr=np.array(tr)
            torch.manual_seed(50000+1000*s+fi); np.random.seed(50000+1000*s+fi)
            O[si,te_i]=train_one(tr,te,s,use_bde,pcols)
    return O
def boot(o,n=2000,seed=0):
    rng=np.random.RandomState(seed); m=[]
    for _ in range(n):
        ix=rng.randint(0,len(Y),len(Y)); m.append(mean_absolute_error(Y[ix],o[ix]))
    return np.percentile(m,[2.5,97.5])
sz=[]
for tr_i,te_i in FIXED:
    bad=set(clusters[cc[te_i]].tolist())
    sz.append(sum(1 for k in cc if clusters[k] not in bad))
pr(f'\n--- resumed {time.strftime("%H:%M")} | property configs train on complete-case only: {sz} ---')
CFG=[("structure only, train ~170",False,(),True,True),
     ("+ BDE edges, train ~170",   False,(),False,True),
     ("+ logKaw",                  False,(4,),True,True),
     ("+ BDE edges + logKaw",      False,(4,),False,True),
     ("+ all 6 DFT props",         False,(0,1,2,3,4,5),True,True),
     ("+ dipole only",             False,(0,),True,True)]
for lbl,ub,pc,zb,cco in CFG:
    try:
        ZB[0]=zb; t=time.time(); O=run_clean(ub,pc,cco)
        e=O.mean(0); pf=np.mean([r2_score(Y[ti],e[ti]) for _,ti in FIXED]); lo,hi=boot(e)
        pr(f'{lbl:30} {mean_absolute_error(Y,e):7.4f} [{lo:.4f},{hi:.4f}] {r2_score(Y,e):+8.4f} {pf:+11.4f}   [{(time.time()-t)/60:.1f} min]')
        np.save(os.path.join(HERE,"prot2_"+lbl.replace(" ","_").replace("+","p").replace(",","").replace("~","")+".npy"),O)
    except Exception as ex:
        pr(f'{lbl:30} FAILED: {type(ex).__name__}: {ex}')
pr("\ndone "+time.strftime("%H:%M"))

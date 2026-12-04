# PREDICTED logKaw at full training size -- the test the 216-molecule limit always blocked.
import os,sys,time,numpy as np,pandas as pd
SRC=open("gpu_run3.py").read().split("t0=time.time()")[0]
exec(SRC)
PLOG=open(os.path.join(HERE,"protocol_results.log"),"a",buffering=1)
def pr(*a):
    s=" ".join(str(x) for x in a); print(s,flush=True); PLOG.write(s+"\n")
K=pd.read_csv("logkaw_pred_832.csv")
assert len(K)==len(FL)
P[:,4]=K.logKaw_pred.values.astype(np.float32)      # slot predicted logKaw into the logKaw column
IND=K.in_domain.values.astype(bool)
FIXED=list(GroupKFold(5).split(cc,groups=clusters[cc])); SEEDS=list(range(8))
NODE_BDE=slice(51,53); EDGE_BDE=slice(29,31); ZB=[False]
_mega=mega
def tox_mega(idx,pcols):
    k=(tuple(idx),tuple(pcols),ZB[0])
    if k not in CACHE:
        p=None
        if pcols:
            p=np.zeros((len(idx),NPROP),np.float32)
            mu=np.nanmean(P[:,4]); sg=np.nanstd(P[:,4])+1e-6
            for r,i in enumerate(idx):
                for j in pcols: p[r,j]=(P[i,j]-mu)/sg
            assert np.isfinite(p).all()
        arrs=[]
        for i in idx:
            X,EI,EA=FL[i]
            if ZB[0]:
                X=X.copy(); EA=EA.copy(); X[:,NODE_BDE]=0.; EA[:,EDGE_BDE]=0.
            arrs.append((X,EI,EA))
        CACHE[k]=_mega(arrs,p)
    return CACHE[k]
def run_clean(use_bde=False,pcols=(),domain_only=False):
    CACHE.clear(); torch.cuda.empty_cache()
    O=np.zeros((len(SEEDS),len(cc)),np.float32)
    for si,s in enumerate(SEEDS):
        for fi,(tr_i,te_i) in enumerate(FIXED):
            te=cc[te_i]; bad=set(clusters[te].tolist())
            tr=[k for k in range(len(FL)) if clusters[k] not in bad]
            if domain_only: tr=[k for k in tr if IND[k]]
            tr=np.array(tr)
            torch.manual_seed(50000+1000*s+fi); np.random.seed(50000+1000*s+fi)
            O[si,te_i]=train_one(tr,te,s,use_bde,pcols)
    return O
def boot(o,n=2000,seed=0):
    rng=np.random.RandomState(seed); m=[]
    for _ in range(n):
        ix=rng.randint(0,len(Y),len(Y)); m.append(mean_absolute_error(Y[ix],o[ix]))
    return np.percentile(m,[2.5,97.5])
nf=[len([k for k in range(len(FL)) if clusters[k] not in set(clusters[cc[t]].tolist())]) for _,t in FIXED]
nd=[len([k for k in range(len(FL)) if clusters[k] not in set(clusters[cc[t]].tolist()) and IND[k]]) for _,t in FIXED]
pr(f'\n--- PREDICTED logKaw {time.strftime("%H:%M")} | pred-vs-truth r=0.991, in-domain MAE 0.173 ---')
pr(f'    train sizes full {nf} | in-domain-only {nd}')
CFG=[("pred logKaw, train ~780",       False,(4,),False,True),
     ("pred logKaw + BDE, train ~780", False,(4,),False,False),
     ("structure only, in-domain",     False,(),  True, True),
     ("pred logKaw, in-domain",        False,(4,),True, True)]
for lbl,ub,pc,dom,zb in CFG:
    try:
        ZB[0]=zb; t=time.time(); O=run_clean(ub,pc,dom); e=O.mean(0)
        pf=np.mean([r2_score(Y[ti],e[ti]) for _,ti in FIXED]); lo,hi=boot(e)
        pr(f'{lbl:32} {mean_absolute_error(Y,e):7.4f} [{lo:.4f},{hi:.4f}] {r2_score(Y,e):+8.4f} {pf:+11.4f}   [{(time.time()-t)/60:.1f} min]')
        np.save(os.path.join(HERE,"prot3_"+lbl.replace(" ","_").replace(",","").replace("+","p").replace("~","")+".npy"),O)
    except Exception as ex:
        pr(f'{lbl:32} FAILED: {type(ex).__name__}: {ex}')
pr("done3 "+time.strftime("%H:%M"))

# Full-batch GPU training. One mega-graph per split -> no per-batch Python overhead.
import os, sys, time, pickle, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
import torch, torch.nn as nn
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
import scipy.stats as st

HERE=os.path.dirname(os.path.abspath(__file__))
LOG=open(os.path.join(HERE,'gpu_results.log'),'a',buffering=1)
def say(*a):
    s=' '.join(str(x) for x in a); print(s,flush=True); LOG.write(s+'\n')
dev='cuda' if torch.cuda.is_available() else 'cpu'
if dev=='cuda': torch.cuda.set_per_process_memory_fraction(0.15)
say(f'\n===== {time.strftime("%H:%M")} | {torch.cuda.get_device_name(0) if dev=="cuda" else dev} | full-batch =====')

T=pd.read_csv(os.path.join(HERE,'tox_832.csv'))
DFTC=['dipole_moment_debye','oxidation_potential_V_vs_SHE','reduction_potential_V_vs_SHE',
      'logKow','logKaw','homo_lumo_gap_eV']
y=T.pLD50.values.astype(np.float32); clusters=T.cluster.values
P=T[DFTC].values.astype(np.float32)
cc=np.where(np.isfinite(P).all(1))[0]
FL=pickle.load(open(os.path.join(HERE,'tox_graphs.pkl'),'rb'))
_bg=pickle.load(open(os.path.join(HERE,'bde_graphs.pkl'),'rb'))
keys=_bg['keys']; BDE_ARR=_bg['arrays']
TG=pd.read_csv(os.path.join(HERE,'bde_targets.csv'))
TG['gi']=TG.key.map({k:i for i,k in enumerate(keys)})
Y=y[cc]; NPROP=6; ND=53+NPROP; ED=31
yT=torch.tensor(y,device=dev)
say(f'tox {len(FL)} | eval {len(cc)} ({len(set(clusters[cc]))} clusters) | BDE {len(keys)} graphs, {len(TG)} labels')

def mega(arrs, props=None):
    """collate a list of (X,EI,EA) into ONE graph; returns GPU tensors + batch index"""
    xs,eis,eas,bid=[],[],[],[]; off=0; eoff=[]; e=0
    for b,(X,EI,EA) in enumerate(arrs):
        X=X.copy(); EA=EA.copy(); X[:,-2:]=0.; EA[:,-2:]=0.
        pc=np.zeros((len(X),NPROP),np.float32)
        if props is not None: pc[:]=props[b]
        xs.append(np.concatenate([X,pc],1)); eas.append(EA); eis.append(EI+off)
        bid.append(np.full(len(X),b)); eoff.append(e); off+=len(X); e+=EA.shape[0]
    return (torch.tensor(np.concatenate(xs),device=dev),
            torch.tensor(np.concatenate(eis,1),device=dev),
            torch.tensor(np.concatenate(eas),device=dev),
            torch.tensor(np.concatenate(bid),dtype=torch.long,device=dev), eoff)

# --- BDE task collated ONCE: all 642 graphs, all 10030 labels, one forward pass ---
BX,BEI,BEA,BBI,beoff=mega(BDE_ARR)
bmu,bsd=float(TG.bde.mean()),float(TG.bde.std())
b_eidx=torch.tensor([beoff[g]+e for g,e in zip(TG.gi.values,TG.edge.values)],dtype=torch.long,device=dev)
b_tgt=torch.tensor(((TG.bde.values-bmu)/bsd).astype(np.float32),device=dev)
b_solv=torch.zeros(len(TG),3,device=dev); b_solv[torch.arange(len(TG)),torch.tensor(TG.solv.values)]=1.
say(f'BDE mega-graph: {BX.shape[0]} atoms, {BEA.shape[0]} directed edges, {len(TG)} targets')

CACHE={}
def tox_mega(idx,pcols):
    k=(tuple(idx),tuple(pcols))
    if k not in CACHE:
        pr=None
        if pcols:
            pr=np.zeros((len(idx),NPROP),np.float32)
            for r,i in enumerate(idx):
                for j in pcols: pr[r,j]=(P[i,j]-np.nanmean(P[cc,j]))/(np.nanstd(P[cc,j])+1e-6)
        CACHE[k]=mega([FL[i] for i in idx],pr)
    return CACHE[k]

class MT(nn.Module):
    def __init__(s,nd,ed,h=64,L=3,p=0.1):
        super().__init__()
        s.emb=nn.Sequential(nn.Linear(nd,h),nn.ReLU())
        s.msg=nn.ModuleList([nn.Sequential(nn.Linear(2*h+ed,h),nn.ReLU(),nn.Linear(h,h)) for _ in range(L)])
        s.upd=nn.ModuleList([nn.Sequential(nn.Linear(2*h,h),nn.ReLU()) for _ in range(L)])
        s.bn=nn.ModuleList([nn.BatchNorm1d(h) for _ in range(L)])
        s.tox=nn.Sequential(nn.Linear(2*h,h),nn.ReLU(),nn.Dropout(p),nn.Linear(h,1))
        s.bde=nn.Sequential(nn.Linear(h+ed+3,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,1))
        s.L=L
    def enc(s,x,ei,ea):
        h=s.emb(x); src,dst=ei[0],ei[1]
        for l in range(s.L):
            mm=s.msg[l](torch.cat([h[src],h[dst],ea],1))
            h=s.bn[l](s.upd[l](torch.cat([h,torch.zeros_like(h).index_add_(0,dst,mm)],1)))+h
        return h
    def ptox(s,X):
        x,ei,ea,bid,_=X; h=s.enc(x,ei,ea); nb=int(bid.max())+1
        sm=torch.zeros(nb,h.shape[1],device=h.device).index_add_(0,bid,h)
        cnt=torch.zeros(nb,1,device=h.device).index_add_(0,bid,torch.ones(len(h),1,device=h.device)).clamp(min=1)
        return s.tox(torch.cat([sm,sm/cnt],1)).squeeze(-1)
    def pbde(s,eidx,solv):
        h=s.enc(BX,BEI,BEA)
        return s.bde(torch.cat([h[BEI[0][eidx]]+h[BEI[1][eidx]],BEA[eidx],solv],1)).squeeze(-1)

def train_one(tr,te,seed,use_bde=False,pcols=(),epochs=3000,pat=250,lr=3e-3):
    torch.manual_seed(seed); np.random.seed(seed)
    rs=np.random.RandomState(seed); pp=rs.permutation(len(tr)); c=int(.85*len(tr))
    a,b=tr[pp[:c]],tr[pp[c:]]
    A=tox_mega(a,pcols); B=tox_mega(b,pcols); TE=tox_mega(te,pcols)
    ya=yT[torch.tensor(a,device=dev)]; mu,sd=float(y[a].mean()),float(y[a].std()+1e-6)
    net=MT(ND,ED).to(dev)
    with torch.no_grad(): net.emb[0].weight[:,51:]=0.
    opt=torch.optim.Adam(net.parameters(),lr=lr,weight_decay=1e-5)
    best=1e9;bst=None;bad=0
    for ep in range(epochs):
        net.train(); opt.zero_grad()
        loss=nn.functional.mse_loss(net.ptox(A),(ya-mu)/sd)
        if use_bde:
            sub_=torch.randperm(len(TG),device=dev)[:4000]
            loss=loss+nn.functional.mse_loss(net.pbde(b_eidx[sub_],b_solv[sub_]),b_tgt[sub_])
        if not torch.isfinite(loss): break
        loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),5.0); opt.step()
        if ep%5==0:
            net.eval()
            with torch.no_grad(): pv=(net.ptox(B)*sd+mu).cpu().numpy()
            l=float(np.abs(pv-y[b]).mean())
            if np.isfinite(l) and l<best-1e-4: best=l;bst={k:v.clone() for k,v in net.state_dict().items()};bad=0
            else:
                bad+=5
                if bad>=pat: break
    if bst is not None: net.load_state_dict(bst)
    net.eval()
    with torch.no_grad(): return (net.ptox(TE)*sd+mu).cpu().numpy()

def run_cv(folds,seeds,use_bde=False,pcols=()):
    O=np.zeros((len(seeds),len(cc)))
    for si,s in enumerate(seeds):
        for tr_i,te_i in folds:
            te=cc[te_i]; ts=set(te.tolist())
            tr=np.array([k for k in range(len(FL)) if k not in ts])
            O[si,te_i]=train_one(tr,te,s,use_bde,pcols)
    return O
def rand_cluster_folds(cl,rng,n=5):
    uq=rng.permutation(np.unique(cl)); load=np.zeros(n); bins=[[] for _ in range(n)]
    for c in uq:
        k=int(np.argmin(load)); bins[k].append(c); load[k]+=int((cl==c).sum())
    out=[]
    for k in range(n):
        te=np.isin(cl,bins[k])
        if te.sum()==0 or te.sum()==len(cl): return None
        out.append((np.where(~te)[0],np.where(te)[0]))
    return out

t0=time.time()
fixed=list(GroupKFold(5).split(cc,groups=clusters[cc]))
O=run_cv(fixed,[0]); say(f'\n[timing] one seed, 5 folds: {time.time()-t0:.0f}s  '
                         f'MAE {mean_absolute_error(Y,O[0]):.4f} R2 {r2_score(Y,O[0]):+.4f}')
O=run_cv(fixed,[0,1,2])
say(f'[PHASE 1] sanity, fixed folds, 3 seeds (CPU gave MAE 0.508 / R2 0.731)')
say(f'  MAE {np.mean([mean_absolute_error(Y,o) for o in O]):.4f}  ens R2 {r2_score(Y,O.mean(0)):+.4f}'
    f'  [{(time.time()-t0)/60:.1f} min]')
np.save(os.path.join(HERE,'p1.npy'),O.mean(0))

say(f'\n[PHASE 2] 25 RANDOM cluster partitions x 2 seeds  (fold composition varies)')
maes=[];r2s=[];pf=[]
for rep in range(25):
    f=rand_cluster_folds(clusters[cc],np.random.RandomState(500+rep))
    if f is None: continue
    o=run_cv(f,[0,1]).mean(0)
    maes.append(mean_absolute_error(Y,o)); r2s.append(r2_score(Y,o))
    for tr,te in f: pf.append(r2_score(Y[te],o[te]))
    if rep%5==0: say(f'  rep {rep:2}: MAE {maes[-1]:.4f} R2 {r2s[-1]:+.4f} [{(time.time()-t0)/60:.1f} min]')
maes=np.array(maes);r2s=np.array(r2s);pf=np.array(pf)
say(f'  --> ACROSS {len(maes)} PARTITIONS: MAE {maes.mean():.4f} +- {maes.std():.4f} (range {maes.min():.3f}-{maes.max():.3f})')
say(f'      pooled R2 {r2s.mean():+.4f} +- {r2s.std():.4f} (range {r2s.min():+.3f} to {r2s.max():+.3f})')
say(f'      per-fold R2 over {len(pf)} folds: {pf.mean():+.4f} +- {pf.std():.4f}')
np.save(os.path.join(HERE,'p2.npy'),np.vstack([maes,r2s]))

say(f'\n[PHASE 3] Route C: BDE multi-task, and DFT properties, 8 seeds, fixed folds')
SEEDS=list(range(8)); res={}
for lbl,ub,pc in [('tox only',False,()),('+ BDE multi-task',True,()),
                  ('+ logKaw',False,(4,)),('+ BDE + logKaw',True,(4,)),
                  ('+ all 6 DFT',False,(0,1,2,3,4,5)),('+ BDE + all 6',True,(0,1,2,3,4,5))]:
    O=run_cv(fixed,SEEDS,ub,pc); res[lbl]=O
    say(f'  {lbl:20} MAE {np.mean([mean_absolute_error(Y,o) for o in O]):.4f}'
        f'+-{np.std([mean_absolute_error(Y,o) for o in O]):.4f}  '
        f'ens R2 {r2_score(Y,O.mean(0)):+.4f}  [{(time.time()-t0)/60:.1f} min]')
    np.save(os.path.join(HERE,f'p3_{lbl.replace(" ","_").replace("+","")}.npy'),O)
ref=np.array([mean_absolute_error(Y,o) for o in res['tox only']])
say('  --- paired by seed, change in MAE vs tox-only (negative = better) ---')
for lbl in res:
    if lbl=='tox only': continue
    v=np.array([mean_absolute_error(Y,o) for o in res[lbl]])
    say(f'  {lbl:20} dMAE {v.mean()-ref.mean():+.4f}  paired p={st.ttest_rel(v,ref).pvalue:.4f}')
say(f'\nDONE in {(time.time()-t0)/60:.1f} min')

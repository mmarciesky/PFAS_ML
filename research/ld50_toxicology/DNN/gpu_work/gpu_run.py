# Runs on nateb's RTX 5080. VRAM capped so the card stays shareable.
import os, sys, time, pickle, numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
import torch, torch.nn as nn
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

HERE=os.path.dirname(os.path.abspath(__file__))
LOG=open(os.path.join(HERE,'gpu_results.log'),'a',buffering=1)
def say(*a):
    s=' '.join(str(x) for x in a); print(s,flush=True); LOG.write(s+'\n')

dev='cuda' if torch.cuda.is_available() else 'cpu'
if dev=='cuda':
    torch.cuda.set_per_process_memory_fraction(0.15)      # ~2.4 GB of 16 GB -> leave the card usable
    torch.backends.cudnn.benchmark=True
say(f'\n===== {time.strftime("%Y-%m-%d %H:%M")} | device {dev} '
    f'{torch.cuda.get_device_name(0) if dev=="cuda" else ""} | VRAM cap 15% =====')

T=pd.read_csv(os.path.join(HERE,'tox_832.csv'))
DFTC=['dipole_moment_debye','oxidation_potential_V_vs_SHE','reduction_potential_V_vs_SHE',
      'logKow','logKaw','homo_lumo_gap_eV']
y=T.pLD50.values.astype(np.float32); clusters=T.cluster.values
P=T[DFTC].values.astype(np.float32)
cc=np.where(np.isfinite(P).all(1))[0]
FL=pickle.load(open(os.path.join(HERE,'tox_graphs.pkl'),'rb'))          # list of (X,EI,EA)
_bg=pickle.load(open(os.path.join(HERE,'bde_graphs.pkl'),'rb'))
keys=_bg['keys']; BDE_ARR=_bg['arrays']
TG=pd.read_csv(os.path.join(HERE,'bde_targets.csv'))
TG['gi']=TG.key.map({k:i for i,k in enumerate(keys)})
Y=y[cc]; NPROP=6; ND=53+NPROP; ED=31
say(f'tox graphs {len(FL)} | eval set {len(cc)} | clusters in eval {len(set(clusters[cc]))} '
    f'| BDE graphs {len(keys)} | BDE labels {len(TG)}')

# ---- pre-move every graph to GPU once ----
def prep(t):
    X=t[0].copy(); EI=t[1]; EA=t[2].copy()
    X[:,-2:]=0.; EA[:,-2:]=0.                 # BDE channels never used as INPUT anywhere here
    X=np.concatenate([X,np.zeros((len(X),NPROP),np.float32)],1)
    return (torch.tensor(X,device=dev),torch.tensor(EI,device=dev),torch.tensor(EA,device=dev))
TOX=[prep(t) for t in FL]
BDEG=[prep(t) for t in BDE_ARR]
bmu,bsd=float(TG.bde.mean()),float(TG.bde.std())
tg_gi=torch.tensor(TG.gi.values,device=dev); tg_e=torch.tensor(TG.edge.values,device=dev)
tg_b=torch.tensor(((TG.bde.values-bmu)/bsd).astype(np.float32),device=dev)
tg_s=torch.tensor(TG.solv.values,device=dev)
yT=torch.tensor(y,device=dev)

def collate(items):
    xs,eis,eas,bid=[],[],[],[]; off=0; eoff=[]; e=0
    for b,(X,EI,EA) in enumerate(items):
        xs.append(X); eas.append(EA); eis.append(EI+off)
        bid.append(torch.full((len(X),),b,dtype=torch.long,device=dev))
        eoff.append(e); off+=len(X); e+=EA.shape[0]
    return torch.cat(xs),torch.cat(eis,1),torch.cat(eas),torch.cat(bid),eoff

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
            agg=torch.zeros_like(h).index_add_(0,dst,mm)
            h=s.bn[l](s.upd[l](torch.cat([h,agg],1)))+h
        return h
    def ptox(s,x,ei,ea,bid,nb):
        h=s.enc(x,ei,ea)
        sm=torch.zeros(nb,h.shape[1],device=h.device).index_add_(0,bid,h)
        cnt=torch.zeros(nb,1,device=h.device).index_add_(0,bid,torch.ones(len(h),1,device=h.device)).clamp(min=1)
        return s.tox(torch.cat([sm,sm/cnt],1)).squeeze(-1)
    def pbde(s,x,ei,ea,eidx,solv):
        h=s.enc(x,ei,ea)
        a=h[ei[0][eidx]]+h[ei[1][eidx]]
        return s.bde(torch.cat([a,ea[eidx],solv],1)).squeeze(-1)

def train_one(tr_idx,te_idx,seed,use_bde=False,epochs=400,pat=40,bs=128):
    torch.manual_seed(seed); np.random.seed(seed)
    rs=np.random.RandomState(seed); pp=rs.permutation(len(tr_idx)); c=int(.85*len(tr_idx))
    a,b=tr_idx[pp[:c]],tr_idx[pp[c:]]
    mu,sd=float(y[a].mean()),float(y[a].std()+1e-6)
    net=MT(ND,ED).to(dev)
    with torch.no_grad(): net.emb[0].weight[:,51:]=0.
    opt=torch.optim.Adam(net.parameters(),lr=2e-3,weight_decay=1e-5)
    VA=collate([TOX[i] for i in b]); best=1e9;bst=None;bad=0
    perm=torch.randperm(len(TG),device=dev); ptr=0
    for ep in range(epochs):
        net.train(); order=np.random.permutation(len(a))
        for s0 in range(0,len(order),bs):
            ii=a[order[s0:s0+bs]]
            X,EI,EA,BI,_=collate([TOX[i] for i in ii]); opt.zero_grad()
            loss=nn.functional.mse_loss(net.ptox(X,EI,EA,BI,len(ii)),(yT[ii]-mu)/sd)
            if use_bde:
                if ptr+256>len(TG): perm=torch.randperm(len(TG),device=dev); ptr=0
                blk=perm[ptr:ptr+256]; ptr+=256
                gl=torch.unique(tg_gi[blk]); gmap={int(g):i for i,g in enumerate(gl)}
                items=[BDEG[int(g)] for g in gl]
                bx,bei,bea,bbi,eoff=collate(items)
                eidx=torch.tensor([eoff[gmap[int(g)]]+int(e) for g,e in
                                   zip(tg_gi[blk].tolist(),tg_e[blk].tolist())],device=dev)
                sv=torch.zeros(len(blk),3,device=dev); sv[torch.arange(len(blk),device=dev),tg_s[blk]]=1.
                loss=loss+nn.functional.mse_loss(net.pbde(bx,bei,bea,eidx,sv),tg_b[blk])
            if not torch.isfinite(loss): break
            loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),5.0); opt.step()
        net.eval()
        with torch.no_grad():
            pv=(net.ptox(VA[0],VA[1],VA[2],VA[3],len(b))*sd+mu).cpu().numpy()
        l=float(np.abs(pv-y[b]).mean())
        if np.isfinite(l) and l<best-1e-4: best=l;bst={k:v.clone() for k,v in net.state_dict().items()};bad=0
        else:
            bad+=1
            if bad>=pat: break
    if bst is not None: net.load_state_dict(bst)
    TE=collate([TOX[i] for i in te_idx]); net.eval()
    with torch.no_grad():
        return (net.ptox(TE[0],TE[1],TE[2],TE[3],len(te_idx))*sd+mu).cpu().numpy()

def run_cv(folds,seeds,use_bde=False):
    O=np.zeros((len(seeds),len(cc)))
    for si,s in enumerate(seeds):
        for tr_i,te_i in folds:
            te=cc[te_i]; te_set=set(te.tolist())
            tr=np.array([k for k in range(len(FL)) if k not in te_set])
            O[si,te_i]=train_one(tr,te,s,use_bde)
    return O

def rand_cluster_folds(cl,rng,n=5):
    """assign whole clusters to folds in random order -> varies fold COMPOSITION"""
    uq=rng.permutation(np.unique(cl)); load=np.zeros(n); bins=[[] for _ in range(n)]
    for c in uq:
        k=int(np.argmin(load)); bins[k].append(c); load[k]+=int((cl==c).sum())
    out=[]
    for k in range(n):
        te=np.isin(cl,bins[k])
        if te.sum()==0 or te.sum()==len(cl): return None
        out.append((np.where(~te)[0],np.where(te)[0]))
    return out

# ================= PHASE 1: sanity check vs the CPU result =================
t0=time.time()
fixed=list(GroupKFold(5).split(cc,groups=clusters[cc]))
O=run_cv(fixed,[0,1,2])
say(f'\n[PHASE 1] sanity, fixed folds, 3 seeds  (CPU gave MAE 0.508 / R2 0.731)')
say(f'  MAE {np.mean([mean_absolute_error(Y,o) for o in O]):.4f}  '
    f'ens R2 {r2_score(Y,O.mean(0)):+.4f}  [{(time.time()-t0)/60:.1f} min]')
np.save(os.path.join(HERE,'gpu_phase1.npy'),O.mean(0))

# ================= PHASE 2: the missing uncertainty test =================
say(f'\n[PHASE 2] 20 RANDOM cluster partitions x 2 seeds -- fold composition varies')
maes=[];r2s=[];pf=[]
for rep in range(20):
    rng=np.random.RandomState(500+rep)
    f=rand_cluster_folds(clusters[cc],rng)
    if f is None: continue
    O=run_cv(f,[0,1])
    o=O.mean(0); maes.append(mean_absolute_error(Y,o)); r2s.append(r2_score(Y,o))
    for tr,te in f: pf.append((len(te),mean_absolute_error(Y[te],o[te]),r2_score(Y[te],o[te])))
    say(f'  rep {rep:2}: MAE {maes[-1]:.4f}  R2 {r2s[-1]:+.4f}   [{(time.time()-t0)/60:.1f} min]')
maes=np.array(maes); r2s=np.array(r2s)
say(f'  --> ACROSS {len(maes)} PARTITIONS: MAE {maes.mean():.4f} +- {maes.std():.4f} '
    f'(range {maes.min():.3f}-{maes.max():.3f})')
say(f'      R2 {r2s.mean():+.4f} +- {r2s.std():.4f} (range {r2s.min():+.3f} to {r2s.max():+.3f})')
pf=np.array(pf)
say(f'      per-fold R2 across all {len(pf)} folds: {pf[:,2].mean():+.4f} +- {pf[:,2].std():.4f}')
np.save(os.path.join(HERE,'gpu_phase2.npy'),np.vstack([maes,r2s]))

# ================= PHASE 3: BDE multi-task, properly seeded =================
say(f'\n[PHASE 3] Route C: BDE multi-task vs tox-only, fixed folds, 6 seeds')
res={}
for lbl,ub in [('tox only',False),('tox + BDE multi-task',True)]:
    O=run_cv(fixed,list(range(6)),ub); res[lbl]=O
    say(f'  {lbl:22} MAE {np.mean([mean_absolute_error(Y,o) for o in O]):.4f}  '
        f'per-seed R2 {np.mean([r2_score(Y,o) for o in O]):+.4f}'
        f'+-{np.std([r2_score(Y,o) for o in O]):.4f}  ens {r2_score(Y,O.mean(0)):+.4f}  '
        f'[{(time.time()-t0)/60:.1f} min]')
    np.save(os.path.join(HERE,f'gpu_phase3_{"bde" if ub else "tox"}.npy'),O)
a=np.array([mean_absolute_error(Y,o) for o in res['tox only']])
b=np.array([mean_absolute_error(Y,o) for o in res['tox + BDE multi-task']])
import scipy.stats as st
say(f'  --> BDE multi-task effect on MAE: {b.mean()-a.mean():+.4f} (negative = better), '
    f'paired-by-seed p={st.ttest_rel(a,b).pvalue:.4f}')
say(f'\nDONE in {(time.time()-t0)/60:.1f} min')

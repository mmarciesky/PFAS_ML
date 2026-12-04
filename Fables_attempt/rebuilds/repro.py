import json,glob,os,pandas as pd,sys
sys.path.insert(0,'lib'); from endpoints import ENDPOINTS
rows=[]
for k,s in sorted(ENDPOINTS.items(),key=lambda x:x[1]['order']):
    f=f'results/{k}_results.csv'
    if not os.path.exists(f): rows.append(dict(endpoint=k,status='NOT RUN')); continue
    d=pd.read_csv(f); a=d[(d.subset=='all')&d.model.str.startswith('A')].sort_values('rmse')
    if not len(a): continue
    best=a.iloc[0]
    pr, pm = s['pub_r2'], s['pub_rmse']
    if pm is None and pr is None: st='no published metric - baseline established'
    elif pm is None: st=f"pub R2 {pr} | ours {best.r2:.3f}"
    else:
        d_=best.rmse-pm
        st=f"pub RMSE {pm} | ours {best.rmse:.3f} ({d_:+.2f}) " + ("REPRODUCED" if abs(d_)<=0.10*pm else ("BETTER" if d_<0 else "not reproduced"))
    rows.append(dict(endpoint=k,n_test=int(best.n),status=st))
R=pd.DataFrame(rows); pd.set_option('display.width',200)
print(R.to_string(index=False)); R.to_csv('results/REPRODUCTION.csv',index=False)

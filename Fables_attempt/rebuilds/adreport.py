import glob, os, pandas as pd, numpy as np
rows=[]
for f in sorted(glob.glob('cache/*_test_*.parquet')):
    k=os.path.basename(f).split('_test_')[0]
    d=pd.read_parquet(f)
    ad=[c for c in d.columns if c.endswith('_indomain')]
    if not ad: continue
    r={'endpoint':k,'n':len(d)}
    for c in ad: r[c.replace('_indomain','')]=round(100*d[c].mean(),1)
    rows.append(r)
A=pd.DataFrame(rows)
pd.set_option('display.width',200)
print("SHARE OF TEST COMPOUNDS INSIDE EACH DFT MODEL'S TRAINING DOMAIN (%)")
print(A.to_string(index=False))
num=A.select_dtypes(include=[np.number]).drop(columns=['n'],errors='ignore')
print()
print("median across endpoints:")
print(num.median().round(1).to_string())
A.to_csv('results/APPLICABILITY_DOMAIN.csv',index=False)

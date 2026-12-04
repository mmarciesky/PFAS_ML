import pandas as pd, numpy as np

b = pd.read_csv('benchmark_rows.csv')
c = pd.read_csv('data/COSMO_K_PFAS.csv')

def stats(exp, pred):
    exp = np.asarray(exp, float); pred = np.asarray(pred, float)
    res = pred - exp
    mae = np.abs(res).mean(); rmse = np.sqrt((res**2).mean()); bias = res.mean()
    # R2 against the 1:1 line (agreement): 1 - SSres/SStot
    r2_11 = 1 - (res**2).sum() / ((exp - exp.mean())**2).sum()
    # Pearson r^2 (correlation / ranking only, ignores offset and scale)
    r = np.corrcoef(exp, pred)[0, 1]
    # OLS slope of pred on exp
    slope, icept = np.polyfit(exp, pred, 1)
    return dict(n=len(exp), MAE=mae, RMSE=rmse, bias=bias, R2_1to1=r2_11, r2_pearson=r**2, slope=slope, intercept=icept)

for prop, cosmo_col in [('logKow', 'logKOW'), ('logKaw', 'logKAW')]:
    sub = b[(b['prop'] == prop) & (~b['strong_acid'].astype(bool))].copy()
    sub = sub.dropna(subset=['value', 'dft'])
    m = sub.merge(c[['InCHIKey', cosmo_col, 'species']], left_on='inchikey', right_on='InCHIKey', how='inner')
    m = m[m['species'].astype(str).str.lower().eq('neutral')] if 'species' in m else m
    m = m.dropna(subset=[cosmo_col]).drop_duplicates(subset='inchikey')
    print("=" * 78)
    print(f"{prop}: full benchmark n={len(sub)} | with a COSMO-RS value n={len(m)}")
    if len(sub):
        s = stats(sub['value'], sub['dft'])
        print(f"  OUR DFT, full set     n={s['n']:3d}  MAE {s['MAE']:.3f}  RMSE {s['RMSE']:.3f}  bias {s['bias']:+.3f}  slope {s['slope']:.3f}  R2(1:1) {s['R2_1to1']:+.3f}  r2(corr) {s['r2_pearson']:.3f}")
    if len(m) >= 3:
        for lab, col in [('OUR DFT ', 'dft'), ('COSMO-RS', cosmo_col)]:
            s = stats(m['value'], m[col])
            print(f"  {lab}, shared       n={s['n']:3d}  MAE {s['MAE']:.3f}  RMSE {s['RMSE']:.3f}  bias {s['bias']:+.3f}  slope {s['slope']:.3f}  R2(1:1) {s['R2_1to1']:+.3f}  r2(corr) {s['r2_pearson']:.3f}")
        print(f"  exp spread on shared set: sd={m['value'].std():.3f}  range {m['value'].min():.2f} to {m['value'].max():.2f}")

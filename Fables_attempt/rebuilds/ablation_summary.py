import glob, os
import pandas as pd, numpy as np
rows = []
for f in sorted(glob.glob('results/*_ablation.csv')):
    k = os.path.basename(f).replace('_ablation.csv', '')
    d = pd.read_csv(f); d['endpoint'] = k
    rows.append(d)
A = pd.concat(rows, ignore_index=True)
A.to_csv('results/ABLATION_ALL.csv', index=False)
pd.set_option('display.width', 220)

ORDER = ['logKow ALONE','logKaw ALONE','dipole ALONE','gap_neutral ALONE','gap_anionic ALONE',
         'oxidation ALONE','reduction ALONE','gap (both states)','redox (ox + red)',
         'partition (Kow + Kaw)','BDE scalars ONLY','all 7 scalars (no BDE)','EVERYTHING']

for sub in ['all', 'fluorinated', 'run>=4 (PFAS)']:
    g = A[A.subset == sub]
    if not len(g): continue
    piv = g.pivot_table(index='feature', columns='endpoint', values='pct')
    piv = piv.reindex([o for o in ORDER if o in piv.index])
    summ = pd.DataFrame({
        'median %': piv.median(axis=1).round(1),
        'helped': (piv < 0).sum(axis=1).astype(str) + '/' + piv.notna().sum(axis=1).astype(str),
        'best %': piv.min(axis=1).round(1),
        'best endpoint': piv.idxmin(axis=1),
        'worst %': piv.max(axis=1).round(1)})
    print(f'===== {sub.upper()} =====')
    print(summ.to_string())
    print()

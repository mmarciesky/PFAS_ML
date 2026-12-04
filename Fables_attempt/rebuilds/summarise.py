import json, glob, os
import pandas as pd, numpy as np
rows = []
for f in sorted(glob.glob('results/*_results.csv')):
    k = os.path.basename(f).replace('_results.csv', '')
    d = pd.read_csv(f)
    for sub in ['all', 'fluorinated', 'run>=4 (PFAS)']:
        s = d[(d.subset == sub) & d.rmse.notna()]
        if not len(s): continue
        base = s[s.model.str.startswith('A')].sort_values('rmse')
        dft  = s[s.model.str.startswith('B')].sort_values('rmse')
        free = s[s.model.str.startswith('C')].sort_values('rmse')
        best = s.sort_values('rmse').iloc[0]
        rows.append(dict(endpoint=k, subset=sub, n=int(best.n),
            best_A=round(base.rmse.iloc[0], 4) if len(base) else np.nan,
            best_B=round(dft.rmse.iloc[0], 4) if len(dft) else np.nan,
            best_C=round(free.rmse.iloc[0], 4) if len(free) else np.nan,
            overall_best=round(best.rmse, 4), best_model=best.model,
            dft_in_winner=bool('dft' in best.model.lower() or 'DFT' in best.model)))
S = pd.DataFrame(rows)
S['B_vs_A_pct'] = ((S.best_B - S.best_A) / S.best_A * 100).round(1)
S['C_vs_A_pct'] = ((S.best_C - S.best_A) / S.best_A * 100).round(1)
S.to_csv('results/CROSS_ENDPOINT_SUMMARY.csv', index=False)
pd.set_option('display.width', 250)
print(S[['endpoint','subset','n','best_A','best_B','B_vs_A_pct','best_C','C_vs_A_pct','dft_in_winner']].to_string(index=False))
print()
print('=== DID THE DFT FEATURES HELP? (negative % = lower error) ===')
for sub in ['all', 'fluorinated', 'run>=4 (PFAS)']:
    g = S[S.subset == sub]
    if not len(g): continue
    print("%-16s endpoints=%2d  median B-vs-A %+6.1f%%  helped %d/%d  DFT in overall winner %d/%d" %
          (sub, len(g), g.B_vs_A_pct.median(), (g.B_vs_A_pct < 0).sum(), len(g),
           g.dft_in_winner.sum(), len(g)))

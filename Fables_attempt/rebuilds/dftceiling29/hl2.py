import pandas as pd
d = pd.read_csv('DFT_CEILING.csv')
r = d.dropna(subset=['mae_control','mae_arm']).iloc[0]
print("SIGN CHECK")
print(f"  mae_control={r.mae_control:.4f} mae_arm={r.mae_arm:.4f} delta_mae={r.delta_mae:.4f} delta_mae_pct={r.delta_mae_pct:.3f} mae_helped={r.mae_helped}")
print(f"  control-arm={r.mae_control-r.mae_arm:.4f}  arm-control={r.mae_arm-r.mae_control:.4f}")
print(f"  -> arm is {'BETTER' if r.mae_arm<r.mae_control else 'WORSE'}; mae_helped agrees? {bool(r.mae_helped)==bool(r.mae_arm<r.mae_control)}")
print()
d = d.dropna(subset=['mae_control','mae_arm'])
print("OVERALL mae_helped True:", int(d.mae_helped.sum()), "/", len(d))
print()
for tr in ['as_shipped','leak_free']:
    for ss in ['all','fluorinated','run>=4 (PFAS)']:
        s = d[(d.track==tr)&(d.subset==ss)]
        if s.empty: continue
        s = s.assign(ratio=s.mae_arm/s.mae_control)
        b = s.loc[s.groupby('endpoint').ratio.idxmin()]
        b = b.assign(pct_better=(1-b.ratio)*100)
        print("="*95)
        print(f"TRACK={tr}  SUBSET={ss}  rows={len(s)}  (best DFT arm per endpoint)")
        print(b[['endpoint','arm','model','n','mae_control','mae_arm','pct_better','mae_pooled_sd_pct','mae_exceeds_spread','mae_helped']].sort_values('pct_better',ascending=False).to_string(index=False))
        print(f"  arm BETTER: {int((b.ratio<1).sum())}/{len(b)}   and exceeding spread: {int(((b.ratio<1)&b.mae_exceeds_spread).sum())}")
